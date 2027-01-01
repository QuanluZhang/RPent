# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lightweight edge HTTP streaming speaker and half-duplex microphone server.

Uses only the Python standard library so it can run standalone on low-power
robot SBCs (e.g. Radxa Cubie A7Z, Raspberry Pi, Jetson) without installing
full RPent or disturbing real-time locomotion control loops:
  - ``GET /healthz``: status, speaking/listening flags, and resolved devices
  - ``POST /audio/play?format=wav|pcm&interrupt=0|1``: streams incoming chunks
    into ``aplay`` (or a pluggable backend) with per-utterance cancellation
  - ``POST /audio/stop``: interrupts active playback and microphone recording
  - ``POST /audio/listen?duration_s=<float>``: acquires the half-duplex audio
    lock, honors the speaker echo guard (plus optional ready chime), and
    records WAV audio via ``arecord`` (or a pluggable backend)
"""

from __future__ import annotations

import argparse
import inspect
import io
import json
import logging
import math
import re
import shutil
import struct
import subprocess
import threading
import time
import wave
from collections.abc import Iterable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Literal, Protocol
from urllib.parse import parse_qs, urlparse

try:
    from rpent.utils.logging import get_logger
except ImportError:  # pragma: no cover - standalone SBC execution without full RPent

    def get_logger(name: str) -> logging.Logger:
        """Fallback logger when running standalone on a robot SBC."""
        return logging.getLogger(name)


logger = get_logger("voice.audio_server")

_ALSA_CARD_LINE_RE = re.compile(
    r"^card\s+(\d+):\s*([^\s\[]+)\s*\[([^\]]*)\],\s*device\s+(\d+):\s*(.*)$",
    re.IGNORECASE,
)


def parse_alsa_usb_device(list_output: str) -> str | None:
    """Return a stable ``plughw:CARD=<id>,DEV=<n>`` string for the first USB audio card."""
    for raw_line in list_output.splitlines():
        match = _ALSA_CARD_LINE_RE.match(raw_line.strip())
        if not match:
            continue
        _card_num, card_id, card_label, dev_num, dev_desc = match.groups()
        combined = f"{card_id} {card_label} {dev_desc}".lower()
        if "usb" in combined:
            return f"plughw:CARD={card_id},DEV={dev_num}"
    return None


def discover_alsa_device(kind: Literal["playback", "capture"]) -> str | None:
    """Auto-detect a USB ALSA playback or capture device via ``aplay -l`` / ``arecord -l``."""
    binary = shutil.which("aplay" if kind == "playback" else "arecord")
    if binary is None:
        return None
    try:
        result = subprocess.run(
            [binary, "-l"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return parse_alsa_usb_device(result.stdout)


def _silent_wav(duration_s: float, sample_rate: int = 16000) -> bytes:
    """Generate deterministic silent 16-bit mono PCM WAV bytes for mock/offline runs."""
    frames = max(1, int(round(duration_s * sample_rate)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * frames)
    return buf.getvalue()


def _listen_cue_wav(
    *,
    frequency_hz: float = 880.0,
    duration_s: float = 0.08,
    sample_rate: int = 16000,
    amplitude: float = 0.25,
) -> bytes:
    """Generate a short soft chime WAV indicating the microphone is about to open."""
    frames = max(1, int(round(duration_s * sample_rate)))
    fade = max(1, int(round(0.01 * sample_rate)))
    samples = bytearray()
    for i in range(frames):
        env = 1.0
        if i < fade:
            env = i / fade
        elif i >= frames - fade:
            env = (frames - 1 - i) / fade
        value = int(
            32767
            * amplitude
            * env
            * math.sin(2.0 * math.pi * frequency_hz * (i / sample_rate))
        )
        samples.extend(struct.pack("<h", max(-32768, min(32767, value))))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(samples))
    return buf.getvalue()


class AudioServerBackend(Protocol):
    """Hardware-agnostic playback and recording driver for :class:`HttpAudioServer`."""

    name: str

    def play_stream(
        self,
        chunks: Iterable[bytes],
        *,
        audio_format: str,
        stop_event: threading.Event,
    ) -> int:
        """Consume streamed audio chunks and return total bytes played."""
        ...

    def stop_playback(self) -> bool:
        """Terminate active playback immediately; return whether anything stopped."""
        ...

    def record_wav(self, duration_s: float, sample_rate: int = 16000) -> bytes:
        """Record ``duration_s`` seconds of mono 16-bit WAV audio."""
        ...


class MockAudioBackend:
    """In-memory audio backend for host development and offline unit tests."""

    name = "mock"

    def __init__(self, *, canned_wav: bytes | None = None) -> None:
        self.played_utterances: list[bytes] = []
        self.chunk_counts: list[int] = []
        self.stop_count = 0
        self._canned_wav = canned_wav
        self._active = False
        self._recording = False
        self._lock = threading.Lock()

    def play_stream(
        self,
        chunks: Iterable[bytes],
        *,
        audio_format: str,
        stop_event: threading.Event,
    ) -> int:
        del audio_format
        collected = bytearray()
        count = 0
        with self._lock:
            self._active = True
        try:
            for chunk in chunks:
                if stop_event.is_set():
                    break
                if chunk:
                    collected.extend(chunk)
                    count += 1
        finally:
            with self._lock:
                self._active = False
                self.played_utterances.append(bytes(collected))
                self.chunk_counts.append(count)
        return len(collected)

    def stop_playback(self) -> bool:
        with self._lock:
            self.stop_count += 1
            was_active = self._active
            self._active = False
            return was_active

    def stop_recording(self) -> bool:
        with self._lock:
            was_recording = self._recording
            self._recording = False
            return was_recording

    def record_wav(
        self,
        duration_s: float,
        sample_rate: int = 16000,
        *,
        stop_event: threading.Event | None = None,
    ) -> bytes:
        with self._lock:
            self._recording = True
        try:
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("recording interrupted")
            if self._canned_wav is not None:
                return self._canned_wav
            return _silent_wav(min(duration_s, 0.25), sample_rate=sample_rate)
        finally:
            with self._lock:
                self._recording = False


class AlsaAudioBackend:
    """Linux ALSA streaming backend using ``aplay`` and ``arecord``."""

    name = "alsa"

    def __init__(
        self,
        *,
        playback_device: str | None = None,
        capture_device: str | None = None,
        pcm_sample_rate: int = 24000,
    ) -> None:
        self._playback_device = self._resolve_device(playback_device, "playback")
        self._capture_device = self._resolve_device(capture_device, "capture")
        self._pcm_sample_rate = pcm_sample_rate
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._rec_proc: subprocess.Popen[bytes] | None = None

    @staticmethod
    def _resolve_device(
        configured: str | None, kind: Literal["playback", "capture"]
    ) -> str | None:
        if configured is not None and configured.strip().lower() not in ("", "auto"):
            return configured.strip()
        detected = discover_alsa_device(kind)
        if detected is not None:
            logger.info("Auto-detected ALSA %s device: %s", kind, detected)
        return detected

    @property
    def playback_device(self) -> str | None:
        """Resolved ALSA playback device string, or ``None`` for system default."""
        return self._playback_device

    @property
    def capture_device(self) -> str | None:
        """Resolved ALSA capture device string, or ``None`` for system default."""
        return self._capture_device

    def _aplay_cmd(self, audio_format: str) -> list[str]:
        aplay = shutil.which("aplay")
        if aplay is None:
            raise RuntimeError("aplay not found on PATH; install alsa-utils")
        cmd = [aplay, "-q"]
        if self._playback_device:
            cmd.extend(["-D", self._playback_device])
        if audio_format == "pcm":
            cmd.extend(
                [
                    "-t",
                    "raw",
                    "-f",
                    "S16_LE",
                    "-r",
                    str(self._pcm_sample_rate),
                    "-c",
                    "1",
                ]
            )
        else:
            cmd.extend(["-t", "wav"])
        return cmd

    def play_stream(
        self,
        chunks: Iterable[bytes],
        *,
        audio_format: str,
        stop_event: threading.Event,
    ) -> int:
        if audio_format not in ("wav", "pcm"):
            raise ValueError(
                f"ALSA streaming backend supports 'wav' or 'pcm', got {audio_format!r}"
            )
        proc = subprocess.Popen(
            self._aplay_cmd(audio_format),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        with self._lock:
            self._proc = proc
        total = 0
        try:
            assert proc.stdin is not None
            for chunk in chunks:
                if stop_event.is_set():
                    break
                if not chunk:
                    continue
                try:
                    proc.stdin.write(chunk)
                    proc.stdin.flush()
                    total += len(chunk)
                except BrokenPipeError:
                    break
            try:
                proc.stdin.close()
            except OSError:
                pass
            if stop_event.is_set():
                self._terminate_proc(proc)
            else:
                stderr_data = proc.stderr.read() if proc.stderr is not None else b""
                returncode = proc.wait()
                if returncode != 0 and not stop_event.is_set():
                    detail = stderr_data.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(
                        f"aplay failed (exit {returncode}): {detail or 'unknown error'}"
                    )
        finally:
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
            with self._lock:
                if self._proc is proc:
                    self._proc = None
        return total

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[bytes] | None) -> bool:
        if proc is None or proc.poll() is not None:
            return False
        proc.terminate()
        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            proc.kill()
        return True

    def stop_playback(self) -> bool:
        with self._lock:
            proc = self._proc
            self._proc = None
        return self._terminate_proc(proc)

    def stop_recording(self) -> bool:
        with self._lock:
            proc = self._rec_proc
            self._rec_proc = None
        return self._terminate_proc(proc)

    def record_wav(
        self,
        duration_s: float,
        sample_rate: int = 16000,
        *,
        stop_event: threading.Event | None = None,
    ) -> bytes:
        arecord = shutil.which("arecord")
        if arecord is None:
            raise RuntimeError("arecord not found on PATH; install alsa-utils")
        seconds = max(1, int(round(duration_s)))
        cmd = [
            arecord,
            "-q",
            "-t",
            "wav",
            "-f",
            "S16_LE",
            "-r",
            str(sample_rate),
            "-c",
            "1",
            "-d",
            str(seconds),
        ]
        if self._capture_device:
            cmd.extend(["-D", self._capture_device])
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        with self._lock:
            self._rec_proc = proc
        try:
            if stop_event is not None and stop_event.is_set():
                self._terminate_proc(proc)
                raise InterruptedError("recording interrupted")
            stdout, stderr = proc.communicate(timeout=seconds + 10.0)
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("recording interrupted")
            if proc.returncode != 0:
                detail = stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"arecord failed (exit {proc.returncode}): {detail}")
            return stdout
        except subprocess.TimeoutExpired:
            self._terminate_proc(proc)
            raise
        finally:
            with self._lock:
                if self._rec_proc is proc:
                    self._rec_proc = None


def _iter_request_body(
    handler: BaseHTTPRequestHandler, *, read_size: int = 8192
) -> Iterable[bytes]:
    """Stream HTTP/1.1 chunked or fixed-length request bodies without full buffering."""
    transfer_encoding = handler.headers.get("Transfer-Encoding", "").lower()
    if "chunked" in transfer_encoding:
        while True:
            size_line = handler.rfile.readline()
            if not size_line:
                break
            chunk_size = int(size_line.split(b";", 1)[0].strip(), 16)
            if chunk_size == 0:
                while True:
                    trailer = handler.rfile.readline()
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            remaining = chunk_size
            while remaining > 0:
                data = handler.rfile.read(min(remaining, read_size))
                if not data:
                    break
                remaining -= len(data)
                yield data
            handler.rfile.readline()
        return

    raw_length = handler.headers.get("Content-Length")
    if raw_length is None:
        return
    remaining = int(raw_length)
    while remaining > 0:
        data = handler.rfile.read(min(remaining, read_size))
        if not data:
            break
        remaining -= len(data)
        yield data


def _record_with_optional_stop(
    backend: AudioServerBackend,
    duration_s: float,
    sample_rate: int,
    stop_event: threading.Event,
) -> bytes:
    """Invoke ``backend.record_wav`` passing ``stop_event`` when supported."""
    params = inspect.signature(backend.record_wav).parameters
    if "stop_event" in params:
        return backend.record_wav(
            duration_s, sample_rate=sample_rate, stop_event=stop_event
        )  # type: ignore[call-arg]
    return backend.record_wav(duration_s, sample_rate=sample_rate)


class HttpAudioServer:
    """Threaded HTTP audio peripheral server for robot edge SBCs.

    Enforces strict half-duplex mutual exclusion between speaker playback and
    microphone recording via ``_io_lock``, and isolates concurrent ``interrupt``
    and ``/audio/stop`` calls with per-utterance epochs and stop events.
    """

    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = 8081,
        backend: AudioServerBackend | None = None,
        echo_guard_s: float = 0.15,
        sample_rate: int = 16000,
        listen_cue: bool = False,
    ) -> None:
        self.backend: AudioServerBackend = backend or MockAudioBackend()
        self.echo_guard_s = max(0.0, float(echo_guard_s))
        self.sample_rate = int(sample_rate)
        self.listen_cue = bool(listen_cue)
        self._cue_wav = _listen_cue_wav(sample_rate=self.sample_rate)
        self._io_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._speaking = threading.Event()
        self._listening = threading.Event()
        self._play_epoch = 0
        self._active_play_stop: threading.Event | None = None
        self._active_listen_stop: threading.Event | None = None
        self._last_spoke_ended = 0.0
        self._httpd = ThreadingHTTPServer((host, port), self._make_handler())
        self.host, self.port = self._httpd.server_address[:2]
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        """Return the base HTTP URL for this audio server."""
        connect_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"http://{connect_host}:{self.port}"

    def is_speaking(self) -> bool:
        """Return whether the speaker is currently playing."""
        return self._speaking.is_set()

    def is_listening(self) -> bool:
        """Return whether the microphone is currently recording."""
        return self._listening.is_set()

    def _stop_active_playback_unlocked(self) -> int:
        self._play_epoch += 1
        if self._active_play_stop is not None:
            self._active_play_stop.set()
        return self._play_epoch

    def stop_playback(self, *, include_recording: bool = False) -> bool:
        """Interrupt active playback (and optionally active recording) immediately."""
        with self._state_lock:
            listen_active = self._active_listen_stop is not None
            self._stop_active_playback_unlocked()
            if include_recording and self._active_listen_stop is not None:
                self._active_listen_stop.set()
        stopped = False
        if include_recording or not listen_active:
            stopped = bool(self.backend.stop_playback())
        if include_recording:
            stop_rec = getattr(self.backend, "stop_recording", None)
            if callable(stop_rec):
                stopped = bool(stop_rec()) or stopped
        return stopped

    def _wait_echo_guard_locked(self) -> None:
        """Honor the post-playback echo guard while holding ``_io_lock``."""
        if self.echo_guard_s > 0 and self._last_spoke_ended > 0:
            remaining = self.echo_guard_s - (time.monotonic() - self._last_spoke_ended)
            if remaining > 0:
                time.sleep(remaining)

    def _play_listen_cue_locked(self, listen_stop: threading.Event) -> None:
        if not self.listen_cue or listen_stop.is_set():
            return
        self._speaking.set()
        try:
            self.backend.play_stream(
                [self._cue_wav],
                audio_format="wav",
                stop_event=listen_stop,
            )
        finally:
            self._speaking.clear()
            self._last_spoke_ended = time.monotonic()
        if self.echo_guard_s > 0 and not listen_stop.is_set():
            time.sleep(self.echo_guard_s)

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                logger.debug(format, *args)

            def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path == "/healthz":
                    payload: dict[str, Any] = {
                        "ok": True,
                        "speaking": server.is_speaking(),
                        "listening": server.is_listening(),
                        "backend": server.backend.name,
                        "sample_rate": server.sample_rate,
                    }
                    if isinstance(server.backend, AlsaAudioBackend):
                        payload["playback_device"] = server.backend.playback_device
                        payload["capture_device"] = server.backend.capture_device
                    self._send_json(HTTPStatus.OK, payload)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                params = parse_qs(parsed.query)
                if parsed.path == "/audio/stop":
                    include_recording = params.get("include_recording", ["0"])[0] in (
                        "1",
                        "true",
                        "yes",
                    )
                    stopped = server.stop_playback(include_recording=include_recording)
                    self._send_json(HTTPStatus.OK, {"ok": True, "stopped": stopped})
                    return

                if parsed.path == "/audio/play":
                    audio_format = params.get("format", ["wav"])[0]
                    interrupt = params.get("interrupt", ["0"])[0] in (
                        "1",
                        "true",
                        "yes",
                    )
                    with server._state_lock:
                        listen_active = server._active_listen_stop is not None
                        if interrupt:
                            my_epoch = server._stop_active_playback_unlocked()
                        else:
                            my_epoch = server._play_epoch
                    if interrupt and not listen_active:
                        server.backend.stop_playback()

                    superseded = False
                    total = 0
                    interrupted_self = False
                    try:
                        with server._io_lock:
                            with server._state_lock:
                                if server._play_epoch != my_epoch:
                                    superseded = True
                                else:
                                    my_stop = threading.Event()
                                    server._active_play_stop = my_stop
                                    server._speaking.set()
                            if not superseded:
                                try:
                                    total = server.backend.play_stream(
                                        _iter_request_body(self),
                                        audio_format=audio_format,
                                        stop_event=my_stop,
                                    )
                                    interrupted_self = my_stop.is_set()
                                finally:
                                    with server._state_lock:
                                        if server._active_play_stop is my_stop:
                                            server._active_play_stop = None
                                        server._speaking.clear()
                                        server._last_spoke_ended = time.monotonic()
                        if superseded:
                            # Close connection without draining a potentially stalled superseded stream.
                            self.close_connection = True
                            self._send_json(
                                HTTPStatus.OK,
                                {
                                    "ok": True,
                                    "bytes_played": 0,
                                    "interrupted": True,
                                    "backend": server.backend.name,
                                },
                            )
                            return
                        if interrupted_self:
                            self.close_connection = True
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "ok": True,
                                "bytes_played": total,
                                "interrupted": interrupted_self,
                                "backend": server.backend.name,
                            },
                        )
                    except Exception as exc:
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)}
                        )
                    return

                if parsed.path == "/audio/listen":
                    raw_dur = params.get("duration_s", ["4.0"])[0]
                    try:
                        duration_s = float(raw_dur)
                        if duration_s <= 0 or duration_s > 30.0:
                            raise ValueError("duration_s must be in (0, 30]")
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return
                    try:
                        with server._io_lock:
                            server._wait_echo_guard_locked()
                            listen_stop = threading.Event()
                            with server._state_lock:
                                server._active_listen_stop = listen_stop
                                server._listening.set()
                            try:
                                server._play_listen_cue_locked(listen_stop)
                                wav_bytes = _record_with_optional_stop(
                                    server.backend,
                                    duration_s,
                                    server.sample_rate,
                                    listen_stop,
                                )
                            finally:
                                with server._state_lock:
                                    if server._active_listen_stop is listen_stop:
                                        server._active_listen_stop = None
                                    server._listening.clear()
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "audio/wav")
                        self.send_header("Content-Length", str(len(wav_bytes)))
                        self.send_header("X-Sample-Rate", str(server.sample_rate))
                        self.end_headers()
                        self.wfile.write(wav_bytes)
                    except InterruptedError:
                        self._send_json(
                            HTTPStatus.CONFLICT,
                            {"error": "recording interrupted"},
                        )
                    except Exception as exc:
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)}
                        )
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        return _Handler

    def start_background(self) -> None:
        """Start serving on a background daemon thread."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="rpent-http-audio-server",
            daemon=True,
        )
        self._thread.start()

    def serve_forever(self) -> None:
        """Block and serve audio requests until shut down."""
        self._httpd.serve_forever()

    def close(self) -> None:
        """Stop playback/recording and shut down the HTTP server."""
        self.stop_playback(include_recording=True)
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run standalone robot edge streaming speaker and microphone HTTP server."
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--backend", choices=("alsa", "mock"), default="alsa")
    parser.add_argument("--alsa-playback-device", default="auto")
    parser.add_argument("--alsa-capture-device", default="auto")
    parser.add_argument("--pcm-sample-rate", type=int, default=24000)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--echo-guard-s", type=float, default=0.15)
    parser.add_argument(
        "--listen-cue",
        action="store_true",
        help="Play a short chime right before opening the microphone on /audio/listen.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Start the standalone edge HTTP audio server."""
    args = _build_parser().parse_args(argv)
    backend: AudioServerBackend = (
        MockAudioBackend()
        if args.backend == "mock"
        else AlsaAudioBackend(
            playback_device=args.alsa_playback_device,
            capture_device=args.alsa_capture_device,
            pcm_sample_rate=args.pcm_sample_rate,
        )
    )
    server = HttpAudioServer(
        host=args.host,
        port=args.port,
        backend=backend,
        echo_guard_s=args.echo_guard_s,
        sample_rate=args.sample_rate,
        listen_cue=args.listen_cue,
    )
    logger.info(
        "HTTP audio server listening on %s:%s (backend=%s)",
        server.host,
        server.port,
        backend.name,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    main()
