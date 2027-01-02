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
full RPent or disturbing real-time locomotion control loops.
"""

from __future__ import annotations

import argparse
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
    """Return ``plughw:CARD=<id>,DEV=<n>`` for the first USB audio card."""
    for raw_line in list_output.splitlines():
        match = _ALSA_CARD_LINE_RE.match(raw_line.strip())
        if not match:
            continue
        _card_num, card_id, card_label, dev_num, dev_desc = match.groups()
        if "usb" in f"{card_id} {card_label} {dev_desc}".lower():
            return f"plughw:CARD={card_id},DEV={dev_num}"
    return None


def discover_alsa_device(kind: Literal["playback", "capture"]) -> str | None:
    """Auto-detect a USB ALSA playback or capture device via ``aplay -l`` / ``arecord -l``."""
    binary = shutil.which("aplay" if kind == "playback" else "arecord")
    if binary is None:
        return None
    try:
        res = subprocess.run(
            [binary, "-l"], capture_output=True, text=True, timeout=5.0, check=False
        )
    except OSError:
        return None
    return parse_alsa_usb_device(res.stdout) if res.returncode == 0 else None


def _pcm16_wav(pcm: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buf.getvalue()


def _chunk_ac_rms(pcm16_chunk: bytes) -> float:
    """Compute DC-removed RMS of a mono signed 16-bit PCM chunk."""
    count = len(pcm16_chunk) // 2
    if count == 0:
        return 0.0
    samples = struct.unpack(f"<{count}h", pcm16_chunk[: count * 2])
    mean = sum(samples) / count
    return math.sqrt(sum((s - mean) ** 2 for s in samples) / count)


class _AcRmsVad:
    """Zero-dependency adaptive AC-RMS silence detector for early recording stop."""

    def __init__(
        self,
        *,
        silence_s: float,
        chunk_s: float = 0.1,
        warmup_s: float = 0.4,
        min_speech_s: float = 0.2,
    ) -> None:
        self._silence_chunks = max(1, int(round(silence_s / chunk_s)))
        self._warmup_chunks = max(1, int(round(warmup_s / chunk_s)))
        self._min_speech_chunks = max(1, int(round(min_speech_s / chunk_s)))
        self._seen = 0
        self._noise_floor: float | None = None
        self._speech_streak = 0
        self._speech_detected = False
        self._silence_streak = 0

    def feed(self, pcm16_chunk: bytes) -> bool:
        """Process one PCM chunk; return ``True`` when speech ended and recording can stop."""
        rms = _chunk_ac_rms(pcm16_chunk)
        self._seen += 1
        if self._seen <= self._warmup_chunks:
            self._noise_floor = (
                rms if self._noise_floor is None else min(self._noise_floor, rms)
            )
            return False
        floor = self._noise_floor if self._noise_floor is not None else rms
        speech_thresh = max(floor * 1.8 + 15.0, 35.0)
        quiet_thresh = max(floor * 1.35 + 10.0, 25.0)
        if not self._speech_detected:
            if rms >= speech_thresh:
                self._speech_streak += 1
                if self._speech_streak >= self._min_speech_chunks:
                    self._speech_detected = True
                    self._silence_streak = 0
            else:
                self._speech_streak = 0
                self._noise_floor = floor * 0.9 + rms * 0.1
            return False
        if rms <= quiet_thresh:
            self._silence_streak += 1
            return self._silence_streak >= self._silence_chunks
        self._silence_streak = 0
        return False


def _listen_cue_wav(sample_rate: int = 16000) -> bytes:
    """Generate a soft 80 ms 880 Hz chime WAV played right before opening the mic."""
    frames = max(1, int(round(0.08 * sample_rate)))
    fade = max(1, int(round(0.01 * sample_rate)))
    pcm = bytearray()
    for i in range(frames):
        env = min(1.0, i / fade, (frames - 1 - i) / fade)
        val = int(8192 * env * math.sin(2.0 * math.pi * 880.0 * (i / sample_rate)))
        pcm.extend(struct.pack("<h", max(-32768, min(32767, val))))
    return _pcm16_wav(bytes(pcm), sample_rate=sample_rate)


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

    def stop_recording(self) -> bool:
        """Terminate active recording immediately; return whether anything stopped."""
        ...

    def record_wav(
        self,
        duration_s: float,
        sample_rate: int = 16000,
        *,
        stop_event: threading.Event | None = None,
    ) -> bytes:
        """Record ``duration_s`` seconds of mono 16-bit WAV audio."""
        ...


class NullAudioBackend:
    """Minimal no-op audio backend for ``--mock`` offline dry runs."""

    name = "mock"

    def play_stream(
        self,
        chunks: Iterable[bytes],
        *,
        audio_format: str,
        stop_event: threading.Event,
    ) -> int:
        del audio_format
        total = 0
        for chunk in chunks:
            if stop_event.is_set():
                break
            total += len(chunk)
        return total

    def stop_playback(self) -> bool:
        return False

    def stop_recording(self) -> bool:
        return False

    def record_wav(
        self,
        duration_s: float,
        sample_rate: int = 16000,
        *,
        stop_event: threading.Event | None = None,
    ) -> bytes:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("recording interrupted")
        frames = max(1, int(round(min(duration_s, 0.25) * sample_rate)))
        return _pcm16_wav(b"\x00\x00" * frames, sample_rate=sample_rate)


class AlsaAudioBackend:
    """Linux ALSA streaming backend using ``aplay`` and ``arecord``."""

    name = "alsa"

    def __init__(
        self,
        *,
        playback_device: str | None = None,
        capture_device: str | None = None,
        pcm_sample_rate: int = 24000,
        vad_silence_s: float = 0.0,
    ) -> None:
        self._playback_device = self._resolve_device(playback_device, "playback")
        self._capture_device = self._resolve_device(capture_device, "capture")
        self._pcm_sample_rate = pcm_sample_rate
        self._vad_silence_s = max(0.0, float(vad_silence_s))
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

    @property
    def vad_silence_s(self) -> float:
        """Trailing silence window (seconds) for early VAD stop, or ``0.0`` if disabled."""
        return self._vad_silence_s

    @staticmethod
    def _require_bin(name: str) -> str:
        path = shutil.which(name)
        if path is None:
            raise RuntimeError(f"{name} not found on PATH; install alsa-utils")
        return path

    @staticmethod
    def _terminate(proc: subprocess.Popen[bytes] | None) -> bool:
        if proc is None or proc.poll() is not None:
            return False
        proc.terminate()
        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            proc.kill()
        return True

    def play_stream(
        self,
        chunks: Iterable[bytes],
        *,
        audio_format: str,
        stop_event: threading.Event,
    ) -> int:
        if audio_format not in ("wav", "pcm"):
            raise ValueError(
                f"ALSA backend supports 'wav' or 'pcm', got {audio_format!r}"
            )
        cmd = [self._require_bin("aplay"), "-q"]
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
        proc = subprocess.Popen(
            cmd,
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
                self._terminate(proc)
            else:
                stderr = proc.stderr.read() if proc.stderr is not None else b""
                rc = proc.wait()
                if rc != 0 and not stop_event.is_set():
                    detail = stderr.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(
                        f"aplay failed (exit {rc}): {detail or 'unknown'}"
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

    def stop_playback(self) -> bool:
        with self._lock:
            proc, self._proc = self._proc, None
        return self._terminate(proc)

    def stop_recording(self) -> bool:
        with self._lock:
            proc, self._rec_proc = self._rec_proc, None
        return self._terminate(proc)

    def record_wav(
        self,
        duration_s: float,
        sample_rate: int = 16000,
        *,
        stop_event: threading.Event | None = None,
    ) -> bytes:
        seconds = max(1, int(round(duration_s)))
        use_vad = self._vad_silence_s > 0.0 and duration_s >= 1.0
        cmd = [
            self._require_bin("arecord"),
            "-q",
            "-t",
            "raw" if use_vad else "wav",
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
                self._terminate(proc)
                raise InterruptedError("recording interrupted")
            if not use_vad:
                stdout, stderr = proc.communicate(timeout=seconds + 10.0)
                if stop_event is not None and stop_event.is_set():
                    raise InterruptedError("recording interrupted")
                if proc.returncode != 0:
                    detail = stderr.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(
                        f"arecord failed (exit {proc.returncode}): {detail}"
                    )
                return stdout

            assert proc.stdout is not None
            chunk_s = 0.1
            chunk_bytes = max(2, int(round(sample_rate * chunk_s)) * 2)
            max_bytes = max(chunk_bytes, int(round(duration_s * sample_rate)) * 2)
            vad = _AcRmsVad(silence_s=self._vad_silence_s, chunk_s=chunk_s)
            pcm = bytearray()
            stopped_early = False
            while len(pcm) < max_bytes:
                if stop_event is not None and stop_event.is_set():
                    self._terminate(proc)
                    raise InterruptedError("recording interrupted")
                chunk = proc.stdout.read(min(chunk_bytes, max_bytes - len(pcm)))
                if not chunk:
                    break
                pcm.extend(chunk)
                if vad.feed(chunk):
                    stopped_early = True
                    break
            if stopped_early:
                self._terminate(proc)
            else:
                stderr = proc.stderr.read() if proc.stderr is not None else b""
                rc = proc.wait(timeout=5.0)
                if stop_event is not None and stop_event.is_set():
                    raise InterruptedError("recording interrupted")
                if rc != 0 and not pcm:
                    detail = stderr.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"arecord failed (exit {rc}): {detail}")
            if not pcm:
                raise RuntimeError("arecord produced no audio samples")
            return _pcm16_wav(bytes(pcm), sample_rate=sample_rate)
        except subprocess.TimeoutExpired:
            self._terminate(proc)
            raise
        finally:
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
            with self._lock:
                if self._rec_proc is proc:
                    self._rec_proc = None


def _iter_request_body(
    handler: BaseHTTPRequestHandler, *, read_size: int = 8192
) -> Iterable[bytes]:
    """Stream HTTP/1.1 chunked or fixed-length request bodies without full buffering."""
    if "chunked" in handler.headers.get("Transfer-Encoding", "").lower():
        while True:
            size_line = handler.rfile.readline()
            if not size_line:
                break
            chunk_size = int(size_line.split(b";", 1)[0].strip(), 16)
            if chunk_size == 0:
                while handler.rfile.readline() not in (b"", b"\r\n", b"\n"):
                    pass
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


class HttpAudioServer:
    """Threaded HTTP audio peripheral server for robot edge SBCs.

    Enforces strict half-duplex exclusion between speaker playback and
    microphone capture via ``_io_lock``, and isolates concurrent interrupts
    with per-utterance epochs and stop events.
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
        self.backend: AudioServerBackend = backend or NullAudioBackend()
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

    def _bump_play_epoch_unlocked(self) -> int:
        self._play_epoch += 1
        if self._active_play_stop is not None:
            self._active_play_stop.set()
        return self._play_epoch

    def stop_playback(self, *, include_recording: bool = False) -> bool:
        """Interrupt active playback (and optionally active recording) immediately."""
        with self._state_lock:
            listen_active = self._active_listen_stop is not None
            self._bump_play_epoch_unlocked()
            if include_recording and self._active_listen_stop is not None:
                self._active_listen_stop.set()
        stopped = (
            bool(self.backend.stop_playback())
            if (include_recording or not listen_active)
            else False
        )
        if include_recording:
            stopped = bool(self.backend.stop_recording()) or stopped
        return stopped

    def _wait_echo_guard_locked(self) -> None:
        if self.echo_guard_s > 0 and self._last_spoke_ended > 0:
            rem = self.echo_guard_s - (time.monotonic() - self._last_spoke_ended)
            if rem > 0:
                time.sleep(rem)

    def _handle_play(
        self,
        handler: BaseHTTPRequestHandler,
        *,
        audio_format: str,
        interrupt: bool,
    ) -> tuple[int, bool]:
        with self._state_lock:
            listen_active = self._active_listen_stop is not None
            my_epoch = (
                self._bump_play_epoch_unlocked() if interrupt else self._play_epoch
            )
        if interrupt and not listen_active:
            self.backend.stop_playback()

        superseded = False
        total = 0
        interrupted_self = False
        with self._io_lock:
            with self._state_lock:
                if self._play_epoch != my_epoch:
                    superseded = True
                else:
                    my_stop = threading.Event()
                    self._active_play_stop = my_stop
                    self._speaking.set()
            if not superseded:
                try:
                    total = self.backend.play_stream(
                        _iter_request_body(handler),
                        audio_format=audio_format,
                        stop_event=my_stop,
                    )
                    interrupted_self = my_stop.is_set()
                finally:
                    with self._state_lock:
                        if self._active_play_stop is my_stop:
                            self._active_play_stop = None
                        self._speaking.clear()
                        self._last_spoke_ended = time.monotonic()
        return total, (superseded or interrupted_self)

    def _handle_listen(self, duration_s: float) -> bytes:
        with self._io_lock:
            self._wait_echo_guard_locked()
            listen_stop = threading.Event()
            with self._state_lock:
                self._active_listen_stop = listen_stop
                self._listening.set()
            try:
                if self.listen_cue and not listen_stop.is_set():
                    self._speaking.set()
                    try:
                        self.backend.play_stream(
                            [self._cue_wav], audio_format="wav", stop_event=listen_stop
                        )
                    finally:
                        self._speaking.clear()
                        self._last_spoke_ended = time.monotonic()
                    if self.echo_guard_s > 0 and not listen_stop.is_set():
                        time.sleep(self.echo_guard_s)
                return self.backend.record_wav(
                    duration_s, sample_rate=self.sample_rate, stop_event=listen_stop
                )
            finally:
                with self._state_lock:
                    if self._active_listen_stop is listen_stop:
                        self._active_listen_stop = None
                    self._listening.clear()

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
                if urlparse(self.path).path != "/healthz":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                    return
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
                    payload["vad_silence_s"] = server.backend.vad_silence_s
                self._send_json(HTTPStatus.OK, payload)

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                params = parse_qs(parsed.query)
                if parsed.path == "/audio/stop":
                    inc = params.get("include_recording", ["0"])[0] in (
                        "1",
                        "true",
                        "yes",
                    )
                    stopped = server.stop_playback(include_recording=inc)
                    self._send_json(HTTPStatus.OK, {"ok": True, "stopped": stopped})
                    return

                if parsed.path == "/audio/play":
                    fmt = params.get("format", ["wav"])[0]
                    interrupt = params.get("interrupt", ["0"])[0] in (
                        "1",
                        "true",
                        "yes",
                    )
                    try:
                        total, interrupted = server._handle_play(
                            self, audio_format=fmt, interrupt=interrupt
                        )
                        if interrupted:
                            self.close_connection = True
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "ok": True,
                                "bytes_played": total,
                                "interrupted": interrupted,
                                "backend": server.backend.name,
                            },
                        )
                    except Exception as exc:
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)}
                        )
                    return

                if parsed.path == "/audio/listen":
                    try:
                        duration_s = float(params.get("duration_s", ["4.0"])[0])
                        if duration_s <= 0 or duration_s > 30.0:
                            raise ValueError("duration_s must be in (0, 30]")
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return
                    try:
                        wav_bytes = server._handle_listen(duration_s)
                        actual_dur = duration_s
                        if len(wav_bytes) > 44 and wav_bytes[:4] == b"RIFF":
                            actual_dur = round(
                                (len(wav_bytes) - 44) / (server.sample_rate * 2.0), 3
                            )
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "audio/wav")
                        self.send_header("Content-Length", str(len(wav_bytes)))
                        self.send_header("X-Sample-Rate", str(server.sample_rate))
                        self.send_header("X-Duration-Seconds", f"{actual_dur:.3f}")
                        self.end_headers()
                        self.wfile.write(wav_bytes)
                    except InterruptedError:
                        self._send_json(
                            HTTPStatus.CONFLICT, {"error": "recording interrupted"}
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


def main(argv: list[str] | None = None) -> None:
    """Start the standalone edge HTTP audio server."""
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
    parser.add_argument(
        "--vad-silence-s",
        type=float,
        default=0.0,
        help="Stop /audio/listen early after this many seconds of post-speech silence (0 disables).",
    )
    args = parser.parse_args(argv)
    backend: AudioServerBackend = (
        NullAudioBackend()
        if args.backend == "mock"
        else AlsaAudioBackend(
            playback_device=args.alsa_playback_device,
            capture_device=args.alsa_capture_device,
            pcm_sample_rate=args.pcm_sample_rate,
            vad_silence_s=args.vad_silence_s,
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
