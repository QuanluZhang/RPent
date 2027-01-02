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

"""Offline loopback HTTP tests for streaming TTS/STT and HttpAudioServer."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from components.tools.voice import (
    AlsaAudioBackend,
    HttpAudioServer,
    RemoteAudioSink,
    StreamingTTSClient,
    STTClient,
    TTSConfig,
    VoiceToolProvider,
    parse_alsa_usb_device,
)
from rpent.tools import Toolkit


class FakeAudioBackend:
    """Configurable in-memory audio backend for unit tests."""

    name = "mock"

    def __init__(
        self,
        *,
        canned_wav: bytes = b"RIFF-fake-mic-wav",
        on_play: Callable[[Any, str, threading.Event], int | None] | None = None,
        on_record: Callable[[float, int, threading.Event | None], bytes | None]
        | None = None,
        on_stop_play: Callable[[], None] | None = None,
        on_stop_record: Callable[[], None] | None = None,
    ) -> None:
        self.canned_wav = canned_wav
        self.played_utterances: list[bytes] = []
        self.stop_count = 0
        self.active = False
        self._lock = threading.Lock()
        self._on_play = on_play
        self._on_record = on_record
        self._on_stop_play = on_stop_play
        self._on_stop_record = on_stop_record

    def play_stream(
        self,
        chunks: Any,
        *,
        audio_format: str,
        stop_event: threading.Event,
    ) -> int:
        with self._lock:
            self.active = True
        try:
            if self._on_play is not None:
                custom = self._on_play(chunks, audio_format, stop_event)
                if custom is not None:
                    return custom
            collected = bytearray()
            for chunk in chunks:
                if stop_event.is_set():
                    break
                if chunk:
                    collected.extend(chunk)
            with self._lock:
                self.played_utterances.append(bytes(collected))
            return len(collected)
        finally:
            with self._lock:
                self.active = False

    def stop_playback(self) -> bool:
        with self._lock:
            self.stop_count += 1
            was_active = self.active
            self.active = False
        if self._on_stop_play is not None:
            self._on_stop_play()
        return was_active

    def stop_recording(self) -> bool:
        if self._on_stop_record is not None:
            self._on_stop_record()
        return True

    def record_wav(
        self,
        duration_s: float,
        sample_rate: int = 16000,
        *,
        stop_event: threading.Event | None = None,
    ) -> bytes:
        if self._on_record is not None:
            custom = self._on_record(duration_s, sample_rate, stop_event)
            if custom is not None:
                return custom
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("recording interrupted")
        return self.canned_wav


@contextmanager
def _running_audio_server(
    backend: FakeAudioBackend,
    *,
    echo_guard_s: float = 0.0,
    listen_cue: bool = False,
) -> Iterator[tuple[HttpAudioServer, RemoteAudioSink]]:
    server = HttpAudioServer(
        host="127.0.0.1",
        port=0,
        backend=backend,
        echo_guard_s=echo_guard_s,
        listen_cue=listen_cue,
    )
    server.start_background()
    sink = RemoteAudioSink(server.url)
    try:
        yield server, sink
    finally:
        sink.close()
        server.close()


@contextmanager
def _fake_speech_server(
    chunks: list[bytes],
    *,
    transcript: str = "hello microduck",
    stt_ndjson: bool = False,
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    requests: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if self.path == "/v1/audio/speech":
                requests.append(
                    {
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                        "json": json.loads(body.decode("utf-8")),
                    }
                )
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for chunk in chunks:
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                    self.wfile.write(chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return
            if self.path == "/v1/audio/transcriptions":
                requests.append({"path": self.path, "size": len(body)})
                if stt_ndjson:
                    parts = transcript.split(" ")
                    raw = (
                        "\n".join(
                            json.dumps({"text": p + (" " if i == 0 else "")})
                            for i, p in enumerate(parts)
                        )
                        + "\n"
                    ).encode("utf-8")
                    ctype = "application/x-ndjson"
                else:
                    raw = json.dumps({"text": transcript}).encode("utf-8")
                    ctype = "application/json"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(HTTPStatus.NOT_FOUND)
            self.send_header("Content-Length", "0")
            self.end_headers()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    host, port = httpd.server_address[:2]
    try:
        yield f"http://{host}:{port}", requests
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_streaming_tts_to_remote_sink_and_listen_roundtrip(
    tmp_path: Path, monkeypatch
) -> None:
    audio_chunks = [b"RIFF\x24\x00\x00\x00WAVE", b"chunk-1-pcm", b"chunk-2-pcm"]
    backend = FakeAudioBackend(canned_wav=b"RIFF-fake-mic-wav")
    monkeypatch.setenv("TEST_TTS_KEY", "secret-token")

    with (
        _fake_speech_server(audio_chunks, transcript="wave hello") as (
            tts_base,
            requests,
        ),
        _running_audio_server(backend, echo_guard_s=0.01) as (_server, sink),
    ):
        tts = StreamingTTSClient(
            TTSConfig(
                endpoint=f"{tts_base}/v1/audio/speech",
                model="tts-1",
                voice="alloy",
                instruct="cheerful duck",
                api_key_env="TEST_TTS_KEY",
                chunk_size=16,
            )
        )
        stt = STTClient(f"{tts_base}/v1/audio/transcriptions")
        provider = VoiceToolProvider(
            tts_client=tts, audio_sink=sink, stt_client=stt, output_dir=tmp_path
        )
        try:
            assert sink.healthz()["ok"] is True
            tools = {item.name: item for item in provider.tools()}
            assert set(tools) == {"speak", "stop_speaking", "listen"}
            for item in tools.values():
                assert item.spec.lock_group is None
                assert item.spec.resolved_observation_mode == "none"

            expected = b"".join(audio_chunks)
            speak_res = provider.speak("Hello from MicroDuck!", interrupt=True)
            assert speak_res.data["spoken"] is True
            assert speak_res.data["bytes_sent"] == len(expected)
            assert backend.played_utterances == [expected]
            assert backend.stop_count >= 1
            assert Path(speak_res.data["audio_path"]).read_bytes() == expected
            assert requests[0]["auth"] == "Bearer secret-token"
            assert requests[0]["json"]["instruct"] == "cheerful duck"

            assert "stopped" in provider.stop_speaking().data
            listen_res = provider.listen(duration_s=1.0)
            assert listen_res.data["recorded"] is True
            assert listen_res.data["transcript"] == "wave hello"
            assert (
                Path(listen_res.data["audio_path"]).read_bytes() == b"RIFF-fake-mic-wav"
            )
        finally:
            provider.close()


def test_half_duplex_echo_gate_and_mutual_exclusion() -> None:
    events: list[tuple[str, float]] = []
    rec_started = threading.Event()

    def _on_play(chunks, fmt, stop_event):
        del fmt, stop_event
        events.append(("play_start", time.monotonic()))
        data = b"".join(chunks)
        time.sleep(0.08)
        events.append(("play_end", time.monotonic()))
        return len(data)

    def _on_record(dur, sr, stop_event):
        del dur, sr, stop_event
        events.append(("record_start", time.monotonic()))
        rec_started.set()
        time.sleep(0.08)
        events.append(("record_end", time.monotonic()))
        return b"RIFF-mic"

    backend = FakeAudioBackend(on_play=_on_play, on_record=_on_record)
    with _running_audio_server(backend, echo_guard_s=0.04) as (_server, sink):
        # 1) listen waits for active play + echo guard
        t = threading.Thread(target=lambda: sink.play_stream([b"abc"]), daemon=True)
        t.start()
        time.sleep(0.02)
        sink.listen(duration_s=0.3)
        t.join(timeout=3.0)
        times = dict(events)
        assert times["record_start"] >= times["play_end"] + 0.03

        # 2) concurrent play waits for active listen to finish
        events.clear()
        rec_started.clear()
        lt = threading.Thread(target=lambda: sink.listen(duration_s=0.3), daemon=True)
        lt.start()
        assert rec_started.wait(timeout=2.0)
        sink.play_stream([b"after"])
        lt.join(timeout=3.0)
        times = dict(events)
        assert times["play_start"] >= times["record_end"]


def test_listen_cue_plays_chime_and_survives_stop_speaking_and_interrupt_play() -> None:
    cue_started = threading.Event()
    cue_aborted = False
    events: list[str] = []

    def _on_stop_play() -> None:
        nonlocal cue_aborted
        cue_aborted = True

    def _on_play(chunks, fmt, stop_event):
        data = b"".join(chunks)
        events.append(f"play:{fmt}")
        if data.startswith(b"RIFF") and not cue_started.is_set():
            cue_started.set()
            time.sleep(0.08)
            if cue_aborted or stop_event.is_set():
                raise RuntimeError("cue killed mid-playback")
        backend.played_utterances.append(data)
        return len(data)

    def _on_record(dur, sr, stop_event):
        del dur, sr, stop_event
        events.append("record")
        time.sleep(0.06)
        return b"RIFF-clean-mic"

    backend = FakeAudioBackend(
        on_play=_on_play, on_record=_on_record, on_stop_play=_on_stop_play
    )
    with _running_audio_server(backend, listen_cue=True) as (server, sink_listen):
        sink_ctrl = RemoteAudioSink(server.url)
        listen_out: list[bytes] = []
        listen_err: list[BaseException] = []

        def _run() -> None:
            try:
                listen_out.append(sink_listen.listen(duration_s=0.5).wav_bytes)
            except BaseException as exc:
                listen_err.append(exc)

        try:
            t = threading.Thread(target=_run, daemon=True)
            t.start()
            assert cue_started.wait(timeout=2.0)
            assert sink_ctrl.stop(include_recording=False) is False
            sink_ctrl.play_stream([b"AFTER-LISTEN"], interrupt=True)
            t.join(timeout=3.0)
            assert not listen_err
            assert listen_out == [b"RIFF-clean-mic"]
            assert not cue_aborted
            assert events[:2] == ["play:wav", "record"]
            assert backend.played_utterances[-1] == b"AFTER-LISTEN"
        finally:
            sink_ctrl.close()


def test_superseded_slow_play_does_not_block_new_interrupt() -> None:
    first_started = threading.Event()
    release_stalled = threading.Event()

    def _on_play(chunks, fmt, stop_event):
        del fmt
        collected = bytearray()
        for chunk in chunks:
            if chunk == b"FIRST":
                first_started.set()
                stop_event.wait(timeout=3.0)
                break
            if stop_event.is_set():
                break
            collected.extend(chunk)
        backend.played_utterances.append(bytes(collected))
        return len(collected)

    backend = FakeAudioBackend(on_play=_on_play)
    with _running_audio_server(backend) as (server, sink1):
        sink2 = RemoteAudioSink(server.url)
        sink3 = RemoteAudioSink(server.url)

        def _stalled() -> Iterator[bytes]:
            yield b"STALLED-1"
            release_stalled.wait(timeout=5.0)
            yield b"STALLED-2"

        def _run_stalled() -> None:
            try:
                sink2.play_stream(_stalled())
            except Exception:
                pass

        t1 = threading.Thread(target=lambda: sink1.play_stream([b"FIRST"]), daemon=True)
        t2 = threading.Thread(target=_run_stalled, daemon=True)
        try:
            t1.start()
            assert first_started.wait(timeout=2.0)
            t2.start()
            time.sleep(0.05)
            t0 = time.monotonic()
            res3 = sink3.play_stream([b"THIRD-WINNER"], interrupt=True)
            assert res3.bytes_sent == len(b"THIRD-WINNER")
            assert time.monotonic() - t0 < 2.0
            assert b"THIRD-WINNER" in backend.played_utterances
            assert not any(b"STALLED" in u for u in backend.played_utterances)
        finally:
            release_stalled.set()
            t1.join(timeout=2.0)
            t2.join(timeout=2.0)
            sink2.close()
            sink3.close()


def test_voice_provider_on_cancel_stops_listen_and_close_releases_resources() -> None:
    rec_entered = threading.Event()
    rec_stopped = threading.Event()

    def _on_record(dur, sr, stop_event):
        del dur, sr
        rec_entered.set()
        if stop_event is not None:
            stop_event.wait(timeout=5.0)
        raise InterruptedError("recording interrupted")

    backend = FakeAudioBackend(
        on_record=_on_record, on_stop_record=lambda: rec_stopped.set()
    )
    with _running_audio_server(backend) as (_server, sink):
        tts = StreamingTTSClient(
            TTSConfig(endpoint="http://127.0.0.1:9/v1/audio/speech")
        )
        toolkit = Toolkit(memory=None)
        toolkit.mount(VoiceToolProvider(tts_client=tts, audio_sink=sink))
        results: list[Any] = []
        t = threading.Thread(
            target=lambda: results.append(
                toolkit.execute_tool("listen", {"duration_s": 5.0})
            ),
            daemon=True,
        )
        try:
            t.start()
            assert rec_entered.wait(timeout=2.0)
            toolkit.cancel_active_and_wait()
            t.join(timeout=3.0)
            assert not t.is_alive()
            assert rec_stopped.is_set()
            assert results and results[0].data["code"] == "tool_cancelled"
            assert results[0].data["interrupted"] is True
        finally:
            toolkit.close()
            assert sink._client.is_closed
            assert tts._client.is_closed


def test_parse_alsa_usb_device_and_stt_ndjson_and_aplay_error(monkeypatch) -> None:
    a7z_output = (
        "card 0: allwinnerhdmi [allwinner-hdmi], device 0: sunxi-snd-plat-i2s []\n"
        "card 1: Device [USB Audio Device], device 0: USB Audio [USB Audio]\n"
    )
    assert parse_alsa_usb_device(a7z_output) == "plughw:CARD=Device,DEV=0"
    assert (
        parse_alsa_usb_device("card 0: allwinnerhdmi [allwinner-hdmi], device 0: i2s\n")
        is None
    )

    with _fake_speech_server([], transcript="hello microduck", stt_ndjson=True) as (
        base,
        _,
    ):
        stt = STTClient(f"{base}/v1/audio/transcriptions")
        try:
            assert stt.transcribe(b"RIFF-fake-wav") == "hello microduck"
        finally:
            stt.close()

    class _FakeProc:
        class _Stdin:
            write = staticmethod(lambda d: len(d))
            flush = staticmethod(lambda: None)
            close = staticmethod(lambda: None)

        class _Stderr:
            read = staticmethod(lambda: b"audio open error: Device or resource busy")
            close = staticmethod(lambda: None)

        stdin = _Stdin()
        stderr = _Stderr()
        poll = staticmethod(lambda: 1)
        wait = staticmethod(lambda timeout=None: 1)

    monkeypatch.setattr(
        "components.tools.voice.audio_server.shutil.which", lambda n: f"/usr/bin/{n}"
    )
    monkeypatch.setattr(
        "components.tools.voice.audio_server.subprocess.Popen",
        lambda *a, **kw: _FakeProc(),
    )
    alsa = AlsaAudioBackend(
        playback_device="plughw:CARD=Device,DEV=0",
        capture_device="plughw:CARD=Device,DEV=0",
    )
    with pytest.raises(RuntimeError, match="Device or resource busy"):
        alsa.play_stream(
            [b"RIFF-data"], audio_format="wav", stop_event=threading.Event()
        )


def test_streaming_pcm_payload_speak_listen_after_and_vad(tmp_path: Path) -> None:
    import struct

    from components.tools.voice.audio_server import _AcRmsVad

    pcm_chunks = [b"\x01\x00" * 16, b"\x02\x00" * 16]
    backend = FakeAudioBackend(canned_wav=b"RIFF-followup-wav")
    with (
        _fake_speech_server(pcm_chunks, transcript="any apples?") as (
            tts_base,
            requests,
        ),
        _running_audio_server(backend) as (_server, sink),
    ):
        tts = StreamingTTSClient(
            TTSConfig(
                endpoint=f"{tts_base}/v1/audio/speech",
                model="tts-1",
                voice="alloy",
                response_format="pcm",
                stream=True,
                streaming_interval=0.6,
            )
        )
        stt = STTClient(f"{tts_base}/v1/audio/transcriptions")
        provider = VoiceToolProvider(
            tts_client=tts, audio_sink=sink, stt_client=stt, output_dir=tmp_path
        )
        try:
            res = provider.speak("Ask me anything!", listen_after_s=1.5)
            assert res.data["spoken"] is True
            assert res.data["recorded"] is True
            assert res.data["transcript"] == "any apples?"
            assert (
                Path(res.data["listen_audio_path"]).read_bytes() == b"RIFF-followup-wav"
            )
            req_json = requests[0]["json"]
            assert req_json["response_format"] == "pcm"
            assert req_json["stream"] is True
            assert req_json["streaming_interval"] == 0.6
        finally:
            provider.close()

    # Pure-Python AC-RMS VAD: never stops during pure silence, stops early after speech+silence.
    vad = _AcRmsVad(silence_s=0.3, chunk_s=0.1, warmup_s=0.2, min_speech_s=0.2)
    quiet = struct.pack("<160h", *([10, -10] * 80))
    loud = struct.pack("<160h", *([600, -600] * 80))
    for _ in range(10):
        assert vad.feed(quiet) is False
    assert vad.feed(loud) is False
    assert vad.feed(loud) is False
    assert vad.feed(quiet) is False
    assert vad.feed(quiet) is False
    assert vad.feed(quiet) is True
