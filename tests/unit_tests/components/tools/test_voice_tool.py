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

"""Offline loopback HTTP tests for streaming TTS/STT and A7Z audio streaming."""

from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from components.tools.voice import (
    AlsaAudioBackend,
    HttpAudioServer,
    MockAudioBackend,
    RemoteAudioSink,
    StreamingTTSClient,
    STTClient,
    TTSConfig,
    VoiceToolProvider,
    parse_alsa_usb_device,
)
from robots.microduck.a7z_audio import A7ZAudioServer
from rpent.tools import Toolkit


def _start_fake_speech_server(
    chunks: list[bytes],
    *,
    transcript: str = "hello microduck",
) -> tuple[ThreadingHTTPServer, str, list[dict[str, Any]]]:
    recorded_requests: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            if self.path == "/v1/audio/speech":
                recorded_requests.append(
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
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return

            if self.path == "/v1/audio/transcriptions":
                recorded_requests.append({"path": self.path, "size": len(body)})
                raw = json.dumps({"text": transcript}).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_response(HTTPStatus.NOT_FOUND)
            self.send_header("Content-Length", "0")
            self.end_headers()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address[:2]
    return httpd, f"http://{host}:{port}", recorded_requests


def test_streaming_tts_to_a7z_remote_sink_and_listen_roundtrip(
    tmp_path: Path, monkeypatch
) -> None:
    audio_chunks = [b"RIFF\x24\x00\x00\x00WAVE", b"chunk-1-pcm", b"chunk-2-pcm"]
    fake_tts, tts_base, requests = _start_fake_speech_server(
        audio_chunks, transcript="wave hello"
    )
    mock_backend = MockAudioBackend(canned_wav=b"RIFF-fake-mic-wav")
    a7z_audio = A7ZAudioServer(
        host="127.0.0.1",
        port=0,
        backend=mock_backend,
        echo_guard_s=0.01,
    )
    a7z_audio.start_background()
    monkeypatch.setenv("TEST_TTS_KEY", "secret-token")

    tts = StreamingTTSClient(
        TTSConfig(
            endpoint=f"{tts_base}/v1/audio/speech",
            model="mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
            voice="Vivian",
            instruct="cheerful duck",
            api_key_env="TEST_TTS_KEY",
            chunk_size=16,
        )
    )
    sink = RemoteAudioSink(a7z_audio.url)
    stt = STTClient(f"{tts_base}/v1/audio/transcriptions")
    provider = VoiceToolProvider(
        tts_client=tts,
        audio_sink=sink,
        stt_client=stt,
        output_dir=tmp_path,
    )

    try:
        health = sink.healthz()
        assert health["ok"] is True
        assert health["backend"] == "mock"

        # Tool specs stay unlocked relative to robot motion and skip camera capture.
        tools = {item.name: item for item in provider.tools()}
        assert set(tools) == {"speak", "stop_speaking", "listen"}
        for item in tools.values():
            assert item.spec.lock_group is None
            assert item.spec.resolved_observation_mode == "none"

        speak_res = provider.speak("Hello from MicroDuck!", interrupt=True)
        expected_bytes = b"".join(audio_chunks)
        assert speak_res.data["spoken"] is True
        assert speak_res.data["bytes_sent"] == len(expected_bytes)
        assert speak_res.data["chunks_sent"] >= 1
        assert mock_backend.played_utterances == [expected_bytes]
        assert mock_backend.stop_count >= 1
        archived = Path(speak_res.data["audio_path"])
        assert archived.read_bytes() == expected_bytes

        # Auth header and model fields propagated to the OpenAI-compatible TTS server.
        assert requests[0]["auth"] == "Bearer secret-token"
        assert requests[0]["json"]["voice"] == "Vivian"
        assert requests[0]["json"]["instruct"] == "cheerful duck"

        stop_res = provider.stop_speaking()
        assert "stopped" in stop_res.data

        listen_res = provider.listen(duration_s=1.0)
        assert listen_res.data["recorded"] is True
        assert listen_res.data["transcript"] == "wave hello"
        assert Path(listen_res.data["audio_path"]).read_bytes() == b"RIFF-fake-mic-wav"
    finally:
        tts.close()
        stt.close()
        sink.close()
        a7z_audio.close()
        fake_tts.shutdown()
        fake_tts.server_close()


def test_a7z_audio_half_duplex_echo_gate_waits_for_speaker() -> None:
    events: list[tuple[str, float]] = []

    class _SlowBackend(MockAudioBackend):
        def play_stream(self, chunks, *, audio_format, stop_event):
            events.append(("play_start", time.monotonic()))
            total = super().play_stream(
                chunks, audio_format=audio_format, stop_event=stop_event
            )
            time.sleep(0.12)
            events.append(("play_end", time.monotonic()))
            return total

        def record_wav(self, duration_s: float, sample_rate: int = 16000) -> bytes:
            events.append(("record_start", time.monotonic()))
            return super().record_wav(duration_s, sample_rate=sample_rate)

    server = A7ZAudioServer(
        host="127.0.0.1", port=0, backend=_SlowBackend(), echo_guard_s=0.05
    )
    server.start_background()
    sink = RemoteAudioSink(server.url)
    try:
        play_thread = threading.Thread(
            target=lambda: sink.play_stream([b"abc"]), daemon=True
        )
        play_thread.start()
        time.sleep(0.03)
        sink.listen(duration_s=0.5)
        play_thread.join(timeout=3.0)

        times = dict(events)
        assert times["record_start"] >= times["play_end"] + 0.04
    finally:
        sink.close()
        server.close()


def test_parse_alsa_usb_device_prefers_usb_audio_over_hdmi() -> None:
    a7z_output = """\
**** List of PLAYBACK Hardware Devices ****
card 0: allwinnerhdmi [allwinner-hdmi], device 0: sunxi-snd-plat-i2s []
  Subdevices: 1/1
card 1: Device [USB Audio Device], device 0: USB Audio [USB Audio]
  Subdevices: 1/1
"""
    assert parse_alsa_usb_device(a7z_output) == "plughw:CARD=Device,DEV=0"

    hdmi_only = """\
**** List of PLAYBACK Hardware Devices ****
card 0: allwinnerhdmi [allwinner-hdmi], device 0: sunxi-snd-plat-i2s []
"""
    assert parse_alsa_usb_device(hdmi_only) is None


def test_stt_client_parses_mlx_audio_ndjson_fallback() -> None:
    class _NdjsonHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = (
                json.dumps({"text": "hello "})
                + "\n"
                + json.dumps({"text": "microduck"})
                + "\n"
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _NdjsonHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address[:2]
    stt = STTClient(f"http://{host}:{port}/v1/audio/transcriptions")
    try:
        assert stt.transcribe(b"RIFF-fake-wav") == "hello microduck"
    finally:
        stt.close()
        httpd.shutdown()
        httpd.server_close()


def test_alsa_backend_surfaces_nonzero_aplay_exit(monkeypatch) -> None:
    class _FakePipe:
        def write(self, data: bytes) -> int:
            return len(data)

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _FakeStderr:
        def read(self) -> bytes:
            return b"aplay: main:831: audio open error: Device or resource busy"

        def close(self) -> None:
            pass

    class _FakeProc:
        stdin = _FakePipe()
        stderr = _FakeStderr()

        def poll(self) -> int:
            return 1

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 1

    monkeypatch.setattr(
        "components.tools.voice.audio_server.shutil.which",
        lambda name: f"/usr/bin/{name}",
    )
    monkeypatch.setattr(
        "components.tools.voice.audio_server.subprocess.Popen",
        lambda *args, **kwargs: _FakeProc(),
    )
    backend = AlsaAudioBackend(
        playback_device="plughw:CARD=Device,DEV=0",
        capture_device="plughw:CARD=Device,DEV=0",
    )
    try:
        backend.play_stream(
            [b"RIFF-data"],
            audio_format="wav",
            stop_event=threading.Event(),
        )
    except RuntimeError as exc:
        assert "Device or resource busy" in str(exc)
    else:
        raise AssertionError("expected RuntimeError on non-zero aplay exit")


def test_a7z_audio_listen_cue_plays_chime_before_recording() -> None:
    events: list[str] = []

    class _CueBackend(MockAudioBackend):
        def play_stream(self, chunks, *, audio_format: str, stop_event) -> int:
            events.append(f"play:{audio_format}")
            return super().play_stream(
                chunks, audio_format=audio_format, stop_event=stop_event
            )

        def record_wav(self, duration_s: float, sample_rate: int = 16000) -> bytes:
            events.append("record")
            return super().record_wav(duration_s, sample_rate=sample_rate)

    backend = _CueBackend()
    server = A7ZAudioServer(
        host="127.0.0.1",
        port=0,
        backend=backend,
        echo_guard_s=0.01,
        listen_cue=True,
    )
    server.start_background()
    sink = RemoteAudioSink(server.url)
    try:
        rec = sink.listen(duration_s=0.5)
        assert rec.wav_bytes.startswith(b"RIFF")
        assert events == ["play:wav", "record"]
        assert len(backend.played_utterances) == 1
        assert backend.played_utterances[0].startswith(b"RIFF")
    finally:
        sink.close()
        server.close()


def test_http_audio_server_blocks_concurrent_play_during_listen_and_isolates_interrupts() -> (
    None
):
    events: list[tuple[str, float]] = []
    rec_started = threading.Event()

    class _HalfDuplexBackend(MockAudioBackend):
        def record_wav(
            self,
            duration_s: float,
            sample_rate: int = 16000,
            *,
            stop_event: threading.Event | None = None,
        ) -> bytes:
            del stop_event
            events.append(("record_start", time.monotonic()))
            rec_started.set()
            time.sleep(0.12)
            events.append(("record_end", time.monotonic()))
            return super().record_wav(duration_s, sample_rate=sample_rate)

        def play_stream(self, chunks, *, audio_format: str, stop_event) -> int:
            events.append(("play_start", time.monotonic()))
            total = super().play_stream(
                chunks, audio_format=audio_format, stop_event=stop_event
            )
            events.append(("play_end", time.monotonic()))
            return total

    assert A7ZAudioServer is HttpAudioServer
    server = HttpAudioServer(
        host="127.0.0.1",
        port=0,
        backend=_HalfDuplexBackend(),
        echo_guard_s=0.0,
    )
    server.start_background()
    sink = RemoteAudioSink(server.url)
    try:
        listen_thread = threading.Thread(
            target=lambda: sink.listen(duration_s=0.3), daemon=True
        )
        listen_thread.start()
        assert rec_started.wait(timeout=2.0)
        sink.play_stream([b"RIFF-after-listen"])
        listen_thread.join(timeout=3.0)

        times = dict(events)
        assert times["play_start"] >= times["record_end"]
    finally:
        sink.close()
        server.close()


def test_voice_provider_on_cancel_stops_listen_and_close_releases_resources() -> None:
    rec_entered = threading.Event()
    rec_stopped = threading.Event()

    class _BlockingRecBackend(MockAudioBackend):
        def stop_recording(self) -> bool:
            rec_stopped.set()
            return super().stop_recording()

        def record_wav(
            self,
            duration_s: float,
            sample_rate: int = 16000,
            *,
            stop_event: threading.Event | None = None,
        ) -> bytes:
            del duration_s, sample_rate
            rec_entered.set()
            if stop_event is not None:
                stop_event.wait(timeout=5.0)
            else:
                rec_stopped.wait(timeout=5.0)
            raise InterruptedError("recording interrupted")

    server = HttpAudioServer(
        host="127.0.0.1",
        port=0,
        backend=_BlockingRecBackend(),
        echo_guard_s=0.0,
    )
    server.start_background()
    tts = StreamingTTSClient(TTSConfig(endpoint="http://127.0.0.1:9/v1/audio/speech"))
    sink = RemoteAudioSink(server.url)
    provider = VoiceToolProvider(tts_client=tts, audio_sink=sink)
    toolkit = Toolkit(memory=None)
    toolkit.mount(provider)
    results: list[Any] = []

    def _run_listen() -> None:
        results.append(toolkit.execute_tool("listen", {"duration_s": 5.0}))

    try:
        t = threading.Thread(target=_run_listen, daemon=True)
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
        server.close()


def test_superseded_slow_play_does_not_block_new_interrupt_or_stop() -> None:
    first_started = threading.Event()
    release_stalled = threading.Event()

    class _InterruptibleBackend(MockAudioBackend):
        def play_stream(self, chunks, *, audio_format: str, stop_event) -> int:
            del audio_format
            collected = bytearray()
            for chunk in chunks:
                if chunk == b"FIRST":
                    first_started.set()
                    stop_event.wait(timeout=3.0)
                    break
                if stop_event.is_set():
                    break
                collected.extend(chunk)
            with self._lock:
                self.played_utterances.append(bytes(collected))
            return len(collected)

    backend = _InterruptibleBackend()
    server = HttpAudioServer(
        host="127.0.0.1", port=0, backend=backend, echo_guard_s=0.0
    )
    server.start_background()
    sink1 = RemoteAudioSink(server.url)
    sink2 = RemoteAudioSink(server.url)
    sink3 = RemoteAudioSink(server.url)
    try:
        t1 = threading.Thread(target=lambda: sink1.play_stream([b"FIRST"]), daemon=True)
        t1.start()
        assert first_started.wait(timeout=2.0)

        def _stalled_chunks():
            yield b"STALLED-1"
            release_stalled.wait(timeout=5.0)
            yield b"STALLED-2"

        def _run_stalled() -> None:
            try:
                sink2.play_stream(_stalled_chunks())
            except Exception:
                pass

        t2 = threading.Thread(target=_run_stalled, daemon=True)
        t2.start()
        time.sleep(0.05)

        # Interrupt with a fresh utterance while t2's body is stalled.
        # Must NOT deadlock waiting for t2 to drain its body.
        t0 = time.monotonic()
        res3 = sink3.play_stream([b"THIRD-WINNER"], interrupt=True)
        elapsed = time.monotonic() - t0
        assert res3.bytes_sent == len(b"THIRD-WINNER")
        assert elapsed < 2.0
        assert b"THIRD-WINNER" in backend.played_utterances
        assert not any(b"STALLED" in u for u in backend.played_utterances)
    finally:
        release_stalled.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)
        for s in (sink1, sink2, sink3):
            s.close()
        server.close()


def test_stop_speaking_and_interrupt_play_do_not_kill_active_listen_or_cue() -> None:
    cue_started = threading.Event()
    cue_aborted = False

    class _CueGuardBackend(MockAudioBackend):
        def stop_playback(self) -> bool:
            nonlocal cue_aborted
            if self._active:
                cue_aborted = True
            return super().stop_playback()

        def play_stream(self, chunks, *, audio_format: str, stop_event) -> int:
            del audio_format
            data = b"".join(chunks)
            with self._lock:
                self._active = True
            try:
                if data.startswith(b"RIFF") and not cue_started.is_set():
                    cue_started.set()
                    time.sleep(0.10)
                    if cue_aborted or stop_event.is_set():
                        raise RuntimeError("aplay failed: cue killed mid-playback")
            finally:
                with self._lock:
                    self._active = False
                    self.played_utterances.append(data)
            return len(data)

        def record_wav(
            self,
            duration_s: float,
            sample_rate: int = 16000,
            *,
            stop_event: threading.Event | None = None,
        ) -> bytes:
            time.sleep(0.08)
            return super().record_wav(
                duration_s, sample_rate=sample_rate, stop_event=stop_event
            )

    backend = _CueGuardBackend(canned_wav=b"RIFF-clean-mic")
    server = HttpAudioServer(
        host="127.0.0.1",
        port=0,
        backend=backend,
        echo_guard_s=0.0,
        listen_cue=True,
    )
    server.start_background()
    sink_listen = RemoteAudioSink(server.url)
    sink_ctrl = RemoteAudioSink(server.url)
    listen_out: list[bytes] = []
    listen_err: list[BaseException] = []

    def _run_listen() -> None:
        try:
            listen_out.append(sink_listen.listen(duration_s=0.5).wav_bytes)
        except BaseException as exc:
            listen_err.append(exc)

    try:
        t = threading.Thread(target=_run_listen, daemon=True)
        t.start()
        assert cue_started.wait(timeout=2.0)

        # Neither stop_speaking (/audio/stop default) nor interrupt=1 play may kill the cue or listen.
        assert sink_ctrl.stop(include_recording=False) is False
        sink_ctrl.play_stream([b"AFTER-LISTEN"], interrupt=True)

        t.join(timeout=3.0)
        assert not listen_err, f"listen failed unexpectedly: {listen_err}"
        assert listen_out == [b"RIFF-clean-mic"]
        assert not cue_aborted
        assert backend.played_utterances[-1] == b"AFTER-LISTEN"
    finally:
        sink_listen.close()
        sink_ctrl.close()
        server.close()
