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

"""Offline unit tests for full-duplex WebSocket bridge, AEC/VAD barge-in, and routing."""

from __future__ import annotations

import asyncio
import io
import json
import struct
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import websockets
from PIL import Image, ImageDraw

from components.tools.voice.duplex_bridge import DuplexAudioBridgeServer
from components.tools.voice.realtime.aec_vad import (
    BargeInSpeechSegmenter,
    NeuralSpeechVad,
    normalize_pcm16_for_stt,
    resample_24k_to_16k,
)
from components.tools.voice.realtime.antigravity_brain import (
    AntigravityConfig,
    AntigravitySlowBrain,
)
from components.tools.voice.realtime.fast_brain import (
    FastBrainConfig,
    LocalQwenFastBrain,
    detect_language_switch,
    detect_teacher_mode_switch,
    has_explicit_cloud_trigger,
    has_wake_word,
    is_accidental_cloud_filler,
    is_sleep_command,
    is_status_check,
    needs_visual_frame,
    parse_route_tag,
)
from components.tools.voice.realtime.privacy import (
    FaceBox,
    FacePrivacyFilter,
)
from components.tools.voice.realtime.session import (
    RealtimeSessionConfig,
    RealtimeVoiceSession,
)
from components.tools.voice.realtime.tts_streamer import (
    SentenceChunker,
    sanitize_for_tts,
)


class _FakeDuplexIO:
    mic_sample_rate = 16000
    spk_sample_rate = 24000

    def __init__(self) -> None:
        self.mic_open = False
        self.spk_written: list[bytes] = []
        self.flush_count = 0
        self._lock = threading.Lock()

    def open_mic(self) -> None:
        self.mic_open = True

    def read_mic_frame(self, num_bytes: int) -> bytes:
        time.sleep(0.01)
        return b"\x01\x00" * (num_bytes // 2)

    def close_mic(self) -> None:
        self.mic_open = False

    def write_spk(self, pcm_bytes: bytes) -> None:
        with self._lock:
            self.spk_written.append(pcm_bytes)

    def flush_spk(self) -> None:
        with self._lock:
            self.flush_count += 1

    def close_all(self) -> None:
        self.close_mic()


def test_duplex_bridge_streams_mic_and_drops_stale_epoch_frames() -> None:
    io_dev = _FakeDuplexIO()
    server = DuplexAudioBridgeServer(host="127.0.0.1", port=0, audio_io=io_dev)
    server.start_background()

    async def _run() -> None:
        async with websockets.connect(server.ws_url, proxy=None) as ws:
            ready = json.loads(await ws.recv())
            assert ready["event"] == "ready"
            assert ready["mic_sample_rate"] == 16000

            mic_frame = await ws.recv()
            assert isinstance(mic_frame, bytes) and len(mic_frame) == 640

            # Send valid epoch-1 frame
            await ws.send(struct.pack("<I", 1) + b"GOOD-EPOCH-1")
            # Stop & advance to epoch 2
            await ws.send(json.dumps({"cmd": "stop", "epoch": 2}))
            # Wait for stopped confirmation (skipping mic binary frames)
            while True:
                msg = await ws.recv()
                if isinstance(msg, str):
                    ev = json.loads(msg)
                    if ev.get("event") == "stopped":
                        assert ev["epoch"] == 2
                        break
            # Stale epoch-1 frame must be dropped; epoch-2 frame must be played
            await ws.send(struct.pack("<I", 1) + b"STALE-EPOCH-1")
            await ws.send(struct.pack("<I", 2) + b"GOOD-EPOCH-2")
            await ws.send(json.dumps({"cmd": "ping", "ts": 42}))
            while True:
                msg = await ws.recv()
                if isinstance(msg, str) and json.loads(msg).get("event") == "pong":
                    break

    try:
        asyncio.run(_run())
        assert b"GOOD-EPOCH-1" in io_dev.spk_written
        assert b"GOOD-EPOCH-2" in io_dev.spk_written
        assert b"STALE-EPOCH-1" not in io_dev.spk_written
        assert io_dev.flush_count >= 1
    finally:
        server.close()


def test_sentence_chunker_and_route_tag_parsing() -> None:
    chunker = SentenceChunker(min_clause_chars=5, soft_break_chars=12)
    out = []
    for tok in ["嘎嘎！", "我看到桌上", "有一个红苹果，", "还有一杯热咖啡。"]:
        out.extend(chunker.feed(tok))
    tail = chunker.flush()
    if tail:
        out.append(tail)
    assert out == ["嘎嘎！我看到桌上有一个红苹果，", "还有一杯热咖啡。"]

    assert parse_route_tag("[IGNORE]") == ("ignore", "")
    assert parse_route_tag("[LOCAL] 嘎嘎，你好呀！") == ("local", "嘎嘎，你好呀！")
    assert parse_route_tag("[LOCAL] <reply> Tennis or frisbee?") == (
        "local",
        "Tennis or frisbee?",
    )
    assert parse_route_tag("[CLOUD:think] 让我仔细想想～") == (
        "cloud_think",
        "让我仔细想想～",
    )
    assert parse_route_tag("[CLOUD:action] 好嘞！") == ("cloud_action", "好嘞！")
    assert has_wake_word("嘿，小鸭子帮我看看")
    assert has_wake_word("小孩子可以听到吗？")
    assert not has_wake_word("楼下小孩子在玩")
    assert detect_language_switch("切换成中文。", explicit_only=True) == "zh"
    assert detect_language_switch("那后面用英文说话吧", explicit_only=True) is None
    assert is_sleep_command("好了先休息吧")
    assert is_sleep_command("Yes, noisy here. Let's let's stop.")
    assert detect_teacher_mode_switch("Can you act as an English teacher?") is True
    assert detect_teacher_mode_switch("开启英语老师模式") is True
    assert detect_teacher_mode_switch("退出英语老师模式") is False
    assert detect_teacher_mode_switch("Exit teacher mode") is False
    assert detect_teacher_mode_switch("My teacher gave me homework") is None
    assert is_status_check("查好了吗？")
    assert is_status_check("Are you done?")
    assert not is_status_check("查一下北京天气")
    assert is_accidental_cloud_filler("Let me check online!")
    assert not is_accidental_cloud_filler("Let's play tennis!")
    assert needs_visual_frame("能看到什么？")
    assert detect_language_switch("那后面就一直用英语说话吧。") == "en"
    assert detect_language_switch("Switch to English mode please") == "en"
    assert detect_language_switch("可以切换到英文吗？") == "en"
    assert detect_language_switch("Can you switch to English?") == "en"
    assert detect_language_switch("切换回中文模式") == "zh"
    assert detect_language_switch("Switch back to Chinese") == "zh"
    assert detect_language_switch("你可以说英文吗？") is None
    assert detect_language_switch("Can you speak English?") is None
    assert detect_language_switch("苹果用英文怎么说？") is None
    assert has_explicit_cloud_trigger("用 Gemini 帮我查一下北京天气")
    assert has_explicit_cloud_trigger("Ask Antigravity about orcas")
    assert not has_explicit_cloud_trigger("今天天气怎么样")
    assert sanitize_for_tts("Hello! 🦆") == "Hello!"
    assert sanitize_for_tts("🦆✨") == ""


def test_barge_in_segmenter_and_resampler() -> None:
    pcm24 = struct.pack("<240h", *([1000, -1000] * 120))
    pcm16 = resample_24k_to_16k(pcm24)
    assert len(pcm16) == 160 * 2

    # Force RMS fallback VAD so test is 100% deterministic offline.
    vad = NeuralSpeechVad(model_path="/nonexistent/vad.onnx")
    assert vad.is_neural is False
    seg = BargeInSpeechSegmenter(
        vad,
        idle_threshold=0.4,
        barge_in_threshold=0.7,
        min_speech_windows=2,
        barge_in_windows=3,
        silence_windows=3,
        preroll_windows=2,
    )
    quiet = struct.pack("<512h", *([5, -5] * 256))
    loud = struct.pack("<512h", *([1200, -1200] * 256))

    # Quiet audio emits nothing
    assert seg.feed(quiet * 4, robot_speaking=True) == []
    # Continuous loud voice during robot speech fires barge_in
    evs = seg.feed(loud * 3, robot_speaking=True)
    assert any(e.barge_in for e in evs)
    # Trailing silence completes the utterance WAV (barge-in -> uses AEC stream)
    done_evs = seg.feed(quiet * 3, robot_speaking=False)
    wav_evs = [e for e in done_evs if e.utterance_wav is not None]
    assert len(wav_evs) == 1 and wav_evs[0].utterance_wav.startswith(b"RIFF")
    assert wav_evs[0].audio_source == "aec"

    # Non-barge-in speech with separate raw_pcm16 selects undistorted raw stream
    raw_loud = struct.pack("<512h", *([800, -800] * 256))
    seg.feed(loud * 3, robot_speaking=False, raw_pcm16=raw_loud * 3)
    idle_evs = seg.feed(quiet * 3, robot_speaking=False, raw_pcm16=quiet * 3)
    idle_wavs = [e for e in idle_evs if e.utterance_wav is not None]
    assert len(idle_wavs) == 1 and idle_wavs[0].audio_source == "raw"
    norm_pcm, rms = normalize_pcm16_for_stt(raw_loud, highpass=True)
    assert rms > 100.0 and len(norm_pcm) == len(raw_loud)


def test_fast_brain_streaming_router_local_and_guardrails() -> None:
    sse_chunks = [
        {"choices": [{"delta": {"content": "[LOC"}}]},
        {"choices": [{"delta": {"content": "AL] 嘎嘎！"}}]},
        {"choices": [{"delta": {"content": "你好呀～"}}]},
    ]

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for item in sse_chunks:
                self.wfile.write(f"data: {json.dumps(item)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    host, port = httpd.server_address[:2]

    async def _run() -> None:
        brain = LocalQwenFastBrain(
            FastBrainConfig(endpoint=f"http://{host}:{port}/v1/chat/completions")
        )
        try:
            # 1) Streamed [LOCAL] response
            evs = [
                ev
                async for ev in brain.stream_turn(
                    user_text="你好呀", state="ACTIVE", history=[], ambient_tail=[]
                )
            ]
            assert evs[0].kind == "route" and evs[0].route == "local"
            assert evs[-1].kind == "done" and evs[-1].text == "嘎嘎！你好呀～"

            # 2) Deterministic guardrail routes weather/lookup straight to cloud_think
            cloud_evs = [
                ev
                async for ev in brain.stream_turn(
                    user_text="查一下明天北京天气",
                    state="ACTIVE",
                    lang="zh",
                    history=[],
                    ambient_tail=[],
                )
            ]
            assert cloud_evs[0].route == "cloud_think"
            assert "查一下" in cloud_evs[-1].text

            # 3) English mode uses English filler for cloud escalation
            en_cloud_evs = [
                ev
                async for ev in brain.stream_turn(
                    user_text="What is the weather in Tokyo?",
                    state="ACTIVE",
                    lang="en",
                    history=[],
                    ambient_tail=[],
                )
            ]
            assert en_cloud_evs[0].route == "cloud_think"
            assert "check" in en_cloud_evs[-1].text.lower()
        finally:
            await brain.close()

    try:
        asyncio.run(_run())
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_face_privacy_filter_redacts_face_and_fails_closed() -> None:
    # Draw a high-contrast synthetic image with distinct features inside the face box
    # and a red cup marker outside the face box.
    img = Image.new("RGB", (320, 320), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    # High-frequency checkerboard inside face region (100..220, 80..200)
    for y in range(80, 200, 4):
        for x in range(100, 220, 4):
            color = (20, 20, 20) if ((x // 4 + y // 4) % 2 == 0) else (235, 210, 190)
            draw.rectangle((x, y, x + 3, y + 3), fill=color)
    # Distinct scene object far from face (bottom-left corner)
    draw.rectangle((10, 260, 50, 300), fill=(220, 30, 30))

    face = FaceBox(x1=100, y1=80, x2=220, y2=200, score=0.95)
    orig_arr = np.asarray(img, dtype=np.int16)

    for mode in ("mosaic", "blur", "solid"):
        pf = FacePrivacyFilter(mode=mode, model_path="/nonexistent/yunet.onnx")
        out_img, count, fail_closed = pf.anonymize_image(img, boxes=[face])
        assert count == 1 and fail_closed is False
        out_arr = np.asarray(out_img, dtype=np.int16)
        # Inner face center must be strongly altered (checkerboard destroyed)
        face_diff = np.abs(
            out_arr[110:170, 130:190] - orig_arr[110:170, 130:190]
        ).mean()
        assert face_diff > 20.0
        # Distant red cup outside the expanded head box must stay crisp and intact
        cup_rgb = out_arr[270:290, 20:40].mean(axis=(0, 1))
        assert cup_rgb[0] > 200 and cup_rgb[1] < 50

    # Fail-closed check: missing detector MUST redact whole frame instead of leaking raw image
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    raw_jpeg = buf.getvalue()
    fc_filter = FacePrivacyFilter(
        mode="mosaic", model_path="/nonexistent/yunet.onnx", fail_closed=True
    )
    res = fc_filter.anonymize_jpeg(raw_jpeg)
    assert res.fail_closed_applied is True
    assert res.jpeg_bytes != raw_jpeg
    with Image.open(io.BytesIO(res.jpeg_bytes)) as redacted:
        red_arr = np.asarray(redacted.convert("RGB"), dtype=np.int16)
        assert (
            np.abs(red_arr[110:170, 130:190] - orig_arr[110:170, 130:190]).mean() > 20.0
        )


def test_antigravity_slow_brain_streams_ndjson_and_cleans_temp_image(
    tmp_path: Any,
) -> None:
    fake_agy = tmp_path / "fake_agy.py"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "print(json.dumps({'event': 'init', 'conversation_id': 'c1'}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    assert msg['event'] == 'user'\n"
        "    print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'text_delta': '成年虎鲸一般三到六吨。'}}), flush=True)\n"
        "    print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'response': '成年虎鲸一般三到六吨。'}}), flush=True)\n",
        encoding="utf-8",
    )
    fake_agy.chmod(0o755)

    img = Image.new("RGB", (64, 64), (100, 120, 140))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    jpeg = buf.getvalue()

    async def _run() -> None:
        brain = AntigravitySlowBrain(
            AntigravityConfig(cli_path=str(fake_agy), privacy_mode="off")
        )
        try:
            chunks = [
                delta
                async for delta in brain.stream_answer(
                    user_text="虎鲸有多重？",
                    route="cloud_think",
                    history=[],
                    lang="zh",
                    image_jpeg=jpeg,
                )
            ]
            assert "".join(chunks) == "成年虎鲸一般三到六吨。"
            # Temporary anonymized camera image must be deleted after turn completes
            assert list(brain._workdir.glob("camera_*.jpg")) == []
        finally:
            await brain.close()

    asyncio.run(_run())


def test_realtime_session_state_machine_modes_and_barge_in() -> None:
    spoken: list[tuple[str, str]] = []
    cloud_calls: list[tuple[str, str, bool]] = []

    class _FakeSlowBrain:
        async def stream_answer(
            self,
            *,
            user_text: str,
            route: str,
            history: list[dict[str, str]],
            lang: str = "zh",
            teacher_mode: bool = False,
            image_jpeg: bytes | None = None,
            is_cancelled: Any = None,
        ) -> Any:
            del route, history, image_jpeg, is_cancelled
            cloud_calls.append((user_text, lang, teacher_mode))
            yield "Orcas usually weigh three to six tons."

        async def close(self) -> None:
            return None

    async def _run() -> None:
        session = RealtimeVoiceSession(
            RealtimeSessionConfig(
                privacy_mode="off",
                enable_cloud=True,
                enable_filler=True,
            ),
            slow_brain=_FakeSlowBrain(),
        )

        async def _fake_speak(text: str, *, epoch: int, **_: Any) -> int:
            del epoch
            spoken.append((session._lang, text))
            return len(text)

        session._tts_zh.speak_clause = _fake_speak  # type: ignore[method-assign]
        session._tts_en.speak_clause = _fake_speak  # type: ignore[method-assign]
        try:
            # 1) Explicit language switch works even while IDLE
            assert session.conversation_state == "IDLE"
            await session.handle_transcript("切换成英文。")
            assert session._lang == "en"
            assert session.conversation_state == "ACTIVE"
            if session._active_reply_task is not None:
                await session._active_reply_task

            # 2) English Teacher Mode switches on and off cleanly
            await session.handle_transcript("开启英语老师模式")
            assert session._teacher_mode is True and session._lang == "en"
            if session._active_reply_task is not None:
                await session._active_reply_task

            # 3) Explicit Gemini invocation bypasses local Qwen and hits SlowBrain
            await session.handle_transcript("Ask Gemini how much an orca weighs.")
            if session._active_reply_task is not None:
                await session._active_reply_task
            assert len(cloud_calls) == 1
            assert cloud_calls[0][1:] == ("en", True)

            # 4) Switching back to Chinese exits English Teacher Mode
            await session.handle_transcript("切换成中文。")
            assert session._lang == "zh" and session._teacher_mode is False
            if session._active_reply_task is not None:
                await session._active_reply_task

            # 5) Barge-in immediately clears _robot_speaking and advances epoch
            session._robot_speaking = True
            prev_epoch = session._epoch
            await session.trigger_barge_in()
            assert session._robot_speaking is False
            assert session._epoch == prev_epoch + 1

            # 6) Low-RMS far-field speech in IDLE without wake word is dropped
            session._last_interaction_ts = 0.0
            prev_ambient = len(session._ambient)
            await session.handle_transcript("旁边有人在聊天", utterance_rms=180.0)
            assert len(session._ambient) == prev_ambient + 1
            assert session.conversation_state == "IDLE"
        finally:
            await session.close()

    asyncio.run(_run())
    assert any("English" in text for _, text in spoken)
