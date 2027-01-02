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

"""Full-duplex real-time voice orchestrator connecting edge audio, local fast brain, and Antigravity."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

import httpx
import websockets

from components.tools.voice.realtime.aec_vad import (
    BargeInSpeechSegmenter,
    NeuralSpeechVad,
    WebRtcAecFrontend,
)
from components.tools.voice.realtime.antigravity_brain import (
    AntigravityConfig,
    AntigravitySlowBrain,
    SlowBrain,
    is_antigravity_cli_available,
)
from components.tools.voice.realtime.fast_brain import (
    FastBrainConfig,
    LangMode,
    LocalQwenFastBrain,
    RouteKind,
    detect_language_switch,
    detect_teacher_mode_switch,
    has_explicit_cloud_trigger,
    has_wake_word,
    is_accidental_cloud_filler,
    is_sleep_command,
    is_status_check,
    needs_visual_frame,
)
from components.tools.voice.realtime.privacy import AnonymizeMode, FacePrivacyFilter
from components.tools.voice.realtime.tts_streamer import (
    DuplexTTSConfig,
    DuplexTTSStreamer,
    SentenceChunker,
)
from components.tools.voice.tts import (
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_VOICE,
    should_trust_env_proxy,
)

logger = logging.getLogger("voice.realtime.session")


class _EdgeRpcHelper:
    """Lightweight sync client for edge robot camera JPEG capture and motion RPC."""

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint.strip().rstrip("/")
        self._client = httpx.Client(
            trust_env=should_trust_env_proxy(self.endpoint),
            timeout=httpx.Timeout(connect=4.0, read=12.0, write=6.0, pool=4.0),
        )

    def _call(self, method: str, kwargs: dict[str, Any] | None = None) -> Any:
        resp = self._client.post(
            f"{self.endpoint}/call",
            json={"method": method, "args": [], "kwargs": kwargs or {}},
        )
        resp.raise_for_status()
        body = resp.json()
        if not body.get("ok"):
            raise RuntimeError(body.get("error", f"RPC {method} failed"))
        return body["result"]

    def capture_jpeg(self) -> bytes:
        obs = self._call("env.observe")
        head = obs["frames"]["head"]["bytes"]
        if isinstance(head, dict) and head.get("__bytes__"):
            return base64.b64decode(head["data"])
        raise RuntimeError("unexpected camera frame payload from edge server")

    def run_robot_action(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "stop"))
        if action == "walk":
            return self._call(
                "env.walk",
                {
                    "vx": float(args.get("vx", 0.0)),
                    "vy": float(args.get("vy", 0.0)),
                    "vyaw": float(args.get("vyaw", 0.0)),
                    "duration_s": float(args.get("duration_s", 1.0)),
                },
            )
        if action == "set_head":
            return self._call(
                "env.set_head",
                {
                    "pitch_deg": float(args.get("pitch_deg", 0.0)),
                    "yaw_deg": float(args.get("yaw_deg", 0.0)),
                    "roll_deg": float(args.get("roll_deg", 0.0)),
                    "duration_s": float(args.get("duration_s", 0.5)),
                },
            )
        if action == "perform_gesture":
            return self._call(
                "env.perform_gesture", {"gesture": str(args.get("gesture", "nod"))}
            )
        return self._call("env.request_stop")

    def close(self) -> None:
        self._client.close()


class _AsyncSTTClient:
    """Async OpenAI-compatible ``/v1/audio/transcriptions`` client."""

    def __init__(self, endpoint: str, *, model: str) -> None:
        self.endpoint = endpoint
        self.model = model
        self._client = httpx.AsyncClient(
            trust_env=should_trust_env_proxy(endpoint),
            timeout=httpx.Timeout(connect=5.0, read=25.0, write=10.0, pool=5.0),
        )

    async def transcribe(self, wav_bytes: bytes) -> str:
        resp = await self._client.post(
            self.endpoint,
            data={"model": self.model, "response_format": "json"},
            files={"file": ("speech.wav", wav_bytes, "audio/wav")},
        )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"STT failed (HTTP {resp.status_code}): {resp.text.strip()}"
            )
        ctype = resp.headers.get("content-type", "").lower()
        if "application/json" in ctype:
            data = resp.json()
            if isinstance(data, dict) and isinstance(data.get("text"), str):
                return data["text"].strip()
        if "ndjson" in ctype:
            parts: list[str] = []
            for line in resp.text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict) and isinstance(obj.get("text"), str):
                    parts.append(obj["text"])
            if parts:
                return "".join(parts).strip()
        return resp.text.strip()

    async def close(self) -> None:
        await self._client.aclose()


@dataclass
class RealtimeSessionConfig:
    """Runtime configuration for :class:`RealtimeVoiceSession`."""

    bridge_ws_url: str = "ws://127.0.0.1:8082/audio/duplex"
    env_endpoint: str | None = None
    stt_endpoint: str = "http://127.0.0.1:8000/v1/audio/transcriptions"
    stt_model: str = "whisper-1"
    tts_endpoint: str = "http://127.0.0.1:8000/v1/audio/speech"
    zh_tts_model: str = DEFAULT_TTS_MODEL
    zh_tts_voice: str = DEFAULT_TTS_VOICE
    zh_tts_instruct: str | None = None
    en_tts_model: str = DEFAULT_TTS_MODEL
    en_tts_voice: str = DEFAULT_TTS_VOICE
    fast_brain_endpoint: str = "http://127.0.0.1:8001/v1/chat/completions"
    fast_brain_model: str = "Qwen3.5-4B"
    agy_model: str = "gemini-helium-low"
    privacy_mode: AnonymizeMode = "mosaic"
    initial_lang: LangMode = "zh"
    active_window_s: float = 30.0
    aec_delay_ms: int = 90
    enable_filler: bool = True
    enable_cloud: bool = True


class RealtimeVoiceSession:
    """Event-driven full-duplex voice session with barge-in and local/cloud routing."""

    def __init__(
        self,
        config: RealtimeSessionConfig,
        *,
        slow_brain: SlowBrain | None = None,
    ) -> None:
        self.config = config
        self._aec = WebRtcAecFrontend(stream_delay_ms=config.aec_delay_ms)
        self._segmenter = BargeInSpeechSegmenter(NeuralSpeechVad())
        self._stt = _AsyncSTTClient(config.stt_endpoint, model=config.stt_model)
        self._fast = LocalQwenFastBrain(
            FastBrainConfig(
                endpoint=config.fast_brain_endpoint,
                model=config.fast_brain_model,
            )
        )
        self._edge = (
            _EdgeRpcHelper(config.env_endpoint) if config.env_endpoint else None
        )
        self._privacy = FacePrivacyFilter(mode=config.privacy_mode)
        self._slow: SlowBrain | None = slow_brain
        if self._slow is None and config.enable_cloud:
            if is_antigravity_cli_available():
                self._slow = AntigravitySlowBrain(
                    AntigravityConfig(
                        model=config.agy_model,
                        privacy_mode=config.privacy_mode,
                    ),
                    capture_jpeg=self._edge.capture_jpeg if self._edge else None,
                    privacy_filter=self._privacy,
                )
            else:
                logger.warning(
                    "Antigravity CLI (agy) not found on PATH; cloud escalation disabled."
                )

        self._ws: Any = None
        self._ws_send_lock = asyncio.Lock()
        self._epoch = 0
        self._lang: LangMode = config.initial_lang
        self._teacher_mode = False
        self._robot_speaking = False
        self._cloud_in_progress = False
        self._last_interaction_ts = 0.0
        self._history: list[dict[str, str]] = []
        self._ambient: deque[str] = deque(maxlen=6)
        self._active_reply_task: asyncio.Task[None] | None = None
        self._partial_spoken = ""

        self._tts_zh = DuplexTTSStreamer(
            DuplexTTSConfig(
                endpoint=config.tts_endpoint,
                model=config.zh_tts_model,
                voice=config.zh_tts_voice,
                instruct=config.zh_tts_instruct,
                lang_code="chinese",
            ),
            send_pcm=self._send_pcm,
            on_playback_pcm=self._aec.feed_speaker_reference,
            get_epoch=lambda: self._epoch,
        )
        self._tts_en = DuplexTTSStreamer(
            DuplexTTSConfig(
                endpoint=config.tts_endpoint,
                model=config.en_tts_model,
                voice=config.en_tts_voice,
                instruct=None,
                lang_code="english",
            ),
            send_pcm=self._send_pcm,
            on_playback_pcm=self._aec.feed_speaker_reference,
            get_epoch=lambda: self._epoch,
        )

    @property
    def conversation_state(self) -> Literal["IDLE", "ACTIVE"]:
        if (
            self._last_interaction_ts > 0
            and (time.monotonic() - self._last_interaction_ts)
            <= self.config.active_window_s
        ):
            return "ACTIVE"
        return "IDLE"

    def _pick_tts(self, lang: LangMode) -> DuplexTTSStreamer:
        return self._tts_zh if lang == "zh" else self._tts_en

    async def _send_pcm(self, epoch: int, pcm24_bytes: bytes) -> None:
        ws = self._ws
        if ws is None or epoch != self._epoch:
            return
        frame = DuplexTTSStreamer.pack_pcm_frame(epoch, pcm24_bytes)
        async with self._ws_send_lock:
            if self._ws is ws and epoch == self._epoch:
                await ws.send(frame)

    async def _send_stop(self, epoch: int) -> None:
        ws = self._ws
        if ws is None:
            return
        payload = json.dumps({"cmd": "stop", "epoch": epoch})
        async with self._ws_send_lock:
            if self._ws is ws:
                await ws.send(payload)

    def _advance_epoch_and_cancel(self) -> tuple[int, bool]:
        """Increment epoch, cancel any in-flight reply, and clear speaking/cloud flags."""
        was_speaking = self._robot_speaking
        self._epoch += 1
        new_epoch = self._epoch
        self._robot_speaking = False
        self._cloud_in_progress = False
        task = self._active_reply_task
        if task is not None and not task.done():
            task.cancel()
        return new_epoch, was_speaking

    async def trigger_barge_in(self) -> None:
        """Immediately mute speaker, cancel in-flight response, and advance epoch."""
        if self._partial_spoken.strip():
            tag = "[interrupted by user]" if self._lang == "en" else "[被用户打断]"
            self._history.append(
                {
                    "role": "assistant",
                    "content": f"{self._partial_spoken.strip()} {tag}",
                }
            )
            self._partial_spoken = ""
        new_epoch, _ = self._advance_epoch_and_cancel()
        await self._send_stop(new_epoch)
        logger.info("[BARGE-IN] 检测到打断 -> 已立即停播 (epoch=%d)", new_epoch)

    async def _speak_clauses_from_queue(
        self,
        clause_queue: asyncio.Queue[str | None],
        *,
        epoch: int,
        lang: LangMode,
    ) -> None:
        tts = self._pick_tts(lang)
        try:
            while True:
                clause = await clause_queue.get()
                if clause is None or epoch != self._epoch:
                    break
                self._robot_speaking = True
                self._partial_spoken += clause
                await tts.speak_clause(clause, epoch=epoch)
                if epoch != self._epoch:
                    break
                # Drop speaking guard while waiting on slow cloud tool calls.
                if clause_queue.empty():
                    await asyncio.sleep(0.12)
                    if epoch == self._epoch and clause_queue.empty():
                        self._robot_speaking = False
        finally:
            if epoch == self._epoch:
                self._robot_speaking = False

    def _schedule_direct_reply(
        self,
        reply_text: str,
        user_text: str,
        *,
        lang: LangMode,
        record_history: bool,
    ) -> None:
        my_epoch, was_speaking = self._advance_epoch_and_cancel()
        if was_speaking:
            asyncio.create_task(self._send_stop(my_epoch))
        self._active_reply_task = asyncio.create_task(
            self._run_direct_reply(
                reply_text,
                user_text,
                lang=lang,
                epoch=my_epoch,
                record_history=record_history,
            )
        )

    async def _run_direct_reply(
        self,
        reply_text: str,
        user_text: str,
        *,
        lang: LangMode,
        epoch: int,
        record_history: bool,
    ) -> None:
        q: asyncio.Queue[str | None] = asyncio.Queue()
        await q.put(reply_text)
        await q.put(None)
        if record_history:
            self._history.append({"role": "user", "content": user_text})
            self._history.append({"role": "assistant", "content": reply_text})
        await self._speak_clauses_from_queue(q, epoch=epoch, lang=lang)

    async def handle_utterance(
        self,
        wav_bytes: bytes,
        *,
        audio_source: str = "raw",
        utterance_rms: float = 0.0,
        duration_s: float = 0.0,
    ) -> None:
        """Transcribe one captured utterance and route to control, local, or cloud."""
        t0 = time.monotonic()
        try:
            transcript = await self._stt.transcribe(wav_bytes)
        except Exception as exc:
            logger.warning("STT failed: %s", exc)
            return
        stt_ms = (time.monotonic() - t0) * 1000
        await self.handle_transcript(
            transcript,
            audio_source=audio_source,
            utterance_rms=utterance_rms,
            duration_s=duration_s,
            stt_ms=stt_ms,
            turn_start=t0,
        )

    async def handle_transcript(
        self,
        transcript: str,
        *,
        audio_source: str = "raw",
        utterance_rms: float = 0.0,
        duration_s: float = 0.0,
        stt_ms: float = 0.0,
        turn_start: float | None = None,
    ) -> None:
        """Route a transcribed utterance through mode switches, fast brain, and cloud."""
        t0 = time.monotonic() if turn_start is None else turn_start
        cleaned = transcript.strip()
        if len(cleaned) < 2:
            return

        state = self.conversation_state
        woken = has_wake_word(cleaned)
        if woken:
            state = "ACTIVE"
        logger.info(
            "[USER | %s | lang=%s | %s %.1fs rms=%.0f | STT %.0fms] %s",
            state,
            self._lang,
            audio_source,
            duration_s,
            utterance_rms,
            stt_ms,
            cleaned,
        )

        # Keep an in-flight cloud turn alive when the user only asks "查好了吗？".
        if (
            self._cloud_in_progress
            and self._active_reply_task is not None
            and not self._active_reply_task.done()
            and is_status_check(cleaned)
        ):
            self._last_interaction_ts = time.monotonic()
            logger.info("[STATUS CHECK] 保留正在进行的云端查询: %s", cleaned)
            return

        # 1) Explicit English Teacher Mode toggle (works in ACTIVE or IDLE).
        teacher_toggle = detect_teacher_mode_switch(cleaned)
        if teacher_toggle is not None:
            self._last_interaction_ts = time.monotonic()
            if teacher_toggle:
                if self._lang != "en" or not self._teacher_mode:
                    self._history.clear()
                self._lang = "en"
                self._teacher_mode = True
                logger.info("[TEACHER MODE -> ON] %s", cleaned)
                ack = (
                    "Awesome! English teacher mode is on. I'll help gently polish your English as we chat. "
                    "To start, what's something fun you did recently, or a place you'd love to visit?"
                )
            else:
                self._teacher_mode = False
                logger.info("[TEACHER MODE -> OFF] %s", cleaned)
                ack = (
                    "Got it! Back to regular MicroDuck chat mode."
                    if self._lang == "en"
                    else "好哒，已经退出英语老师模式，回到普通小鸭子聊天啦，嘎嘎！"
                )
            self._schedule_direct_reply(
                ack, cleaned, lang=self._lang, record_history=False
            )
            return

        # 2) Persistent language-mode switch (explicit commands work even in IDLE).
        target_lang = detect_language_switch(
            cleaned, explicit_only=(state != "ACTIVE" and not woken)
        )
        if target_lang is not None:
            changed = target_lang != self._lang
            self._lang = target_lang
            if target_lang == "zh":
                self._teacher_mode = False
            self._last_interaction_ts = time.monotonic()
            if changed:
                self._history.clear()
            logger.info("[LANG SWITCH -> %s] %s", target_lang.upper(), cleaned)
            if target_lang == "en":
                ack = (
                    "Got it! Switching to English mode. Let's chat in English!"
                    if changed
                    else "I'm already in English mode!"
                )
            else:
                ack = (
                    "好哒，已经切换回中文模式啦，嘎嘎！"
                    if changed
                    else "我现在就是中文模式呀，嘎嘎！"
                )
            self._schedule_direct_reply(
                ack, cleaned, lang=target_lang, record_history=False
            )
            return

        # 3) Drop low-energy far-field background speech when IDLE without a wake word.
        if state == "IDLE" and not woken and 0.0 < utterance_rms < 280.0:
            self._ambient.append(cleaned)
            logger.info("[FAR-FIELD IGNORE | rms=%.0f] %s", utterance_rms, cleaned)
            return

        # 4) Sleep command.
        if is_sleep_command(cleaned) and state == "ACTIVE":
            self._last_interaction_ts = 0.0
            bye = (
                "好哒，我先乖乖休息，叫我就醒，嘎嘎～"
                if self._lang == "zh"
                else "Okay, resting now! Just call my name anytime."
            )
            self._schedule_direct_reply(
                bye, cleaned, lang=self._lang, record_history=True
            )
            return

        force_cloud = (state == "ACTIVE" or woken) and has_explicit_cloud_trigger(
            cleaned
        )
        my_epoch, was_speaking = self._advance_epoch_and_cancel()
        if was_speaking:
            await self._send_stop(my_epoch)
        self._active_reply_task = asyncio.create_task(
            self._run_turn(
                cleaned,
                state=state,
                lang=self._lang,
                teacher_mode=self._teacher_mode,
                epoch=my_epoch,
                turn_start=t0,
                force_cloud=force_cloud,
            )
        )

    @staticmethod
    def _parse_local_robot_action(text: str) -> dict[str, Any] | None:
        low = text.lower()
        rules: tuple[tuple[tuple[str, ...], dict[str, Any]], ...] = (
            (("点头", "nod"), {"action": "perform_gesture", "gesture": "nod"}),
            (("摇头", "shake"), {"action": "perform_gesture", "gesture": "shake"}),
            (("鞠躬", "bow"), {"action": "perform_gesture", "gesture": "bow"}),
            (
                ("抬头", "look up"),
                {"action": "set_head", "pitch_deg": 18.0, "duration_s": 0.6},
            ),
            (
                ("低头", "look down"),
                {"action": "set_head", "pitch_deg": -18.0, "duration_s": 0.6},
            ),
            (
                ("往前走", "向前走", "走两步", "走几步", "walk forward"),
                {"action": "walk", "vx": 0.12, "duration_s": 1.2},
            ),
            (
                ("往后走", "后退", "walk back"),
                {"action": "walk", "vx": -0.10, "duration_s": 1.0},
            ),
            (
                ("向左转", "左转", "turn left"),
                {"action": "walk", "vyaw": 0.5, "duration_s": 1.0},
            ),
            (
                ("向右转", "右转", "转个身", "turn right"),
                {"action": "walk", "vyaw": -0.5, "duration_s": 1.0},
            ),
        )
        for keywords, cmd in rules:
            if any(k in low for k in keywords):
                return cmd
        return None

    async def _run_turn(
        self,
        user_text: str,
        *,
        state: Literal["IDLE", "ACTIVE"],
        lang: LangMode,
        teacher_mode: bool = False,
        epoch: int,
        turn_start: float,
        force_cloud: bool = False,
    ) -> None:
        self._partial_spoken = ""
        image_jpeg: bytes | None = None
        if self._edge is not None and needs_visual_frame(user_text):
            try:
                image_jpeg = await asyncio.to_thread(self._edge.capture_jpeg)
            except Exception as exc:
                logger.warning("Camera capture failed: %s", exc)

        clause_queue: asyncio.Queue[str | None] = asyncio.Queue()
        speaker_task: asyncio.Task[None] | None = None
        chunker = (
            SentenceChunker(min_clause_chars=8, soft_break_chars=12)
            if lang == "en"
            else SentenceChunker(min_clause_chars=6, soft_break_chars=14)
        )
        route: RouteKind | None = None
        filler_text = ""
        local_full = ""

        try:
            if force_cloud:
                route = "cloud_vision" if image_jpeg is not None else "cloud_think"
                self._last_interaction_ts = time.monotonic()
                speaker_task = asyncio.create_task(
                    self._speak_clauses_from_queue(clause_queue, epoch=epoch, lang=lang)
                )
                filler_text = (
                    "Let me ask Gemini for you!"
                    if lang == "en"
                    else "嘎嘎，我请 Gemini 帮你回答～"
                )
            else:
                async for ev in self._fast.stream_turn(
                    user_text=user_text,
                    state=state,
                    lang=lang,
                    teacher_mode=teacher_mode,
                    history=self._history,
                    ambient_tail=list(self._ambient),
                    image_jpeg=image_jpeg,
                ):
                    if epoch != self._epoch:
                        return
                    if ev.kind == "route":
                        route = ev.route
                        if route == "ignore":
                            self._ambient.append(user_text)
                            logger.info(
                                "[IGNORE | %.0fms] 未触发回复: %s",
                                (time.monotonic() - turn_start) * 1000,
                                user_text,
                            )
                            return
                        self._last_interaction_ts = time.monotonic()
                        speaker_task = asyncio.create_task(
                            self._speak_clauses_from_queue(
                                clause_queue, epoch=epoch, lang=lang
                            )
                        )
                    elif ev.kind == "delta":
                        if route == "local":
                            local_full += ev.text
                            for clause in chunker.feed(ev.text):
                                await clause_queue.put(clause)
                        elif route and route.startswith("cloud_"):
                            filler_text += ev.text
                    elif ev.kind == "done" and route == "local":
                        if is_accidental_cloud_filler(local_full):
                            route = "cloud_think"
                            filler_text = ""
                            break
                        tail = chunker.flush()
                        if tail:
                            await clause_queue.put(tail)
                        await clause_queue.put(None)
                        logger.info(
                            "[LOCAL Qwen | lang=%s | %.0fms] %s",
                            lang,
                            (time.monotonic() - turn_start) * 1000,
                            local_full.strip(),
                        )
                        self._history.append({"role": "user", "content": user_text})
                        self._history.append(
                            {"role": "assistant", "content": local_full.strip()}
                        )
                        if speaker_task is not None:
                            await speaker_task
                        self._last_interaction_ts = time.monotonic()
                        return

            if route is None or not route.startswith("cloud_"):
                await clause_queue.put(None)
                if speaker_task is not None:
                    await speaker_task
                return

            self._cloud_in_progress = True
            filler_clean = filler_text.strip()
            max_filler = 18 if lang == "zh" else 50
            if len(filler_clean) > max_filler:
                filler_clean = (
                    "嘎嘎，我想一下哦～"
                    if lang == "zh"
                    else "Good question, let me think."
                )

            if route == "cloud_action":
                if self.config.enable_filler and filler_clean:
                    await clause_queue.put(filler_clean)
                action_cmd = self._parse_local_robot_action(user_text)
                if self._edge is not None and action_cmd is not None:
                    try:
                        await asyncio.to_thread(self._edge.run_robot_action, action_cmd)
                    except Exception as exc:
                        logger.warning("Robot action RPC failed: %s", exc)
                await clause_queue.put(None)
                if speaker_task is not None:
                    await speaker_task
                if epoch == self._epoch:
                    self._last_interaction_ts = time.monotonic()
                return

            if self.config.enable_filler and filler_clean:
                logger.info("[FILLER | %s] %s", route, filler_clean)
                await clause_queue.put(filler_clean)

            if self._slow is None:
                no_cloud_msg = (
                    "Cloud assistant is currently disabled."
                    if lang == "en"
                    else "云端大模型当前未开启哦。"
                )
                await clause_queue.put(no_cloud_msg)
                await clause_queue.put(None)
                if speaker_task is not None:
                    await speaker_task
                return

            cloud_chunker = (
                SentenceChunker(min_clause_chars=8, soft_break_chars=12)
                if lang == "en"
                else SentenceChunker(min_clause_chars=6, soft_break_chars=14)
            )
            cloud_full = ""
            async for delta in self._slow.stream_answer(
                user_text=user_text,
                route=route,
                lang=lang,
                teacher_mode=teacher_mode,
                history=self._history,
                image_jpeg=image_jpeg,
                is_cancelled=lambda: epoch != self._epoch,
            ):
                if epoch != self._epoch:
                    return
                cloud_full += delta
                for clause in cloud_chunker.feed(delta):
                    await clause_queue.put(clause)
            tail = cloud_chunker.flush()
            if tail and epoch == self._epoch:
                await clause_queue.put(tail)
            await clause_queue.put(None)
            if epoch == self._epoch and cloud_full.strip():
                logger.info(
                    "[CLOUD ANTIGRAVITY | %s | lang=%s | %.0fms] %s",
                    route,
                    lang,
                    (time.monotonic() - turn_start) * 1000,
                    cloud_full.strip(),
                )
                self._history.append({"role": "user", "content": user_text})
                self._history.append(
                    {"role": "assistant", "content": cloud_full.strip()}
                )
                self._history = self._history[-16:]
            if speaker_task is not None:
                await speaker_task
            if epoch == self._epoch:
                self._last_interaction_ts = time.monotonic()
        except asyncio.CancelledError:
            if speaker_task is not None and not speaker_task.done():
                speaker_task.cancel()
            raise
        except Exception as exc:
            logger.exception("Turn error: %s", exc)
            await clause_queue.put(None)
            if speaker_task is not None and not speaker_task.done():
                await speaker_task
        finally:
            if epoch == self._epoch:
                self._cloud_in_progress = False
                self._partial_spoken = ""

    async def run_forever(self) -> None:
        """Connect to the edge full-duplex bridge and run continuous voice interaction."""
        logger.info(
            "Starting Real-Time Duplex Voice (AEC=%s, SileroVAD=%s, FacePrivacy=%s/YuNet=%s, Antigravity=%s, bridge=%s)",
            self._aec.enabled,
            self._segmenter.vad.is_neural,
            self.config.privacy_mode,
            self._privacy.detector_available,
            self._slow is not None,
            self.config.bridge_ws_url,
        )
        if isinstance(self._slow, AntigravitySlowBrain):
            asyncio.create_task(self._slow.start())
        while True:
            try:
                async with websockets.connect(
                    self.config.bridge_ws_url,
                    max_size=2**20,
                    ping_interval=15,
                    ping_timeout=10,
                    proxy=None,
                ) as ws:
                    self._ws = ws
                    logger.info(
                        "Connected to duplex audio bridge! Free-talk ready (no beep)."
                    )
                    async for msg in ws:
                        if isinstance(msg, str):
                            logger.debug("Bridge control: %s", msg)
                            continue
                        cleaned = self._aec.process_mic(msg)
                        for ev in self._segmenter.feed(
                            cleaned,
                            robot_speaking=self._robot_speaking,
                            raw_pcm16=msg,
                        ):
                            if ev.barge_in:
                                await self.trigger_barge_in()
                            if ev.utterance_wav is not None:
                                asyncio.create_task(
                                    self.handle_utterance(
                                        ev.utterance_wav,
                                        audio_source=ev.audio_source,
                                        utterance_rms=ev.utterance_rms,
                                        duration_s=ev.duration_s,
                                    )
                                )
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Bridge disconnected (%s); reconnecting in 2s...", exc)
                self._ws = None
                await asyncio.sleep(2.0)

    async def close(self) -> None:
        if self._active_reply_task is not None and not self._active_reply_task.done():
            self._active_reply_task.cancel()
        await self._stt.close()
        await self._fast.close()
        await self._tts_zh.close()
        await self._tts_en.close()
        if self._slow is not None:
            await self._slow.close()
        if self._edge is not None:
            self._edge.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run real-time full-duplex voice interaction (Local FastBrain + Antigravity Gemini)."
    )
    parser.add_argument("--bridge-ws", default="ws://127.0.0.1:8082/audio/duplex")
    parser.add_argument("--env-endpoint", default="")
    parser.add_argument(
        "--stt-endpoint", default="http://127.0.0.1:8000/v1/audio/transcriptions"
    )
    parser.add_argument("--stt-model", default="whisper-1")
    parser.add_argument(
        "--tts-endpoint", default="http://127.0.0.1:8000/v1/audio/speech"
    )
    parser.add_argument("--zh-tts-model", default=DEFAULT_TTS_MODEL)
    parser.add_argument("--zh-tts-voice", default=DEFAULT_TTS_VOICE)
    parser.add_argument("--zh-tts-instruct", default="")
    parser.add_argument("--en-tts-model", default=DEFAULT_TTS_MODEL)
    parser.add_argument("--en-tts-voice", default=DEFAULT_TTS_VOICE)
    parser.add_argument(
        "--fast-brain-endpoint", default="http://127.0.0.1:8001/v1/chat/completions"
    )
    parser.add_argument("--fast-brain-model", default="Qwen3.5-4B")
    parser.add_argument("--agy-model", default="gemini-helium-low")
    parser.add_argument(
        "--privacy-mode",
        choices=["mosaic", "blur", "solid", "off"],
        default="mosaic",
    )
    parser.add_argument("--lang", choices=["zh", "en"], default="zh")
    parser.add_argument("--active-window-s", type=float, default=30.0)
    parser.add_argument("--aec-delay-ms", type=int, default=90)
    parser.add_argument("--no-filler", action="store_true")
    parser.add_argument("--no-cloud", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    session = RealtimeVoiceSession(
        RealtimeSessionConfig(
            bridge_ws_url=args.bridge_ws,
            env_endpoint=args.env_endpoint or None,
            stt_endpoint=args.stt_endpoint,
            stt_model=args.stt_model,
            tts_endpoint=args.tts_endpoint,
            zh_tts_model=args.zh_tts_model,
            zh_tts_voice=args.zh_tts_voice,
            zh_tts_instruct=args.zh_tts_instruct or None,
            en_tts_model=args.en_tts_model,
            en_tts_voice=args.en_tts_voice,
            fast_brain_endpoint=args.fast_brain_endpoint,
            fast_brain_model=args.fast_brain_model,
            agy_model=args.agy_model,
            privacy_mode=args.privacy_mode,
            initial_lang=args.lang,
            active_window_s=args.active_window_s,
            aec_delay_ms=args.aec_delay_ms,
            enable_filler=not args.no_filler,
            enable_cloud=not args.no_cloud,
        )
    )

    async def _run() -> None:
        try:
            await session.run_forever()
        finally:
            await session.close()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
