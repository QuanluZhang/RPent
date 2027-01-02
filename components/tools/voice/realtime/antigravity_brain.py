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

"""Warm persistent Antigravity CLI (``agy``) slow brain for Gemini cloud escalation."""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import shutil
import tempfile
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from components.tools.voice.realtime.fast_brain import LangMode, RouteKind
from components.tools.voice.realtime.privacy import AnonymizeMode, FacePrivacyFilter

logger = logging.getLogger("voice.realtime.antigravity")


class SlowBrain(Protocol):
    """Streaming cloud-reasoning interface for real-time voice escalation."""

    def stream_answer(
        self,
        *,
        user_text: str,
        route: RouteKind,
        history: list[dict[str, str]],
        lang: LangMode = "zh",
        teacher_mode: bool = False,
        image_jpeg: bytes | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> AsyncIterator[str]: ...

    async def close(self) -> None: ...


@dataclass(frozen=True)
class AntigravityConfig:
    """Configuration for the local Antigravity CLI (``agy``) streaming backend."""

    cli_path: str = "agy"
    model: str = "gemini-helium-low"
    privacy_mode: AnonymizeMode = "mosaic"
    turn_timeout_s: float = 45.0


def is_antigravity_cli_available(cli_path: str = "agy") -> bool:
    """Return True if the ``agy`` executable is discoverable on PATH or at ``cli_path``."""
    return shutil.which(cli_path) is not None


class AntigravitySlowBrain:
    """Persistent ``agy --input-format stream-json --output-format stream-json`` client.

    Keeps one warm Antigravity CLI subprocess alive across turns to eliminate ~6 s
    process startup latency while giving MicroDuck native access to Gemini models and
    Antigravity's built-in Google ``search_web`` tool. Any attached camera image is
    redacted locally via :class:`FacePrivacyFilter` before being read by the agent.
    """

    def __init__(
        self,
        config: AntigravityConfig | None = None,
        *,
        capture_jpeg: Callable[[], bytes] | None = None,
        privacy_filter: FacePrivacyFilter | None = None,
    ) -> None:
        self.config = config or AntigravityConfig()
        self._capture_jpeg = capture_jpeg
        self._privacy = (
            privacy_filter
            if privacy_filter is not None
            else FacePrivacyFilter(mode=self.config.privacy_mode)
        )
        self._workdir = Path(tempfile.mkdtemp(prefix="microduck_agy_"))
        self._proc: asyncio.subprocess.Process | None = None
        self._turn_lock = asyncio.Lock()
        self._init_done = False

    @property
    def privacy_filter(self) -> FacePrivacyFilter:
        return self._privacy

    async def start(self) -> None:
        """Pre-spawn the persistent ``agy`` subprocess so the first turn is warm."""
        async with self._turn_lock:
            await self._ensure_process()

    async def _ensure_process(self) -> asyncio.subprocess.Process:
        if self._proc is not None and self._proc.returncode is None:
            return self._proc
        exe = shutil.which(self.config.cli_path)
        if exe is None:
            raise RuntimeError(
                f"Antigravity CLI {self.config.cli_path!r} not found on PATH"
            )
        cmd = [
            exe,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--model",
            self.config.model,
            "--disable-slash-commands",
            "--sandbox",
        ]
        logger.info(
            "Starting warm Antigravity CLI backend (model=%s, cwd=%s)",
            self.config.model,
            self._workdir,
        )
        self._init_done = False
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self._workdir),
            limit=4 * 1024 * 1024,
        )
        return self._proc

    async def _terminate_process(self) -> None:
        proc = self._proc
        self._proc = None
        self._init_done = False
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.is_closing():
                proc.stdin.close()
        except Exception:
            pass
        if proc.returncode is None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass

    def _build_turn_prompt(
        self,
        *,
        user_text: str,
        lang: LangMode,
        history: list[dict[str, str]],
        image_path: Path | None,
        teacher_mode: bool = False,
    ) -> str:
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M %A")
        if teacher_mode:
            lang_rule = (
                "Persona: Friendly native American English speaking coach helping a Chinese learner practice spoken English. "
                "Reply strictly in natural American English (never Chinese). "
                "If the user had a clear grammar or phrasing mistake, gently suggest 1 natural correction first; "
                "then answer their question clearly and end with 1 short follow-up question."
            )
        else:
            lang_rule = (
                "Reply strictly in natural, concise American English (never Chinese)."
                if lang == "en"
                else "请严格使用自然简短的中文口语回答（不要混杂英文）。"
            )
        parts = [
            f"[MicroDuck Voice Mode | {now_str}]",
            lang_rule,
            (
                "Rules: Reply in 2 to 3 short spoken sentences ONLY. "
                "NO markdown, NO bullet points, NO URLs, NO emojis. "
                "Answer general knowledge, encyclopedia facts (animals, places, history, science), and language coaching DIRECTLY from your own knowledge WITHOUT calling search_web. "
                "ONLY call search_web when the question needs truly live/time-sensitive info (today's weather, breaking news, current stock prices, live scores). "
                "Do NOT edit files or run shell commands."
            ),
        ]
        recent = history[-4:]
        if recent:
            ctx_lines = [f"{item['role']}: {item['content'][:160]}" for item in recent]
            parts.append("Recent context:\n" + "\n".join(ctx_lines))
        if image_path is not None:
            parts.append(
                f"A privacy-redacted camera frame is saved at `{image_path}` "
                "(human faces are already mosaiced locally; ignore the mosaic). "
                "Call `read_file` on that path to inspect the scene before answering."
            )
        parts.append(f"User question: {user_text}")
        return "\n".join(parts)

    async def stream_answer(
        self,
        *,
        user_text: str,
        route: RouteKind,
        history: list[dict[str, str]],
        lang: LangMode = "zh",
        teacher_mode: bool = False,
        image_jpeg: bytes | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> AsyncIterator[str]:
        """Submit a turn to warm Antigravity CLI and stream spoken text deltas."""
        if (
            image_jpeg is None
            and route == "cloud_vision"
            and self._capture_jpeg is not None
        ):
            image_jpeg = await asyncio.to_thread(self._capture_jpeg)

        temp_img: Path | None = None
        if image_jpeg is not None:
            if self._privacy.enabled:
                res = await asyncio.to_thread(self._privacy.anonymize_jpeg, image_jpeg)
                safe_jpeg = res.jpeg_bytes
            else:
                safe_jpeg = image_jpeg
            temp_img = self._workdir / f"camera_{int(time.time() * 1000)}.jpg"
            await asyncio.to_thread(temp_img.write_bytes, safe_jpeg)

        prompt = self._build_turn_prompt(
            user_text=user_text,
            lang=lang,
            history=history,
            image_path=temp_img,
            teacher_mode=teacher_mode,
        )

        cancelled_mid_turn = False
        try:
            async with self._turn_lock:
                if is_cancelled is not None and is_cancelled():
                    return
                proc = await self._ensure_process()
                assert proc.stdin is not None and proc.stdout is not None
                payload = json.dumps(
                    {"event": "user", "message": {"content": prompt}},
                    ensure_ascii=False,
                )
                proc.stdin.write((payload + "\n").encode("utf-8"))
                await proc.stdin.drain()

                deadline = time.monotonic() + self.config.turn_timeout_s
                emitted_any = False
                while True:
                    if is_cancelled is not None and is_cancelled():
                        cancelled_mid_turn = True
                        return
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        cancelled_mid_turn = True
                        logger.warning("Antigravity CLI turn timed out")
                        return
                    try:
                        raw_line = await asyncio.wait_for(
                            proc.stdout.readline(),
                            timeout=min(0.5, remaining),
                        )
                    except asyncio.TimeoutError:
                        continue
                    if not raw_line:
                        # Subprocess exited unexpectedly.
                        self._proc = None
                        self._init_done = False
                        return
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    etype = ev.get("event")
                    if etype == "init":
                        self._init_done = True
                        logger.info(
                            "[AGY] Warm session ready (model=%s, cid=%s)",
                            self.config.model,
                            ev.get("conversation_id", ""),
                        )
                    elif etype == "step_update":
                        su = ev.get("step_update") or {}
                        stype = su.get("step_type")
                        if stype == "tool" and su.get("state") == "DONE":
                            logger.info(
                                "[AGY TOOL] %s in %.0fms",
                                su.get("tool_name", "?"),
                                float(su.get("duration_seconds") or 0.0) * 1000.0,
                            )
                        elif stype == "agent_response":
                            delta = su.get("text_delta") or ""
                            if delta:
                                emitted_any = True
                                yield delta
                    elif etype == "result":
                        res_obj = ev.get("result") or {}
                        if res_obj.get("status") != "SUCCESS":
                            logger.warning(
                                "[AGY] Turn ended with status=%s error=%s",
                                res_obj.get("status"),
                                res_obj.get("error"),
                            )
                        elif not emitted_any:
                            fallback = str(res_obj.get("response") or "").strip()
                            if fallback:
                                yield fallback
                        return
                    elif etype == "error":
                        logger.warning("[AGY] Error event: %s", ev)
                        return
        finally:
            if temp_img is not None:
                try:
                    temp_img.unlink(missing_ok=True)
                except OSError:
                    pass
            if cancelled_mid_turn:
                # Reset process cleanly so an interrupted turn never bleeds into the next.
                await self._terminate_process()

    async def close(self) -> None:
        await self._terminate_process()
        try:
            shutil.rmtree(self._workdir, ignore_errors=True)
        except OSError:
            pass
