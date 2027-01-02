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

"""Incremental sentence splitter and epoch-guarded streaming PCM TTS sender."""

from __future__ import annotations

import asyncio
import re
import struct
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx

from components.tools.voice.tts import should_trust_env_proxy

_HARD_BREAKS = frozenset("。！？!?\n；;")
_SOFT_BREAKS = frozenset("，,、：:")
_EMOJI_RE = re.compile(
    "["
    "\U0001f300-\U0001faff"
    "\U00002600-\U000027bf"
    "\U0000fe00-\U0000fe0f"
    "\U0001f1e0-\U0001f1ff"
    "]+",
)
_SPEAKABLE_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]")


def sanitize_for_tts(text: str) -> str:
    """Strip emojis and markdown markers; return empty string if nothing speakable remains."""
    cleaned = _EMOJI_RE.sub("", text).replace("*", "").replace("`", "").strip()
    return cleaned if _SPEAKABLE_RE.search(cleaned) else ""


class SentenceChunker:
    """Split streaming LLM text deltas into natural short clauses for low-TTFB TTS."""

    def __init__(
        self, *, min_clause_chars: int = 6, soft_break_chars: int = 16
    ) -> None:
        self._min_clause = max(1, int(min_clause_chars))
        self._soft_break = max(self._min_clause, int(soft_break_chars))
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        """Consume a text delta and emit any complete speakable clauses."""
        if not delta:
            return []
        self._buf += delta
        out: list[str] = []
        while True:
            split_idx = self._find_split(self._buf)
            if split_idx is None:
                break
            clause = sanitize_for_tts(self._buf[: split_idx + 1])
            self._buf = self._buf[split_idx + 1 :]
            if clause:
                out.append(clause)
        return out

    def flush(self) -> str | None:
        """Emit any remaining buffered text at the end of an LLM response."""
        tail = sanitize_for_tts(self._buf)
        self._buf = ""
        return tail or None

    def _find_split(self, text: str) -> int | None:
        for i, ch in enumerate(text):
            if ch in _HARD_BREAKS and i + 1 >= self._min_clause:
                return i
            if ch in _SOFT_BREAKS and i + 1 >= self._soft_break:
                return i
        return None


@dataclass(frozen=True)
class DuplexTTSConfig:
    """TTS endpoint configuration for real-time streaming PCM playback."""

    endpoint: str
    model: str
    voice: str = ""
    instruct: str | None = None
    lang_code: str | None = None
    speed: float = 1.0
    streaming_interval: float = 0.6
    sample_rate: int = 24000
    api_key: str | None = None


class DuplexTTSStreamer:
    """Stream synthesized 24 kHz PCM chunks over a full-duplex bridge with epoch cancellation."""

    def __init__(
        self,
        config: DuplexTTSConfig,
        *,
        send_pcm: Callable[[int, bytes], Awaitable[None]],
        on_playback_pcm: Callable[[bytes], None] | None = None,
        get_epoch: Callable[[], int],
    ) -> None:
        self.config = config
        self._send_pcm = send_pcm
        self._on_playback_pcm = on_playback_pcm
        self._get_epoch = get_epoch
        self._client = httpx.AsyncClient(
            trust_env=should_trust_env_proxy(config.endpoint),
            timeout=httpx.Timeout(connect=10.0, read=60.0, write=15.0, pool=10.0),
        )

    async def speak_clause(
        self,
        text: str,
        *,
        epoch: int,
        voice: str | None = None,
        instruct: str | None = None,
    ) -> int:
        """Synthesize one clause via streaming PCM and push frames while ``epoch`` stays current."""
        cleaned = sanitize_for_tts(text)
        if not cleaned or self._get_epoch() != epoch:
            return 0
        payload: dict[str, object] = {
            "model": self.config.model,
            "input": cleaned,
            "response_format": "pcm",
            "speed": float(self.config.speed),
            "stream": True,
            "streaming_interval": float(self.config.streaming_interval),
        }
        if self.config.lang_code:
            payload["lang_code"] = self.config.lang_code
        eff_voice = self.config.voice if voice is None else voice
        if eff_voice:
            payload["voice"] = eff_voice
        eff_instruct = self.config.instruct if instruct is None else instruct
        if eff_instruct:
            payload["instruct"] = eff_instruct
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        total_bytes = 0
        # 20 ms @ 24 kHz mono S16_LE = 960 bytes
        frame_bytes = int(round(self.config.sample_rate * 0.02)) * 2
        pending = bytearray()
        async with self._client.stream(
            "POST", self.config.endpoint, json=payload, headers=headers
        ) as resp:
            if resp.status_code >= 400:
                detail = (await resp.aread()).decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"TTS streaming failed (HTTP {resp.status_code}): {detail}"
                )
            async for chunk in resp.aiter_bytes(chunk_size=4096):
                if self._get_epoch() != epoch:
                    return total_bytes
                if not chunk:
                    continue
                pending.extend(chunk)
                while len(pending) >= frame_bytes:
                    if self._get_epoch() != epoch:
                        return total_bytes
                    frame = bytes(pending[:frame_bytes])
                    del pending[:frame_bytes]
                    if self._on_playback_pcm is not None:
                        self._on_playback_pcm(frame)
                    await self._send_pcm(epoch, frame)
                    total_bytes += len(frame)
                    # Pace slightly under real-time so AEC reference stays aligned
                    # and barge-in leaves minimal audio queued in ALSA.
                    await asyncio.sleep(0.015)
        if pending and self._get_epoch() == epoch:
            if len(pending) % 2 == 1:
                pending.append(0)
            frame = bytes(pending)
            if self._on_playback_pcm is not None:
                self._on_playback_pcm(frame)
            await self._send_pcm(epoch, frame)
            total_bytes += len(frame)
        return total_bytes

    @staticmethod
    def pack_pcm_frame(epoch: int, pcm_bytes: bytes) -> bytes:
        """Prefix a PCM frame with its little-endian uint32 ``epoch`` tag."""
        return struct.pack("<I", epoch) + pcm_bytes

    async def close(self) -> None:
        await self._client.aclose()
