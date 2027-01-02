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

"""OpenAI-compatible streaming TTS and STT HTTP clients."""

from __future__ import annotations

import ipaddress
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlparse

import httpx

ResponseFormat = Literal["wav", "pcm", "mp3"]
DEFAULT_TTS_MODEL = "tts-1"
DEFAULT_TTS_VOICE = "alloy"


def should_trust_env_proxy(url: str) -> bool:
    """Bypass desktop HTTP proxies for loopback, ``.local``, and private LAN hosts."""
    host = (urlparse(url).hostname or "").strip().lower()
    if not host or host == "localhost" or host.endswith(".local"):
        return False
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return True
    return not (addr.is_loopback or addr.is_private or addr.is_link_local)


@dataclass(frozen=True)
class TTSConfig:
    """Configuration for an OpenAI-compatible ``/v1/audio/speech`` endpoint."""

    endpoint: str
    model: str = DEFAULT_TTS_MODEL
    voice: str = DEFAULT_TTS_VOICE
    response_format: ResponseFormat = "wav"
    speed: float = 1.0
    instruct: str | None = None
    stream: bool = False
    streaming_interval: float | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    timeout_s: float = 60.0
    chunk_size: int = 8192

    def resolved_api_key(self) -> str | None:
        """Return explicit ``api_key`` or the value of ``api_key_env``."""
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env)
        return None


class StreamingTTSClient:
    """Stream synthesized audio chunks from an OpenAI-compatible TTS server.

    Compatible with any OpenAI-style ``/v1/audio/speech`` endpoint (Linux
    Kokoro-FastAPI / vLLM-Omni, cloud APIs, or macOS ``mlx_audio.server``).
    """

    def __init__(self, config: TTSConfig) -> None:
        if not config.endpoint.strip():
            raise ValueError("TTS endpoint must be a non-empty URL")
        if config.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {config.chunk_size}")
        self.config = config
        self._client = httpx.Client(
            trust_env=should_trust_env_proxy(config.endpoint),
            timeout=httpx.Timeout(
                connect=min(10.0, config.timeout_s),
                read=config.timeout_s,
                write=min(15.0, config.timeout_s),
                pool=10.0,
            ),
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        key = self.config.resolved_api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def stream_speech(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        instruct: str | None = None,
        response_format: ResponseFormat | None = None,
    ) -> Iterator[bytes]:
        """Yield raw audio chunks as the TTS server streams the response body."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("text to speak must be non-empty")
        payload: dict[str, object] = {
            "model": self.config.model,
            "input": cleaned,
            "response_format": response_format or self.config.response_format,
            "speed": float(self.config.speed if speed is None else speed),
        }
        effective_voice = self.config.voice if voice is None else voice
        if effective_voice:
            payload["voice"] = effective_voice
        effective_instruct = self.config.instruct if instruct is None else instruct
        if effective_instruct:
            payload["instruct"] = effective_instruct
        if self.config.stream:
            payload["stream"] = True
            if self.config.streaming_interval is not None:
                payload["streaming_interval"] = float(self.config.streaming_interval)

        with self._client.stream(
            "POST",
            self.config.endpoint,
            json=payload,
            headers=self._headers(),
        ) as response:
            if response.status_code >= 400:
                detail = response.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"TTS server returned HTTP {response.status_code} from "
                    f"{self.config.endpoint}: {detail or 'empty error body'}"
                )
            for chunk in response.iter_bytes(chunk_size=self.config.chunk_size):
                if chunk:
                    yield chunk

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()


class STTClient:
    """Transcribe recorded WAV audio via an OpenAI-compatible STT endpoint."""

    def __init__(
        self,
        endpoint: str,
        *,
        model: str = "whisper-1",
        language: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        if not endpoint.strip():
            raise ValueError("STT endpoint must be a non-empty URL")
        self.endpoint = endpoint
        self.model = model
        self.language = language
        self._api_key = api_key
        self._api_key_env = api_key_env
        self._client = httpx.Client(
            trust_env=should_trust_env_proxy(endpoint),
            timeout=timeout_s,
        )

    def _headers(self) -> dict[str, str]:
        key = self._api_key or (
            os.environ.get(self._api_key_env) if self._api_key_env else None
        )
        return {"Authorization": f"Bearer {key}"} if key else {}

    def transcribe(self, wav_bytes: bytes) -> str:
        """Send WAV bytes to ``/v1/audio/transcriptions`` and return transcript text."""
        data: dict[str, str] = {
            "model": self.model,
            "response_format": "json",
        }
        if self.language:
            data["language"] = self.language
        response = self._client.post(
            self.endpoint,
            data=data,
            files={"file": ("utterance.wav", wav_bytes, "audio/wav")},
            headers=self._headers(),
        )
        if response.status_code >= 400:
            raise RuntimeError(
                f"STT server returned HTTP {response.status_code} from "
                f"{self.endpoint}: {response.text.strip()}"
            )
        content_type = response.headers.get("content-type", "").lower()
        if "application/json" in content_type:
            body = response.json()
            if isinstance(body, dict) and isinstance(body.get("text"), str):
                return body["text"].strip()
        if "ndjson" in content_type:
            parts: list[str] = []
            for raw_line in response.text.splitlines():
                line = raw_line.strip()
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
        return response.text.strip()

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()
