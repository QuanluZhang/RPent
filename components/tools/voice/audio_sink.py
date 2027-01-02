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

"""Audio playback and microphone sink abstractions (remote edge node or local host)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

from components.tools.voice.tts import should_trust_env_proxy
from rpent.utils.logging import get_logger

logger = get_logger("voice.sink")


@dataclass(frozen=True)
class PlaybackResult:
    """Summary returned after streaming an utterance to a speaker sink."""

    bytes_sent: int
    chunks_sent: int
    elapsed_s: float
    backend: str
    interrupted: bool = False


@dataclass(frozen=True)
class RecordingResult:
    """Raw WAV audio captured from a microphone sink."""

    wav_bytes: bytes
    duration_s: float
    sample_rate: int
    backend: str


class AudioSink(Protocol):
    """Playback and optional microphone capture interface for voice tools."""

    supports_listen: bool

    def play_stream(
        self,
        chunks: Iterable[bytes],
        *,
        audio_format: str = "wav",
        interrupt: bool = False,
    ) -> PlaybackResult:
        """Play streamed audio bytes on the target speaker."""
        ...

    def stop(self, *, include_recording: bool = False) -> bool:
        """Interrupt active playback (and optionally recording) immediately."""
        ...

    def listen(self, duration_s: float = 5.0) -> RecordingResult:
        """Record ``duration_s`` seconds of WAV audio from the microphone."""
        ...

    def close(self) -> None:
        """Release underlying transports or playback processes."""
        ...


class RemoteAudioSink:
    """Stream audio chunks over HTTP to a robot-side audio daemon (e.g. Radxa A7Z).

    The remote daemon exposes:
      - ``POST /audio/play?format=<fmt>&interrupt=<0|1>`` (chunked stream body)
      - ``POST /audio/stop``
      - ``POST /audio/listen?duration_s=<float>`` (returns ``audio/wav`` bytes)
      - ``GET /healthz``
    """

    supports_listen: bool = True

    def __init__(self, endpoint: str, *, timeout_s: float = 60.0) -> None:
        base = endpoint.strip().rstrip("/")
        if not base.startswith(("http://", "https://")):
            raise ValueError(
                f"audio endpoint must start with http:// or https://, got {endpoint!r}"
            )
        self.endpoint = base
        self._client = httpx.Client(
            trust_env=should_trust_env_proxy(base),
            timeout=httpx.Timeout(
                connect=min(10.0, timeout_s),
                read=timeout_s,
                write=timeout_s,
                pool=10.0,
            ),
        )

    def healthz(self) -> dict[str, object]:
        """Query remote audio daemon readiness."""
        response = self._client.get(f"{self.endpoint}/healthz", timeout=5.0)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError(
                f"expected JSON object from {self.endpoint}/healthz, got {payload!r}"
            )
        return payload

    def play_stream(
        self,
        chunks: Iterable[bytes],
        *,
        audio_format: str = "wav",
        interrupt: bool = False,
    ) -> PlaybackResult:
        """Forward audio chunks directly to the remote speaker as they arrive."""
        start = time.monotonic()
        stats = {"bytes": 0, "chunks": 0}

        def _counting_stream() -> Iterator[bytes]:
            for chunk in chunks:
                if not chunk:
                    continue
                stats["bytes"] += len(chunk)
                stats["chunks"] += 1
                yield chunk

        response = self._client.post(
            f"{self.endpoint}/audio/play",
            params={
                "format": audio_format,
                "interrupt": "1" if interrupt else "0",
            },
            content=_counting_stream(),
            headers={"Content-Type": f"audio/{audio_format}"},
        )
        if response.status_code >= 400:
            raise RuntimeError(
                f"remote audio playback failed (HTTP {response.status_code}): "
                f"{response.text.strip()}"
            )
        return PlaybackResult(
            bytes_sent=stats["bytes"],
            chunks_sent=stats["chunks"],
            elapsed_s=round(time.monotonic() - start, 3),
            backend="remote_http",
            interrupted=interrupt,
        )

    def stop(self, *, include_recording: bool = False) -> bool:
        """Interrupt active playback (and optionally active recording) on the remote node."""
        params = {"include_recording": "1"} if include_recording else None
        response = self._client.post(
            f"{self.endpoint}/audio/stop", params=params, timeout=5.0
        )
        response.raise_for_status()
        payload = response.json()
        return bool(isinstance(payload, dict) and payload.get("stopped", False))

    def listen(self, duration_s: float = 5.0) -> RecordingResult:
        """Request a half-duplex microphone recording from the remote audio daemon."""
        response = self._client.post(
            f"{self.endpoint}/audio/listen",
            params={"duration_s": f"{float(duration_s):.2f}"},
            timeout=max(15.0, float(duration_s) + 15.0),
        )
        if response.status_code >= 400:
            raise RuntimeError(
                f"remote microphone capture failed (HTTP {response.status_code}): "
                f"{response.text.strip()}"
            )
        sample_rate = int(response.headers.get("X-Sample-Rate", "16000"))
        actual_duration = float(
            response.headers.get("X-Duration-Seconds", f"{float(duration_s):.3f}")
        )
        return RecordingResult(
            wav_bytes=response.content,
            duration_s=actual_duration,
            sample_rate=sample_rate,
            backend="remote_http",
        )

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()


class LocalAudioSink:
    """Play synthesized audio on the local host (``afplay`` on macOS, ``aplay`` on Linux)."""

    supports_listen: bool = False

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_proc: subprocess.Popen[bytes] | None = None

    @staticmethod
    def _player_command(audio_path: Path) -> list[str]:
        if sys.platform == "darwin" and shutil.which("afplay"):
            return ["afplay", str(audio_path)]
        if shutil.which("aplay"):
            return ["aplay", "-q", str(audio_path)]
        if shutil.which("ffplay"):
            return [
                "ffplay",
                "-nodisp",
                "-autoexit",
                "-loglevel",
                "error",
                str(audio_path),
            ]
        raise RuntimeError(
            "no supported local audio player found (expected afplay, aplay, or ffplay)"
        )

    def play_stream(
        self,
        chunks: Iterable[bytes],
        *,
        audio_format: str = "wav",
        interrupt: bool = False,
    ) -> PlaybackResult:
        """Buffer streamed audio to a temp file and play it locally."""
        start = time.monotonic()
        if interrupt:
            self.stop()
        total_bytes = 0
        chunk_count = 0
        if audio_format == "pcm":
            pcm_buf = bytearray()
            for chunk in chunks:
                if not chunk:
                    continue
                pcm_buf.extend(chunk)
                total_bytes += len(chunk)
                chunk_count += 1
            with tempfile.NamedTemporaryFile(
                suffix=".wav", prefix="rpent-tts-", delete=False
            ) as handle:
                tmp_path = Path(handle.name)
            with wave.open(str(tmp_path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(24000)
                wav.writeframes(bytes(pcm_buf))
        else:
            with tempfile.NamedTemporaryFile(
                suffix=f".{audio_format}", prefix="rpent-tts-", delete=False
            ) as handle:
                tmp_path = Path(handle.name)
                for chunk in chunks:
                    if not chunk:
                        continue
                    handle.write(chunk)
                    total_bytes += len(chunk)
                    chunk_count += 1
        try:
            cmd = self._player_command(tmp_path)
            with self._lock:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
                self._active_proc = proc
            proc.wait()
        finally:
            with self._lock:
                if (
                    self._active_proc is not None
                    and self._active_proc.poll() is not None
                ):
                    self._active_proc = None
            tmp_path.unlink(missing_ok=True)
        return PlaybackResult(
            bytes_sent=total_bytes,
            chunks_sent=chunk_count,
            elapsed_s=round(time.monotonic() - start, 3),
            backend="local_player",
            interrupted=interrupt,
        )

    def stop(self, *, include_recording: bool = False) -> bool:
        """Terminate any active local playback process."""
        del include_recording
        with self._lock:
            proc = self._active_proc
            self._active_proc = None
        if proc is None or proc.poll() is not None:
            return False
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        return True

    def listen(self, duration_s: float = 5.0) -> RecordingResult:
        """Local host sink does not record robot microphone audio."""
        raise RuntimeError(
            "LocalAudioSink does not support microphone capture; configure a remote audio endpoint"
        )

    def close(self) -> None:
        """Stop active playback on shutdown."""
        self.stop()
