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

"""Planner-facing streaming voice tool provider (``speak``, ``stop_speaking``, ``listen``)."""

from __future__ import annotations

import argparse
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from components.tools.voice.audio_sink import (
    AudioSink,
    LocalAudioSink,
    RemoteAudioSink,
)
from components.tools.voice.tts import (
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_VOICE,
    StreamingTTSClient,
    STTClient,
    TTSConfig,
)
from rpent.tools import (
    BaseToolProvider,
    Tool,
    ToolCancelled,
    ToolResult,
    current_tool_operation,
    tool,
)


def add_voice_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register standard streaming voice CLI options on a robot parser."""
    parser.add_argument(
        "--audio-endpoint",
        default=None,
        help="HTTP URL of the robot edge audio server (auto-derived when omitted).",
    )
    parser.add_argument(
        "--tts-endpoint",
        default=os.environ.get("RPENT_TTS_ENDPOINT"),
        help="OpenAI-compatible streaming TTS URL (e.g. http://127.0.0.1:8000/v1/audio/speech).",
    )
    parser.add_argument(
        "--tts-model",
        default=os.environ.get("RPENT_TTS_MODEL", DEFAULT_TTS_MODEL),
        help="TTS model name passed to /v1/audio/speech.",
    )
    parser.add_argument(
        "--tts-voice",
        default=os.environ.get("RPENT_TTS_VOICE", DEFAULT_TTS_VOICE),
        help="Default TTS speaker voice.",
    )
    parser.add_argument(
        "--tts-format",
        choices=("wav", "pcm"),
        default=os.environ.get("RPENT_TTS_FORMAT", "wav"),
        help="Audio format requested from /v1/audio/speech (use 'pcm' with --tts-stream).",
    )
    parser.add_argument(
        "--tts-stream",
        action="store_true",
        help="Request incremental chunked TTS streaming (low first-audio latency).",
    )
    parser.add_argument(
        "--tts-instruct",
        default=os.environ.get("RPENT_TTS_INSTRUCT"),
        help="Optional default voice style instruction for models that support it.",
    )
    parser.add_argument(
        "--stt-endpoint",
        default=os.environ.get("RPENT_STT_ENDPOINT"),
        help="Optional OpenAI-compatible /v1/audio/transcriptions URL for listen().",
    )
    parser.add_argument(
        "--stt-model",
        default=os.environ.get("RPENT_STT_MODEL", "whisper-1"),
        help="STT model name passed to /v1/audio/transcriptions.",
    )
    parser.add_argument(
        "--local-audio",
        action="store_true",
        help="Play synthesized TTS audio on the local RPent host instead of the robot speaker.",
    )


def build_voice_runtime(
    args: argparse.Namespace,
    *,
    audio_endpoint: str | None,
) -> dict[str, Any]:
    """Construct ``tts_client``, ``audio_sink``, and optional ``stt_client``."""
    tts_fmt = getattr(args, "tts_format", "wav") or "wav"
    tts_stream = bool(getattr(args, "tts_stream", False))
    tts_client = StreamingTTSClient(
        TTSConfig(
            endpoint=args.tts_endpoint,
            model=args.tts_model,
            voice=args.tts_voice,
            response_format=tts_fmt,
            instruct=getattr(args, "tts_instruct", None),
            stream=tts_stream,
            streaming_interval=0.6 if tts_stream else None,
            api_key_env="RPENT_TTS_API_KEY",
        )
    )
    try:
        if args.local_audio:
            audio_sink: AudioSink = LocalAudioSink()
        elif audio_endpoint:
            remote = RemoteAudioSink(audio_endpoint)
            remote.healthz()
            audio_sink = remote
        else:
            raise ValueError(
                "Unable to resolve a remote robot audio endpoint; pass "
                "--audio-endpoint http://<robot-ip>:8081, enable the edge audio "
                "server, or pass --local-audio explicitly."
            )
        runtime: dict[str, Any] = {
            "tts_client": tts_client,
            "audio_sink": audio_sink,
        }
        if args.stt_endpoint:
            runtime["stt_client"] = STTClient(
                args.stt_endpoint,
                model=args.stt_model,
                api_key_env="RPENT_TTS_API_KEY",
            )
        return runtime
    except BaseException:
        tts_client.close()
        raise


class VoiceToolProvider(BaseToolProvider):
    """Expose non-blocking streaming TTS and optional microphone listening tools.

    Voice tools use ``lock_group=None`` and ``observation_mode="none"`` so the
    robot can keep moving without waiting on speech playback or triggering
    extra camera captures.
    """

    def __init__(
        self,
        *,
        tts_client: StreamingTTSClient,
        audio_sink: AudioSink,
        stt_client: STTClient | None = None,
        output_dir: Path | str | None = None,
        include_listen: bool | None = None,
    ) -> None:
        super().__init__("tools.voice")
        self._tts = tts_client
        self._sink = audio_sink
        self._stt = stt_client
        self._audio_dir = Path(output_dir) / "audio" if output_dir is not None else None
        self._include_listen = (
            audio_sink.supports_listen if include_listen is None else include_listen
        )
        self._speech_lock = threading.Lock()
        self._recording_seq_lock = threading.Lock()
        self._utterance_seq = 0
        self._recording_seq = 0
        self._closed = False

    def close(self) -> None:
        """Stop active audio I/O and close underlying HTTP clients idempotently."""
        if self._closed:
            return
        self._closed = True
        try:
            self._sink.stop(include_recording=True)
        except Exception:
            pass
        for handle in (self._sink, self._tts, self._stt):
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass

    def tools(self) -> tuple[Tool, ...]:
        """Return voice tools, omitting ``listen`` when the sink lacks a mic."""
        all_tools = super().tools()
        if self._include_listen:
            return all_tools
        return tuple(item for item in all_tools if item.name != "listen")

    def _archive_stream(
        self,
        chunks: Iterator[bytes],
        target_path: Path | None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[bytes]:
        if target_path is None:
            for chunk in chunks:
                if cancel_event is not None and cancel_event.is_set():
                    break
                yield chunk
            return
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with target_path.open("wb") as handle:
            for chunk in chunks:
                if cancel_event is not None and cancel_event.is_set():
                    break
                handle.write(chunk)
                yield chunk

    def _capture_and_transcribe(
        self,
        *,
        duration_s: float,
        operation: Any,
    ) -> dict[str, Any]:
        cancel_event = operation.cancel_event if operation is not None else None
        if cancel_event is not None and cancel_event.is_set():
            raise ToolCancelled("listening interrupted")

        unregister = (
            operation.on_cancel(lambda: self._sink.stop(include_recording=True))
            if operation is not None
            else (lambda: None)
        )
        try:
            recording = self._sink.listen(duration_s=duration_s)
            if cancel_event is not None and cancel_event.is_set():
                raise ToolCancelled("listening interrupted")
        except Exception:
            if cancel_event is not None and cancel_event.is_set():
                raise ToolCancelled("listening interrupted") from None
            raise
        finally:
            unregister()

        audio_path: Path | None = None
        if self._audio_dir is not None:
            with self._recording_seq_lock:
                self._recording_seq += 1
                seq = self._recording_seq
            self._audio_dir.mkdir(parents=True, exist_ok=True)
            audio_path = self._audio_dir / f"listen_{seq:04d}.wav"
            audio_path.write_bytes(recording.wav_bytes)

        payload: dict[str, Any] = {
            "recorded": True,
            "duration_s": recording.duration_s,
            "sample_rate": recording.sample_rate,
            "bytes_recorded": len(recording.wav_bytes),
            "backend": recording.backend,
        }
        if audio_path is not None:
            payload["audio_path"] = str(audio_path)
        if self._stt is not None:
            if cancel_event is not None and cancel_event.is_set():
                raise ToolCancelled("listening interrupted")
            payload["transcript"] = self._stt.transcribe(recording.wav_bytes)
        else:
            payload["transcript"] = None
            payload["note"] = (
                "No STT endpoint configured; raw audio saved for inspection."
            )
        return payload

    @tool(
        readonly=False,
        lock_group=None,
        exclusive=False,
        observation_mode="none",
        uncertain_on_error=False,
    )
    def speak(
        self,
        text: Annotated[str, Field(min_length=1, max_length=1000)],
        interrupt: bool = False,
        voice: str | None = None,
        speed: Annotated[float | None, Field(ge=0.5, le=2.0)] = None,
        instruct: str | None = None,
        listen_after_s: Annotated[float | None, Field(gt=0.2, le=15.0)] = None,
    ) -> ToolResult:
        """Synthesize text via streaming TTS and play it on the robot speaker.

        Args:
            text: Short natural utterance to speak aloud.
            interrupt: Stop any currently playing utterance before speaking.
            voice: Optional speaker voice override.
            speed: Optional speaking speed multiplier in [0.5, 2.0].
            instruct: Optional style instruction for models that support it.
            listen_after_s: Optional follow-up microphone capture window (seconds)
                run immediately after playback finishes to avoid an extra LLM turn.
        """
        operation = current_tool_operation()
        cancel_event = operation.cancel_event if operation is not None else None
        if cancel_event is not None and cancel_event.is_set():
            raise ToolCancelled("speech interrupted")

        if interrupt:
            self._sink.stop(include_recording=False)

        unregister = (
            operation.on_cancel(lambda: self._sink.stop(include_recording=False))
            if operation is not None
            else (lambda: None)
        )
        try:
            with self._speech_lock:
                if cancel_event is not None and cancel_event.is_set():
                    raise ToolCancelled("speech interrupted")
                self._utterance_seq += 1
                fmt = self._tts.config.response_format
                audio_path = (
                    self._audio_dir / f"utterance_{self._utterance_seq:04d}.{fmt}"
                    if self._audio_dir is not None
                    else None
                )
                raw_chunks = self._tts.stream_speech(
                    text,
                    voice=voice,
                    speed=speed,
                    instruct=instruct,
                    response_format=fmt,
                )
                playback = self._sink.play_stream(
                    self._archive_stream(raw_chunks, audio_path, cancel_event),
                    audio_format=fmt,
                    interrupt=False,
                )
                if cancel_event is not None and cancel_event.is_set():
                    raise ToolCancelled("speech interrupted")
        finally:
            unregister()

        payload: dict[str, Any] = {
            "spoken": True,
            "text": text,
            "bytes_sent": playback.bytes_sent,
            "chunks_sent": playback.chunks_sent,
            "elapsed_s": playback.elapsed_s,
            "backend": playback.backend,
            "interrupted_previous": interrupt,
        }
        if audio_path is not None:
            payload["audio_path"] = str(audio_path)
        if listen_after_s is not None and self._include_listen:
            listen_data = self._capture_and_transcribe(
                duration_s=listen_after_s, operation=operation
            )
            payload["recorded"] = listen_data["recorded"]
            payload["listen_duration_s"] = listen_data["duration_s"]
            payload["transcript"] = listen_data["transcript"]
            if "audio_path" in listen_data:
                payload["listen_audio_path"] = listen_data["audio_path"]
            if "note" in listen_data:
                payload["listen_note"] = listen_data["note"]
        return ToolResult(data=payload)

    @tool(
        readonly=False,
        lock_group=None,
        exclusive=False,
        observation_mode="none",
        uncertain_on_error=False,
    )
    def stop_speaking(self) -> ToolResult:
        """Immediately stop ongoing speech playback on the robot speaker."""
        return ToolResult(data={"stopped": self._sink.stop(include_recording=False)})

    @tool(
        readonly=False,
        lock_group=None,
        exclusive=False,
        observation_mode="none",
        uncertain_on_error=False,
    )
    def listen(
        self,
        duration_s: Annotated[float, Field(gt=0.2, le=15.0)] = 4.0,
    ) -> ToolResult:
        """Record audio from the robot microphone and transcribe it if STT is configured.

        Args:
            duration_s: Recording window in seconds (0.2 to 15.0).
        """
        payload = self._capture_and_transcribe(
            duration_s=duration_s, operation=current_tool_operation()
        )
        return ToolResult(data=payload)
