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

"""WebRTC AEC3/NS audio frontend, Silero VAD v5 ONNX, and barge-in segmenter."""

from __future__ import annotations

import glob
import io
import math
import struct
import threading
import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from aec_audio_processing import AudioProcessor as _WebRtcAP
except ImportError:  # pragma: no cover - optional native extension
    _WebRtcAP = None

try:
    import onnxruntime as _ort
except ImportError:  # pragma: no cover - optional runtime
    _ort = None


def pcm16_to_wav(pcm_bytes: bytes, *, sample_rate: int = 16000) -> bytes:
    """Wrap raw mono signed 16-bit PCM bytes in a standard RIFF WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm_bytes)
    return buf.getvalue()


def normalize_pcm16_for_stt(
    pcm16_bytes: bytes,
    *,
    highpass: bool = True,
    target_peak: float = 22000.0,
    max_gain: float = 6.0,
) -> tuple[bytes, float]:
    """Remove DC/low-frequency fan rumble and gently normalize peak amplitude for STT.

    Returns ``(processed_pcm16_bytes, rms_before_gain)``.
    """
    if len(pcm16_bytes) < 4:
        return pcm16_bytes, 0.0
    samples = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32)
    samples -= float(np.mean(samples))
    if highpass and len(samples) > 160:
        # Zero-phase ~100 Hz high-pass via 10 ms moving-average subtraction (strips fan rumble).
        kernel = 160
        pad = kernel // 2
        padded = np.pad(samples, (pad, kernel - 1 - pad), mode="edge")
        cs = np.cumsum(np.insert(padded, 0, 0.0))
        low = (cs[kernel:] - cs[:-kernel]) / float(kernel)
        samples = samples - low
    rms = float(np.sqrt(np.mean(samples * samples)))
    peak = float(np.max(np.abs(samples)))
    if peak > 100.0:
        gain = min(max_gain, target_peak / peak)
        if gain > 1.05:
            samples = samples * gain
    out = np.clip(samples, -32768.0, 32767.0).astype(np.int16).tobytes()
    return out, rms


def resample_24k_to_16k(pcm24_bytes: bytes) -> bytes:
    """Downsample mono S16_LE PCM from 24 kHz to 16 kHz for AEC reverse stream."""
    if len(pcm24_bytes) < 4:
        return b""
    samples = np.frombuffer(pcm24_bytes, dtype=np.int16).astype(np.float32)
    out_len = max(1, (len(samples) * 2) // 3)
    xp = np.arange(len(samples), dtype=np.float32)
    x = np.linspace(0.0, len(samples) - 1, out_len, dtype=np.float32)
    out = np.interp(x, xp, samples)
    return np.clip(out, -32768.0, 32767.0).astype(np.int16).tobytes()


class WebRtcAecFrontend:
    """10 ms frame-aligned WebRTC AEC3 + Noise Suppression wrapper (16 kHz mono)."""

    FRAME_BYTES = 320  # 10 ms @ 16 kHz mono S16_LE

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        stream_delay_ms: int = 90,
        ns_level: int = 2,
        enable_aec: bool = True,
        enable_ns: bool = True,
    ) -> None:
        self._sr = sample_rate
        self._lock = threading.Lock()
        self._mic_rem = bytearray()
        self._rev_rem = bytearray()
        self._ap = None
        if _WebRtcAP is not None:
            ap = _WebRtcAP(
                enable_aec=enable_aec,
                enable_ns=enable_ns,
                ns_level=ns_level,
                enable_agc=False,
                enable_vad=False,
            )
            ap.set_stream_format(sample_rate, 1)
            ap.set_reverse_stream_format(sample_rate, 1)
            ap.set_stream_delay(int(stream_delay_ms))
            self._ap = ap

    @property
    def enabled(self) -> bool:
        return self._ap is not None

    def feed_speaker_reference(
        self, pcm_bytes: bytes, *, sample_rate: int = 24000
    ) -> None:
        """Feed outgoing speaker audio into the AEC far-end reference path."""
        if self._ap is None or not pcm_bytes:
            return
        pcm16 = (
            resample_24k_to_16k(pcm_bytes)
            if sample_rate == 24000 and self._sr == 16000
            else pcm_bytes
        )
        with self._lock:
            self._rev_rem.extend(pcm16)
            while len(self._rev_rem) >= self.FRAME_BYTES:
                frame = bytes(self._rev_rem[: self.FRAME_BYTES])
                del self._rev_rem[: self.FRAME_BYTES]
                self._ap.process_reverse_stream(frame)

    def process_mic(self, pcm16_bytes: bytes) -> bytes:
        """Apply AEC + fan noise suppression to incoming 16 kHz mic bytes."""
        if self._ap is None or not pcm16_bytes:
            return pcm16_bytes
        out = bytearray()
        with self._lock:
            self._mic_rem.extend(pcm16_bytes)
            while len(self._mic_rem) >= self.FRAME_BYTES:
                frame = bytes(self._mic_rem[: self.FRAME_BYTES])
                del self._mic_rem[: self.FRAME_BYTES]
                out.extend(self._ap.process_stream(frame))
        return bytes(out)


def find_silero_vad_onnx() -> Path | None:
    """Locate a locally cached ``silero_vad`` ONNX model if present."""
    patterns = [
        str(
            Path.home()
            / ".cache/huggingface/hub/models--onnx-community--silero-vad/snapshots/*/onnx/model.onnx"
        ),
        str(Path.home() / ".cache/rpent/silero_vad.onnx"),
    ]
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            return Path(matches[-1])
    return None


class NeuralSpeechVad:
    """Silero VAD v5 ONNX scorer (512 samples = 32 ms @ 16 kHz) with RMS fallback."""

    WINDOW_SAMPLES = 512

    def __init__(self, model_path: Path | str | None = None) -> None:
        resolved = (
            Path(model_path) if model_path is not None else find_silero_vad_onnx()
        )
        self._sess = None
        if resolved is not None and resolved.is_file() and _ort is not None:
            opts = _ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self._sess = _ort.InferenceSession(
                str(resolved),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._ctx = np.zeros((1, 64), dtype=np.float32)
        self._sr = np.array(16000, dtype=np.int64)

    @property
    def is_neural(self) -> bool:
        return self._sess is not None

    def reset(self) -> None:
        self._state.fill(0.0)
        self._ctx.fill(0.0)

    def score_window(self, pcm512_bytes: bytes) -> float:
        """Return speech probability in ``[0.0, 1.0]`` for one 512-sample 16 kHz window."""
        if len(pcm512_bytes) < self.WINDOW_SAMPLES * 2:
            return 0.0
        if self._sess is not None:
            arr = (
                np.frombuffer(
                    pcm512_bytes[: self.WINDOW_SAMPLES * 2], dtype=np.int16
                ).astype(np.float32)
                / 32768.0
            ).reshape(1, self.WINDOW_SAMPLES)
            inp = np.concatenate([self._ctx, arr], axis=1)
            out, self._state = self._sess.run(
                None, {"input": inp, "state": self._state, "sr": self._sr}
            )
            self._ctx = arr[:, -64:]
            return float(out[0, 0])
        # Fallback AC-RMS heuristic for offline unit tests without ONNX weights.
        samples = struct.unpack(f"<{self.WINDOW_SAMPLES}h", pcm512_bytes[:1024])
        mean = sum(samples) / self.WINDOW_SAMPLES
        rms = math.sqrt(sum((s - mean) ** 2 for s in samples) / self.WINDOW_SAMPLES)
        return min(1.0, max(0.0, (rms - 40.0) / 260.0))


@dataclass(frozen=True)
class SegmenterEvent:
    """Output emitted by :class:`BargeInSpeechSegmenter`."""

    barge_in: bool = False
    utterance_wav: bytes | None = None
    speech_prob: float = 0.0
    audio_source: str = "raw"
    utterance_rms: float = 0.0
    duration_s: float = 0.0


class BargeInSpeechSegmenter:
    """Continuous VAD utterance segmenter with dual-stream audio and barge-in detection.

    Silero VAD always scores the AEC+NS cleaned stream (immune to fan noise and speaker
    echo). When the robot is silent, the utterance sent to STT comes from the undistorted
    raw mic stream (high-pass filtered + normalized) so WebRTC NS never eats soft
    consonants; when barge-in occurs during robot speech, the AEC-cleaned stream is used.
    """

    WINDOW_BYTES = NeuralSpeechVad.WINDOW_SAMPLES * 2  # 32 ms @ 16 kHz = 1024 B

    def __init__(
        self,
        vad: NeuralSpeechVad | None = None,
        *,
        idle_threshold: float = 0.55,
        barge_in_threshold: float = 0.78,
        min_speech_windows: int = 5,  # ~160 ms
        barge_in_windows: int = 8,  # ~256 ms continuous during playback
        silence_windows: int = 33,  # ~1.05 s trailing pause (handles thinking pauses)
        preroll_windows: int = 14,  # ~448 ms pre-speech buffer (protects initial consonants)
        max_utterance_s: float = 15.0,
        min_utterance_rms: float = 35.0,
    ) -> None:
        self.vad = vad or NeuralSpeechVad()
        self._idle_thresh = idle_threshold
        self._barge_thresh = barge_in_threshold
        self._min_speech_w = max(1, min_speech_windows)
        self._barge_w = max(1, barge_in_windows)
        self._silence_w = max(1, silence_windows)
        self._max_bytes = int(round(max_utterance_s * 16000)) * 2
        self._min_utterance_rms = max(0.0, float(min_utterance_rms))
        self._rem = bytearray()
        self._raw_rem = bytearray()
        self._preroll: deque[bytes] = deque(maxlen=max(1, preroll_windows))
        self._raw_preroll: deque[bytes] = deque(maxlen=max(1, preroll_windows))
        self._in_speech = False
        self._used_aec = False
        self._speech_streak = 0
        self._silence_streak = 0
        self._utterance = bytearray()
        self._raw_utterance = bytearray()

    def reset_utterance(self) -> None:
        """Discard any partially buffered speech."""
        self._in_speech = False
        self._used_aec = False
        self._speech_streak = 0
        self._silence_streak = 0
        self._utterance.clear()
        self._raw_utterance.clear()

    def feed(
        self,
        cleaned_pcm16: bytes,
        *,
        robot_speaking: bool,
        raw_pcm16: bytes | None = None,
    ) -> list[SegmenterEvent]:
        """Consume 16 kHz mic bytes and return any barge-in or utterance events."""
        events: list[SegmenterEvent] = []
        raw_src = cleaned_pcm16 if raw_pcm16 is None else raw_pcm16
        self._rem.extend(cleaned_pcm16)
        self._raw_rem.extend(raw_src)
        while len(self._rem) >= self.WINDOW_BYTES:
            win = bytes(self._rem[: self.WINDOW_BYTES])
            del self._rem[: self.WINDOW_BYTES]
            if len(self._raw_rem) >= self.WINDOW_BYTES:
                raw_win = bytes(self._raw_rem[: self.WINDOW_BYTES])
                del self._raw_rem[: self.WINDOW_BYTES]
            else:
                raw_win = win
            prob = self.vad.score_window(win)
            thresh = self._barge_thresh if robot_speaking else self._idle_thresh
            is_voice = prob >= thresh

            if not self._in_speech:
                self._preroll.append(win)
                self._raw_preroll.append(raw_win)
                if is_voice:
                    self._speech_streak += 1
                    needed = self._barge_w if robot_speaking else self._min_speech_w
                    if self._speech_streak >= needed:
                        self._in_speech = True
                        self._used_aec = bool(robot_speaking)
                        self._silence_streak = 0
                        self._utterance.clear()
                        self._raw_utterance.clear()
                        for pre in self._preroll:
                            self._utterance.extend(pre)
                        for rpre in self._raw_preroll:
                            self._raw_utterance.extend(rpre)
                        if robot_speaking:
                            events.append(
                                SegmenterEvent(barge_in=True, speech_prob=prob)
                            )
                else:
                    self._speech_streak = 0
            else:
                if robot_speaking:
                    self._used_aec = True
                self._utterance.extend(win)
                self._raw_utterance.extend(raw_win)
                if prob >= self._idle_thresh:
                    self._silence_streak = 0
                else:
                    self._silence_streak += 1
                if (
                    self._silence_streak >= self._silence_w
                    or len(self._utterance) >= self._max_bytes
                ):
                    use_aec = self._used_aec or raw_pcm16 is None
                    selected_pcm = (
                        bytes(self._utterance)
                        if use_aec
                        else bytes(self._raw_utterance)
                    )
                    source = "aec" if use_aec else "raw"
                    norm_pcm, rms = normalize_pcm16_for_stt(
                        selected_pcm, highpass=(not use_aec)
                    )
                    dur_s = len(norm_pcm) / (16000.0 * 2.0)
                    self.reset_utterance()
                    if rms >= self._min_utterance_rms:
                        wav_bytes = pcm16_to_wav(norm_pcm, sample_rate=16000)
                        events.append(
                            SegmenterEvent(
                                utterance_wav=wav_bytes,
                                speech_prob=prob,
                                audio_source=source,
                                utterance_rms=rms,
                                duration_s=dur_s,
                            )
                        )
        return events
