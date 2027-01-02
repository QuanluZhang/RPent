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

"""Local privacy-preserving face anonymization before cloud image upload.

Uses OpenCV Zoo's lightweight YuNet ONNX model (``face_detection_yunet_2023mar.onnx``,
~230 KB) via ``onnxruntime`` + ``Pillow`` + ``numpy`` so faces are detected and
irreversibly redacted (randomized coarse mosaic, heavy blur, or solid oval mask)
strictly on the local host before any image bytes are transmitted to cloud APIs.
"""

from __future__ import annotations

import glob
import io
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    import onnxruntime as _ort
except ImportError:  # pragma: no cover - optional runtime
    _ort = None

logger = logging.getLogger("voice.realtime.privacy")

AnonymizeMode = Literal["mosaic", "blur", "solid", "off"]


@dataclass(frozen=True)
class FaceBox:
    """Detected face bounding box in original image pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float


@dataclass(frozen=True)
class AnonymizeResult:
    """Output of :meth:`FacePrivacyFilter.anonymize_jpeg`."""

    jpeg_bytes: bytes
    faces_redacted: int
    elapsed_ms: float
    fail_closed_applied: bool = False


def find_yunet_onnx() -> Path | None:
    """Locate a locally cached ``face_detection_yunet_2023mar.onnx`` model if present."""
    patterns = [
        str(
            Path.home()
            / ".cache/huggingface/hub/models--opencv--face_detection_yunet/snapshots/*/face_detection_yunet_2023mar.onnx"
        ),
        str(Path.home() / ".cache/rpent/face_detection_yunet_2023mar.onnx"),
    ]
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            return Path(matches[-1])
    return None


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy Non-Maximum Suppression on ``[N, 4]`` ``(x1, y1, x2, y2)`` boxes."""
    if len(scores) == 0:
        return []
    order = scores.argsort()[::-1]
    keep: list[int] = []
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-6
        iou = inter / union
        order = rest[iou <= iou_threshold]
    return keep


class YuNetFaceDetector:
    """ONNXRuntime wrapper for OpenCV Zoo's ``face_detection_yunet_2023mar.onnx``."""

    INPUT_SIZE = 640
    _STRIDES = (8, 16, 32)

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        score_threshold: float = 0.45,
        nms_threshold: float = 0.30,
    ) -> None:
        resolved = Path(model_path) if model_path is not None else find_yunet_onnx()
        self._score_thresh = float(score_threshold)
        self._nms_thresh = float(nms_threshold)
        self._sess = None
        self._input_name = "input"
        self._output_names: list[str] = []
        if resolved is not None and resolved.is_file() and _ort is not None:
            opts = _ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._sess = _ort.InferenceSession(
                str(resolved),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._sess.get_inputs()[0].name
            self._output_names = [o.name for o in self._sess.get_outputs()]

    @property
    def available(self) -> bool:
        return self._sess is not None

    def detect(self, image: Image.Image) -> list[FaceBox]:
        """Detect human faces in a PIL image, preserving aspect ratio via letterboxing."""
        if self._sess is None:
            return []
        rgb = image.convert("RGB")
        orig_w, orig_h = rgb.size
        if orig_w <= 0 or orig_h <= 0:
            return []

        size = self.INPUT_SIZE
        scale = min(size / float(orig_w), size / float(orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)

        # Pad on bottom/right so coordinate mapping is pure division by ``scale``.
        canvas = np.zeros((size, size, 3), dtype=np.float32)
        arr_rgb = np.asarray(resized, dtype=np.float32)
        # YuNet expects BGR float32 in [0, 255].
        canvas[:new_h, :new_w, :] = arr_rgb[:, :, ::-1]
        blob = np.transpose(canvas, (2, 0, 1))[np.newaxis, :, :, :]

        raw_outputs = self._sess.run(self._output_names, {self._input_name: blob})
        out_map = dict(zip(self._output_names, raw_outputs, strict=True))

        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        for stride in self._STRIDES:
            cls = out_map[f"cls_{stride}"][0, :, 0]
            obj = out_map[f"obj_{stride}"][0, :, 0]
            bbox = out_map[f"bbox_{stride}"][0]
            scores = np.sqrt(np.clip(cls, 0.0, 1.0) * np.clip(obj, 0.0, 1.0))
            mask = scores >= self._score_thresh
            if not np.any(mask):
                continue

            cols_n = size // stride
            rows_n = size // stride
            grid_x, grid_y = np.meshgrid(
                np.arange(cols_n, dtype=np.float32),
                np.arange(rows_n, dtype=np.float32),
            )
            gx = grid_x.reshape(-1)[mask]
            gy = grid_y.reshape(-1)[mask]
            sel_bbox = bbox[mask]
            sel_scores = scores[mask]

            cx = (gx + sel_bbox[:, 0]) * stride
            cy = (gy + sel_bbox[:, 1]) * stride
            bw = np.exp(np.clip(sel_bbox[:, 2], -10.0, 10.0)) * stride
            bh = np.exp(np.clip(sel_bbox[:, 3], -10.0, 10.0)) * stride

            x1 = (cx - bw * 0.5) / scale
            y1 = (cy - bh * 0.5) / scale
            x2 = (cx + bw * 0.5) / scale
            y2 = (cy + bh * 0.5) / scale
            boxes = np.stack([x1, y1, x2, y2], axis=1)
            all_boxes.append(boxes)
            all_scores.append(sel_scores)

        if not all_boxes:
            return []
        cat_boxes = np.concatenate(all_boxes, axis=0)
        cat_scores = np.concatenate(all_scores, axis=0)
        keep = _nms(cat_boxes, cat_scores, self._nms_thresh)

        faces: list[FaceBox] = []
        for idx in keep:
            x1 = max(0, min(orig_w, int(round(float(cat_boxes[idx, 0])))))
            y1 = max(0, min(orig_h, int(round(float(cat_boxes[idx, 1])))))
            x2 = max(0, min(orig_w, int(round(float(cat_boxes[idx, 2])))))
            y2 = max(0, min(orig_h, int(round(float(cat_boxes[idx, 3])))))
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                faces.append(
                    FaceBox(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        score=float(cat_scores[idx]),
                    )
                )
        return faces


def _expand_head_box(box: FaceBox, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """Expand a tight face box generously to cover forehead, hair, ears, chin, and glasses."""
    bw = box.x2 - box.x1
    bh = box.y2 - box.y1
    x1 = max(0, int(round(box.x1 - bw * 0.25)))
    y1 = max(0, int(round(box.y1 - bh * 0.35)))
    x2 = min(img_w, int(round(box.x2 + bw * 0.25)))
    y2 = min(img_h, int(round(box.y2 + bh * 0.20)))
    return x1, y1, x2, y2


def _redact_region(
    base_img: Image.Image,
    region: tuple[int, int, int, int],
    *,
    mode: Literal["mosaic", "blur", "solid"],
    rng: np.random.Generator,
) -> None:
    """In-place irreversible redaction of an elliptical head region on ``base_img``."""
    x1, y1, x2, y2 = region
    rw, rh = x2 - x1, y2 - y1
    if rw < 4 or rh < 4:
        return

    crop = base_img.crop((x1, y1, x2, y2))
    if mode == "mosaic":
        # Coarse ~6x6 block mosaic + OS-entropy per-block RGB jitter destroys identity
        # irreversibly while preserving scene context around the person.
        block = max(14, min(rw, rh) // 6)
        grid_w = max(2, rw // block)
        grid_h = max(2, rh // block)
        tiny = crop.resize((grid_w, grid_h), Image.Resampling.BOX)
        arr = np.asarray(tiny, dtype=np.int16)
        jitter = rng.integers(-28, 29, size=arr.shape, dtype=np.int16)
        arr = np.clip(arr + jitter, 0, 255).astype(np.uint8)
        redacted = Image.fromarray(arr, mode="RGB").resize(
            (rw, rh), Image.Resampling.NEAREST
        )
    elif mode == "blur":
        radius = max(20, min(rw, rh) // 4)
        blurred = crop.filter(ImageFilter.GaussianBlur(radius=radius))
        arr = np.asarray(blurred, dtype=np.int16)
        noise = rng.integers(-10, 11, size=arr.shape, dtype=np.int16)
        redacted = Image.fromarray(
            np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB"
        )
    else:
        mean_rgb = tuple(int(v) for v in np.asarray(crop).mean(axis=(0, 1)))
        redacted = Image.new("RGB", (rw, rh), mean_rgb)

    mask = Image.new("L", (rw, rh), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((0, 0, rw - 1, rh - 1), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(2, min(rw, rh) // 30)))
    base_img.paste(redacted, (x1, y1), mask)


class FacePrivacyFilter:
    """Local face-redaction filter guaranteed to run before cloud image upload.

    When ``fail_closed=True`` (the default), if the ONNX face detector cannot load,
    the entire frame is heavily mosaiced so no unredacted human face can ever be
    uploaded to external cloud APIs.
    """

    def __init__(
        self,
        *,
        mode: AnonymizeMode = "mosaic",
        detector: YuNetFaceDetector | None = None,
        model_path: Path | str | None = None,
        score_threshold: float = 0.45,
        fail_closed: bool = True,
        jpeg_quality: int = 85,
    ) -> None:
        self.mode: AnonymizeMode = mode
        self.fail_closed = bool(fail_closed)
        self.jpeg_quality = int(jpeg_quality)
        self._rng = np.random.default_rng()
        self._detector = (
            detector
            if detector is not None
            else (
                YuNetFaceDetector(
                    model_path=model_path, score_threshold=score_threshold
                )
                if mode != "off"
                else None
            )
        )

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def detector_available(self) -> bool:
        return self._detector is not None and self._detector.available

    def anonymize_image(
        self, image: Image.Image, *, boxes: list[FaceBox] | None = None
    ) -> tuple[Image.Image, int, bool]:
        """Return ``(redacted_rgb_image, num_faces, fail_closed_applied)``."""
        rgb = image.convert("RGB").copy()
        if self.mode == "off":
            return rgb, 0, False

        img_w, img_h = rgb.size
        if boxes is None:
            if not self.detector_available:
                if self.fail_closed:
                    logger.warning(
                        "[PRIVACY] YuNet face detector unavailable; applying fail-closed full-frame mosaic"
                    )
                    block = max(24, min(img_w, img_h) // 12)
                    gw, gh = max(2, img_w // block), max(2, img_h // block)
                    arr = np.asarray(
                        rgb.resize((gw, gh), Image.Resampling.BOX), dtype=np.int16
                    )
                    arr = np.clip(
                        arr
                        + self._rng.integers(-20, 21, size=arr.shape, dtype=np.int16),
                        0,
                        255,
                    ).astype(np.uint8)
                    return (
                        Image.fromarray(arr, mode="RGB").resize(
                            (img_w, img_h), Image.Resampling.NEAREST
                        ),
                        0,
                        True,
                    )
                return rgb, 0, False
            assert self._detector is not None
            faces = self._detector.detect(rgb)
        else:
            faces = boxes

        for face in faces:
            expanded = _expand_head_box(face, img_w, img_h)
            _redact_region(rgb, expanded, mode=self.mode, rng=self._rng)
        return rgb, len(faces), False

    def anonymize_jpeg(self, jpeg_bytes: bytes) -> AnonymizeResult:
        """Decode a JPEG frame, redact all detected faces locally, and re-encode JPEG."""
        t0 = time.monotonic()
        if self.mode == "off":
            return AnonymizeResult(
                jpeg_bytes=jpeg_bytes,
                faces_redacted=0,
                elapsed_ms=0.0,
                fail_closed_applied=False,
            )
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            redacted, count, fail_closed = self.anonymize_image(img)
        buf = io.BytesIO()
        redacted.save(buf, format="JPEG", quality=self.jpeg_quality)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        logger.info(
            "[PRIVACY] mode=%s faces=%d fail_closed=%s in %.1fms",
            self.mode,
            count,
            fail_closed,
            elapsed_ms,
        )
        return AnonymizeResult(
            jpeg_bytes=buf.getvalue(),
            faces_redacted=count,
            elapsed_ms=elapsed_ms,
            fail_closed_applied=fail_closed,
        )
