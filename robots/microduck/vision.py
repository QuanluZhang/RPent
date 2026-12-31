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

"""Host-side (macOS/server) image processing tools for MicroDuck snapshots."""

from __future__ import annotations

import io
from typing import Annotated, Any

import numpy as np
from pydantic import Field

from rpent.tools import BaseToolProvider, ToolResult, tool
from rpent.tools.media import CameraMetadata
from rpent.tools.robot import SnapshotStore


def _encode_png(image: Any) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _dominant_color_label(r: float, g: float, b: float) -> str:
    hi = max(r, g, b)
    lo = min(r, g, b)
    if hi < 55:
        return "dark"
    if hi - lo < 25:
        return "light" if hi > 185 else "gray"
    if r >= g and r >= b:
        return "yellow" if g > 0.75 * r and b < 0.55 * r else "red"
    if g >= r and g >= b:
        return "green"
    return "blue"


class MicroDuckVisionProvider(BaseToolProvider):
    """Run lightweight host-side image inspection over recorded MicroDuck frames.

    All image processing executes on the RPent host (macOS or server) against
    the snapshot store so Radxa Cubie A7Z only captures and compresses raw RGB.
    """

    def __init__(self, store: SnapshotStore) -> None:
        super().__init__("microduck.vision")
        self._store = store

    @tool(readonly=True, lock_group=None, observation_mode="none")
    def inspect_region(
        self,
        box_rc: Annotated[
            list[int],
            Field(
                min_length=4,
                max_length=4,
                description="Pixel bounding box [row_min, col_min, row_max, col_max].",
            ),
        ],
        step: int = -1,
        camera: str = "head",
        zoom: Annotated[float, Field(ge=1.0, le=6.0)] = 2.0,
        draw_grid: bool = False,
    ) -> ToolResult:
        """Crop and zoom a region of a recorded camera image on the RPent host.

        Args:
            box_rc: Pixel crop bounds ``[row_min, col_min, row_max, col_max]``.
            step: Recorded snapshot index (``-1`` uses the latest snapshot).
            camera: Camera name (default ``"head"``).
            zoom: Upsampling factor in ``[1.0, 6.0]``.
            draw_grid: Overlay a 3x3 guide grid onto the zoomed crop.
        """
        from PIL import Image, ImageDraw

        frame = self._store.get_observation(camera=camera, step=step)
        rgb = frame.rgb
        height, width = rgb.shape[:2]
        r0, c0, r1, c1 = (int(v) for v in box_rc)
        if not (0 <= r0 < r1 <= height and 0 <= c0 < c1 <= width):
            raise ValueError(
                f"box_rc={box_rc!r} must satisfy 0 <= r0 < r1 <= {height} and "
                f"0 <= c0 < c1 <= {width}"
            )
        crop = Image.fromarray(rgb[r0:r1, c0:c1], mode="RGB")
        out_w = max(1, int(round((c1 - c0) * float(zoom))))
        out_h = max(1, int(round((r1 - r0) * float(zoom))))
        if zoom != 1.0:
            crop = crop.resize((out_w, out_h), Image.Resampling.LANCZOS)
        if draw_grid:
            draw = ImageDraw.Draw(crop)
            for frac in (1 / 3, 2 / 3):
                x = int(round(out_w * frac))
                y = int(round(out_h * frac))
                draw.line([(x, 0), (x, out_h - 1)], fill=(255, 255, 0), width=1)
                draw.line([(0, y), (out_w - 1, y)], fill=(255, 255, 0), width=1)
        png = _encode_png(crop)
        meta = CameraMetadata(
            camera=f"{camera}_crop",
            step=frame.step,
            image_shape=(out_h, out_w),
            media_type="image/png",
            role="crop",
            is_primary=False,
            kind="tool_image",
        )
        return ToolResult.from_images(
            {
                "camera": camera,
                "step": frame.step,
                "source_shape": [height, width],
                "box_rc": [r0, c0, r1, c1],
                "crop_shape": [out_h, out_w],
                "zoom": float(zoom),
            },
            [(png, meta)],
        )

    @tool(readonly=True, lock_group=None, observation_mode="none")
    def analyze_image_regions(
        self,
        step: int = -1,
        camera: str = "head",
        grid: Annotated[int, Field(ge=2, le=5)] = 3,
    ) -> ToolResult:
        """Summarize brightness, dominant color, and edge density per image grid cell.

        Args:
            step: Recorded snapshot index (``-1`` uses the latest snapshot).
            camera: Camera name (default ``"head"``).
            grid: Grid dimension (e.g. ``3`` produces a 3x3 layout from top-left to bottom-right).
        """
        frame = self._store.get_observation(camera=camera, step=step)
        rgb = frame.rgb.astype(np.float32)
        height, width = rgb.shape[:2]
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

        cells: list[dict[str, Any]] = []
        row_edges = np.linspace(0, height, grid + 1, dtype=int)
        col_edges = np.linspace(0, width, grid + 1, dtype=int)
        for r_idx in range(grid):
            r0, r1 = int(row_edges[r_idx]), int(row_edges[r_idx + 1])
            for c_idx in range(grid):
                c0, c1 = int(col_edges[c_idx]), int(col_edges[c_idx + 1])
                patch_rgb = rgb[r0:r1, c0:c1]
                patch_gray = gray[r0:r1, c0:c1]
                mean_rgb = patch_rgb.mean(axis=(0, 1))
                gx = np.abs(np.diff(patch_gray, axis=1)).mean() if c1 - c0 > 1 else 0.0
                gy = np.abs(np.diff(patch_gray, axis=0)).mean() if r1 - r0 > 1 else 0.0
                cells.append(
                    {
                        "cell": [r_idx, c_idx],
                        "box_rc": [r0, c0, r1, c1],
                        "brightness": round(float(patch_gray.mean()), 1),
                        "mean_rgb": [round(float(v), 1) for v in mean_rgb],
                        "color": _dominant_color_label(
                            float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
                        ),
                        "edge_activity": round(float(gx + gy), 2),
                    }
                )
        return ToolResult(
            data={
                "camera": camera,
                "step": frame.step,
                "image_shape": [height, width],
                "grid": int(grid),
                "cells": cells,
            }
        )
