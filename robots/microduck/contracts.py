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

"""Shared contracts, kinematic safety limits, and metadata for MicroDuck."""

from __future__ import annotations

import math
from typing import Any

MICRODUCK_CONTRACT_VERSION = "microduck.v1"
MICRODUCK_CAMERA_NAMES = ("head",)

# Safe velocity bounds for MicroDuck's 50 Hz on-board locomotion controller (m/s, rad/s).
VX_BOUNDS_MPS = (-0.30, 0.30)
VY_BOUNDS_MPS = (-0.20, 0.20)
VYAW_BOUNDS_RADPS = (-1.00, 1.00)
WALK_DURATION_BOUNDS_S = (0.1, 5.0)

# Safe head orientation bounds in degrees.
HEAD_PITCH_BOUNDS_DEG = (-35.0, 35.0)
HEAD_YAW_BOUNDS_DEG = (-60.0, 60.0)
HEAD_ROLL_BOUNDS_DEG = (-25.0, 25.0)
HEAD_DURATION_BOUNDS_S = (0.1, 3.0)

MICRODUCK_GESTURES = (
    "stand",
    "nod",
    "shake_head",
    "happy",
    "curious",
    "attention",
    "rest",
)


def _check_finite_range(name: str, value: float, bounds: tuple[float, float]) -> float:
    low, high = bounds
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < low or numeric > high:
        raise ValueError(
            f"{name} must be finite and within [{low}, {high}], got {value!r}"
        )
    return numeric


def validate_walk_command(
    vx: float, vy: float, vyaw: float, duration_s: float
) -> tuple[float, float, float, float]:
    """Validate bounded velocity and duration for MicroDuck locomotion."""
    return (
        _check_finite_range("vx", vx, VX_BOUNDS_MPS),
        _check_finite_range("vy", vy, VY_BOUNDS_MPS),
        _check_finite_range("vyaw", vyaw, VYAW_BOUNDS_RADPS),
        _check_finite_range("duration_s", duration_s, WALK_DURATION_BOUNDS_S),
    )


def validate_head_command(
    pitch_deg: float, yaw_deg: float, roll_deg: float, duration_s: float
) -> tuple[float, float, float, float]:
    """Validate bounded head pose angles (degrees) and transition duration."""
    return (
        _check_finite_range("pitch_deg", pitch_deg, HEAD_PITCH_BOUNDS_DEG),
        _check_finite_range("yaw_deg", yaw_deg, HEAD_YAW_BOUNDS_DEG),
        _check_finite_range("roll_deg", roll_deg, HEAD_ROLL_BOUNDS_DEG),
        _check_finite_range("duration_s", duration_s, HEAD_DURATION_BOUNDS_S),
    )


def validate_gesture(gesture: str) -> str:
    """Validate a discrete expressive gesture name."""
    cleaned = str(gesture).strip().lower()
    if cleaned not in MICRODUCK_GESTURES:
        allowed = ", ".join(MICRODUCK_GESTURES)
        raise ValueError(f"unknown gesture {gesture!r}; expected one of: {allowed}")
    return cleaned


def env_runtime_contract(
    *,
    motion_backend: str,
    camera_backend: str,
    image_width: int = 640,
    image_height: int = 480,
    audio_port: int | None = None,
) -> dict[str, Any]:
    """Build the runtime metadata dict verified during RPC handshake."""
    return {
        "robot": "microduck",
        "contract_version": MICRODUCK_CONTRACT_VERSION,
        "cameras": list(MICRODUCK_CAMERA_NAMES),
        "image_shape": [int(image_height), int(image_width)],
        "gestures": list(MICRODUCK_GESTURES),
        "motion_backend": str(motion_backend),
        "camera_backend": str(camera_backend),
        "audio_port": audio_port,
        "limits": {
            "vx_mps": list(VX_BOUNDS_MPS),
            "vy_mps": list(VY_BOUNDS_MPS),
            "vyaw_radps": list(VYAW_BOUNDS_RADPS),
            "walk_duration_s": list(WALK_DURATION_BOUNDS_S),
            "head_pitch_deg": list(HEAD_PITCH_BOUNDS_DEG),
            "head_yaw_deg": list(HEAD_YAW_BOUNDS_DEG),
            "head_roll_deg": list(HEAD_ROLL_BOUNDS_DEG),
        },
    }
