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

"""Pluggable Radxa Cubie A7Z hardware drivers for MicroDuck motion and camera capture.

The A7Z edge node owns only real-time locomotion forwarding and raw camera
frame capture; image processing and high-level planning live on the RPent host.
"""

from __future__ import annotations

import json
import math
import socket
import threading
import time
from typing import Any, Protocol

import numpy as np

from robots.microduck.contracts import (
    validate_gesture,
    validate_head_command,
    validate_walk_command,
)


class MicroDuckMotionDriver(Protocol):
    """Interface to MicroDuck's on-board locomotion / servo controller on A7Z."""

    name: str

    def walk(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        duration_s: float,
        *,
        stop_event: threading.Event,
    ) -> dict[str, Any]:
        """Execute a bounded velocity command and return updated state."""
        ...

    def set_head(
        self,
        pitch_deg: float,
        yaw_deg: float,
        roll_deg: float,
        duration_s: float,
    ) -> dict[str, Any]:
        """Move MicroDuck's head smoothly to the target orientation."""
        ...

    def perform_gesture(self, gesture: str) -> dict[str, Any]:
        """Trigger a discrete expressive posture or gesture."""
        ...

    def emergency_stop(self) -> None:
        """Immediately command zero velocity (safe deadman stop)."""
        ...

    def get_state(self) -> dict[str, Any]:
        """Return current locomotion, head, and telemetry state."""
        ...

    def close(self) -> None:
        """Release controller sockets or hardware handles."""
        ...


class MicroDuckVisionDriver(Protocol):
    """Interface to MicroDuck's on-board camera capture client on A7Z."""

    name: str
    width: int
    height: int

    def capture_rgb(self, state: dict[str, Any]) -> np.ndarray:
        """Return a uint8 ``[H, W, 3]`` RGB camera frame."""
        ...

    def close(self) -> None:
        """Release the camera capture handle."""
        ...


class MockMotionDriver:
    """Kinematic dead-reckoning mock controller for offline macOS runs and tests."""

    name = "mock"

    def __init__(self, *, step_sleep_s: float = 0.0) -> None:
        self._step_sleep_s = max(0.0, float(step_sleep_s))
        self._lock = threading.Lock()
        self._x_m = 0.0
        self._y_m = 0.0
        self._yaw_rad = 0.0
        self._head_pitch_deg = 0.0
        self._head_yaw_deg = 0.0
        self._head_roll_deg = 0.0
        self._posture = "standing"
        self._last_gesture = "stand"
        self._steps = 0
        self._stopped_early = False

    def walk(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        duration_s: float,
        *,
        stop_event: threading.Event,
    ) -> dict[str, Any]:
        vx, vy, vyaw, duration_s = validate_walk_command(vx, vy, vyaw, duration_s)
        ticks = max(1, int(round(duration_s * 10)))
        dt = duration_s / ticks
        executed_s = 0.0
        stopped = False
        for _ in range(ticks):
            if stop_event.is_set():
                stopped = True
                break
            if self._step_sleep_s > 0:
                time.sleep(self._step_sleep_s)
            with self._lock:
                cos_y = math.cos(self._yaw_rad)
                sin_y = math.sin(self._yaw_rad)
                self._x_m += (vx * cos_y - vy * sin_y) * dt
                self._y_m += (vx * sin_y + vy * cos_y) * dt
                self._yaw_rad += vyaw * dt
                self._posture = "standing"
                self._steps += 1
            executed_s += dt
        with self._lock:
            self._stopped_early = stopped
            state = self._state_unlocked()
        return {
            "executed_s": round(executed_s, 3),
            "stopped_early": stopped,
            "state": state,
        }

    def set_head(
        self,
        pitch_deg: float,
        yaw_deg: float,
        roll_deg: float,
        duration_s: float,
    ) -> dict[str, Any]:
        pitch_deg, yaw_deg, roll_deg, duration_s = validate_head_command(
            pitch_deg, yaw_deg, roll_deg, duration_s
        )
        with self._lock:
            self._head_pitch_deg = pitch_deg
            self._head_yaw_deg = yaw_deg
            self._head_roll_deg = roll_deg
            self._steps += 1
            state = self._state_unlocked()
        return {"duration_s": duration_s, "state": state}

    def perform_gesture(self, gesture: str) -> dict[str, Any]:
        name = validate_gesture(gesture)
        with self._lock:
            self._last_gesture = name
            self._posture = "resting" if name == "rest" else "standing"
            if name == "curious":
                self._head_roll_deg = 15.0
            elif name == "stand":
                self._head_pitch_deg = 0.0
                self._head_yaw_deg = 0.0
                self._head_roll_deg = 0.0
            self._steps += 1
            state = self._state_unlocked()
        return {"gesture": name, "state": state}

    def emergency_stop(self) -> None:
        with self._lock:
            self._stopped_early = True

    def _state_unlocked(self) -> dict[str, Any]:
        return {
            "position_xy_m": [round(self._x_m, 4), round(self._y_m, 4)],
            "heading_deg": round(math.degrees(self._yaw_rad), 2),
            "head_pose_deg": {
                "pitch": round(self._head_pitch_deg, 2),
                "yaw": round(self._head_yaw_deg, 2),
                "roll": round(self._head_roll_deg, 2),
            },
            "posture": self._posture,
            "last_gesture": self._last_gesture,
            "steps": self._steps,
            "battery_pct": 92,
            "walking": False,
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return self._state_unlocked()

    def close(self) -> None:
        return None


class UdpJsonMotionDriver:
    """Send bounded JSON/UDP commands to the on-board 50 Hz MicroDuck policy daemon.

    Designed for Radxa Cubie A7Z so RPent never blocks the real-time servo loop:
    publishes velocity commands at ``command_hz`` during ``walk`` and always
    emits a zero-velocity deadman packet when ``duration_s`` expires or
    ``emergency_stop`` triggers.
    """

    name = "udp_json"

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 9001,
        command_hz: float = 20.0,
    ) -> None:
        self._target = (host, int(port))
        self._period_s = 1.0 / max(1.0, float(command_hz))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._lock = threading.Lock()
        self._head_pose = {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}
        self._posture = "standing"
        self._last_gesture = "stand"
        self._steps = 0

    def _send(self, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._sock.sendto(raw, self._target)

    def walk(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        duration_s: float,
        *,
        stop_event: threading.Event,
    ) -> dict[str, Any]:
        vx, vy, vyaw, duration_s = validate_walk_command(vx, vy, vyaw, duration_s)
        start = time.monotonic()
        deadline = start + duration_s
        stopped = False
        try:
            while time.monotonic() < deadline:
                if stop_event.is_set():
                    stopped = True
                    break
                self._send({"type": "velocity", "vx": vx, "vy": vy, "vyaw": vyaw})
                time.sleep(min(self._period_s, max(0.0, deadline - time.monotonic())))
        finally:
            self._send({"type": "velocity", "vx": 0.0, "vy": 0.0, "vyaw": 0.0})
        with self._lock:
            self._posture = "standing"
            self._steps += 1
            state = self._state_unlocked()
        return {
            "executed_s": round(time.monotonic() - start, 3),
            "stopped_early": stopped,
            "state": state,
        }

    def set_head(
        self,
        pitch_deg: float,
        yaw_deg: float,
        roll_deg: float,
        duration_s: float,
    ) -> dict[str, Any]:
        pitch_deg, yaw_deg, roll_deg, duration_s = validate_head_command(
            pitch_deg, yaw_deg, roll_deg, duration_s
        )
        self._send(
            {
                "type": "head",
                "pitch_deg": pitch_deg,
                "yaw_deg": yaw_deg,
                "roll_deg": roll_deg,
                "duration_s": duration_s,
            }
        )
        with self._lock:
            self._head_pose = {
                "pitch": pitch_deg,
                "yaw": yaw_deg,
                "roll": roll_deg,
            }
            self._steps += 1
            state = self._state_unlocked()
        return {"duration_s": duration_s, "state": state}

    def perform_gesture(self, gesture: str) -> dict[str, Any]:
        name = validate_gesture(gesture)
        self._send({"type": "gesture", "name": name})
        with self._lock:
            self._last_gesture = name
            self._posture = "resting" if name == "rest" else "standing"
            self._steps += 1
            state = self._state_unlocked()
        return {"gesture": name, "state": state}

    def emergency_stop(self) -> None:
        self._send({"type": "stop", "vx": 0.0, "vy": 0.0, "vyaw": 0.0})

    def _state_unlocked(self) -> dict[str, Any]:
        return {
            "head_pose_deg": dict(self._head_pose),
            "posture": self._posture,
            "last_gesture": self._last_gesture,
            "steps": self._steps,
            "walking": False,
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return self._state_unlocked()

    def close(self) -> None:
        try:
            self.emergency_stop()
        finally:
            self._sock.close()


class MockVisionDriver:
    """Synthetic camera capture reflecting head yaw/pitch so offline tests see motion."""

    name = "mock"

    def __init__(self, *, width: int = 320, height: int = 240) -> None:
        self.width = int(width)
        self.height = int(height)

    def capture_rgb(self, state: dict[str, Any]) -> np.ndarray:
        frame = np.full((self.height, self.width, 3), (220, 232, 242), dtype=np.uint8)
        horizon = self.height // 2
        head = state.get("head_pose_deg", {})
        pitch = float(head.get("pitch", 0.0))
        yaw = float(head.get("yaw", 0.0))
        horizon = int(np.clip(horizon + pitch * 2.0, 20, self.height - 20))
        frame[horizon:, :, :] = (165, 148, 128)  # desk/floor surface

        # Draw a red beacon whose screen position shifts with head yaw/pitch.
        cx = int(np.clip(self.width // 2 - yaw * 2.2, 24, self.width - 24))
        cy = int(np.clip(horizon - 18, 24, self.height - 24))
        frame[cy - 16 : cy + 16, cx - 16 : cx + 16, :] = (210, 48, 48)
        return frame

    def close(self) -> None:
        return None


class OpenCvCameraDriver:
    """Linux V4L2/OpenCV raw camera capture driver for Radxa Cubie A7Z."""

    name = "opencv"

    def __init__(
        self, *, device_index: int = 0, width: int = 640, height: int = 480
    ) -> None:
        import cv2

        self._cv2 = cv2
        self._cap = cv2.VideoCapture(int(device_index))
        if not self._cap.isOpened():
            raise RuntimeError(
                f"failed to open MicroDuck camera device index {device_index}"
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or width)
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or height)
        self._lock = threading.Lock()

    def capture_rgb(self, state: dict[str, Any]) -> np.ndarray:
        del state
        with self._lock:
            ok, bgr = self._cap.read()
        if not ok or bgr is None:
            raise RuntimeError("MicroDuck camera capture returned an empty frame")
        rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def close(self) -> None:
        with self._lock:
            self._cap.release()
