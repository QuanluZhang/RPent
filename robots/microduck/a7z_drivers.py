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

"""Pluggable Radxa Cubie A7Z hardware drivers for MicroDuck motion and camera capture."""

from __future__ import annotations

import json
import socket
import threading
import time
from typing import Any, Protocol

import numpy as np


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


class StubMotionDriver:
    """Minimal no-op motion stub for ``--mock`` offline and staged voice runs."""

    name = "mock"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._head_pose = {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}
        self._posture = "standing"
        self._last_gesture = "stand"
        self._steps = 0

    def walk(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        duration_s: float,
        *,
        stop_event: threading.Event,
    ) -> dict[str, Any]:
        del vx, vy, vyaw
        with self._lock:
            self._posture = "standing"
            self._steps += 1
            state = self._state_unlocked()
        return {
            "executed_s": 0.0 if stop_event.is_set() else round(duration_s, 3),
            "stopped_early": stop_event.is_set(),
            "state": state,
        }

    def set_head(
        self,
        pitch_deg: float,
        yaw_deg: float,
        roll_deg: float,
        duration_s: float,
    ) -> dict[str, Any]:
        with self._lock:
            self._head_pose = {"pitch": pitch_deg, "yaw": yaw_deg, "roll": roll_deg}
            self._steps += 1
            state = self._state_unlocked()
        return {"duration_s": duration_s, "state": state}

    def perform_gesture(self, gesture: str) -> dict[str, Any]:
        with self._lock:
            self._last_gesture = gesture
            self._posture = "resting" if gesture == "rest" else "standing"
            self._steps += 1
            state = self._state_unlocked()
        return {"gesture": gesture, "state": state}

    def emergency_stop(self) -> None:
        return None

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
        return None


class UdpJsonMotionDriver:
    """Send bounded JSON/UDP commands to the on-board 50 Hz MicroDuck policy daemon.

    Publishes velocity commands at ``command_hz`` during ``walk`` and always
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
        self._sock.sendto(
            json.dumps(payload, separators=(",", ":")).encode("utf-8"), self._target
        )

    def walk(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        duration_s: float,
        *,
        stop_event: threading.Event,
    ) -> dict[str, Any]:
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
            self._head_pose = {"pitch": pitch_deg, "yaw": yaw_deg, "roll": roll_deg}
            self._steps += 1
            state = self._state_unlocked()
        return {"duration_s": duration_s, "state": state}

    def perform_gesture(self, gesture: str) -> dict[str, Any]:
        self._send({"type": "gesture", "name": gesture})
        with self._lock:
            self._last_gesture = gesture
            self._posture = "resting" if gesture == "rest" else "standing"
            self._steps += 1
            state = self._state_unlocked()
        return {"gesture": gesture, "state": state}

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


class StubVisionDriver:
    """Minimal blank-frame vision stub for ``--mock`` offline and staged voice runs."""

    name = "mock"

    def __init__(self, *, width: int = 320, height: int = 240) -> None:
        self.width = int(width)
        self.height = int(height)

    def capture_rgb(self, state: dict[str, Any]) -> np.ndarray:
        del state
        return np.full((self.height, self.width, 3), 180, dtype=np.uint8)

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
        return np.ascontiguousarray(
            self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB), dtype=np.uint8
        )

    def close(self) -> None:
        with self._lock:
            self._cap.release()
