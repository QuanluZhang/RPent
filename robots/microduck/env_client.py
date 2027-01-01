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

"""RPC client running on the macOS/server RPent host to drive MicroDuck on A7Z."""

from __future__ import annotations

import io
from copy import deepcopy
from typing import Any

import numpy as np

from robots.microduck.contracts import MICRODUCK_CONTRACT_VERSION
from rpent.components.env.client import BaseEnvClient
from rpent.utils.rpc import RpcClient


def _decode_frame(payload: dict[str, Any]) -> np.ndarray:
    raw = payload.get("bytes")
    if isinstance(raw, (bytes, bytearray)):
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(payload.get("rgb"), dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected [H, W, 3] RGB frame, got shape {arr.shape}")
    return arr


class MicroDuckEnvClient(BaseEnvClient):
    """Typed RPC client for one MicroDuck edge server on Radxa Cubie A7Z."""

    def __init__(self, client: RpcClient) -> None:
        server_meta = client.call(
            "env.get_env_meta", timeout_s=self._TIMEOUT_S["default"]
        )
        if not isinstance(server_meta, dict):
            raise ValueError(
                f"MicroDuck server metadata must be a mapping, got {server_meta!r}"
            )
        if server_meta.get("robot") != "microduck":
            raise ValueError(
                f"expected MicroDuck endpoint (robot='microduck'), got {server_meta.get('robot')!r}"
            )
        if server_meta.get("contract_version") != MICRODUCK_CONTRACT_VERSION:
            raise ValueError(
                f"MicroDuck contract mismatch: expected {MICRODUCK_CONTRACT_VERSION!r}, "
                f"got {server_meta.get('contract_version')!r}"
            )
        super().__init__(
            client,
            expected_meta=server_meta,
            reset_on_connect=False,
        )
        self.server_meta = deepcopy(server_meta)
        self._last_obs: dict[str, Any] | None = None

    def observe(self) -> dict[str, Any]:
        """Fetch current telemetry and raw camera frame from A7Z and decode on host."""
        raw = self._client.call("env.observe", timeout_s=self._TIMEOUT_S["default"])
        if not isinstance(raw, dict):
            raise TypeError(f"env.observe must return a mapping, got {raw!r}")
        frames_raw = raw.get("frames", {})
        decoded_frames = {
            name: _decode_frame(frame_payload)
            for name, frame_payload in frames_raw.items()
        }
        obs = {
            "state": dict(raw.get("state", {})),
            "frames": decoded_frames,
            "terminated": bool(raw.get("terminated", False)),
            "truncated": bool(raw.get("truncated", False)),
        }
        self._last_obs = obs
        return obs

    def get_state(self) -> dict[str, Any]:
        """Fetch lightweight telemetry without capturing a camera image."""
        raw = self._client.call("env.get_state", timeout_s=self._TIMEOUT_S["default"])
        if not isinstance(raw, dict):
            raise TypeError(f"env.get_state must return a mapping, got {raw!r}")
        return raw

    def walk(
        self,
        *,
        vx: float = 0.0,
        vy: float = 0.0,
        vyaw: float = 0.0,
        duration_s: float = 1.0,
    ) -> dict[str, Any]:
        """Send a bounded velocity walk command to A7Z."""
        timeout_s = max(self._TIMEOUT_S["default"], float(duration_s) + 15.0)
        return self._client.call(
            "env.walk",
            kwargs={
                "vx": float(vx),
                "vy": float(vy),
                "vyaw": float(vyaw),
                "duration_s": float(duration_s),
            },
            timeout_s=timeout_s,
        )

    def set_head(
        self,
        *,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        roll_deg: float = 0.0,
        duration_s: float = 0.5,
    ) -> dict[str, Any]:
        """Set MicroDuck's head orientation in degrees."""
        return self._client.call(
            "env.set_head",
            kwargs={
                "pitch_deg": float(pitch_deg),
                "yaw_deg": float(yaw_deg),
                "roll_deg": float(roll_deg),
                "duration_s": float(duration_s),
            },
            timeout_s=self._TIMEOUT_S["default"],
        )

    def perform_gesture(self, gesture: str) -> dict[str, Any]:
        """Trigger a discrete expressive posture or gesture."""
        return self._client.call(
            "env.perform_gesture",
            kwargs={"gesture": str(gesture)},
            timeout_s=self._TIMEOUT_S["default"],
        )

    def request_stop(self) -> dict[str, Any]:
        """Immediately halt locomotion on A7Z (bypasses server write lock)."""
        return self._client.call("env.request_stop", timeout_s=5.0)

    def close(self) -> None:
        """Close the underlying RPC transport client."""
        self._client.close()
