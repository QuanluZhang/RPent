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

"""MicroDuck observation adapter, motion provider, and composable toolkit assembly."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal
from uuid import uuid4

import numpy as np
from pydantic import Field

from components.tools.voice import VoiceToolProvider
from robots.microduck.contracts import (
    HEAD_DURATION_BOUNDS_S,
    HEAD_PITCH_BOUNDS_DEG,
    HEAD_ROLL_BOUNDS_DEG,
    HEAD_YAW_BOUNDS_DEG,
    VX_BOUNDS_MPS,
    VY_BOUNDS_MPS,
    VYAW_BOUNDS_RADPS,
    WALK_DURATION_BOUNDS_S,
    validate_gesture,
    validate_head_command,
    validate_walk_command,
)
from robots.microduck.vision import MicroDuckVisionProvider
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.tools import (
    BaseToolProvider,
    ImageDeliveryPolicy,
    Toolkit,
    ToolResult,
    current_tool_operation,
    tool,
)
from rpent.tools.robot import (
    CalibratedFrame,
    DiskSnapshotStore,
    InMemoryObservationStore,
    ObservationToolProvider,
    RobotSnapshot,
    SnapshotStore,
)

if TYPE_CHECKING:
    from rpent.memory import MemoryManager

GestureName = Literal[
    "stand", "nod", "shake_head", "happy", "curious", "attention", "rest"
]


class MicroDuckAdapter:
    """Adapter bridging :class:`MicroDuckEnvClient` to RPent's observation contract."""

    def __init__(
        self,
        *,
        env: Any,
        instruction: str = "",
        check_cancelled: Callable[[], None] = lambda: None,
    ) -> None:
        self.env = env
        self.instruction = instruction
        self.check_cancelled = check_cancelled
        self._world_frame_id = f"microduck_body/{uuid4().hex[:12]}"

    def bind_cancel(self, check_cancelled: Callable[[], None]) -> None:
        """Bind toolkit cancellation after toolkit construction."""
        self.check_cancelled = check_cancelled

    def capture(self) -> RobotSnapshot:
        """Fetch telemetry and raw head camera RGB from A7Z into a host snapshot."""
        obs = self.env.observe()
        frames: dict[str, CalibratedFrame] = {}
        for camera_name, rgb in obs["frames"].items():
            frames[camera_name] = CalibratedFrame(
                camera_name,
                step=0,
                world_frame_id=self._world_frame_id,
                rgb=np.asarray(rgb, dtype=np.uint8),
                role="head" if camera_name == "head" else camera_name,
                is_primary=camera_name == "head",
                require_3d=False,
            )
        proprio = dict(obs.get("state", {}))
        if self.instruction:
            proprio.setdefault("instruction", self.instruction)
        return RobotSnapshot(
            step=0,
            proprio=proprio,
            frames=frames,
            terminated=bool(obs.get("terminated", False)),
            truncated=bool(obs.get("truncated", False)),
            success=False,
        )

    def walk(
        self, vx: float, vy: float, vyaw: float, duration_s: float
    ) -> dict[str, Any]:
        self.check_cancelled()
        vx, vy, vyaw, duration_s = validate_walk_command(vx, vy, vyaw, duration_s)
        return self.env.walk(vx=vx, vy=vy, vyaw=vyaw, duration_s=duration_s)

    def set_head(
        self,
        pitch_deg: float,
        yaw_deg: float,
        roll_deg: float,
        duration_s: float,
    ) -> dict[str, Any]:
        self.check_cancelled()
        pitch_deg, yaw_deg, roll_deg, duration_s = validate_head_command(
            pitch_deg, yaw_deg, roll_deg, duration_s
        )
        return self.env.set_head(
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            duration_s=duration_s,
        )

    def perform_gesture(self, gesture: str) -> dict[str, Any]:
        self.check_cancelled()
        name = validate_gesture(gesture)
        return self.env.perform_gesture(name)

    def request_stop(self) -> dict[str, Any]:
        return self.env.request_stop()


class MicroDuckMotionProvider(BaseToolProvider):
    """Planner tools driving MicroDuck's on-board locomotion policy on A7Z."""

    def __init__(
        self,
        adapter: MicroDuckAdapter,
        *,
        check_cancelled: Callable[[], None] = lambda: None,
    ) -> None:
        super().__init__("microduck.motion")
        self._adapter = adapter
        self._check_cancelled = check_cancelled

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
    )
    def walk(
        self,
        vx: Annotated[float, Field(ge=VX_BOUNDS_MPS[0], le=VX_BOUNDS_MPS[1])] = 0.0,
        vy: Annotated[float, Field(ge=VY_BOUNDS_MPS[0], le=VY_BOUNDS_MPS[1])] = 0.0,
        vyaw: Annotated[
            float, Field(ge=VYAW_BOUNDS_RADPS[0], le=VYAW_BOUNDS_RADPS[1])
        ] = 0.0,
        duration_s: Annotated[
            float, Field(ge=WALK_DURATION_BOUNDS_S[0], le=WALK_DURATION_BOUNDS_S[1])
        ] = 1.0,
    ) -> ToolResult:
        """Walk MicroDuck at a bounded body velocity for ``duration_s`` seconds.

        Automatically stops to zero velocity when ``duration_s`` finishes.

        Args:
            vx: Forward/backward speed in m/s (positive forward).
            vy: Lateral strafe speed in m/s (positive left).
            vyaw: Yaw turn rate in rad/s (positive counter-clockwise/left).
            duration_s: Bounded walking duration in seconds.
        """
        self._check_cancelled()
        operation = current_tool_operation()
        unregister = (
            operation.on_cancel(lambda: self._adapter.request_stop())
            if operation is not None
            else (lambda: None)
        )
        try:
            result = self._adapter.walk(vx, vy, vyaw, duration_s)
        finally:
            unregister()
        self._check_cancelled()
        return ToolResult(
            data={
                "vx": vx,
                "vy": vy,
                "vyaw": vyaw,
                "duration_s": duration_s,
                "executed_s": result.get("executed_s", duration_s),
                "stopped_early": bool(result.get("stopped_early", False)),
            }
        )

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
    )
    def set_head(
        self,
        pitch_deg: Annotated[
            float,
            Field(ge=HEAD_PITCH_BOUNDS_DEG[0], le=HEAD_PITCH_BOUNDS_DEG[1]),
        ] = 0.0,
        yaw_deg: Annotated[
            float, Field(ge=HEAD_YAW_BOUNDS_DEG[0], le=HEAD_YAW_BOUNDS_DEG[1])
        ] = 0.0,
        roll_deg: Annotated[
            float, Field(ge=HEAD_ROLL_BOUNDS_DEG[0], le=HEAD_ROLL_BOUNDS_DEG[1])
        ] = 0.0,
        duration_s: Annotated[
            float,
            Field(ge=HEAD_DURATION_BOUNDS_S[0], le=HEAD_DURATION_BOUNDS_S[1]),
        ] = 0.5,
    ) -> ToolResult:
        """Aim MicroDuck's head camera to look around the scene.

        Args:
            pitch_deg: Pitch angle in degrees (positive looks up, negative down).
            yaw_deg: Yaw angle in degrees (positive looks left, negative right).
            roll_deg: Head tilt roll angle in degrees.
            duration_s: Transition duration in seconds.
        """
        self._check_cancelled()
        result = self._adapter.set_head(pitch_deg, yaw_deg, roll_deg, duration_s)
        return ToolResult(
            data={
                "pitch_deg": pitch_deg,
                "yaw_deg": yaw_deg,
                "roll_deg": roll_deg,
                "duration_s": result.get("duration_s", duration_s),
            }
        )

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
    )
    def perform_gesture(self, gesture: GestureName) -> ToolResult:
        """Perform an expressive MicroDuck posture or gesture.

        Args:
            gesture: One of ``stand``, ``nod``, ``shake_head``, ``happy``,
                ``curious``, ``attention``, or ``rest``.
        """
        self._check_cancelled()
        result = self._adapter.perform_gesture(gesture)
        return ToolResult(data={"gesture": result.get("gesture", gesture)})

    @tool(
        readonly=False,
        lock_group=None,
        exclusive=False,
        observation_mode="none",
        uncertain_on_error=False,
    )
    def stop_motion(self) -> ToolResult:
        """Immediately halt MicroDuck walking without waiting for active motion."""
        result = self._adapter.request_stop()
        return ToolResult(data={"stopped": bool(result.get("stopped", True))})


def build_microduck_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink | None = None,
    memory: MemoryManager | None = None,
    instruction: str = "",
    state_output_dir: Path | str | None = None,
    in_memory: bool = False,
    image_delivery: ImageDeliveryPolicy = "all",
) -> Toolkit:
    """Assemble MicroDuck's composable toolkit (vision, motion, optional voice)."""
    env = runtime_kwargs["env_client"]
    tts_client = runtime_kwargs.get("tts_client")
    audio_sink = runtime_kwargs.get("audio_sink")
    stt_client = runtime_kwargs.get("stt_client")

    env_state: EnvState | None = (
        None if in_memory or state_output_dir is None else EnvState(state_output_dir)
    )
    store: SnapshotStore = (
        InMemoryObservationStore(cameras=("head",))
        if env_state is None
        else DiskSnapshotStore(env_state, cameras=("head",))
    )
    adapter = MicroDuckAdapter(env=env, instruction=instruction)
    observation = ObservationToolProvider(store, source=adapter, include_observe=True)

    toolkit = Toolkit(
        dashboard_events=dashboard_events,
        state=env_state,
        memory=memory,
        image_delivery=image_delivery,
        hooks=observation,
    )
    try:
        adapter.bind_cancel(toolkit.raise_if_cancelled)
        toolkit.mount(observation)
        toolkit.mount(
            MicroDuckMotionProvider(
                adapter,
                check_cancelled=toolkit.raise_if_cancelled,
            )
        )
        toolkit.mount(MicroDuckVisionProvider(store))
        if tts_client is not None and audio_sink is not None:
            toolkit.mount(
                VoiceToolProvider(
                    tts_client=tts_client,
                    audio_sink=audio_sink,
                    stt_client=stt_client,
                    output_dir=state_output_dir,
                )
            )
        toolkit.capture_initial_state()
        return toolkit
    except BaseException:
        toolkit.close()
        raise
