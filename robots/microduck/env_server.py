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

"""Radxa Cubie A7Z edge RPC server for MicroDuck motion, raw camera, and audio."""

from __future__ import annotations

import argparse
import io
import threading
from typing import Any

import numpy as np

from components.tools.voice.audio_server import (
    AlsaAudioBackend,
    HttpAudioServer,
    NullAudioBackend,
)
from robots.microduck.a7z_drivers import (
    MicroDuckMotionDriver,
    MicroDuckVisionDriver,
    OpenCvCameraDriver,
    StubMotionDriver,
    StubVisionDriver,
    UdpJsonMotionDriver,
    V4l2MjpegCameraDriver,
)
from robots.microduck.contracts import (
    MICRODUCK_CAMERA_NAMES,
    env_runtime_contract,
    validate_gesture,
    validate_head_command,
    validate_walk_command,
)
from rpent.components.env.facade import BaseEnvFacade


def _encode_jpeg(rgb: np.ndarray, *, quality: int = 85) -> bytes:
    """Encode a uint8 RGB array to JPEG bytes for low-bandwidth Wi-Fi transfer."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class MicroDuckEnvFacade(BaseEnvFacade):
    """Stateless RPC boundary running on Radxa Cubie A7Z.

    ``env.request_stop`` bypasses the write lock so emergency stops take effect
    immediately without waiting for an ongoing ``walk`` command to finish.
    """

    def __init__(
        self,
        *,
        motion: MicroDuckMotionDriver,
        vision: MicroDuckVisionDriver,
        audio_server: HttpAudioServer | None = None,
        jpeg_quality: int = 85,
    ) -> None:
        self._motion = motion
        self._vision = vision
        self._audio_server = audio_server
        self._jpeg_quality = int(jpeg_quality)
        self._stop_event = threading.Event()
        self._metadata = env_runtime_contract(
            motion_backend=motion.name,
            camera_backend=vision.name,
            image_width=vision.width,
            image_height=vision.height,
            audio_port=audio_server.port if audio_server is not None else None,
        )
        super().__init__()

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc.update(
            {
                "env.observe": self.observe,
                "env.get_state": self.get_state,
                "env.walk": self.walk,
                "env.set_head": self.set_head,
                "env.perform_gesture": self.perform_gesture,
                "env.request_stop": self.request_stop,
            }
        )
        self._readonly_methods.update({"env.observe", "env.get_state"})

    def _dispatch(self, method: str, args: Any, kwargs: Any, *, session_id=None) -> Any:
        # Never queue an emergency stop behind an in-flight walk command.
        if method == "env.request_stop":
            return self.request_stop()
        return super()._dispatch(method, args, kwargs, session_id=session_id)

    def get_env_meta(self) -> dict[str, Any]:
        return dict(self._metadata)

    def get_task_language(self) -> str:
        return "Operate MicroDuck safely using observations, motion, and voice."

    def get_state(self) -> dict[str, Any]:
        state = self._motion.get_state()
        if self._audio_server is not None:
            state["speaking"] = self._audio_server.is_speaking()
        return state

    def observe(self) -> dict[str, Any]:
        state = self.get_state()
        capture_jpeg = getattr(self._vision, "capture_jpeg", None)
        if callable(capture_jpeg):
            jpeg_bytes = capture_jpeg(state)
            shape = [self._vision.height, self._vision.width]
        else:
            rgb = self._vision.capture_rgb(state)
            jpeg_bytes = _encode_jpeg(rgb, quality=self._jpeg_quality)
            shape = list(rgb.shape[:2])
        return {
            "state": state,
            "frames": {
                "head": {
                    "format": "jpeg",
                    "shape": shape,
                    "bytes": jpeg_bytes,
                }
            },
            "terminated": False,
            "truncated": False,
        }

    def render_camera(self, camera_name: str = "head", *, depth: bool = False) -> Any:
        if camera_name not in MICRODUCK_CAMERA_NAMES:
            raise ValueError(
                f"unknown camera {camera_name!r}; expected one of {MICRODUCK_CAMERA_NAMES}"
            )
        if depth:
            raise ValueError("MicroDuck head camera provides RGB only")
        return self._vision.capture_rgb(self.get_state())

    def get_camera_meta(self, camera_name: str = "head") -> dict[str, Any]:
        if camera_name not in MICRODUCK_CAMERA_NAMES:
            raise ValueError(
                f"unknown camera {camera_name!r}; expected one of {MICRODUCK_CAMERA_NAMES}"
            )
        return {
            "camera": camera_name,
            "width": self._vision.width,
            "height": self._vision.height,
            "has_depth": False,
        }

    def walk(
        self,
        vx: float = 0.0,
        vy: float = 0.0,
        vyaw: float = 0.0,
        duration_s: float = 1.0,
    ) -> dict[str, Any]:
        vx, vy, vyaw, duration_s = validate_walk_command(vx, vy, vyaw, duration_s)
        self._stop_event.clear()
        return self._motion.walk(vx, vy, vyaw, duration_s, stop_event=self._stop_event)

    def set_head(
        self,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        roll_deg: float = 0.0,
        duration_s: float = 0.5,
    ) -> dict[str, Any]:
        pitch_deg, yaw_deg, roll_deg, duration_s = validate_head_command(
            pitch_deg, yaw_deg, roll_deg, duration_s
        )
        return self._motion.set_head(pitch_deg, yaw_deg, roll_deg, duration_s)

    def perform_gesture(self, gesture: str) -> dict[str, Any]:
        name = validate_gesture(gesture)
        return self._motion.perform_gesture(name)

    def request_stop(self) -> dict[str, Any]:
        self._stop_event.set()
        self._motion.emergency_stop()
        return {"ok": True, "stopped": True}

    def reset(self, *args: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        del args, kwargs
        self.request_stop()
        return self.observe(), {"reset": False, "real_robot": True}

    def step(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "MicroDuck uses structured locomotion RPCs (env.walk, env.set_head, env.perform_gesture)"
        )

    def chunk_step(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "MicroDuck uses structured locomotion RPCs (env.walk, env.set_head, env.perform_gesture)"
        )

    def close(self) -> None:
        try:
            self._motion.close()
        finally:
            try:
                self._vision.close()
            finally:
                if self._audio_server is not None:
                    self._audio_server.close()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the MicroDuck A7Z edge RPC and audio peripheral server."
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--audio-port", type=int, default=8081)
    parser.add_argument("--no-audio-server", action="store_true")
    parser.add_argument(
        "--motion-backend",
        choices=("mock", "udp_json"),
        default="udp_json",
    )
    parser.add_argument("--policy-udp-host", default="127.0.0.1")
    parser.add_argument("--policy-udp-port", type=int, default=9001)
    parser.add_argument(
        "--camera-backend",
        choices=("mock", "v4l2", "opencv"),
        default="opencv",
    )
    parser.add_argument("--camera-device", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument(
        "--audio-backend",
        choices=("mock", "alsa"),
        default="alsa",
    )
    parser.add_argument("--alsa-playback-device", default=None)
    parser.add_argument("--alsa-capture-device", default=None)
    parser.add_argument(
        "--listen-cue",
        action="store_true",
        help="Play a short chime right before opening the microphone on /audio/listen.",
    )
    parser.add_argument(
        "--vad-silence-s",
        type=float,
        default=0.0,
        help="Stop /audio/listen early after post-speech silence seconds (0 disables).",
    )
    parser.add_argument("--parent-watch", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Start the MicroDuck edge RPC server and paired streaming audio server."""
    args = _build_parser().parse_args(argv)
    motion: MicroDuckMotionDriver = (
        StubMotionDriver()
        if args.motion_backend == "mock"
        else UdpJsonMotionDriver(host=args.policy_udp_host, port=args.policy_udp_port)
    )
    if args.camera_backend == "mock":
        vision: MicroDuckVisionDriver = StubVisionDriver(
            width=args.width, height=args.height
        )
    elif args.camera_backend == "v4l2":
        vision = V4l2MjpegCameraDriver(
            device_index=args.camera_device, width=args.width, height=args.height
        )
    else:
        vision = OpenCvCameraDriver(
            device_index=args.camera_device, width=args.width, height=args.height
        )
    audio_server: HttpAudioServer | None = None
    if not args.no_audio_server:
        audio_backend = (
            NullAudioBackend()
            if args.audio_backend == "mock"
            else AlsaAudioBackend(
                playback_device=args.alsa_playback_device,
                capture_device=args.alsa_capture_device,
                vad_silence_s=args.vad_silence_s,
            )
        )
        audio_server = HttpAudioServer(
            host=args.host,
            port=args.audio_port,
            backend=audio_backend,
            listen_cue=args.listen_cue,
        )
        audio_server.start_background()

    facade = MicroDuckEnvFacade(
        motion=motion,
        vision=vision,
        audio_server=audio_server,
        jpeg_quality=args.jpeg_quality,
    )
    try:
        facade.serve(
            transport="http",
            host=args.host,
            port=args.port,
            parent_watch=args.parent_watch,
        )
    finally:
        facade.close()


if __name__ == "__main__":
    main()
