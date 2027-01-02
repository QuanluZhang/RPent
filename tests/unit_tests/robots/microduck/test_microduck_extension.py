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

"""Offline loopback contract tests for the MicroDuck robot extension."""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from components.tools.voice import HttpAudioServer, NullAudioBackend
from robots.microduck.a7z_drivers import StubMotionDriver, StubVisionDriver
from robots.microduck.env_client import MicroDuckEnvClient
from robots.microduck.env_server import MicroDuckEnvFacade
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.robots import enumerate_robots, get_robot_spec, get_toolkit
from rpent.utils.daemon import pick_free_port
from rpent.utils.logging import init_output_dir
from rpent.utils.rpc import make_rpc_client


class _RecordingAudioBackend(NullAudioBackend):
    def __init__(self) -> None:
        self.played_utterances: list[bytes] = []

    def play_stream(self, chunks, *, audio_format: str, stop_event) -> int:
        del audio_format
        collected = bytearray()
        for chunk in chunks:
            if stop_event.is_set():
                break
            collected.extend(chunk)
        self.played_utterances.append(bytes(collected))
        return len(collected)


class _SlowWalkDriver(StubMotionDriver):
    def __init__(self) -> None:
        super().__init__()
        self.walk_entered = threading.Event()

    def walk(self, vx, vy, vyaw, duration_s, *, stop_event):
        del vx, vy, vyaw
        self.walk_entered.set()
        stopped = stop_event.wait(timeout=duration_s)
        with self._lock:
            self._steps += 1
            state = self._state_unlocked()
        return {"executed_s": 0.05, "stopped_early": stopped, "state": state}


@contextmanager
def _microduck_server(
    *,
    motion: Any = None,
    with_audio: bool = True,
) -> Iterator[tuple[MicroDuckEnvFacade, _RecordingAudioBackend | None, str]]:
    port = pick_free_port()
    audio_backend = _RecordingAudioBackend() if with_audio else None
    audio_server = (
        HttpAudioServer(
            host="127.0.0.1", port=0, backend=audio_backend, echo_guard_s=0.0
        )
        if with_audio
        else None
    )
    if audio_server is not None:
        audio_server.start_background()
    facade = MicroDuckEnvFacade(
        motion=motion or StubMotionDriver(),
        vision=StubVisionDriver(width=160, height=120),
        audio_server=audio_server,
    )
    thread = threading.Thread(
        target=facade.serve,
        kwargs={"transport": "http", "host": "127.0.0.1", "port": port},
        daemon=True,
    )
    thread.start()
    rpc_url = f"http://127.0.0.1:{port}"
    try:
        yield facade, audio_backend, rpc_url
    finally:
        make_rpc_client(rpc_url).call("shutdown", timeout_s=5.0)
        thread.join(timeout=3.0)
        facade.close()
        if audio_server is not None:
            audio_server.close()


@contextmanager
def _loopback_tts() -> Iterator[str]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = b"RIFF-mock-wav-bytes"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    host, port = httpd.server_address[:2]
    try:
        yield f"http://{host}:{port}/v1/audio/speech"
    finally:
        httpd.shutdown()
        httpd.server_close()


def _make_parser() -> tuple[Any, argparse.ArgumentParser]:
    spec = get_robot_spec("microduck")
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    spec.add_cli_args(parser, False)
    return spec, parser


def test_microduck_discovery_cli_validation_and_dashboard_spec(tmp_path: Path) -> None:
    assert "microduck" in enumerate_robots()
    spec, parser = _make_parser()
    assert spec.is_real_robot is True
    assert spec.supports_no_am is True
    assert spec.supports_exploration is False

    with pytest.raises(ValueError, match="--env-endpoint"):
        spec.validate_args(parser.parse_args([]))
    with pytest.raises(ValueError, match="cannot be combined"):
        spec.validate_args(
            parser.parse_args(["--mock", "--env-endpoint", "http://127.0.0.1:8080"])
        )

    parsed = parser.parse_args(
        [
            "--env-endpoint",
            "http://192.168.1.50:8080",
            "--tts-endpoint",
            "http://127.0.0.1:8000/v1/audio/speech",
            "--task",
            "Greet the user",
            "--output-dir",
            str(tmp_path / "run"),
            "--memory-dir",
            str(tmp_path / "mem"),
        ]
    )
    config = spec.parse_config(parsed)
    assert config.prompt_vars["instruction"] == "Greet the user"
    assert config.task_desc["tts_enabled"] is True

    dashboard = spec.resolve_dashboard(parsed)
    assert dashboard is not None
    assert [c["name"] for c in dashboard["runtime_components"]] == ["env", "voice"]
    assert all(c["scope"] == "unique" for c in dashboard["runtime_components"])
    assert {"observe", "walk", "speak", "listen"} <= set(dashboard["primitives"])


def test_microduck_end_to_end_rpc_motion_and_streaming_voice(tmp_path: Path) -> None:
    spec, parser = _make_parser()
    with (
        _microduck_server() as (_facade, audio_backend, rpc_url),
        _loopback_tts() as tts,
    ):
        args = parser.parse_args(
            [
                "--env-endpoint",
                rpc_url,
                "--tts-endpoint",
                tts,
                "--task",
                "Look around and say hello.",
                "--output-dir",
                str(tmp_path / "run"),
                "--memory-dir",
                str(tmp_path / "mem"),
            ]
        )
        config = spec.parse_config(args)
        config.output_dir.mkdir(parents=True, exist_ok=True)
        init_output_dir(config.output_dir)
        spec.prepare_memory(args, config)

        daemons, runtime_kwargs = spec.init_runtime(
            args, config.output_dir, NullDashboardEventSink(), None
        )
        assert daemons == []
        assert isinstance(runtime_kwargs["env_client"], MicroDuckEnvClient)
        assert (config.output_dir / "environment.json").is_file()

        toolkit = get_toolkit(
            "microduck",
            runtime_kwargs=runtime_kwargs,
            dashboard_events=NullDashboardEventSink(),
            config=config,
        )
        try:
            names = {tool.name for tool in toolkit.list_tools()}
            assert {
                "view_env_state",
                "observe",
                "walk",
                "set_head",
                "perform_gesture",
                "stop_motion",
                "speak",
                "stop_speaking",
                "listen",
            } <= names

            assert (
                toolkit.execute_tool("walk", {"vx": 0.2, "duration_s": 0.5}).data[
                    "step"
                ]
                == 1
            )
            assert toolkit.execute_tool(
                "set_head", {"pitch_deg": 10.0, "yaw_deg": -20.0, "roll_deg": 5.0}
            ).data["head_pose_deg"] == {"pitch": 10.0, "yaw": -20.0, "roll": 5.0}
            assert (
                toolkit.execute_tool("perform_gesture", {"gesture": "happy"}).data[
                    "last_gesture"
                ]
                == "happy"
            )
            assert toolkit.execute_tool("stop_motion", {}).data["stopped"] is True

            assert (
                toolkit.execute_tool("speak", {"text": "Quack!"}).data["spoken"] is True
            )
            assert audio_backend is not None
            assert audio_backend.played_utterances == [b"RIFF-mock-wav-bytes"]

            result_path = spec.finalize_run(
                RunFinalizationContext(
                    output_dir=config.output_dir,
                    robot_name="microduck",
                    task_desc=config.task_desc,
                    environment_success=None,
                    agent_error=None,
                    elapsed_s=1.25,
                    planner="api",
                    model="anthropic:claude-opus-4-8",
                    reasoning_effort="medium",
                    max_turns=20,
                    planner_timeout_s=120,
                    finish_result={"status": "done"},
                    stats={},
                )
            )
            assert result_path is not None
            saved = json.loads(Path(result_path).read_text(encoding="utf-8"))
            assert saved["robot"] == "microduck"
            assert saved["tts_enabled"] is True
        finally:
            toolkit.close()
            runtime_kwargs["env_client"].close()


def test_microduck_walk_cancellation_and_no_silent_local_audio_and_rpc_bounds(
    tmp_path: Path,
) -> None:
    spec, parser = _make_parser()
    driver = _SlowWalkDriver()
    with _microduck_server(motion=driver, with_audio=False) as (facade, _, rpc_url):
        # 1) RPC boundary rejects invalid bounds directly.
        with pytest.raises(ValueError, match="vx"):
            facade.walk(vx=9.9)
        with pytest.raises(ValueError, match="pitch_deg"):
            facade.set_head(pitch_deg=120.0)
        with pytest.raises(ValueError, match="unknown gesture"):
            facade.perform_gesture("backflip")

        # Zero-reencode JPEG passthrough (e.g. V4l2MjpegCameraDriver) skips capture_rgb.
        class _PassthroughJpegVision(StubVisionDriver):
            name = "v4l2"

            def capture_jpeg(self, state: dict[str, Any]) -> bytes:
                del state
                return b"\xff\xd8passthrough-mjpg\xff\xd9"

            def capture_rgb(self, state: dict[str, Any]):
                raise AssertionError("observe() must use capture_jpeg passthrough")

        passthrough_facade = MicroDuckEnvFacade(
            motion=StubMotionDriver(),
            vision=_PassthroughJpegVision(width=640, height=480),
        )
        obs = passthrough_facade.observe()
        assert obs["frames"]["head"]["bytes"] == b"\xff\xd8passthrough-mjpg\xff\xd9"
        assert obs["frames"]["head"]["shape"] == [480, 640]
        passthrough_facade.close()

        # 2) Missing edge audio_port without --local-audio must raise instead of falling back.
        bad_args = parser.parse_args(
            [
                "--env-endpoint",
                rpc_url,
                "--tts-endpoint",
                "http://127.0.0.1:8000/v1/audio/speech",
                "--output-dir",
                str(tmp_path / "bad_run"),
                "--memory-dir",
                str(tmp_path / "mem"),
            ]
        )
        bad_cfg = spec.parse_config(bad_args)
        bad_cfg.output_dir.mkdir(parents=True, exist_ok=True)
        with pytest.raises(ValueError, match="--local-audio"):
            spec.init_runtime(
                bad_args, bad_cfg.output_dir, NullDashboardEventSink(), None
            )

        # 3) Cancelling an in-flight walk invokes env.request_stop immediately.
        args = parser.parse_args(
            [
                "--env-endpoint",
                rpc_url,
                "--output-dir",
                str(tmp_path / "run"),
                "--memory-dir",
                str(tmp_path / "mem"),
            ]
        )
        config = spec.parse_config(args)
        config.output_dir.mkdir(parents=True, exist_ok=True)
        init_output_dir(config.output_dir)
        _daemons, runtime_kwargs = spec.init_runtime(
            args, config.output_dir, NullDashboardEventSink(), None
        )
        toolkit = get_toolkit(
            "microduck",
            runtime_kwargs=runtime_kwargs,
            dashboard_events=NullDashboardEventSink(),
            config=config,
        )
        results: list[Any] = []
        t = threading.Thread(
            target=lambda: results.append(
                toolkit.execute_tool("walk", {"vx": 0.2, "duration_s": 3.0})
            ),
            daemon=True,
        )
        try:
            t0 = time.monotonic()
            t.start()
            assert driver.walk_entered.wait(timeout=2.0)
            toolkit.cancel_active_and_wait()
            t.join(timeout=2.0)
            assert not t.is_alive()
            assert time.monotonic() - t0 < 1.5
            assert results and results[0].data["code"] == "tool_cancelled"
            assert results[0].data["interrupted"] is True
            assert facade._stop_event.is_set()
        finally:
            toolkit.close()
            runtime_kwargs["env_client"].close()
