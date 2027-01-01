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
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from components.tools.voice import HttpAudioServer, MockAudioBackend
from robots.microduck.a7z_drivers import MockMotionDriver, MockVisionDriver
from robots.microduck.env_client import MicroDuckEnvClient
from robots.microduck.env_server import MicroDuckEnvFacade
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.robots import enumerate_robots, get_robot_spec, get_toolkit
from rpent.utils.daemon import pick_free_port
from rpent.utils.logging import init_output_dir
from rpent.utils.rpc import make_rpc_client


def _start_loopback_microduck_server(
    *, step_sleep_s: float = 0.0, with_audio: bool = True
) -> tuple[
    MicroDuckEnvFacade,
    HttpAudioServer | None,
    MockAudioBackend | None,
    str,
    threading.Thread,
]:
    port = pick_free_port()
    audio_backend: MockAudioBackend | None = None
    audio_server: HttpAudioServer | None = None
    if with_audio:
        audio_backend = MockAudioBackend()
        audio_server = HttpAudioServer(
            host="127.0.0.1", port=0, backend=audio_backend, echo_guard_s=0.0
        )
        audio_server.start_background()
    facade = MicroDuckEnvFacade(
        motion=MockMotionDriver(step_sleep_s=step_sleep_s),
        vision=MockVisionDriver(width=160, height=120),
        audio_server=audio_server,
    )
    thread = threading.Thread(
        target=facade.serve,
        kwargs={"transport": "http", "host": "127.0.0.1", "port": port},
        daemon=True,
    )
    thread.start()
    return facade, audio_server, audio_backend, f"http://127.0.0.1:{port}", thread


def _start_loopback_tts() -> tuple[ThreadingHTTPServer, str]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            body = b"RIFF-mock-wav-bytes"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    host, port = httpd.server_address[:2]
    return httpd, f"http://{host}:{port}/v1/audio/speech"


def test_microduck_discovery_cli_validation_and_dashboard_spec(tmp_path: Path) -> None:
    assert "microduck" in enumerate_robots()
    spec = get_robot_spec("microduck")
    assert spec.is_real_robot is True
    assert spec.supports_no_am is True
    assert spec.supports_exploration is False

    parser = argparse.ArgumentParser()
    parser.add_argument("--memory-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    spec.add_cli_args(parser, False)

    # Missing both --env-endpoint and --mock fails validation early.
    with pytest.raises(ValueError, match="--env-endpoint"):
        spec.validate_args(parser.parse_args([]))

    # Conflicting --mock and --env-endpoint fails validation.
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
    assert "speak" in dashboard["primitives"]
    assert "walk" in dashboard["primitives"]
    assert "analyze_image_regions" not in dashboard["primitives"]


def test_microduck_end_to_end_rpc_vision_motion_and_streaming_voice(
    tmp_path: Path,
) -> None:
    facade, audio_server, audio_backend, rpc_url, thread = (
        _start_loopback_microduck_server()
    )
    tts_server, tts_url = _start_loopback_tts()
    spec = get_robot_spec("microduck")
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    spec.add_cli_args(parser, False)
    args = parser.parse_args(
        [
            "--env-endpoint",
            rpc_url,
            "--tts-endpoint",
            tts_url,
            "--task",
            "Inspect the red beacon and say hello.",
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
    # Borrowed external A7Z server must not register any owned local daemon.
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
            "inspect_region",
            "speak",
            "stop_speaking",
            "listen",
        } <= names
        assert "analyze_image_regions" not in names

        # 1. Host-side image inspection over A7Z snapshot.
        crop_res = toolkit.execute_tool(
            "inspect_region",
            {"box_rc": [20, 40, 80, 120], "zoom": 2.0, "draw_grid": True},
        )
        assert crop_res.data["crop_shape"] == [120, 160]
        assert len(crop_res.images) == 1

        # 2. Motion commands advance A7Z state and capture updated observations.
        walk_res = toolkit.execute_tool(
            "walk", {"vx": 0.2, "vy": 0.0, "vyaw": 0.0, "duration_s": 0.5}
        )
        assert walk_res.data["step"] == 1
        assert walk_res.data["position_xy_m"][0] > 0.05

        head_res = toolkit.execute_tool(
            "set_head", {"pitch_deg": 10.0, "yaw_deg": -20.0, "roll_deg": 5.0}
        )
        assert head_res.data["head_pose_deg"] == {
            "pitch": 10.0,
            "yaw": -20.0,
            "roll": 5.0,
        }

        gesture_res = toolkit.execute_tool("perform_gesture", {"gesture": "happy"})
        assert gesture_res.data["last_gesture"] == "happy"

        stop_res = toolkit.execute_tool("stop_motion", {})
        assert stop_res.data["stopped"] is True

        # 3. Streaming TTS on macOS host routes automatically to A7Z's advertised audio_port.
        speak_res = toolkit.execute_tool(
            "speak", {"text": "Quack! I see a red target."}
        )
        assert speak_res.data["spoken"] is True
        assert audio_backend.played_utterances == [b"RIFF-mock-wav-bytes"]

        # 4. Run finalization writes result.json cleanly.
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
        for key in ("tts_client", "audio_sink", "stt_client", "env_client"):
            handle = runtime_kwargs.get(key)
            if handle is not None:
                handle.close()
        make_rpc_client(rpc_url).call("shutdown", timeout_s=5.0)
        thread.join(timeout=3.0)
        facade.close()
        if audio_server is not None:
            audio_server.close()
        tts_server.shutdown()
        tts_server.server_close()


def test_microduck_walk_cancellation_calls_emergency_stop_and_no_silent_local_audio(
    tmp_path: Path,
) -> None:
    facade, _audio_server, _audio_backend, rpc_url, thread = (
        _start_loopback_microduck_server(step_sleep_s=0.05, with_audio=False)
    )
    spec = get_robot_spec("microduck")
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    spec.add_cli_args(parser, False)

    # Without an edge audio_port and without --local-audio, voice init must fail explicitly.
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
        spec.init_runtime(bad_args, bad_cfg.output_dir, NullDashboardEventSink(), None)

    # Cancelling an in-flight walk invokes env.request_stop out-of-band immediately.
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

    def _run_walk() -> None:
        results.append(toolkit.execute_tool("walk", {"vx": 0.2, "duration_s": 3.0}))

    try:
        t = threading.Thread(target=_run_walk, daemon=True)
        t.start()
        deadline = 2.0
        elapsed = 0.0
        while not facade._motion.get_state()["steps"] and elapsed < deadline:
            threading.Event().wait(0.02)
            elapsed += 0.02
        toolkit.cancel_active_and_wait()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert results and results[0].data["code"] == "tool_cancelled"
        assert results[0].data["interrupted"] is True
        assert facade._stop_event.is_set()
    finally:
        toolkit.close()
        runtime_kwargs["env_client"].close()
        make_rpc_client(rpc_url).call("shutdown", timeout_s=5.0)
        thread.join(timeout=3.0)
        facade.close()


def test_microduck_facade_validates_motion_bounds_at_rpc_boundary() -> None:
    class _UncheckedDriver:
        name = "unchecked"

        def walk(self, vx, vy, vyaw, duration_s, *, stop_event):
            raise AssertionError("driver.walk must not be called with invalid bounds")

        def set_head(self, pitch_deg, yaw_deg, roll_deg, duration_s):
            raise AssertionError(
                "driver.set_head must not be called with invalid bounds"
            )

        def perform_gesture(self, gesture):
            raise AssertionError(
                "driver.perform_gesture must not be called with invalid gesture"
            )

        def emergency_stop(self):
            return None

        def get_state(self):
            return {}

        def close(self):
            return None

    facade = MicroDuckEnvFacade(
        motion=_UncheckedDriver(),  # type: ignore[arg-type]
        vision=MockVisionDriver(width=64, height=48),
    )
    try:
        with pytest.raises(ValueError, match="vx"):
            facade.walk(vx=9.9)
        with pytest.raises(ValueError, match="pitch_deg"):
            facade.set_head(pitch_deg=120.0)
        with pytest.raises(ValueError, match="unknown gesture"):
            facade.perform_gesture("backflip")
    finally:
        facade.close()
