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

"""MicroDuck robot extension — RobotSpec, runtime lifecycle, and Dashboard spec."""

from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from components.tools.voice.tts import DEFAULT_TTS_MODEL, DEFAULT_TTS_VOICE
from robots.microduck.prompt_bundle import (
    code_system_prompt,
    system_prompt,
    user_prompt,
)
from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.dashboard.spec import DashboardSpec
from rpent.evaluation import RunFinalizationContext, write_json_atomic
from rpent.memory import MemoryManager
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import (
    stop_owned_daemons,
    try_spawn_server,
    try_wait_server,
)
from rpent.tools.toolkit import Toolkit
from rpent.utils.config import get_memory_dir, get_repo_root
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.rpc import make_rpc_client

DEFAULT_TASK = (
    "Look around, greet anyone you see, and briefly describe what is in front of you."
)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:32] or "task"


def _derive_audio_endpoint(
    env_endpoint: str | None, server_meta: dict[str, Any]
) -> str | None:
    """Derive the paired A7Z audio URL from ``env_endpoint`` and advertised ``audio_port``."""
    audio_port = server_meta.get("audio_port")
    if not audio_port or not env_endpoint:
        return None
    parsed = urlparse(env_endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    return f"{parsed.scheme}://{parsed.hostname}:{int(audio_port)}"


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool = False) -> None:
    parser.add_argument(
        "--task",
        default=None if use_dashboard else DEFAULT_TASK,
        help="Natural-language task instruction for MicroDuck.",
    )
    parser.add_argument(
        "--env-endpoint",
        default=None,
        help="HTTP URL of the MicroDuck A7Z edge server (e.g. http://<a7z-ip>:8080).",
    )
    parser.add_argument(
        "--audio-endpoint",
        default=None,
        help="HTTP URL of the MicroDuck A7Z audio server (auto-derived from A7Z metadata when omitted).",
    )
    parser.add_argument(
        "--tts-endpoint",
        default=os.environ.get("MICRODUCK_TTS_ENDPOINT")
        or os.environ.get("RPENT_TTS_ENDPOINT"),
        help="OpenAI-compatible streaming TTS URL on macOS/server (e.g. http://127.0.0.1:8000/v1/audio/speech).",
    )
    parser.add_argument(
        "--tts-model",
        default=os.environ.get("MICRODUCK_TTS_MODEL", DEFAULT_TTS_MODEL),
        help="TTS model name passed to /v1/audio/speech.",
    )
    parser.add_argument(
        "--tts-voice",
        default=os.environ.get("MICRODUCK_TTS_VOICE", DEFAULT_TTS_VOICE),
        help="Default TTS speaker voice.",
    )
    parser.add_argument(
        "--tts-instruct",
        default=None,
        help="Optional voice style instruction (supported by Qwen3-TTS / CosyVoice 2).",
    )
    parser.add_argument(
        "--tts-api-key-env",
        default=None,
        help="Environment variable holding an optional Bearer token for the TTS server.",
    )
    parser.add_argument(
        "--stt-endpoint",
        default=os.environ.get("MICRODUCK_STT_ENDPOINT"),
        help="Optional OpenAI-compatible /v1/audio/transcriptions URL for listen().",
    )
    parser.add_argument(
        "--stt-model",
        default=os.environ.get("MICRODUCK_STT_MODEL", "whisper-1"),
        help="STT model name passed to /v1/audio/transcriptions.",
    )
    parser.add_argument(
        "--local-audio",
        action="store_true",
        help="Play synthesized TTS audio on the local RPent host instead of the A7Z speaker.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Spawn an owned local mock MicroDuck edge server for offline testing without A7Z hardware.",
    )
    parser.set_defaults(memory_profile="local")


def _validate(args: argparse.Namespace) -> None:
    if args.memory_profile != "local":
        raise ValueError("MicroDuck supports only --memory-profile local")
    if not args.mock and not args.env_endpoint:
        raise ValueError(
            "MicroDuck requires --env-endpoint http://<a7z-ip>:8080 (or pass --mock for offline testing)"
        )
    if args.mock and args.env_endpoint:
        raise ValueError("--mock and --env-endpoint cannot be combined")
    if args.local_audio and args.audio_endpoint:
        raise ValueError("--local-audio and --audio-endpoint cannot be combined")


def _parse_config(args: argparse.Namespace) -> RunConfig:
    _validate(args)
    instruction = (args.task or DEFAULT_TASK).strip()
    if not instruction:
        raise ValueError("--task must be a non-empty instruction")
    tag = f"microduck_{_slugify(instruction)}"
    memory = Path(args.memory_dir or get_memory_dir("microduck")).expanduser().resolve()
    output = Path(
        args.output_dir
        or get_repo_root() / "logs" / f"{datetime.now():%Y%m%d-%H%M%S}_{tag}"
    )
    return RunConfig(
        recipe_tag=tag,
        output_dir=output,
        prompt_vars={
            "instruction": instruction,
            "memory_dir": str(memory),
        },
        task_desc={
            "robot": "microduck",
            "instruction": instruction,
            "mock": bool(args.mock),
            "tts_enabled": bool(args.tts_endpoint),
        },
    )


def _prepare_memory(args: argparse.Namespace, config: RunConfig) -> None:
    if not config.use_memory:
        return
    if args.memory_profile != "local":
        raise ValueError("MicroDuck supports only --memory-profile local")
    Path(config.prompt_vars["memory_dir"]).mkdir(parents=True, exist_ok=True)


def _spawn_mock_server(
    output_dir: Path,
) -> tuple[ProcessDaemon, Any, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    host = "127.0.0.1"
    rpc_port = pick_free_port()
    audio_port = pick_free_port()
    daemon = ProcessDaemon(
        name="microduck_mock_a7z",
        cmd=[
            sys.executable,
            "-m",
            "robots.microduck.env_server",
            "--host",
            host,
            "--port",
            str(rpc_port),
            "--audio-port",
            str(audio_port),
            "--motion-backend",
            "mock",
            "--camera-backend",
            "mock",
            "--audio-backend",
            "mock",
            "--parent-watch",
        ],
        cwd=str(get_repo_root()),
        log_path=str(output_dir / "microduck_env_server.log"),
    )
    daemon.start()
    return daemon, make_rpc_client(f"http://{host}:{rpc_port}"), audio_port


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None = None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """Connect to the borrowed A7Z server (or spawn an owned mock) and wire voice."""
    from components.tools.voice import (
        LocalAudioSink,
        RemoteAudioSink,
        StreamingTTSClient,
        STTClient,
        TTSConfig,
    )
    from robots.microduck.env_client import MicroDuckEnvClient

    available = {"env", "voice"} if args.tts_endpoint else {"env"}
    selected = available if components is None else set(components)
    if unknown := selected - available:
        raise ValueError(
            f"expected MicroDuck runtime components in {sorted(available)}, "
            f"got {sorted(unknown)}"
        )

    daemons: dict[str, ProcessDaemon] = {}
    runtime_kwargs: dict[str, Any] = {}
    mock_audio_port: int | None = None
    env_url = args.env_endpoint

    try:
        if "env" in selected:
            if args.mock:
                daemon, rpc, mock_audio_port = _spawn_mock_server(output_dir)
                daemons["env"] = daemon
                env_url = (
                    f"http://127.0.0.1:{daemon.cmd[daemon.cmd.index('--port') + 1]}"
                )
                dashboard_events.emit(RuntimeStatusEvent("env", "starting"))
            else:
                daemon, rpc = try_spawn_server(
                    daemons,
                    dashboard_events,
                    "env",
                    lambda: (None, make_rpc_client(args.env_endpoint)),
                )

            def _connect() -> MicroDuckEnvClient:
                client = MicroDuckEnvClient(rpc)
                write_json_atomic(output_dir / "environment.json", client.server_meta)
                return client

            runtime_kwargs["env_client"] = try_wait_server(
                daemons,
                dashboard_events,
                "env",
                rpc,
                daemon,
                30.0,
                post_fn=_connect,
            )

        if "voice" in selected and args.tts_endpoint:
            dashboard_events.emit(RuntimeStatusEvent("voice", "starting"))
            tts_client = StreamingTTSClient(
                TTSConfig(
                    endpoint=args.tts_endpoint,
                    model=args.tts_model,
                    voice=args.tts_voice,
                    instruct=args.tts_instruct,
                    api_key_env=args.tts_api_key_env,
                )
            )
            audio_endpoint = args.audio_endpoint
            if not args.local_audio and audio_endpoint is None:
                if mock_audio_port is not None:
                    audio_endpoint = f"http://127.0.0.1:{mock_audio_port}"
                elif "env_client" in runtime_kwargs:
                    audio_endpoint = _derive_audio_endpoint(
                        env_url, runtime_kwargs["env_client"].server_meta
                    )

            if args.local_audio:
                audio_sink = LocalAudioSink()
            elif audio_endpoint:
                remote_sink = RemoteAudioSink(audio_endpoint)
                remote_sink.healthz()
                audio_sink = remote_sink
            else:
                raise ValueError(
                    "Unable to resolve a remote MicroDuck audio endpoint; pass "
                    "--audio-endpoint http://<a7z-ip>:8081, enable the edge audio "
                    "server on A7Z, or pass --local-audio explicitly."
                )

            runtime_kwargs["tts_client"] = tts_client
            runtime_kwargs["audio_sink"] = audio_sink
            if args.stt_endpoint:
                runtime_kwargs["stt_client"] = STTClient(
                    args.stt_endpoint,
                    model=args.stt_model,
                    api_key_env=args.tts_api_key_env,
                )
            dashboard_events.emit(RuntimeStatusEvent("voice", "ready"))
    except BaseException:
        for key in ("tts_client", "audio_sink", "stt_client", "env_client"):
            handle = runtime_kwargs.pop(key, None)
            if handle is not None:
                handle.close()
        stop_owned_daemons(daemons, dashboard_events)
        raise

    return list(daemons.values()), runtime_kwargs


def _finalize(context: RunFinalizationContext) -> Path:
    return write_json_atomic(
        context.output_dir / "result.json",
        {
            **context.task_desc,
            "success": context.environment_success,
            "agent_error_present": context.agent_error is not None,
            "stop_reason": context.stop_reason,
            "elapsed_s": round(context.elapsed_s, 2),
            "planner": context.planner,
            "model": context.model,
            "reasoning_effort": context.reasoning_effort,
            "max_turns": context.max_turns,
            "planner_timeout_s": context.planner_timeout_s,
            "planner_finish": context.finish_result,
        },
    )


def _resolve_dashboard(args: argparse.Namespace) -> DashboardSpec:
    components: list[dict[str, Any]] = [
        {"name": "env", "label": "A7Z", "scope": "unique"}
    ]
    primitives: list[str] = [
        "observe",
        "walk",
        "set_head",
        "perform_gesture",
        "stop_motion",
        "inspect_region",
    ]
    if args.tts_endpoint:
        components.append({"name": "voice", "label": "VOICE", "scope": "unique"})
        primitives.extend(["speak", "stop_speaking", "listen"])
    return {
        "task": {
            "command": "/rpent-task",
            "usage": "/rpent-task <task>",
            "fields": ({"name": "task"},),
            "display": "{task}",
            "output_slug": "microduck",
        },
        "runtime_components": tuple(components),
        "primitives": tuple(primitives),
    }


def get_robot_spec() -> RobotSpec:
    """Return MicroDuck's RobotSpec, runtime lifecycle, and Dashboard spec."""
    return RobotSpec(
        name="microduck",
        prompts=PromptBundle(
            system=system_prompt,
            user=user_prompt,
            code_system=code_system_prompt,
        ),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        validate_args=_validate,
        prepare_memory=_prepare_memory,
        finalize_run=_finalize,
        resolve_dashboard=_resolve_dashboard,
        is_real_robot=True,
        supports_exploration=False,
        supports_no_am=True,
    )


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    mode: str = "evaluation",
    attempts_per_session: int = 0,
    state_output_dir: Path | str | None = None,
    **kwargs: Any,
) -> Toolkit:
    """Build MicroDuck's composed visual, motion, and optional voice toolkit."""
    from robots.microduck.adapter import build_microduck_toolkit

    del attempts_per_session
    if mode != "evaluation":
        raise ValueError(
            "MicroDuck currently supports evaluation/interactive runs only"
        )
    return build_microduck_toolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=(
            MemoryManager(root=Path(config.prompt_vars["memory_dir"]))
            if config.use_memory
            else None
        ),
        instruction=str(config.prompt_vars.get("instruction", "")),
        state_output_dir=state_output_dir or config.output_dir,
        in_memory=bool(kwargs.get("in_memory", False)),
        image_delivery=kwargs.get("image_delivery", "all"),
    )
