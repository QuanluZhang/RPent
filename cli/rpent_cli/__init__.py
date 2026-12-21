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

"""Offline, zero-dependency trampoline launcher for the unified ``rpent`` CLI.

Locates the active RPent checkout (via ``--root``, current working directory,
or ``RPENT_REPO_ROOT``) and delegates all command parsing and execution to
``rpent.cli.entry``. When invoked outside a checkout with ``--venv <dir>`` or
an active ``VIRTUAL_ENV`` containing RPent, re-execs into that environment.
"""

from __future__ import annotations

import importlib.metadata
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


def _launcher_version() -> str:
    try:
        return importlib.metadata.version("rpent-cli")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _is_checkout(path: Path) -> bool:
    return (
        (path / "pyproject.toml").is_file()
        and (path / "rpent" / "cli" / "entry.py").is_file()
        and (path / "components").is_dir()
    )


def _extract_flag(args: Sequence[str], flag: str) -> str | None:
    prefix = f"{flag}="
    found: str | None = None
    idx = 0
    while idx < len(args):
        token = args[idx]
        if token == "--":
            break
        if token == flag:
            if idx + 1 >= len(args):
                raise ValueError(f"{flag} requires a directory argument")
            if found is not None:
                raise ValueError(f"{flag} specified more than once")
            found = args[idx + 1]
            idx += 2
            continue
        if token.startswith(prefix):
            raw = token[len(prefix) :]
            if not raw:
                raise ValueError(f"{flag} requires a directory argument")
            if found is not None:
                raise ValueError(f"{flag} specified more than once")
            found = raw
            idx += 1
            continue
        idx += 1
    return found


def _find_checkout(args: Sequence[str]) -> Path | None:
    raw_root = _extract_flag(args, "--root")
    if raw_root is not None:
        candidate = Path(raw_root).expanduser().resolve()
        if not _is_checkout(candidate):
            raise ValueError(
                f"{candidate} is not an RPent checkout; pass a valid --root <dir>."
            )
        return candidate

    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if _is_checkout(candidate):
            return candidate

    env_root = os.environ.get("RPENT_REPO_ROOT", "").strip()
    if env_root:
        candidate = Path(env_root).expanduser().resolve()
        if not _is_checkout(candidate):
            raise ValueError(
                f"RPENT_REPO_ROOT={env_root!r} is not a valid RPent checkout."
            )
        return candidate

    return None


def _venv_python(venv: Path) -> Path | None:
    for rel in (("bin", "python"), ("Scripts", "python.exe")):
        candidate = venv.joinpath(*rel)
        if candidate.exists():
            return candidate
    return None


def _exec_in_venv(venv_python: Path, argv: Sequence[str]) -> int:
    bootstrap = (
        "import sys; "
        "sys.path[:1] == [''] and sys.path.pop(0); "
        "from rpent.cli.entry import main; "
        "raise SystemExit(main())"
    )
    cmd = [str(venv_python), "-c", bootstrap, *argv]
    env = dict(os.environ)
    env["_RPENT_REEXEC"] = "1"
    if os.name == "nt":
        proc = subprocess.Popen(cmd, env=env)
        while True:
            try:
                return proc.wait()
            except KeyboardInterrupt:
                if proc.poll() is not None:
                    return proc.returncode or 0
    os.execvpe(cmd[0], cmd, env)
    return 127


def _print_missing_checkout_help() -> None:
    sys.stdout.write(
        "usage: rpent <command> [options]\n\n"
        f"RPent CLI launcher ({_launcher_version()}).\n"
        "Run inside an RPent checkout, set RPENT_REPO_ROOT, or pass --venv <dir>\n"
        "to delegate to a checkout or installed RPent virtual environment.\n\n"
        "Options available anywhere:\n"
        "  -V, --version  Show launcher version and exit\n"
        "  -h, --help     Show this help message and exit\n"
    )
    sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
    """Delegate ``rpent`` invocations to an active checkout or RPent virtualenv."""
    raw = list(sys.argv[1:] if argv is None else argv)
    try:
        checkout = _find_checkout(raw)
    except ValueError as exc:
        sys.stderr.write(f"rpent: {exc}\n")
        return 2

    if checkout is not None:
        root_str = str(checkout)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from rpent.cli.entry import main as checkout_main

        return checkout_main(raw, repo_root=checkout)

    # Outside a checkout: try delegating to an explicit --venv or active VIRTUAL_ENV
    # only if we haven't already re-execed into it.
    if os.environ.get("_RPENT_REEXEC") != "1":
        try:
            raw_venv = _extract_flag(raw, "--venv")
        except ValueError as exc:
            sys.stderr.write(f"rpent: {exc}\n")
            return 2
        env_venv = os.environ.get("VIRTUAL_ENV", "").strip()
        target_raw = raw_venv if raw_venv is not None else env_venv
        if target_raw:
            target = Path(target_raw).expanduser().resolve()
            python = _venv_python(target)
            if python is not None and (target / "pyvenv.cfg").is_file():
                probe = subprocess.run(
                    [
                        str(python),
                        "-I",
                        "-c",
                        "import importlib.util, sys; "
                        "sys.exit(0 if importlib.util.find_spec('rpent.cli.entry') else 1)",
                    ],
                    capture_output=True,
                )
                if probe.returncode == 0:
                    return _exec_in_venv(python, raw)

    if raw in (["-V"], ["--version"]):
        sys.stdout.write(
            f"rpent-cli {_launcher_version()} "
            "(no active RPent checkout or virtualenv)\n"
        )
        sys.stdout.flush()
        return 0
    if not raw or raw in (["-h"], ["--help"]):
        _print_missing_checkout_help()
        return 0

    sys.stderr.write(
        f"rpent: could not locate an RPent checkout or virtualenv from '{Path.cwd()}'.\n"
        "Run inside an RPent checkout, set RPENT_REPO_ROOT, or pass --venv <dir>.\n"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
