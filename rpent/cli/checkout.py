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

"""Single source of truth for RPent checkout discovery and CLI flag extraction.

This module uses only the Python standard library so both the unified
``rpent`` dispatcher and the installer bootstrap can import it before any
third-party dependency is installed.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path


class CheckoutNotFoundError(ValueError):
    """An explicit ``--root`` or ``RPENT_REPO_ROOT`` is not an RPent checkout."""


def is_checkout(path: Path) -> bool:
    """Return whether ``path`` is the root of an RPent repository checkout."""
    return (
        (path / "pyproject.toml").is_file()
        and (path / "rpent" / "cli" / "entry.py").is_file()
        and (path / "components").is_dir()
    )


def find_checkout_upward(start: Path) -> Path | None:
    """Return the nearest RPent checkout at or above ``start``, if any."""
    resolved = start.expanduser().resolve()
    for candidate in (resolved, *resolved.parents):
        if is_checkout(candidate):
            return candidate
    return None


def resolve_checkout(
    explicit_root: Path | None = None,
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    package_file: Path | None = None,
) -> Path | None:
    """Resolve the active RPent checkout root with one deterministic precedence.

    Precedence:
    1. Explicit ``--root`` argument (must be a valid checkout).
    2. Current working directory walking upward.
    3. ``RPENT_REPO_ROOT`` environment variable (must be a valid checkout if set).
    4. Parent tree of ``package_file`` (covers editable installs run outside cwd).
    """
    if explicit_root is not None:
        resolved = explicit_root.expanduser().resolve()
        if not is_checkout(resolved):
            raise CheckoutNotFoundError(
                f"{resolved} is not an RPent checkout; run from a checkout "
                "or pass --root <dir>."
            )
        return resolved

    found = find_checkout_upward(cwd if cwd is not None else Path.cwd())
    if found is not None:
        return found

    environ = os.environ if env is None else env
    raw_env = environ.get("RPENT_REPO_ROOT", "").strip()
    if raw_env:
        candidate = Path(raw_env).expanduser().resolve()
        if not is_checkout(candidate):
            raise CheckoutNotFoundError(
                f"RPENT_REPO_ROOT={raw_env!r} is not a valid RPent checkout."
            )
        return candidate

    if package_file is not None:
        resolved_pkg = package_file.resolve()
        if len(resolved_pkg.parents) >= 3:
            candidate = resolved_pkg.parents[2]
            if is_checkout(candidate):
                return candidate

    return None


def extract_flag_value(
    args: Sequence[str],
    flag: str,
) -> tuple[str | None, list[str]]:
    """Extract a single ``flag VALUE`` or ``flag=VALUE`` before any ``--``.

    Returns ``(value_or_none, remaining_args)``. Raises ``ValueError`` when the
    option appears more than once or is missing its value.
    """
    prefix = f"{flag}="
    found: str | None = None
    remaining: list[str] = []
    idx = 0
    while idx < len(args):
        token = args[idx]
        if token == "--":
            remaining.extend(args[idx:])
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
        remaining.append(token)
        idx += 1
    return found, remaining
