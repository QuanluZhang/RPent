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

"""Zero-dependency in-tree PEP 517 / PEP 660 build backend for ``rpent-cli``.

Uses only the Python standard library (including a minimal fallback reader for
Python 3.10 where ``tomllib`` is not yet in stdlib) so ``uv tool install ./cli``
and ``uvx --from ./cli rpent ...`` succeed completely offline without fetching
``setuptools`` or any other build requirement.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import re
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE_NAME = "rpent_cli"


def _parse_pyproject() -> dict[str, str]:
    """Read basic project fields from ``cli/pyproject.toml``."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    try:
        import tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        project: dict[str, str] = {}
        in_project = False
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                in_project = line == "[project]"
                continue
            if not in_project or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if key in {"name", "version", "description", "requires-python"} and (
                (val.startswith('"') and val.endswith('"'))
                or (val.startswith("'") and val.endswith("'"))
            ):
                project[key] = val[1:-1]
            elif key == "license":
                match = re.search(r'text\s*=\s*"([^"]+)"', val)
                if match:
                    project["license"] = match.group(1)
        return project

    data = tomllib.loads(text)
    proj = data["project"]
    lic = proj.get("license", "")
    if isinstance(lic, dict):
        lic = lic.get("text", "")
    return {
        "name": str(proj["name"]),
        "version": str(proj["version"]),
        "description": str(proj.get("description", "")),
        "requires-python": str(proj.get("requires-python", ">=3.10")),
        "license": str(lic),
    }


def _normalized_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name)


def _dist_info_name(meta: dict[str, str]) -> str:
    return f"{_normalized_dist_name(meta['name'])}-{meta['version']}.dist-info"


def _wheel_filename(meta: dict[str, str]) -> str:
    return f"{_normalized_dist_name(meta['name'])}-{meta['version']}-py3-none-any.whl"


def _sdist_stem(meta: dict[str, str]) -> str:
    return f"{_normalized_dist_name(meta['name'])}-{meta['version']}"


def _metadata_bytes(meta: dict[str, str]) -> bytes:
    readme_path = ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else ""
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {meta['name']}",
        f"Version: {meta['version']}",
    ]
    if meta.get("description"):
        lines.append(f"Summary: {meta['description']}")
    if meta.get("requires-python"):
        lines.append(f"Requires-Python: {meta['requires-python']}")
    if meta.get("license"):
        lines.append(f"License: {meta['license']}")
    if readme:
        lines.append("Description-Content-Type: text/markdown")
    header = "\n".join(lines) + "\n"
    if readme:
        header += "\n" + readme
    return header.encode("utf-8")


def _wheel_metadata_bytes() -> bytes:
    return (
        "Wheel-Version: 1.0\n"
        "Generator: rpent-cli-in-tree\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    ).encode("utf-8")


def _entry_points_bytes() -> bytes:
    return b"[console_scripts]\nrpent = rpent_cli:main\n"


def _record_line(arcname: str, data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={encoded},{len(data)}"


def _write_dist_info(target_dir: Path, meta: dict[str, str]) -> str:
    dist_info = _dist_info_name(meta)
    out = target_dir / dist_info
    out.mkdir(parents=True, exist_ok=True)
    (out / "METADATA").write_bytes(_metadata_bytes(meta))
    (out / "WHEEL").write_bytes(_wheel_metadata_bytes())
    (out / "entry_points.txt").write_bytes(_entry_points_bytes())
    return dist_info


def _build_wheel_impl(wheel_directory: str, *, editable: bool) -> str:
    meta = _parse_pyproject()
    wheel_name = _wheel_filename(meta)
    wheel_path = Path(wheel_directory) / wheel_name
    dist_info = _dist_info_name(meta)

    files: list[tuple[str, bytes]] = []
    if editable:
        pth_name = f"{_normalized_dist_name(meta['name'])}.pth"
        files.append((pth_name, (str(ROOT) + "\n").encode("utf-8")))
    else:
        pkg_dir = ROOT / PACKAGE_NAME
        for path in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(ROOT).as_posix()
            files.append((rel, path.read_bytes()))

    files.extend(
        [
            (f"{dist_info}/METADATA", _metadata_bytes(meta)),
            (f"{dist_info}/WHEEL", _wheel_metadata_bytes()),
            (f"{dist_info}/entry_points.txt", _entry_points_bytes()),
        ]
    )

    record_entries = [_record_line(arcname, data) for arcname, data in files]
    record_entries.append(f"{dist_info}/RECORD,,")
    files.append(
        (f"{dist_info}/RECORD", ("\n".join(record_entries) + "\n").encode("utf-8"))
    )

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, data in files:
            info = zipfile.ZipInfo(arcname, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)
    return wheel_name


def get_requires_for_build_wheel(config_settings: dict | None = None) -> list[str]:
    return []


def get_requires_for_build_sdist(config_settings: dict | None = None) -> list[str]:
    return []


def get_requires_for_build_editable(config_settings: dict | None = None) -> list[str]:
    return []


def prepare_metadata_for_build_wheel(
    metadata_directory: str, config_settings: dict | None = None
) -> str:
    return _write_dist_info(Path(metadata_directory), _parse_pyproject())


def prepare_metadata_for_build_editable(
    metadata_directory: str, config_settings: dict | None = None
) -> str:
    return _write_dist_info(Path(metadata_directory), _parse_pyproject())


def build_wheel(
    wheel_directory: str,
    config_settings: dict | None = None,
    metadata_directory: str | None = None,
) -> str:
    return _build_wheel_impl(wheel_directory, editable=False)


def build_editable(
    wheel_directory: str,
    config_settings: dict | None = None,
    metadata_directory: str | None = None,
) -> str:
    return _build_wheel_impl(wheel_directory, editable=True)


def build_sdist(sdist_directory: str, config_settings: dict | None = None) -> str:
    meta = _parse_pyproject()
    stem = _sdist_stem(meta)
    sdist_name = f"{stem}.tar.gz"
    sdist_path = Path(sdist_directory) / sdist_name

    include_files = [
        ROOT / "pyproject.toml",
        ROOT / "_build_backend.py",
        ROOT / "README.md",
        *sorted((ROOT / PACKAGE_NAME).rglob("*.py")),
    ]

    with tarfile.open(sdist_path, "w:gz") as tf:
        for path in include_files:
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            data = path.read_bytes()
            arcname = f"{stem}/{path.relative_to(ROOT).as_posix()}"
            info = tarfile.TarInfo(name=arcname)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(data))

        pkg_info = _metadata_bytes(meta)
        info = tarfile.TarInfo(name=f"{stem}/PKG-INFO")
        info.size = len(pkg_info)
        info.mtime = 0
        info.mode = 0o644
        tf.addfile(info, io.BytesIO(pkg_info))

    _ = os.fspath(sdist_path)
    return sdist_name
