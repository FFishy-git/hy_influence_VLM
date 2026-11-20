#!/usr/bin/env python3
"""Inspect candidate source files and release artifacts using only the standard library."""
from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import zipfile
import tomllib


SECRET = re.compile(
    rb"(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|"
    rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)"
)


def payload_path(name: str) -> bool:
    parts = PurePosixPath(name).parts
    if "datasets" in parts and PurePosixPath(name).name != "README.md":
        return True
    return (
        any(
            part in ("runs", "artifacts", ".venv") or part == ".env" or part.startswith(".env.")
            for part in parts
        )
        or name.endswith((".distcp", ".safetensors", ".pt", ".pth", ".pem"))
    )


def _check_license(root: Path, config: dict) -> list[str]:
    errors = []
    license_path = root / "LICENSE"
    license_id = config["project"].get("license")
    if not license_path.is_file() or not license_path.read_text(encoding="utf-8").strip():
        errors.append("Owner-approved LICENSE file is missing")
    if not isinstance(license_id, str) or not license_id.strip():
        errors.append("project.license must contain the owner-selected SPDX expression")
    return errors


def _check_source(root: Path) -> list[str]:
    errors = []
    command = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root, capture_output=True, check=True,
    )
    paths = set(command.stdout.decode("utf-8").split("\0")) - {""}
    for name in sorted(paths):
        if payload_path(name):
            errors.append(f"Private/data payload in candidate source set: {name}")
        path = root / name
        if path.is_file() and path.suffix in (".py", ".md", ".toml", ".yaml", ".yml", ".json"):
            if SECRET.search(path.read_bytes()):
                errors.append(f"Possible credential in source: {name}")
    return errors


def _archive_contents(archive: Path) -> dict[str, bytes]:
    if archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as reader:
            return {name: reader.read(name) for name in reader.namelist() if not name.endswith("/")}
    with tarfile.open(archive) as reader:
        return {
            member.name: reader.extractfile(member).read()
            for member in reader.getmembers() if member.isfile()
        }


def _check_archive(archive: Path) -> list[str]:
    errors = []
    contents = _archive_contents(archive)
    if archive.suffix != ".whl":
        for required in (
            "examples/end_to_end_hf_moe.py", "configs/pipeline.example.toml",
            "tests/test_end_to_end_pipeline.py",
        ):
            if not any(name.endswith("/" + required) for name in contents):
                errors.append(f"{archive.name} lacks source-test resource: {required}")
    for name, data in contents.items():
        if payload_path(name):
            errors.append(f"Private/data payload in {archive.name}: {name}")
        if SECRET.search(data):
            errors.append(f"Possible credential in {archive.name}: {name}")
    return errors


def check(root: Path, *, require_license: bool = False, artifacts: Path | None = None) -> list[str]:
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    errors = _check_license(root, config) if require_license else []
    errors.extend(_check_source(root))
    if artifacts is None:
        return errors
    archives = list(artifacts.glob("*.whl")) + list(artifacts.glob("*.tar.gz"))
    if not archives:
        errors.append(f"No wheel or source archive found in {artifacts}")
    for archive in archives:
        errors.extend(_check_archive(archive))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--require-license", action="store_true")
    parser.add_argument("--artifacts", type=Path)
    args = parser.parse_args()
    errors = check(args.root, require_license=args.require_license, artifacts=args.artifacts)
    for error in errors:
        print(f"FAIL: {error}")
    if not errors:
        print("Release file checks passed")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
