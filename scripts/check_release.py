#!/usr/bin/env python3
"""Inspect candidate source files and release artifacts using only the standard library."""
from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tomllib
import zipfile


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


def check(root: Path, *, require_license: bool = False, artifacts: Path | None = None) -> list[str]:
    errors = []
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    if require_license:
        license_path = root / "LICENSE"
        license_id = config["project"].get("license")
        if not license_path.is_file() or not license_path.read_text(encoding="utf-8").strip():
            errors.append("Owner-approved LICENSE file is missing")
        if not isinstance(license_id, str) or not license_id.strip():
            errors.append("project.license must contain the owner-selected SPDX expression")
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
    if artifacts is not None:
        archives = list(artifacts.glob("*.whl")) + list(artifacts.glob("*.tar.gz"))
        if not archives:
            errors.append(f"No wheel or source archive found in {artifacts}")
        for archive in archives:
            if archive.suffix == ".whl":
                with zipfile.ZipFile(archive) as reader:
                    contents = {n: reader.read(n) for n in reader.namelist() if not n.endswith("/")}
            else:
                with tarfile.open(archive) as reader:
                    contents = {
                        m.name: reader.extractfile(m).read()
                        for m in reader.getmembers() if m.isfile()
                    }
                for required in (
                    "examples/end_to_end_hf_moe.py", "configs/pipeline.example.toml",
                    "tests/test_end_to_end_pipeline.py",
                ):
                    if not any(n.endswith("/" + required) for n in contents):
                        errors.append(f"{archive.name} lacks source-test resource: {required}")
            for name, data in contents.items():
                if payload_path(name):
                    errors.append(f"Private/data payload in {archive.name}: {name}")
                if SECRET.search(data):
                    errors.append(f"Possible credential in {archive.name}: {name}")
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
