"""Release guard and synthetic dataset contract tests."""
import io
from pathlib import Path
import subprocess
import tarfile
import zipfile

import pytest

from examples.image2000_correlation.generate_synthetic import generate
from contrastive_is.data.jsonl import load_candidate_jsonl, load_paired_reference_jsonl
from scripts.check_release import check


def test_synthetic_dataset_contract(tmp_path: Path):
    root = tmp_path / "synthetic"
    manifest = generate(root, count=4)
    assert manifest["reference_pairs"] == 4
    assert len(load_paired_reference_jsonl(root / "reference_pairs.jsonl")) == 4
    assert len(load_candidate_jsonl(root / "candidates.jsonl")) == 8
    assert len(list(root.glob("images/*.png"))) == 4


def test_release_guard_rejects_data_and_unresolved_license(tmp_path: Path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    assert len(check(tmp_path, require_license=True)) == 2
    media = tmp_path / "datasets" / "private"
    media.mkdir(parents=True)
    (media / "image.jpg").write_bytes(b"private")
    assert any("Private/data payload" in error for error in check(tmp_path))


def test_package_version_matches_metadata():
    import tomllib
    from contrastive_is import __version__

    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["project"]["version"] == __version__


@pytest.mark.parametrize("archive_format", ["wheel", "source"])
def test_release_guard_checks_archive_payloads_and_credentials(tmp_path, archive_format):
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    artifacts = tmp_path / "dist"
    artifacts.mkdir()
    files = {
        "demo/examples/end_to_end_hf_moe.py": b"",
        "demo/configs/pipeline.example.toml": b"",
        "demo/tests/test_end_to_end_pipeline.py": b"",
        "demo/datasets/private.jpg": b"private",
        "demo/config.py": b"token = 'ghp_" + b"a" * 36 + b"'",
    }
    if archive_format == "wheel":
        archive = artifacts / "demo.whl"
        with zipfile.ZipFile(archive, "w") as writer:
            writer.writestr("demo/", b"")
            for name, data in files.items():
                writer.writestr(name, data)
    else:
        archive = artifacts / "demo.tar.gz"
        with tarfile.open(archive, "w:gz") as writer:
            directory = tarfile.TarInfo("demo")
            directory.type = tarfile.DIRTYPE
            writer.addfile(directory)
            for name, data in files.items():
                member = tarfile.TarInfo(name)
                member.size = len(data)
                writer.addfile(member, io.BytesIO(data))
    errors = check(root, artifacts=artifacts)
    assert len(errors) == 2
    assert any("Private/data payload" in error for error in errors)
    assert any("Possible credential" in error for error in errors)


def test_release_guard_reports_empty_artifacts_and_missing_source_resources(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    artifacts = tmp_path / "dist"
    artifacts.mkdir()
    assert check(tmp_path, artifacts=artifacts) == [
        f"No wheel or source archive found in {artifacts}"
    ]
    with tarfile.open(artifacts / "demo.tar.gz", "w:gz"):
        pass
    errors = check(tmp_path, artifacts=artifacts)
    assert len(errors) == 3
    assert all("lacks source-test resource" in error for error in errors)
