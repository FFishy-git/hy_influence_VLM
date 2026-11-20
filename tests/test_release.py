"""Release guard and synthetic dataset contract tests."""
from pathlib import Path
import subprocess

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
