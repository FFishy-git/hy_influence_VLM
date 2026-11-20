"""CLI stdlib discovery, dry-run planning, and end-to-end HuggingFace MoE pipeline test."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import json
import pytest

from contrastive_is.cli import main as cli_main
from examples.end_to_end_hf_moe import run_demo
from contrastive_is.workflow.pipeline import run_pipeline


def test_cli_help_does_not_import_torch():
    repo_root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; "
        "from contrastive_is.cli import build_parser; "
        "build_parser().format_help(); "
        "assert 'torch' not in sys.modules, 'CLI discovery imported torch!'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0


def test_cli_pipeline_dry_run(tmp_path: Path, capsys):
    repo_root = Path(__file__).resolve().parents[1]
    example_toml = repo_root / "configs" / "pipeline.example.toml"
    rc = cli_main(["pipeline", "--config", str(example_toml), "--dry-run"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert '"status": "planned"' in captured


def test_dry_run_uses_stdlib_and_preserves_hub_ids(tmp_path: Path):
    config = {
        "checkpoint": {
            "model_path": "Qwen/Qwen3-Omni-30B-A3B-Thinking",
            "use_adamw_preconditioner": False,
        },
        "reference": {"pairs": ["pairs.jsonl"]},
        "candidates": {"source": "candidates.jsonl"},
        "output": {"directory": "out"},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[1]
    code = (
        "import json,sys; from contrastive_is import run_pipeline; "
        f"config=json.load(open({str(config_path)!r})); "
        "plan=run_pipeline(config,dry_run=True); "
        "assert plan['model_path']==config['checkpoint']['model_path']; "
        "assert plan['preconditioning']=='identity'; "
        "assert 'torch' not in sys.modules; assert 'numpy' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], cwd=repo_root, check=True)
    config["checkpoint"]["use_adamw_preconditioner"] = True
    with pytest.raises(ValueError, match="dcp_path"):
        run_pipeline(config, dry_run=True)


def test_scoring_clis_require_explicit_preconditioning():
    from examples.image2000_correlation.run_study import parse_args

    with pytest.raises(SystemExit) as exc:
        parse_args(["--model", "test/model", "--out-dir", "out"])
    assert exc.value.code == 2
    assert parse_args([
        "--model", "test/model", "--out-dir", "out", "--unpreconditioned"
    ]).unpreconditioned
    with pytest.raises(SystemExit):
        cli_main([
            "score", "--model", "test/model", "--q-dir", "q",
            "--candidates", "data.jsonl", "--out", "out",
        ])


def test_end_to_end_hf_qwen3_moe_pipeline(tmp_path: Path):
    result = run_demo(tmp_path)
    assert result["status"] == "passed"
    audit = result["audit"]
    assert audit["unique_candidates"] == 4
    assert audit["model_unchanged"] is True
    assert audit["preconditioning"] == "adamw"
    assert max(audit["oracle_max_rel_error"].values()) < 1e-4

    ranked_file = Path(result["ranked_scores_path"])
    assert ranked_file.is_file()
    text = ranked_file.read_text(encoding="utf-8")
    # Positive reference match ("Paris") must rank strictly higher than negative match ("London").
    assert text.index("cand_helpful_paris") < text.index("cand_wrong_london")
