"""Study runner orchestration and output-directory regression tests."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from examples.image2000_correlation import run_study


@pytest.mark.parametrize("reuse_reference", [False, True])
def test_study_main_preserves_checkpoint_reference_and_completion(tmp_path, monkeypatch, reuse_reference):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for name in ("reference_pairs.jsonl", "candidates.jsonl", "quality_labels.jsonl"):
        (dataset / name).write_text("", encoding="utf-8")
    out_dir = tmp_path / "out"
    checkpoint = tmp_path / "checkpoint"
    argv = [
        "--model", "test/model", "--dcp", str(checkpoint),
        "--dataset-dir", str(dataset), "--out-dir", str(out_dir),
    ]
    if reuse_reference:
        argv.extend(["--reuse-q-dir", str(tmp_path / "existing_q")])
    args = run_study.parse_args(argv)
    monkeypatch.setattr(run_study, "parse_args", lambda: args)
    monkeypatch.setattr(run_study.dist, "is_initialized", lambda: False)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = torch.nn.Linear(3, 3)
    load_model = Mock(return_value=model)
    restore = Mock()
    processor = Mock()
    load_processor = Mock(return_value=processor)
    build_reference = Mock(return_value={"built": True})
    verify_reference = Mock()
    scales = {"weight": torch.ones_like(model.weight)}
    load_scales = Mock(return_value=(scales, {}))
    score = Mock(return_value={"audit": {"passed": True}})
    correlation = Mock(return_value={"summary_path": "summary.json", "report_path": "report.md"})
    monkeypatch.setattr(run_study, "load_hf_model", load_model)
    monkeypatch.setattr(run_study, "strict_restore", restore)
    monkeypatch.setattr(run_study.SampleProcessor, "from_pretrained", load_processor)
    monkeypatch.setattr(run_study, "build_contrastive_reference", build_reference)
    monkeypatch.setattr(run_study, "verify_reference_dir", verify_reference)
    monkeypatch.setattr(run_study, "load_adamw_scales", load_scales)
    monkeypatch.setattr(run_study, "score_candidates", score)
    monkeypatch.setattr(run_study, "evaluate_correlation", correlation)
    monkeypatch.setattr(run_study, "render_correlation_markdown", lambda _: "report")

    assert run_study.main() == 0
    assert load_model.call_args.kwargs["torch_dtype"] == torch.float32
    assert load_model.call_args.kwargs["device"] == torch.device("cpu")
    restore.assert_called_once_with(model, checkpoint)
    load_scales.assert_called_once_with(dict(model.named_parameters()), checkpoint)
    score_kwargs = score.call_args.kwargs
    expected_q = tmp_path / "existing_q" if reuse_reference else out_dir / "reference" / "q"
    assert score_kwargs["q"] == expected_q
    assert score_kwargs["precond"] is scales
    assert score_kwargs["checkpoint_id"] == str(checkpoint)
    assert score_kwargs["processor"] is processor
    assert correlation.call_args.kwargs["strict_population"] is True
    if reuse_reference:
        build_reference.assert_not_called()
        verify_reference.assert_not_called()
    else:
        assert build_reference.call_args.args == (model, dataset / "reference_pairs.jsonl", expected_q)
        verify_reference.assert_called_once_with(expected_q, workers=4, mode="full")
    completion = json.loads((out_dir / "study_completion.json").read_text(encoding="utf-8"))
    assert completion["status"] == "passed"
    assert completion["score_audit"] == {"passed": True}
    assert completion["correlation_report_path"] == "report.md"


def test_study_paths_reject_missing_dataset_and_nonempty_output(tmp_path):
    args = run_study.parse_args([
        "--model", "test/model", "--unpreconditioned",
        "--dataset-dir", str(tmp_path), "--out-dir", str(tmp_path / "out"),
    ])
    with pytest.raises(FileNotFoundError, match="Dataset file missing"):
        run_study._prepare_paths(args, 0)
    for name in ("reference_pairs.jsonl", "candidates.jsonl", "quality_labels.jsonl"):
        (tmp_path / name).write_text("", encoding="utf-8")
    output = Path(args.out_dir)
    output.mkdir()
    (output / "previous_result.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="new/empty"):
        run_study._prepare_paths(args, 0)
