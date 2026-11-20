"""DCP checkpoint save/restore, AdamW bias-corrected scales, and qload compatibility gates."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from contrastive_is.engine import (
    QCompatibilityError,
    load_adamw_scales,
    load_q,
    save_dcp_checkpoint,
    scales_from_adamw_optimizer,
    strict_restore,
)
from contrastive_is.workflow import build_contrastive_reference, verify_reference_dir
from contrastive_is.workflow.score import score_candidates
from contrastive_is.models.loader import model_fingerprint


class SmallLM(nn.Module):
    def __init__(self, vocab: int = 12, dim: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, vocab)

    def forward(self, input_ids: torch.Tensor, **_: object) -> torch.Tensor:
        return self.proj(self.embed(input_ids))


def test_dcp_save_strict_restore_and_adamw_scales_match_in_memory(tmp_path: Path):
    torch.manual_seed(5)
    model = SmallLM()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, betas=(0.9, 0.8), eps=1e-6)
    for _ in range(3):
        ids = torch.randint(0, 12, (2, 6))
        loss = model(ids).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    mem_scales, _ = scales_from_adamw_optimizer(model, opt)
    ckpt_dir = save_dcp_checkpoint(tmp_path / "ckpt", model, opt)

    fresh = SmallLM()
    for p in fresh.parameters():
        nn.init.zeros_(p)
    rep = strict_restore(fresh, ckpt_dir)
    assert rep["strict"] is True
    for k, v in model.state_dict().items():
        torch.testing.assert_close(fresh.state_dict()[k], v)

    params = dict(fresh.named_parameters())
    dcp_scales, dcp_meta = load_adamw_scales(params, ckpt_dir)
    assert set(dcp_scales) == set(mem_scales)
    for k in dcp_scales:
        assert dcp_meta[k]["step"] == 3
        assert dcp_meta[k]["eps"] == pytest.approx(1e-6)
        assert dcp_meta[k]["beta2"] == pytest.approx(0.8)
        torch.testing.assert_close(dcp_scales[k], mem_scales[k], rtol=1e-6, atol=1e-7)


def test_reference_build_verify_and_qload_guards(tmp_path: Path):
    torch.manual_seed(6)
    model = SmallLM()
    pairs_file = tmp_path / "pairs.jsonl"
    pairs = [
        {
            "sample_id": "p1",
            "positive": {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]},
            "negative": {"input_ids": [1, 2, 5, 6], "labels": [-100, -100, 5, 6]},
        },
        {
            "sample_id": "p2",
            "positive": {"input_ids": [2, 3, 4, 5], "labels": [-100, 3, 4, 5]},
            "negative": {"input_ids": [2, 7, 8, 9], "labels": [-100, 7, 8, 9]},
        },
    ]
    pairs_file.write_text("".join(json.dumps(r) + "\n" for r in pairs), encoding="utf-8")

    q_dir = tmp_path / "q"
    build_contrastive_reference(
        model, pairs_file, q_dir, checkpoint_id="ckpt-v1", processor_mode="pretok"
    )
    ver = verify_reference_dir(q_dir, workers=2, mode="full")
    assert ver["status"] == "passed"
    assert ver["saved_difference_bitwise_exact"] is True

    params = dict(model.named_parameters())
    fingerprint = model_fingerprint(model)
    loaded = load_q(
        q_dir,
        arm="diff",
        params=params,
        checkpoint_id="ckpt-v1",
        theta_sha256=fingerprint,
        processor_mode="pretok",
        param_dtype="float32",
    )
    assert "_meta" in loaded

    # Mismatched checkpoint_id or processor_mode must fail closed.
    with pytest.raises(QCompatibilityError, match="checkpoint_id"):
        load_q(
            q_dir,
            arm="diff",
            params=params,
            checkpoint_id="ckpt-v2",
            theta_sha256=fingerprint,
            processor_mode="pretok",
            param_dtype="float32",
        )
    with pytest.raises(QCompatibilityError, match="processor mode"):
        load_q(
            q_dir,
            arm="diff",
            params=params,
            checkpoint_id="ckpt-v1",
            theta_sha256=fingerprint,
            processor_mode="sft",
            param_dtype="float32",
        )

    with pytest.raises(QCompatibilityError, match="scope"):
        load_q(
            q_dir, params=params, checkpoint_id="ckpt-v1",
            theta_sha256=fingerprint, processor_mode="pretok",
            model_profile_name="moe_vlm_frozen_vision",
        )
    with torch.no_grad():
        model.proj.weight.add_(0.25)
    with pytest.raises(QCompatibilityError, match="fingerprint"):
        load_q(
            q_dir, params=params, checkpoint_id="ckpt-v1",
            theta_sha256=model_fingerprint(model), processor_mode="pretok",
        )
    candidate = tmp_path / "candidates.jsonl"
    candidate.write_text(json.dumps({
        "sample_id": "c1", "input_ids": [1, 2, 3], "labels": [-100, 2, 3]
    }) + "\n", encoding="utf-8")
    with pytest.raises(QCompatibilityError, match="fingerprint"):
        score_candidates(
            model, candidate, q=q_dir, checkpoint_id="ckpt-v1", processor_mode="pretok"
        )


def test_same_size_optimizer_groups_keep_their_own_semantics(tmp_path: Path):
    torch.manual_seed(7)
    model = SmallLM()
    params = list(model.parameters())
    opt = torch.optim.AdamW([
        {"params": [params[1]], "betas": (0.9, 0.8), "eps": 1e-6},
        {"params": [params[0]], "betas": (0.9, 0.95), "eps": 1e-8},
        {"params": [params[2]], "betas": (0.9, 0.99), "eps": 1e-7},
    ])
    model(torch.tensor([[1, 2, 3]])).square().mean().backward()
    opt.step()
    expected, semantics = scales_from_adamw_optimizer(model, opt)
    checkpoint = save_dcp_checkpoint(tmp_path / "groups", model, opt)
    actual, loaded_semantics = load_adamw_scales(dict(model.named_parameters()), checkpoint)
    assert loaded_semantics == semantics
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])
