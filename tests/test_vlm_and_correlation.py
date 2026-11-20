"""Numerical oracle tests for VLM / MoE-VLM architectures, relative media, and correlation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from scipy.stats import pearsonr, spearmanr
import torch

from contrastive_is.data.jsonl import load_candidate_jsonl, load_paired_reference_jsonl
from contrastive_is.data.processor import (
    SampleProcessor,
    collate_packed_samples,
    load_image,
)
from contrastive_is.engine.collector import InfluenceCollector
from contrastive_is.models.loader import apply_profile_freeze, untie_shared_parameters
from contrastive_is.models.profile import DEFAULT_PROFILE, MOE_VLM_FROZEN_VISION_PROFILE
from contrastive_is.oracle.definition import (
    influence,
    max_relative_error,
    per_sample_gradients,
    preconditioner_from_v,
)
from contrastive_is.workflow.correlation import (
    evaluate_correlation,
    pearson_corr,
    rankdata_average,
    spearman_corr,
)
from contrastive_is.workflow.loss import causal_lm_sample_losses, extract_logits


def _tiny_qwen25_vl() -> torch.nn.Module:
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    cfg = Qwen2_5_VLConfig()
    cfg.vision_config.depth = 2
    cfg.vision_config.hidden_size = 32
    cfg.vision_config.num_heads = 4
    cfg.vision_config.out_hidden_size = 32
    cfg.vision_config.intermediate_size = 64
    cfg.vision_config.patch_size = 14
    cfg.vision_config.temporal_patch_size = 2
    cfg.vision_config.spatial_merge_size = 2
    cfg.vision_config.window_size = 56
    cfg.text_config.num_hidden_layers = 2
    cfg.text_config.hidden_size = 32
    cfg.text_config.intermediate_size = 64
    cfg.text_config.num_attention_heads = 4
    cfg.text_config.num_key_value_heads = 2
    cfg.text_config.vocab_size = 128
    cfg.hidden_size = 32
    cfg.vocab_size = 128
    cfg.image_token_id = 120
    cfg.video_token_id = 121
    cfg.vision_start_token_id = 122
    cfg.vision_end_token_id = 123
    cfg.rope_scaling = {"rope_type": "default", "mrope_section": [1, 1, 2]}
    cfg.text_config.rope_scaling = {"rope_type": "default", "mrope_section": [1, 1, 2]}
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"

    torch.manual_seed(17)
    model = Qwen2_5_VLForConditionalGeneration(cfg).to(torch.float64)
    untie_shared_parameters(model)
    model.eval()
    return model


def _tiny_qwen3_vl_moe() -> torch.nn.Module:
    from transformers import Qwen3VLMoeConfig, Qwen3VLMoeForConditionalGeneration

    cfg = Qwen3VLMoeConfig()
    cfg.vision_config.depth = 2
    cfg.vision_config.hidden_size = 32
    cfg.vision_config.num_heads = 4
    cfg.vision_config.out_hidden_size = 32
    cfg.vision_config.intermediate_size = 64
    cfg.vision_config.patch_size = 16
    cfg.vision_config.temporal_patch_size = 2
    cfg.vision_config.spatial_merge_size = 2
    cfg.vision_config.num_position_embeddings = 64
    cfg.vision_config.deepstack_visual_indexes = [0, 1]
    cfg.text_config.num_hidden_layers = 2
    cfg.text_config.hidden_size = 32
    cfg.text_config.intermediate_size = 64
    cfg.text_config.moe_intermediate_size = 24
    cfg.text_config.num_experts = 4
    cfg.text_config.num_experts_per_tok = 2
    cfg.text_config.num_attention_heads = 4
    cfg.text_config.num_key_value_heads = 2
    cfg.text_config.head_dim = 8
    cfg.text_config.vocab_size = 128
    cfg.text_config.rope_scaling = {"rope_type": "default", "mrope_section": [1, 1, 2]}
    cfg.image_token_id = 120
    cfg.video_token_id = 121
    cfg.vision_start_token_id = 122
    cfg.vision_end_token_id = 123
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"

    torch.manual_seed(29)
    model = Qwen3VLMoeForConditionalGeneration(cfg).to(torch.float64)
    untie_shared_parameters(model)
    model.eval()
    return model


def test_qwen25_vl_multimodal_ghost_matches_autograd_oracle() -> None:
    model = _tiny_qwen25_vl()
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    gen = torch.Generator().manual_seed(101)
    q = {
        n: torch.randn(p.shape, dtype=torch.float64, generator=gen)
        for n, p in params.items()
    }
    v = {
        n: torch.rand(p.shape, dtype=torch.float64, generator=gen) + 0.05
        for n, p in params.items()
    }
    precond = preconditioner_from_v(v, eps=1e-8, beta2=0.95, step=150)

    # 1 image with grid_thw = [1, 4, 4] -> 16 raw patches -> 4 merged visual tokens (id=120)
    patch_dim = 3 * 2 * 14 * 14
    pixel_values = torch.randn((16, patch_dim), dtype=torch.float64, generator=gen)
    image_grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)
    input_ids = torch.tensor([[10, 122, 120, 120, 120, 120, 123, 25, 26, 27]], dtype=torch.long)
    labels = torch.tensor([[-100, -100, -100, -100, -100, -100, -100, 25, 26, 27]], dtype=torch.long)

    collector = InfluenceCollector(
        model,
        q=q,
        precond=precond,
        loss_denom_n=1.0,
        profile=DEFAULT_PROFILE,
    ).install()
    try:
        model.zero_grad(set_to_none=True)
        with collector.collect(sample_id="vlm_s1", boundaries=[0, 10]) as stats:
            logits = extract_logits(
                model(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                )
            )
            loss = causal_lm_sample_losses(logits, labels, [0, 10])[0]
            loss.backward()
        got_dot = stats.dot_tensor()
        got_norm = stats.gamma_sq_tensor()
        got_cos = stats.cosine_tensor(collector.q_norm)
    finally:
        collector.uninstall()

    def _oracle_loss(_i: int) -> torch.Tensor:
        lg = extract_logits(
            model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )
        )
        return causal_lm_sample_losses(lg, labels, [0, 10])[0]

    grads = per_sample_gradients(params, _oracle_loss, 1)
    expected = influence(grads, q, precond=precond)

    assert max_relative_error(got_dot, expected.score) < 1e-9
    assert max_relative_error(got_norm, expected.gamma_norm.square()) < 1e-9
    assert max_relative_error(got_cos, expected.cosine) < 1e-9


def test_qwen3_vl_moe_3d_experts_image_and_packed_text_match_oracle() -> None:
    model = _tiny_qwen3_vl_moe()
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert any(n.endswith(".experts.gate_up_proj") for n in params)
    assert any(n.endswith(".experts.down_proj") for n in params)

    gen = torch.Generator().manual_seed(202)
    q = {
        n: torch.randn(p.shape, dtype=torch.float64, generator=gen)
        for n, p in params.items()
    }
    v = {
        n: torch.rand(p.shape, dtype=torch.float64, generator=gen) + 0.1
        for n, p in params.items()
    }
    precond = preconditioner_from_v(v, eps=1e-8, beta2=0.95, step=200)

    # Part A: Multimodal single-sample pass through Vision Conv3d + pos_embed + DeepStack + 3D MoE
    patch_dim = 3 * 2 * 16 * 16
    pixel_values = torch.randn((16, patch_dim), dtype=torch.float64, generator=gen)
    image_grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)
    input_ids = torch.tensor([[5, 122, 120, 120, 120, 120, 123, 31, 32, 33]], dtype=torch.long)
    labels = torch.tensor([[-100, -100, -100, -100, -100, -100, -100, 31, 32, 33]], dtype=torch.long)

    collector = InfluenceCollector(
        model,
        q=q,
        precond=precond,
        loss_denom_n=1.0,
        profile=DEFAULT_PROFILE,
    ).install()
    try:
        model.zero_grad(set_to_none=True)
        with collector.collect(sample_id="vlmoe_img", boundaries=[0, 10]) as stats:
            logits = extract_logits(
                model(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                )
            )
            loss = causal_lm_sample_losses(logits, labels, [0, 10])[0]
            loss.backward()
        img_dot = stats.dot_tensor()
        img_norm = stats.gamma_sq_tensor()
        img_cos = stats.cosine_tensor(collector.q_norm)
    finally:
        collector.uninstall()

    def _img_loss(_i: int) -> torch.Tensor:
        lg = extract_logits(
            model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )
        )
        return causal_lm_sample_losses(lg, labels, [0, 10])[0]

    expected_img = influence(per_sample_gradients(params, _img_loss, 1), q, precond=precond)
    assert max_relative_error(img_dot, expected_img.score) < 1e-8
    assert max_relative_error(img_norm, expected_img.gamma_norm.square()) < 1e-8
    assert max_relative_error(img_cos, expected_img.cosine) < 1e-8

    # Part B: Packed 2-sample text pass through 3D MoE experts + QK-Norm
    from contrastive_is.data.processor import TokenizedSample

    t1 = TokenizedSample(
        sample_id="p1",
        modality="text",
        input_ids=torch.tensor([3, 14, 15, 16, 17], dtype=torch.long),
        labels=torch.tensor([-100, -100, 15, 16, 17], dtype=torch.long),
    )
    t2 = TokenizedSample(
        sample_id="p2",
        modality="text",
        input_ids=torch.tensor([8, 21, 22, 23, 24, 25], dtype=torch.long),
        labels=torch.tensor([-100, -100, -100, 23, 24, 25], dtype=torch.long),
    )
    pack = collate_packed_samples([t1, t2], build_4d_mask=True)
    # Qwen3VL text model accepts 3-D mrope position_ids (3, B, T)
    pos_3d = pack.position_ids.unsqueeze(0).expand(3, -1, -1)

    collector = InfluenceCollector(
        model,
        q=q,
        precond=precond,
        loss_denom_n=1.0,
        profile=DEFAULT_PROFILE,
    ).install()
    try:
        model.zero_grad(set_to_none=True)
        with collector.collect(sample_id="p1,p2", boundaries=pack.boundaries) as stats:
            logits = extract_logits(
                model(
                    input_ids=pack.input_ids,
                    position_ids=pos_3d,
                    attention_mask=pack.attention_mask_4d,
                )
            )
            losses = causal_lm_sample_losses(logits, pack.labels, pack.boundaries)
            sum(losses).backward()
        pk_dot = stats.dot_tensor()
        pk_norm = stats.gamma_sq_tensor()
        pk_cos = stats.cosine_tensor(collector.q_norm)
    finally:
        collector.uninstall()

    def _txt_loss(i: int) -> torch.Tensor:
        s, e = pack.boundaries[i], pack.boundaries[i + 1]
        lg = extract_logits(model(input_ids=pack.input_ids[:, s:e]))
        return causal_lm_sample_losses(lg, pack.labels[:, s:e], [0, e - s])[0]

    # Qwen3VLMoeTextRMSNorm and eager_attention_forward cast intermediates to float32
    # (~1.2e-7 machine epsilon), so packed vs. separate sequences agree to ~1e-6.
    expected_pk = influence(per_sample_gradients(params, _txt_loss, 2), q, precond=precond)
    assert max_relative_error(pk_dot, expected_pk.score) < 5e-6
    assert max_relative_error(pk_norm, expected_pk.gamma_norm.square()) < 5e-6
    assert max_relative_error(pk_cos, expected_pk.cosine) < 5e-6


def test_frozen_vision_profile_freezes_backbone_keeps_merger() -> None:
    model = _tiny_qwen3_vl_moe()
    frozen = apply_profile_freeze(model, MOE_VLM_FROZEN_VISION_PROFILE)
    assert any("model.visual.blocks.0" in n for n in frozen)
    assert any("model.visual.patch_embed" in n for n in frozen)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any(".merger." in n for n in trainable)
    assert any(".deepstack_merger_list." in n for n in trainable)
    assert any("model.language_model." in n for n in trainable)


def test_relative_media_paths_and_pixel_budget(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    big_img = img_dir / "big.png"
    Image.new("RGB", (800, 600), color=(40, 120, 200)).save(big_img)

    # Downscaled via max_pixels
    resized = load_image(big_img, max_pixels=60000)
    assert resized.size[0] * resized.size[1] <= 60000

    cand_jsonl = tmp_path / "candidates.jsonl"
    cand_jsonl.write_text(
        json.dumps(
            {
                "sample_id": "c_rel_1",
                "task_type": "caption",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": "images/big.png", "text": None}
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "A solid blue image."}],
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cands = load_candidate_jsonl(cand_jsonl)
    assert len(cands) == 1
    assert cands[0].modality == "image"
    assert cands[0].task_type == "caption"
    resolved_img = cands[0].payload["messages"][0]["content"][0]["image"]
    assert Path(resolved_img).is_absolute() and Path(resolved_img).is_file()
    assert "text" not in cands[0].payload["messages"][0]["content"][0]

    pair_jsonl = tmp_path / "pairs.jsonl"
    pair_jsonl.write_text(
        json.dumps(
            {
                "sample_id": "p_rel_1",
                "positive": {
                    "messages": [
                        {"role": "user", "content": [{"type": "image", "image": "images/big.png"}]},
                        {"role": "assistant", "content": "Blue."},
                    ]
                },
                "negative": {
                    "messages": [
                        {"role": "user", "content": [{"type": "image", "image": "images/big.png"}]},
                        {"role": "assistant", "content": "Red."},
                    ]
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pairs = load_paired_reference_jsonl(pair_jsonl)
    assert len(pairs) == 1
    assert pairs[0].modality == "image"


def test_correlation_matches_scipy_and_stratifies_tasks(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=120)
    # Include ties in y
    y = np.round(np.clip(0.5 + 0.25 * x + rng.normal(scale=0.2, size=120), 0.0, 1.0) * 10) / 10.0

    got_rho = spearman_corr(x, y)
    want_rho = float(spearmanr(x, y).statistic)
    got_r = pearson_corr(x, y)
    want_r = float(pearsonr(x, y).statistic)
    assert got_rho is not None and got_r is not None
    assert abs(got_rho - want_rho) < 1e-13
    assert abs(got_r - want_r) < 1e-13

    # Check rankdata_average with heavy ties
    tied = np.array([1.0, 0.5, 0.5, 0.0, 1.0, 0.5])
    from scipy.stats import rankdata

    np.testing.assert_allclose(rankdata_average(tied), rankdata(tied, method="average"))

    scores = []
    labels = []
    for i in range(60):
        sid = f"s_{i:03d}"
        task = "qa" if i < 30 else "caption"
        cos = float(x[i]) * 0.1
        gamma_sq = float(rng.uniform(0.5, 4.0))
        q_norm = 2.0
        dot = cos * (gamma_sq**0.5) * q_norm
        scores.append(
            {
                "sample_id": sid,
                "modality": "image",
                "task_type": task,
                "ghost": {
                    "cosine": cos,
                    "dot": dot,
                    "gamma_sq": gamma_sq,
                    "q_norm": q_norm,
                },
            }
        )
        labels.append(
            {
                "sample_id": sid,
                "modality": "image",
                "task_type": task,
                "target_correctness": float(y[i]),
                "target_completeness": float(np.clip(y[i] * 0.9, 0.0, 1.0)),
                "task_validity": 1.0 if i % 7 != 0 else 0.5,
            }
        )

    out_dir = tmp_path / "corr_out"
    res = evaluate_correlation(
        scores,
        labels,
        out_dir=out_dir,
        bootstrap_draws=100,
        strict_population=True,
    )
    assert res["status"] == "passed"
    assert res["joined_candidates"] == 60
    assert set(res["strata"]) == {"qa", "caption", "all"}
    assert res["strata"]["qa"]["population"] == 30
    assert res["strata"]["caption"]["population"] == 30
    assert (out_dir / "correlation_summary.json").is_file()
    assert (out_dir / "CORRELATION_REPORT.md").is_file()
