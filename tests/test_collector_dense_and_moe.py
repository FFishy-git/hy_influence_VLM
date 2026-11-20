"""End-to-end InfluenceCollector numerical gates on Dense, Fused MoE, GDN, and HF Qwen3-MoE."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from contrastive_is.data.processor import build_block_causal_mask
from contrastive_is.engine.collector import InfluenceCollector
from contrastive_is.models import (
    ChunkWiseLinear,
    GatedDeltaNet,
    GroupedLinear,
    MoEDispatcher,
    untie_shared_parameters,
)
from contrastive_is.oracle import (
    influence,
    max_relative_error,
    per_sample_gradients,
    preconditioner_from_v,
    reference_gradient,
)
from contrastive_is.workflow.loss import causal_lm_sample_losses

DT = torch.float64


class FusedMoEBlock(nn.Module):
    def __init__(self, shift: int, pad: int, dim: int = 4, experts: int = 3) -> None:
        super().__init__()
        self.dispatcher = MoEDispatcher(experts, pad_multiple_of=pad)
        self.gate_up_proj = GroupedLinear(experts, dim, dim, dtype=DT)
        self.down_proj = GroupedLinear(experts, dim, dim, dtype=DT)
        self.shift = shift
        self.experts = experts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        token = torch.arange(x.shape[0], device=x.device)
        ids = torch.stack(
            ((token + self.shift) % self.experts, (token + self.shift + 1) % self.experts),
            dim=-1,
        )
        out = self.dispatcher.dispatch_postprocess(
            pre_dispatched={"hidden_states": x, "topk_ids": ids}
        )
        h = self.gate_up_proj(out["hidden_states"], out["tokens_per_expert"])
        h = self.down_proj(h.tanh(), out["tokens_per_expert"])
        rid = out["row_ids_map"].long()
        valid = rid >= 0
        return torch.zeros_like(x).index_add(0, rid[valid] // 2, h[valid]) / 2.0


class Checkpointed(nn.Module):
    def __init__(self, module: nn.Module, *, reentrant: bool) -> None:
        super().__init__()
        self._checkpoint_wrapped_module = module
        self.reentrant = reentrant

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return checkpoint(self._checkpoint_wrapped_module, x, use_reentrant=self.reentrant)


@pytest.mark.parametrize("ac", [False, "reentrant", "nonreentrant"])
@pytest.mark.parametrize("pad", [1, 4])
@pytest.mark.parametrize("adamw", [False, True])
@pytest.mark.parametrize("combined", [False, True])
def test_fused_moe_collector_matches_autograd(ac, pad, adamw, combined):
    torch.manual_seed(321)
    raw_layers = [FusedMoEBlock(0, pad), FusedMoEBlock(1, pad)]
    model = nn.Sequential(
        *(
            Checkpointed(m, reentrant=(ac == "reentrant")) if ac else m
            for m in raw_layers
        )
    )
    x = torch.randn(7, 4, dtype=DT, requires_grad=True)
    params = dict(model.named_parameters())
    q = {n: torch.randn_like(p) for n, p in params.items()}
    scales = {n: torch.rand_like(p) * 3.0 + 0.1 for n, p in params.items()} if adamw else None
    bounds = [0, 2, 7]

    oracle_model = nn.Sequential(
        *(m._checkpoint_wrapped_module if ac else m for m in model)
    )
    grads = per_sample_gradients(
        params, lambda i: oracle_model(x)[bounds[i] : bounds[i + 1]].square().sum(), 2
    )
    expected = influence(grads, q, precond=scales)

    collector = InfluenceCollector(
        model,
        q=q,
        precond=scales,
        loss_denom_n=1.0,
        combined_stats=combined,
    ).install()
    try:
        with collector.collect(sample_id="pack", boundaries=bounds) as st:
            model(x).square().sum().backward()
        torch.testing.assert_close(st.dot_tensor(), expected.score, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(
            st.gamma_sq_tensor(), expected.gamma_norm.square(), rtol=1e-10, atol=1e-12
        )
        torch.testing.assert_close(
            st.cosine_tensor(collector.q_norm), expected.cosine, rtol=1e-10, atol=1e-12
        )
    finally:
        collector.uninstall()


def test_missing_dispatcher_fails_closed():
    model = GroupedLinear(3, 4, 4, dtype=DT)
    collector = InfluenceCollector(
        model, q={"weight": torch.ones_like(model.weight)}, precond=None, loss_denom_n=1.0
    ).install()
    try:
        with pytest.raises(RuntimeError, match="dispatcher routing"):
            with collector.collect(sample_id="bad", boundaries=[0, 3]):
                model(
                    torch.ones(3, 4, dtype=DT), torch.tensor([1, 1, 1])
                ).sum().backward()
    finally:
        collector.uninstall()


def test_gdn_and_chunked_lm_head_single_sample_native_and_bf16_rounding():
    torch.manual_seed(8)
    model = nn.Sequential(
        nn.Linear(4, 4, dtype=DT),
        GatedDeltaNet(4, dtype=DT),
        ChunkWiseLinear(4, 7, chunk_size=2, dtype=DT),
    )
    x = torch.randn(5, 4, dtype=DT)
    params = dict(model.named_parameters())
    q = {n: torch.randn_like(p) for n, p in params.items()}
    scales = {n: torch.rand_like(p) + 0.2 for n, p in params.items()}
    grads = per_sample_gradients(params, lambda _: model(x).square().sum(), 1)
    expected = influence(grads, q, precond=scales)

    collector = InfluenceCollector(
        model,
        q=q,
        precond=scales,
        loss_denom_n=1.0,
        single_sample_native=True,
        combined_stats=True,
    ).install()
    collector.native_oracle = True
    try:
        with collector.collect(sample_id="gdn", boundaries=[0, 5]) as st:
            model(x).square().sum().backward()
        assert st.seen_parameters == set(params)
        torch.testing.assert_close(st.dot_tensor(), expected.score, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(
            st.gamma_sq_tensor(), expected.gamma_norm.square(), rtol=1e-10, atol=1e-12
        )
    finally:
        collector.uninstall()


def test_gdn_preserves_checkpoint_parameter_names():
    model = GatedDeltaNet(4, dtype=DT)
    state = model.state_dict()
    assert "A_log" in state
    assert "a_log" not in state
    restored = GatedDeltaNet(4, dtype=DT)
    restored.load_state_dict(state, strict=True)
    assert "A_log" in dict(restored.named_parameters())
    x = torch.randn(3, 4, dtype=DT)
    torch.testing.assert_close(model(x), restored(x))


@pytest.mark.parametrize("match_dtype", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_native_oracle_epsilon_mask_and_hook_cleanup(match_dtype, fused):
    torch.manual_seed(41)
    model = nn.LayerNorm(4, dtype=DT)
    params = dict(model.named_parameters())
    q = {name: torch.randn_like(param) for name, param in params.items()}
    scales = {name: torch.tensor([0.1, 0.4, 0.8, 1.2], dtype=DT) for name in params}
    x = torch.randn(3, 4, dtype=DT)
    grads = dict(zip(params, torch.autograd.grad(model(x).square().sum(), tuple(params.values())), strict=True))
    scaled = {name: grad * scales[name] for name, grad in grads.items()}
    expected_dot = sum((grad * q[name]).sum() for name, grad in scaled.items())
    expected_norm = sum(grad.square().sum() for grad in scaled.values())
    masked_dot = sum((grad * q[name] * (scales[name] >= 0.4)).sum() for name, grad in scaled.items())
    masked_norm = sum((grad.square() * (scales[name] >= 0.4)).sum() for name, grad in scaled.items())
    collector = InfluenceCollector(
        model, q=q, precond=scales, loss_denom_n=1.0, single_sample_native=True,
        match_native_gradient_dtype=match_dtype, fused_reductions=fused,
    )
    collector.native_oracle = True
    collector.eps_scale_threshold = 0.4
    collector.install()
    try:
        for iteration in range(2):
            model.zero_grad(set_to_none=True)
            with collector.collect(sample_id=str(iteration), boundaries=[0, 3]) as stats:
                model(x).square().sum().backward()
            assert stats.seen_parameters == set(params)
            assert collector.oracle_stats is not None
            assert collector.oracle_eps_stats is not None
            for result in (stats, collector.oracle_stats):
                torch.testing.assert_close(result.dot_tensor()[0], expected_dot)
                torch.testing.assert_close(result.gamma_sq_tensor()[0], expected_norm)
            torch.testing.assert_close(collector.oracle_eps_stats.dot_tensor()[0], masked_dot)
            torch.testing.assert_close(collector.oracle_eps_stats.gamma_sq_tensor()[0], masked_norm)
    finally:
        collector.uninstall()


@pytest.mark.parametrize("combined", [False, True])
def test_packed_huggingface_qwen3_moe_matches_per_sample_autograd(combined):
    """Verify unmodified HuggingFace Qwen3MoeForCausalLM packed scoring to 1e-10 in fp64."""
    torch.manual_seed(99)
    cfg = Qwen3MoeConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    model = Qwen3MoeForCausalLM(cfg).to(DT)
    untie_shared_parameters(model)
    model.eval()

    boundaries = [0, 5, 11]
    ids = torch.randint(0, 32, (1, 11))
    labels = ids.clone()
    labels[0, 0] = -100
    labels[0, 5] = -100
    pos_ids = torch.cat([torch.arange(5), torch.arange(6)]).unsqueeze(0)
    mask_4d = build_block_causal_mask(boundaries, dtype=DT)

    params = dict(model.named_parameters())

    def sample_loss(i: int) -> torch.Tensor:
        s, e = boundaries[i], boundaries[i + 1]
        sub_pos = torch.arange(e - s).unsqueeze(0)
        logits = model(input_ids=ids[:, s:e], position_ids=sub_pos).logits
        return causal_lm_sample_losses(logits, labels[:, s:e], [0, e - s])[0]

    grads = per_sample_gradients(params, sample_loss, 2)
    q = reference_gradient(grads)
    v = {n: (grads[0][n] ** 2 + grads[1][n] ** 2) * 0.5 + 1e-5 for n in params}
    precond = preconditioner_from_v(v, eps=1e-8)
    expected = influence(grads, q, precond=precond)

    collector = InfluenceCollector(
        model,
        q=q,
        precond=precond,
        loss_denom_n=1.0,
        combined_stats=combined,
    ).install()
    try:
        model.zero_grad(set_to_none=True)
        with collector.collect(sample_id="hf_pack", boundaries=boundaries) as st:
            out = model(
                input_ids=ids, position_ids=pos_ids, attention_mask=mask_4d
            )
            losses = causal_lm_sample_losses(out.logits, labels, boundaries)
            torch.stack(losses).sum().backward()

        # HuggingFace Qwen3MoeSparseMoeBlock casts router_logits to float32 inside
        # softmax even on float64 models, bounding packed-vs-single agreement at ~1e-9.
        assert max_relative_error(st.dot_tensor(), expected.score) <= 1e-8
        assert (
            max_relative_error(st.gamma_sq_tensor(), expected.gamma_norm.square())
            <= 1e-8
        )
        assert (
            max_relative_error(st.cosine_tensor(collector.q_norm), expected.cosine)
            <= 1e-8
        )
    finally:
        collector.uninstall()
