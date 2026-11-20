"""Bimodal MoE grouped-expert fast sampler vs. reference sampler and empty-expert edge cases."""
from __future__ import annotations

import pytest
import torch

from contrastive_is.engine.samplers import (
    grouped_expert_dot,
    grouped_expert_dot_fast,
    grouped_expert_norm2,
    grouped_expert_norm2_fast,
    grouped_expert_preconditioned_norm2,
    grouped_expert_preconditioned_stats_fast,
)

DT = torch.float64


@pytest.mark.parametrize("gram_max_rows", [2, 16, 1024])
def test_grouped_expert_fast_matches_reference_under_skewed_routing(gram_max_rows):
    torch.manual_seed(21)
    n_experts, d_in, d_out, num_samples = 6, 8, 5, 3
    # Skewed counts including empty experts (0), tiny groups (1), and large groups (19).
    counts = torch.tensor([0, 1, 19, 0, 4, 7], dtype=torch.long)
    total_rows = int(counts.sum().item())
    a = torch.randn(total_rows, d_in, dtype=DT)
    b = torch.randn(total_rows, d_out, dtype=DT)
    row_ids = torch.randint(0, num_samples, (total_rows,), dtype=torch.long)
    rw = torch.randn(n_experts * d_out, d_in, dtype=DT)
    ws = torch.rand(n_experts * d_out, d_in, dtype=DT) + 0.1

    ref_dot = grouped_expert_dot(
        a, b, rw, row_sample_ids=row_ids, tokens_per_expert=counts, num_samples=num_samples
    )
    fast_dot = grouped_expert_dot_fast(
        a, b, rw, row_sample_ids=row_ids, tokens_per_expert=counts, num_samples=num_samples
    )
    torch.testing.assert_close(fast_dot, ref_dot, rtol=1e-12, atol=1e-12)

    ref_n2 = grouped_expert_norm2(
        a, b, row_sample_ids=row_ids, tokens_per_expert=counts, num_samples=num_samples
    )
    fast_n2 = grouped_expert_norm2_fast(
        a,
        b,
        row_sample_ids=row_ids,
        tokens_per_expert=counts,
        num_samples=num_samples,
        gram_max_rows=gram_max_rows,
    )
    torch.testing.assert_close(fast_n2, ref_n2, rtol=1e-12, atol=1e-12)

    ref_pn2 = grouped_expert_preconditioned_norm2(
        a,
        b,
        weight_scale=ws,
        row_sample_ids=row_ids,
        tokens_per_expert=counts,
        num_samples=num_samples,
        row_tile=3,
    )
    ref_pdot = grouped_expert_dot(
        a,
        b,
        rw * ws,
        row_sample_ids=row_ids,
        tokens_per_expert=counts,
        num_samples=num_samples,
    )
    comb_dot, comb_pn2 = grouped_expert_preconditioned_stats_fast(
        a,
        b,
        weight_scale=ws,
        ref_weight=rw,
        row_sample_ids=row_ids,
        tokens_per_expert=counts,
        num_samples=num_samples,
        row_tile=3,
    )
    assert comb_dot is not None
    torch.testing.assert_close(comb_dot, ref_pdot, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(comb_pn2, ref_pn2, rtol=1e-12, atol=1e-12)


def test_grouped_expert_fast_handles_zero_total_rows():
    a = torch.empty((0, 4), dtype=DT)
    b = torch.empty((0, 3), dtype=DT)
    ids = torch.empty((0,), dtype=torch.long)
    counts = torch.tensor([0, 0], dtype=torch.long)
    rw = torch.randn(6, 4, dtype=DT)
    ws = torch.ones(6, 4, dtype=DT)

    assert grouped_expert_dot_fast(
        a, b, rw, row_sample_ids=ids, tokens_per_expert=counts, num_samples=2
    ).tolist() == [0.0, 0.0]
    assert grouped_expert_norm2_fast(
        a, b, row_sample_ids=ids, tokens_per_expert=counts, num_samples=2
    ).tolist() == [0.0, 0.0]
    d, n = grouped_expert_preconditioned_stats_fast(
        a, b, weight_scale=ws, ref_weight=rw, row_sample_ids=ids, tokens_per_expert=counts, num_samples=2
    )
    assert d is not None
    assert d.tolist() == [0.0, 0.0] and n.tolist() == [0.0, 0.0]
