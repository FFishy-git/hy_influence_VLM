"""Numerical verification of the per-sample autograd oracle and AdamW preconditioner."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from contrastive_is.oracle import (
    influence,
    max_relative_error,
    per_sample_gradients,
    preconditioner_from_v,
    rank_agreement,
    reference_gradient,
)

DT = torch.float64


def test_preconditioner_denominator_placement_and_bias_correction():
    v = {"w": torch.tensor([0.0, 0.04], dtype=DT)}
    eps = 1e-4
    # Without bias correction: 1 / (sqrt(v) + eps)
    raw = preconditioner_from_v(v, eps)
    torch.testing.assert_close(
        raw["w"],
        torch.tensor([1.0 / eps, 1.0 / (0.2 + eps)], dtype=DT),
    )
    # Placement must be sqrt(v) + eps (1e4 at v=0), NOT sqrt(v + eps) (1e2 at v=0).
    assert float(raw["w"][0]) == pytest.approx(1e4)

    # With bias correction at step=2, beta2=0.75: v_hat = v / (1 - 0.75^2) = v / 0.4375
    corrected = preconditioner_from_v(v, eps, beta2=0.75, step=2)
    expected_vhat_1 = (0.04 / (1.0 - 0.75**2)) ** 0.5
    torch.testing.assert_close(
        corrected["w"],
        torch.tensor([1.0 / eps, 1.0 / (expected_vhat_1 + eps)], dtype=DT),
    )


def test_oracle_self_cosine_is_one_and_negated_is_minus_one():
    torch.manual_seed(7)
    model = nn.Linear(4, 3, dtype=DT)
    x = torch.randn(2, 4, dtype=DT)
    params = dict(model.named_parameters())

    grads = per_sample_gradients(params, lambda i: model(x[i]).square().sum(), 2)
    q_self = {k: v.clone() for k, v in grads[0].items()}
    res = influence(grads, q_self)
    assert max_relative_error(res.cosine[0], torch.tensor(1.0, dtype=DT)) < 1e-14

    q_neg = {k: -v.clone() for k, v in grads[0].items()}
    res_neg = influence(grads, q_neg)
    assert max_relative_error(res_neg.cosine[0], torch.tensor(-1.0, dtype=DT)) < 1e-14


def test_reference_gradient_is_sample_count_invariant():
    g = {"w": torch.tensor([2.0, -4.0], dtype=DT)}
    q_one = reference_gradient([g])
    q_three = reference_gradient([g, g, g])
    torch.testing.assert_close(q_one["w"], q_three["w"])


def test_rank_agreement_metrics():
    a = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=DT)
    b = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=DT)
    metrics = rank_agreement(a, b)
    assert metrics["spearman"] == pytest.approx(1.0)
    assert metrics["sign_agreement"] == pytest.approx(1.0)
    assert metrics["top_overlap"] == pytest.approx(1.0)
