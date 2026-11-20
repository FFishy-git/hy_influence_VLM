"""Opt-in CUDA collector and Triton equivalence tests."""
import os
import pytest
import torch

from contrastive_is.engine.collector import InfluenceCollector
from contrastive_is.engine.samplers.reductions import paired_stats

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        os.environ.get("RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
        reason="set RUN_CUDA_TESTS=1 on a CUDA runner",
    ),
]


def test_cuda_collector_matches_autograd():
    torch.manual_seed(12)
    model = torch.nn.Linear(8, 5).cuda().double()
    q = {n: torch.randn_like(p) for n, p in model.named_parameters()}
    scales = {n: torch.rand_like(p) + 0.5 for n, p in model.named_parameters()}
    x = torch.randn(1, 6, 8, device="cuda", dtype=torch.float64)
    expected_dot, expected_norm = [], []
    for start, end in ((0, 3), (3, 6)):
        grads = torch.autograd.grad(model(x[:, start:end]).square().sum(), tuple(model.parameters()))
        scaled = {n: g * scales[n] for (n, _), g in zip(model.named_parameters(), grads)}
        expected_dot.append(sum((g * q[n]).sum() for n, g in scaled.items()))
        expected_norm.append(sum(g.square().sum() for g in scaled.values()))
    collector = InfluenceCollector(model, q=q, precond=scales, loss_denom_n=1.0).install()
    try:
        with collector.collect(sample_id="pack", boundaries=[0, 3, 6]) as stats:
            model(x).square().sum().backward()
        torch.testing.assert_close(
            stats.dot_tensor(), torch.stack(expected_dot).cpu(), rtol=1e-10, atol=1e-10
        )
        torch.testing.assert_close(
            stats.gamma_sq_tensor(), torch.stack(expected_norm).cpu(), rtol=1e-10, atol=1e-10
        )
    finally:
        collector.uninstall()


def test_triton_paired_reductions_match_fp64():
    pytest.importorskip("triton")
    torch.manual_seed(13)
    g = torch.randn(3, 10001, device="cuda")
    q = torch.randn_like(g)
    expected = paired_stats(g, q, groups=3)
    actual = paired_stats(g, q, groups=3, fused=True)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-10)
