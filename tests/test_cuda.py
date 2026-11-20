"""Opt-in CUDA collector and Triton equivalence tests."""
import os
import pytest
import torch

from contrastive_is.engine.collector import InfluenceCollector
from contrastive_is.engine.samplers.embedding import embedding_preconditioned_norm2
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


@pytest.mark.parametrize("gradient_dtype", [None, torch.bfloat16])
def test_triton_scaled_reductions_match_reference(gradient_dtype):
    pytest.importorskip("triton")
    from contrastive_is.engine.samplers.reductions_triton import launch_scaled

    torch.manual_seed(19)
    gradient = torch.randn(3, 2, 3001, device="cuda")
    scales = torch.rand(4, 5, 3001, device="cuda") + 0.2
    reference = torch.randn_like(scales)
    experts = torch.tensor([3, 0, 3], device="cuda")
    rounded = gradient.bfloat16().float() if gradient_dtype == torch.bfloat16 else gradient
    scaled = (rounded * scales[experts, 1:3]).double()
    expected_dot = (scaled * reference[experts, 1:3].double()).sum(dim=(1, 2))
    expected_norm = scaled.square().sum(dim=(1, 2))
    dot, norm = launch_scaled(gradient, scales, reference, experts, 1, gradient_dtype)
    torch.testing.assert_close(dot, expected_dot, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(norm, expected_norm, rtol=1e-10, atol=1e-10)


def test_embedding_norm_cpu_scale_rows_on_cuda():
    indices = torch.tensor([0, 1, 1, 2], device="cuda")
    backprop = torch.randn(4, 3, device="cuda", dtype=torch.float64)
    scales = torch.rand(3, 3, dtype=torch.float64)
    expected = embedding_preconditioned_norm2(
        indices.cpu(), backprop.cpu(), [0, 0, 4], weight_scale=scales, padding_idx=0
    )
    actual = embedding_preconditioned_norm2(
        indices, backprop, [0, 0, 4], weight_scale=scales, padding_idx=0
    )
    torch.testing.assert_close(actual.cpu(), expected)
