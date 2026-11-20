"""Ghost samplers vs. direct per-sample PyTorch autograd across layer families."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from contrastive_is.engine.samplers import (
    conv_dot,
    conv_norm2,
    embedding_dot,
    embedding_norm2,
    embedding_preconditioned_norm2,
    gated_rmsnorm_stats,
    layernorm_stats,
    linear_dot,
    linear_norm2,
    linear_preconditioned_norm2,
    linear_preconditioned_stats,
    per_sample_param_grads,
    rmsnorm_stats,
    small_param_dot,
    small_param_norm2,
)

DT = torch.float64


def test_linear_samplers_match_autograd():
    torch.manual_seed(11)
    d_in, d_out = 6, 5
    boundaries = [0, 3, 8]
    a = torch.randn(8, d_in, dtype=DT)
    b = torch.randn(8, d_out, dtype=DT)
    rw = torch.randn(d_out, d_in, dtype=DT)
    rb = torch.randn(d_out, dtype=DT)
    ws = torch.rand(d_out, d_in, dtype=DT) + 0.2
    bs = torch.rand(d_out, dtype=DT) + 0.2

    want_dot, want_n2, want_pn2, want_pdot = [], [], [], []
    for s, e in zip(boundaries, boundaries[1:]):
        gw = b[s:e].T @ a[s:e]
        gb = b[s:e].sum(dim=0)
        want_dot.append(float((gw * rw).sum() + (gb * rb).sum()))
        want_n2.append(float(gw.square().sum() + gb.square().sum()))
        want_pn2.append(float((gw * ws).square().sum() + (gb * bs).square().sum()))
        want_pdot.append(float((gw * ws * rw).sum() + (gb * bs * rb).sum()))

    got_dot = linear_dot(a, b, rw, boundaries, ref_bias=rb, reference_row_tile=2)
    got_mat = linear_dot(a, b, rw, boundaries, ref_bias=rb, materialize=True)
    got_n2 = linear_norm2(a, b, boundaries, has_bias=True, tile_rows=2)
    got_pn2 = linear_preconditioned_norm2(
        a, b, boundaries, weight_scale=ws, bias_scale=bs, row_tile=2
    )
    got_pdot, got_pn2_comb = linear_preconditioned_stats(
        a,
        b,
        rw,
        boundaries,
        weight_scale=ws,
        ref_bias=rb,
        bias_scale=bs,
        row_tile=2,
    )

    torch.testing.assert_close(got_dot, torch.tensor(want_dot, dtype=DT))
    torch.testing.assert_close(got_mat, torch.tensor(want_dot, dtype=DT))
    torch.testing.assert_close(got_n2, torch.tensor(want_n2, dtype=DT))
    torch.testing.assert_close(got_pn2, torch.tensor(want_pn2, dtype=DT))
    torch.testing.assert_close(got_pdot, torch.tensor(want_pdot, dtype=DT))
    torch.testing.assert_close(got_pn2_comb, torch.tensor(want_pn2, dtype=DT))


def test_embedding_samplers_handle_repeated_tokens_and_padding():
    torch.manual_seed(12)
    vocab, dim = 6, 4
    boundaries = [0, 5, 9]
    idx = torch.tensor([1, 1, 0, 2, 1, 3, 3, 4, 0])
    b = torch.randn(9, dim, dtype=DT)
    ref = torch.randn(vocab, dim, dtype=DT)
    ws = torch.rand(vocab, dim, dtype=DT) + 0.5

    grads = []
    for s, e in zip(boundaries, boundaries[1:]):
        w = torch.zeros(vocab, dim, dtype=DT, requires_grad=True)
        F.embedding(idx[s:e], w, padding_idx=0).backward(b[s:e])
        assert w.grad is not None
        grads.append(w.grad.clone())

    torch.testing.assert_close(
        embedding_dot(idx, b, ref, boundaries, padding_idx=0),
        torch.tensor([float((g * ref).sum()) for g in grads], dtype=DT),
    )
    torch.testing.assert_close(
        embedding_norm2(idx, b, boundaries, padding_idx=0),
        torch.tensor([float(g.square().sum()) for g in grads], dtype=DT),
    )
    torch.testing.assert_close(
        embedding_preconditioned_norm2(idx, b, boundaries, weight_scale=ws, padding_idx=0),
        torch.tensor([float((g * ws).square().sum()) for g in grads], dtype=DT),
    )


def test_norm_and_gated_rmsnorm_samplers_match_autograd():
    torch.manual_seed(13)
    dim, boundaries, eps = 4, [0, 3, 7], 1e-6
    a = torch.randn(7, dim, dtype=DT)
    b = torch.randn(7, dim, dtype=DT)
    gate = torch.randn(7, dim, dtype=DT)
    rw = torch.randn(dim, dtype=DT)
    rb = torch.randn(dim, dtype=DT)

    ln_dot, ln_n2 = layernorm_stats(
        a, b, rw, boundaries, normalized_shape=(dim,), eps=1e-5, ref_bias=rb, compute_norm=True
    )
    want_ln_dot, want_ln_n2 = [], []
    for s, e in zip(boundaries, boundaries[1:]):
        ln = nn.LayerNorm(dim, eps=1e-5, dtype=DT)
        ln(a[s:e]).backward(b[s:e])
        assert ln.weight.grad is not None and ln.bias.grad is not None
        want_ln_dot.append(float((ln.weight.grad * rw).sum() + (ln.bias.grad * rb).sum()))
        want_ln_n2.append(float(ln.weight.grad.square().sum() + ln.bias.grad.square().sum()))
    torch.testing.assert_close(ln_dot, torch.tensor(want_ln_dot, dtype=DT))
    torch.testing.assert_close(ln_n2, torch.tensor(want_ln_n2, dtype=DT))

    gated_dot, gated_n2 = gated_rmsnorm_stats(
        a, b, gate, rw, boundaries, eps=eps, compute_norm=True
    )
    plain_dot, _ = rmsnorm_stats(a, b, rw, boundaries, eps=eps)
    assert abs(float(gated_dot[0]) - float(plain_dot[0])) > 1e-6

    want_g_dot, want_g_n2 = [], []
    for s, e in zip(boundaries, boundaries[1:]):
        w = torch.ones(dim, dtype=DT, requires_grad=True)
        x, g = a[s:e], gate[s:e]
        y = w * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)) * F.silu(g)
        y.backward(b[s:e])
        assert w.grad is not None
        want_g_dot.append(float((w.grad * rw).sum()))
        want_g_n2.append(float(w.grad.square().sum()))
    torch.testing.assert_close(gated_dot, torch.tensor(want_g_dot, dtype=DT))
    torch.testing.assert_close(gated_n2, torch.tensor(want_g_n2, dtype=DT))


def test_embedding_norms_handle_empty_samples_and_loss_scaling():
    indices = torch.tensor([0, 0, 1, 1, 2])
    backprop = torch.tensor([[1.0, 2.0]] * 5, dtype=DT)
    boundaries = [0, 0, 2, 5, 5]
    weight_scale = torch.tensor([[9.0, 9.0], [2.0, 3.0], [4.0, 5.0]], dtype=DT)
    options = {"padding_idx": 0, "scale": 2.0}
    torch.testing.assert_close(
        embedding_norm2(indices, backprop, boundaries, **options),
        torch.tensor([0.0, 0.0, 100.0, 0.0], dtype=DT),
    )
    torch.testing.assert_close(
        embedding_preconditioned_norm2(
            indices, backprop, boundaries, weight_scale=weight_scale, **options
        ),
        torch.tensor([0.0, 0.0, 1104.0, 0.0], dtype=DT),
    )
    torch.testing.assert_close(
        embedding_norm2(indices[:0], backprop[:0], [0, 0]),
        torch.zeros(1, dtype=DT),
    )
    with pytest.raises(ValueError, match="at least one segment"):
        embedding_norm2(indices[:0], backprop[:0], [0])


def test_depthwise_conv_and_small_param_samplers_match_autograd():
    torch.manual_seed(14)
    c, k = 4, 3
    a = torch.randn(3, c, 9, dtype=DT)
    b = torch.randn(3, c, 7, dtype=DT)
    rw = torch.randn(c, 1, k, dtype=DT)
    rb = torch.randn(c, dtype=DT)
    sizes = [1, 2]

    got_dot = conv_dot(a, b, rw, sizes, ref_bias=rb, groups=c)
    got_n2 = conv_norm2(a, b, (c, 1, k), sizes, has_bias=True, groups=c)
    want_dot, want_n2 = [], []
    off = 0
    for n in sizes:
        conv = nn.Conv1d(c, c, k, groups=c, dtype=DT)
        nn.init.zeros_(conv.weight)
        nn.init.zeros_(conv.bias)
        conv(a[off : off + n]).backward(b[off : off + n])
        assert conv.weight.grad is not None and conv.bias.grad is not None
        want_dot.append(float((conv.weight.grad * rw).sum() + (conv.bias.grad * rb).sum()))
        want_n2.append(float(conv.weight.grad.square().sum() + conv.bias.grad.square().sum()))
        off += n
    torch.testing.assert_close(got_dot, torch.tensor(want_dot, dtype=DT))
    torch.testing.assert_close(got_n2, torch.tensor(want_n2, dtype=DT))

    a_log = torch.randn(4, dtype=DT, requires_grad=True)
    dt_bias = torch.randn(4, dtype=DT, requires_grad=True)
    acts = [torch.randn(5, 4, dtype=DT) for _ in range(2)]
    refs = [torch.randn(4, dtype=DT), torch.randn(4, dtype=DT)]

    def sample_loss(i: int) -> torch.Tensor:
        return (-a_log.exp() * F.softplus(acts[i] + dt_bias)).sum()

    grads = per_sample_param_grads([a_log, dt_bias], sample_loss, 2)
    s_dot = small_param_dot(grads, refs)
    s_n2 = small_param_norm2(grads)
    for i in range(2):
        g_a, g_b = torch.autograd.grad(sample_loss(i), (a_log, dt_bias), retain_graph=True)
        assert float(s_dot[i]) == pytest.approx(float((g_a * refs[0]).sum() + (g_b * refs[1]).sum()))
        assert float(s_n2[i]) == pytest.approx(float(g_a.square().sum() + g_b.square().sum()))
