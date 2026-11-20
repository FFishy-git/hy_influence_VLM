"""Per-sample Ghost gradient statistics for ``nn.Linear``.

Uses the reassociation identity ``<D_i^T X_i, R_W> = sum_t ((D_i R_W) * X_i)[t, :]``
for inner products, two-dimensional token Gram tiling for unpreconditioned norms,
and output-row tiling for AdamW preconditioned norms and combined statistics.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from contrastive_is.engine.samplers.base import (
    can_use_tensorcore_wgrad,
    compute_dtype,
    flatten_rows,
    prepare_ab,
    segment_sum,
    validate_boundaries,
    weight_gradient,
)
from contrastive_is.engine.samplers.reductions import paired_stats


@torch.no_grad()
def linear_dot(
    activation: Tensor,
    backprop: Tensor,
    ref_weight: Tensor,
    boundaries: Sequence[int],
    *,
    ref_bias: Tensor | None = None,
    scale: float = 1.0,
    reference_row_tile: int = 4096,
    materialize: bool = False,
) -> Tensor:
    """Compute per-sample ``<G_i, R>`` for a linear layer without materializing ``G_i``."""
    a, b = prepare_ab(activation, backprop, boundaries, scale)
    rw = ref_weight.to(a.dtype)

    if materialize:
        out = torch.empty(len(boundaries) - 1, dtype=torch.float64, device=a.device)
        for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            grad_w = b[start:end].T @ a[start:end]
            out[i] = torch.dot(
                grad_w.reshape(-1).double(),
                rw.to(a.device).reshape(-1).double(),
            )
        if ref_bias is not None:
            rb = ref_bias.to(a.dtype).to(a.device)
            for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
                out[i] += (b[start:end].sum(dim=0) * rb).sum(dtype=torch.float64)
        return out

    if rw.device == a.device:
        token_dot = ((b @ rw) * a).sum(dim=-1, dtype=torch.float64)
    else:
        token_dot = torch.zeros(a.shape[0], dtype=torch.float64, device=a.device)
        for start in range(0, rw.shape[0], reference_row_tile):
            stop = min(start + reference_row_tile, rw.shape[0])
            tile = rw[start:stop].to(a.device)
            token_dot.add_(
                ((b[:, start:stop] @ tile) * a).sum(dim=-1, dtype=torch.float64)
            )
            del tile

    out = segment_sum(token_dot, boundaries)
    if ref_bias is not None:
        rb = ref_bias.to(a.dtype).to(a.device)
        for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            out[i] += (b[start:end].sum(dim=0) * rb).sum(dtype=torch.float64)
    return out


@torch.no_grad()
def linear_norm2(
    activation: Tensor,
    backprop: Tensor,
    boundaries: Sequence[int],
    *,
    has_bias: bool,
    scale: float = 1.0,
    tile_rows: int = 256,
) -> Tensor:
    """Compute per-sample ``||G_i||^2`` via 2-D tiled token Gram matrices."""
    a, b = prepare_ab(activation, backprop, boundaries, scale)
    out = torch.zeros(len(boundaries) - 1, dtype=torch.float64, device=a.device)
    for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        ai, bi = a[start:end], b[start:end]
        value = torch.zeros((), dtype=torch.float64, device=a.device)
        for left in range(0, end - start, tile_rows):
            a_left, b_left = ai[left : left + tile_rows], bi[left : left + tile_rows]
            for right in range(0, end - start, tile_rows):
                a_right = ai[right : right + tile_rows]
                b_right = bi[right : right + tile_rows]
                value = value + ((a_left @ a_right.T) * (b_left @ b_right.T)).sum(
                    dtype=torch.float64
                )
        if has_bias:
            value = value + bi.sum(dim=0).square().sum(dtype=torch.float64)
        out[i] = value
    return out


@torch.no_grad()
def linear_preconditioned_norm2(
    activation: Tensor,
    backprop: Tensor,
    boundaries: Sequence[int],
    *,
    weight_scale: Tensor,
    bias_scale: Tensor | None = None,
    scale: float = 1.0,
    row_tile: int = 512,
) -> Tensor:
    """Compute per-sample ``||P(G_i)||^2`` one output-row tile at a time."""
    a, b = prepare_ab(activation, backprop, boundaries, scale)
    ws = weight_scale.to(a.dtype).to(a.device)
    if ws.shape != (b.shape[-1], a.shape[-1]):
        raise ValueError(
            f"weight_scale must be ({b.shape[-1]}, {a.shape[-1]}), got {tuple(ws.shape)}"
        )

    out = torch.zeros(len(boundaries) - 1, dtype=torch.float64, device=a.device)
    for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        ai, bi = a[start:end], b[start:end]
        value = torch.zeros((), dtype=torch.float64, device=a.device)
        for row in range(0, bi.shape[-1], row_tile):
            stop = min(row + row_tile, bi.shape[-1])
            grad_tile = bi[:, row:stop].T @ ai
            value = value + (grad_tile * ws[row:stop]).square().sum(dtype=torch.float64)
            del grad_tile
        if bias_scale is not None:
            bs = bias_scale.to(a.dtype).to(a.device)
            value = value + (bi.sum(dim=0) * bs).square().sum(dtype=torch.float64)
        out[i] = value
    return out


@torch.no_grad()
def linear_preconditioned_stats(
    activation: Tensor,
    backprop: Tensor,
    ref_weight: Tensor,
    boundaries: Sequence[int],
    *,
    weight_scale: Tensor,
    ref_bias: Tensor | None = None,
    bias_scale: Tensor | None = None,
    scale: float = 1.0,
    row_tile: int = 512,
    gradient_dtype: torch.dtype | None = None,
    bias_gradient_dtype: torch.dtype | None = None,
    tensorcore: bool = False,
    fused_reductions: bool = False,
    pad_wgrad_rows: bool = False,
) -> tuple[Tensor, Tensor]:
    """Share each output-row weight-gradient tile between AdamW dot and squared norm."""
    if row_tile < 1:
        raise ValueError("row_tile must be positive")
    dtype = compute_dtype(activation, backprop)
    if tensorcore and can_use_tensorcore_wgrad(activation, backprop, scale):
        a, b = flatten_rows(activation), flatten_rows(backprop)
        validate_boundaries(boundaries, a.shape[0])
        if a.shape[0] != b.shape[0]:
            raise ValueError("activation/backprop row mismatch")
    else:
        a, b = prepare_ab(activation, backprop, boundaries, scale)
    expected = (b.shape[-1], a.shape[-1])
    if tuple(weight_scale.shape) != expected or tuple(ref_weight.shape) != expected:
        raise ValueError(f"reference and weight_scale must have shape {expected}")
    if (ref_bias is None) != (bias_scale is None):
        raise ValueError("ref_bias and bias_scale must be provided together")

    dot = torch.zeros(len(boundaries) - 1, dtype=torch.float64, device=a.device)
    norm = torch.zeros_like(dot)
    for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        ai, bi = a[start:end], b[start:end]
        if end == start:
            continue
        for row in range(0, b.shape[-1], row_tile):
            stop = min(row + row_tile, b.shape[-1])
            gradient = weight_gradient(bi[:, row:stop], ai, pad_rows=pad_wgrad_rows)
            if gradient_dtype is not None:
                gradient = gradient.to(gradient_dtype).to(dtype)
            gradient = gradient * weight_scale[row:stop].to(device=a.device, dtype=dtype)
            reference = ref_weight[row:stop].to(device=a.device, dtype=dtype)
            d, n = paired_stats(gradient, reference, fused=fused_reductions)
            dot[i] += d[0]
            norm[i] += n[0]
        if ref_bias is not None and bias_scale is not None:
            gradient = bi.sum(dim=0, dtype=dtype)
            if bias_gradient_dtype is not None:
                gradient = gradient.to(bias_gradient_dtype).to(dtype)
            gradient = gradient * bias_scale.to(device=a.device, dtype=dtype)
            dot[i] += (gradient.double() * ref_bias.to(a.device).double()).sum()
            norm[i] += gradient.double().square().sum()
    return dot, norm
