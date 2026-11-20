"""Per-sample gradient statistics for Conv1d, Conv2d, and Conv3d layers."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn.grad import conv1d_weight, conv2d_weight, conv3d_weight

from contrastive_is.engine.samplers.base import compute_dtype

_WEIGHT_GRAD = {1: conv1d_weight, 2: conv2d_weight, 3: conv3d_weight}


def _per_sample_conv_grads(
    activation: Tensor,
    backprop: Tensor,
    weight_shape: tuple[int, ...],
    sample_sizes: Sequence[int],
    *,
    stride: int | tuple[int, ...],
    padding: int | tuple[int, ...],
    dilation: int | tuple[int, ...],
    groups: int,
    scale: float,
) -> list[Tensor]:
    spatial = len(weight_shape) - 2
    if spatial not in _WEIGHT_GRAD:
        raise NotImplementedError(f"unsupported conv rank: {spatial}")
    fn = _WEIGHT_GRAD[spatial]

    dt = compute_dtype(activation, backprop)
    a, b = activation.to(dt), backprop.to(dt)
    if scale != 1.0:
        b = b * float(scale)
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"batch mismatch: {a.shape[0]} vs {b.shape[0]}")
    if sum(sample_sizes) != a.shape[0]:
        raise ValueError(
            f"sample_sizes sums to {sum(sample_sizes)} != batch size {a.shape[0]}"
        )

    grads: list[Tensor] = []
    offset = 0
    for n in sample_sizes:
        if n == 0:
            grads.append(torch.zeros(weight_shape, dtype=dt, device=a.device))
            continue
        sl = slice(offset, offset + n)
        grads.append(
            fn(
                a[sl],
                weight_shape,
                b[sl],
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        )
        offset += n
    return grads


@torch.no_grad()
def conv_dot(
    activation: Tensor,
    backprop: Tensor,
    ref_weight: Tensor,
    sample_sizes: Sequence[int],
    *,
    ref_bias: Tensor | None = None,
    stride: int | tuple[int, ...] = 1,
    padding: int | tuple[int, ...] = 0,
    dilation: int | tuple[int, ...] = 1,
    groups: int = 1,
    scale: float = 1.0,
) -> Tensor:
    """Compute per-sample ``<G_i, R>`` for a 1D/2D/3D convolution."""
    grads = _per_sample_conv_grads(
        activation,
        backprop,
        tuple(ref_weight.shape),
        sample_sizes,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        scale=scale,
    )
    out = torch.empty(len(sample_sizes), dtype=torch.float64, device=activation.device)
    rw = ref_weight.to(device=activation.device, dtype=torch.float64)
    for i, g in enumerate(grads):
        out[i] = (g.double() * rw).sum()

    if ref_bias is not None:
        dt = compute_dtype(activation, backprop)
        b = backprop.to(dt)
        if scale != 1.0:
            b = b * float(scale)
        rb = ref_bias.to(device=activation.device, dtype=torch.float64)
        offset = 0
        for i, n in enumerate(sample_sizes):
            if n == 0:
                continue
            chunk = b[offset : offset + n]
            gb = chunk.sum(dim=tuple(d for d in range(chunk.dim()) if d != 1))
            out[i] += (gb.double() * rb).sum()
            offset += n
    return out


@torch.no_grad()
def conv_norm2(
    activation: Tensor,
    backprop: Tensor,
    weight_shape: tuple[int, ...],
    sample_sizes: Sequence[int],
    *,
    weight_scale: Tensor | None = None,
    bias_scale: Tensor | None = None,
    has_bias: bool = False,
    stride: int | tuple[int, ...] = 1,
    padding: int | tuple[int, ...] = 0,
    dilation: int | tuple[int, ...] = 1,
    groups: int = 1,
    scale: float = 1.0,
) -> Tensor:
    """Compute per-sample ``||G_i||^2`` or ``||P(G_i)||^2`` for a convolution."""
    grads = _per_sample_conv_grads(
        activation,
        backprop,
        tuple(weight_shape),
        sample_sizes,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        scale=scale,
    )
    out = torch.empty(len(sample_sizes), dtype=torch.float64, device=activation.device)
    ws = (
        None
        if weight_scale is None
        else weight_scale.to(device=activation.device, dtype=torch.float64)
    )
    for i, g in enumerate(grads):
        v = g.double()
        if ws is not None:
            v = v * ws
        out[i] = v.square().sum()

    if has_bias or bias_scale is not None:
        dt = compute_dtype(activation, backprop)
        b = backprop.to(dt)
        if scale != 1.0:
            b = b * float(scale)
        bs = (
            None
            if bias_scale is None
            else bias_scale.to(device=activation.device, dtype=torch.float64)
        )
        offset = 0
        for i, n in enumerate(sample_sizes):
            if n == 0:
                continue
            chunk = b[offset : offset + n]
            gb = chunk.sum(dim=tuple(d for d in range(chunk.dim()) if d != 1)).double()
            if bs is not None:
                gb = gb * bs
            out[i] += gb.square().sum()
            offset += n
    return out
