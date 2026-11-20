"""Per-sample gradient statistics for LayerNorm, RMSNorm, and SiLU-gated RMSNorm."""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from contrastive_is.engine.samplers.base import compute_dtype, segment_reduce_features


def _stats(
    grad_w: Tensor,
    ref_weight: Tensor,
    *,
    grad_b: Tensor | None = None,
    ref_bias: Tensor | None = None,
    compute_norm: bool = False,
    weight_scale: Tensor | float = 1.0,
    bias_scale: Tensor | float | None = None,
) -> tuple[Tensor, Tensor | None]:
    rw = ref_weight.to(device=grad_w.device, dtype=grad_w.dtype)
    dot = (grad_w * rw).sum(dim=-1, dtype=torch.float64)
    ws = (
        weight_scale.to(device=grad_w.device, dtype=grad_w.dtype)
        if isinstance(weight_scale, Tensor)
        else weight_scale
    )
    norm2 = (
        (grad_w * ws).square().sum(dim=-1, dtype=torch.float64)
        if compute_norm
        else None
    )
    if grad_b is not None and ref_bias is not None:
        rb = ref_bias.to(device=grad_b.device, dtype=grad_b.dtype)
        dot = dot + (grad_b * rb).sum(dim=-1, dtype=torch.float64)
        if norm2 is not None:
            bs = (
                1.0
                if bias_scale is None
                else (
                    bias_scale.to(device=grad_b.device, dtype=grad_b.dtype)
                    if isinstance(bias_scale, Tensor)
                    else bias_scale
                )
            )
            norm2 = norm2 + (grad_b * bs).square().sum(dim=-1, dtype=torch.float64)
    return dot, norm2


@torch.no_grad()
def layernorm_stats(
    activation: Tensor,
    backprop: Tensor,
    ref_weight: Tensor,
    boundaries: Sequence[int],
    *,
    normalized_shape: tuple[int, ...],
    eps: float,
    ref_bias: Tensor | None = None,
    scale: float = 1.0,
    compute_norm: bool = False,
    weight_scale: Tensor | float = 1.0,
    bias_scale: Tensor | float | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Compute per-sample LayerNorm weight/bias dot and optional squared norm."""
    if len(normalized_shape) != 1:
        raise NotImplementedError(
            f"only one-dimensional LayerNorm is supported, got {normalized_shape}"
        )
    dt = compute_dtype(activation, backprop)
    a, b = activation.to(dt), backprop.to(dt)
    if scale != 1.0:
        b = b * float(scale)
    xhat = F.layer_norm(a, normalized_shape, eps=eps)
    grad_w = segment_reduce_features(b * xhat, boundaries)
    grad_b = segment_reduce_features(b, boundaries) if ref_bias is not None else None
    return _stats(
        grad_w,
        ref_weight,
        grad_b=grad_b,
        ref_bias=ref_bias,
        compute_norm=compute_norm,
        weight_scale=weight_scale,
        bias_scale=bias_scale,
    )


@torch.no_grad()
def rmsnorm_stats(
    activation: Tensor,
    backprop: Tensor,
    ref_weight: Tensor,
    boundaries: Sequence[int],
    *,
    eps: float,
    scale: float = 1.0,
    compute_norm: bool = False,
    weight_scale: Tensor | float = 1.0,
) -> tuple[Tensor, Tensor | None]:
    """Compute per-sample RMSNorm weight dot and optional squared norm."""
    dt = compute_dtype(activation, backprop)
    a, b = activation.to(dt), backprop.to(dt)
    if scale != 1.0:
        b = b * float(scale)
    xhat = a * torch.rsqrt(a.square().mean(dim=-1, keepdim=True) + eps)
    grad_w = segment_reduce_features(b * xhat, boundaries)
    return _stats(
        grad_w, ref_weight, compute_norm=compute_norm, weight_scale=weight_scale
    )


@torch.no_grad()
def gated_rmsnorm_stats(
    activation: Tensor,
    backprop: Tensor,
    gate: Tensor,
    ref_weight: Tensor,
    boundaries: Sequence[int],
    *,
    eps: float,
    scale: float = 1.0,
    compute_norm: bool = False,
    weight_scale: Tensor | float = 1.0,
) -> tuple[Tensor, Tensor | None]:
    """Compute per-sample SiLU-gated RMSNorm (``weight * xhat * silu(gate)``) stats."""
    dt = compute_dtype(activation, backprop, gate)
    a, b, g = activation.to(dt), backprop.to(dt), gate.to(dt)
    if scale != 1.0:
        b = b * float(scale)
    xhat = a * torch.rsqrt(a.square().mean(dim=-1, keepdim=True) + eps)
    grad_w = segment_reduce_features(b * xhat * F.silu(g), boundaries)
    return _stats(
        grad_w, ref_weight, compute_norm=compute_norm, weight_scale=weight_scale
    )
