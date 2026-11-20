"""Per-sample gradient statistics for ``nn.Embedding``."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from contrastive_is.engine.samplers.base import (
    compute_dtype,
    flatten_rows,
    segment_sum,
    validate_boundaries,
)


def _prepare(
    indices: Tensor,
    backprop: Tensor,
    boundaries: Sequence[int],
    scale: float,
    padding_idx: int | None,
) -> tuple[Tensor, Tensor]:
    dt = compute_dtype(backprop)
    idx = indices.reshape(-1).long()
    b = flatten_rows(backprop).to(dt)
    if idx.numel() != b.shape[0]:
        raise ValueError(f"index/backprop row mismatch: {idx.shape} vs {b.shape}")
    validate_boundaries(boundaries, idx.numel())
    if scale != 1.0:
        b = b * float(scale)
    if padding_idx is not None:
        b = b.masked_fill((idx == padding_idx).unsqueeze(-1).to(b.device), 0)
    return idx, b


@torch.no_grad()
def embedding_dot(
    indices: Tensor,
    backprop: Tensor,
    ref_weight: Tensor,
    boundaries: Sequence[int],
    *,
    padding_idx: int | None = None,
    scale: float = 1.0,
) -> Tensor:
    """Compute per-sample ``<G_i, R>`` for an embedding table."""
    idx, b = _prepare(indices, backprop, boundaries, scale, padding_idx)
    ref = ref_weight.to(b.dtype)
    selected = ref[idx] if ref.device == b.device else ref[idx.cpu()].to(b.device)
    per_token = (b * selected).sum(dim=-1, dtype=torch.float64)
    del selected
    return segment_sum(per_token, boundaries)


@torch.no_grad()
def embedding_norm2(
    indices: Tensor,
    backprop: Tensor,
    boundaries: Sequence[int],
    *,
    padding_idx: int | None = None,
    scale: float = 1.0,
) -> Tensor:
    """Compute per-sample ``||G_i||^2``, summing repeated token IDs before squaring."""
    idx, b = _prepare(indices, backprop, boundaries, scale, padding_idx)
    out = torch.empty(len(boundaries) - 1, dtype=torch.float64, device=b.device)
    for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        if end == start:
            out[i] = 0.0
            continue
        sample_idx, sample_b = idx[start:end], b[start:end]
        unique, inverse = torch.unique(sample_idx, return_inverse=True)
        aggregate = torch.zeros(
            (unique.numel(), sample_b.shape[-1]), dtype=b.dtype, device=b.device
        )
        aggregate.index_add_(0, inverse.to(b.device), sample_b)
        out[i] = aggregate.square().sum(dtype=torch.float64)
    return out


@torch.no_grad()
def embedding_preconditioned_norm2(
    indices: Tensor,
    backprop: Tensor,
    boundaries: Sequence[int],
    *,
    weight_scale: Tensor,
    padding_idx: int | None = None,
    scale: float = 1.0,
) -> Tensor:
    """Compute per-sample ``||P(G_i)||^2`` for an embedding table."""
    idx, b = _prepare(indices, backprop, boundaries, scale, padding_idx)
    ws = weight_scale.to(b.dtype)
    out = torch.empty(len(boundaries) - 1, dtype=torch.float64, device=b.device)
    for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        if end == start:
            out[i] = 0.0
            continue
        sample_idx, sample_b = idx[start:end], b[start:end]
        unique, inverse = torch.unique(sample_idx, return_inverse=True)
        aggregate = torch.zeros(
            (unique.numel(), sample_b.shape[-1]), dtype=b.dtype, device=b.device
        )
        aggregate.index_add_(0, inverse.to(b.device), sample_b)
        rows = ws[unique] if ws.device == b.device else ws[unique.cpu()].to(b.device)
        out[i] = (aggregate * rows).square().sum(dtype=torch.float64)
    return out
