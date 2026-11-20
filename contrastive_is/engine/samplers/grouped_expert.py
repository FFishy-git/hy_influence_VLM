"""Reference per-sample gradient statistics for fused MoE experts (``GroupedLinear``)."""
from __future__ import annotations

import torch
from torch import Tensor

from contrastive_is.engine.samplers.base import compute_dtype, flatten_rows


def _check(
    activation: Tensor,
    backprop: Tensor,
    row_sample_ids: Tensor,
    tokens_per_expert: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    dt = compute_dtype(activation, backprop)
    a = flatten_rows(activation).to(dt)
    b = flatten_rows(backprop).to(dt)
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"activation/backprop row mismatch: {a.shape} vs {b.shape}")
    ids = row_sample_ids.reshape(-1).long().to(a.device)
    if ids.numel() != a.shape[0]:
        raise ValueError(
            f"row_sample_ids has {ids.numel()} entries vs {a.shape[0]} rows"
        )
    counts = tokens_per_expert.reshape(-1).long().cpu()
    total = int(counts.sum().item())
    if total != a.shape[0]:
        raise ValueError(
            f"tokens_per_expert sums to {total} vs {a.shape[0]} rows"
        )
    return a, b, counts


@torch.no_grad()
def grouped_expert_dot(
    activation: Tensor,
    backprop: Tensor,
    ref_weight: Tensor,
    *,
    row_sample_ids: Tensor,
    tokens_per_expert: Tensor,
    num_samples: int,
    scale: float = 1.0,
) -> Tensor:
    """Compute per-sample ``<G_i, R>`` summed over all visited experts."""
    a, b, counts = _check(activation, backprop, row_sample_ids, tokens_per_expert)
    ids = row_sample_ids.reshape(-1).long().to(a.device)
    if scale != 1.0:
        b = b * float(scale)
    n_experts = counts.numel()
    d_out, d_in = b.shape[-1], a.shape[-1]

    rw = ref_weight.to(a.dtype)
    if rw.dim() == 2:
        rw = rw.view(n_experts, d_out, d_in)
    if rw.shape != (n_experts, d_out, d_in):
        raise ValueError(
            f"ref_weight must be ({n_experts}, {d_out}, {d_in}), got {tuple(rw.shape)}"
        )

    out = torch.zeros(num_samples, dtype=torch.float64, device=a.device)
    offset = 0
    for e in range(n_experts):
        n = int(counts[e].item())
        if n == 0:
            continue
        sl = slice(offset, offset + n)
        tile = rw[e].to(a.device) if rw.device != a.device else rw[e]
        token_dot = ((b[sl] @ tile) * a[sl]).sum(dim=-1, dtype=torch.float64)
        out.index_add_(0, ids[sl], token_dot)
        offset += n
    return out


@torch.no_grad()
def grouped_expert_norm2(
    activation: Tensor,
    backprop: Tensor,
    *,
    row_sample_ids: Tensor,
    tokens_per_expert: Tensor,
    num_samples: int,
    scale: float = 1.0,
) -> Tensor:
    """Compute per-sample ``||G_i||^2`` across all experts via per-(expert, sample) Gram."""
    a, b, counts = _check(activation, backprop, row_sample_ids, tokens_per_expert)
    ids = row_sample_ids.reshape(-1).long().to(a.device)
    if scale != 1.0:
        b = b * float(scale)

    out = torch.zeros(num_samples, dtype=torch.float64, device=a.device)
    offset = 0
    for e in range(counts.numel()):
        n = int(counts[e].item())
        if n == 0:
            continue
        sl = slice(offset, offset + n)
        a_e, b_e, ids_e = a[sl], b[sl], ids[sl]
        for sample in torch.unique(ids_e).tolist():
            m = ids_e == sample
            ai, bi = a_e[m], b_e[m]
            gram = (ai @ ai.T) * (bi @ bi.T)
            out[sample] += gram.sum(dtype=torch.float64)
        offset += n
    return out


@torch.no_grad()
def grouped_expert_preconditioned_norm2(
    activation: Tensor,
    backprop: Tensor,
    *,
    weight_scale: Tensor,
    row_sample_ids: Tensor,
    tokens_per_expert: Tensor,
    num_samples: int,
    scale: float = 1.0,
    row_tile: int = 512,
) -> Tensor:
    """Compute per-sample ``||P(G_i)||^2`` tiled over output rows per (expert, sample)."""
    a, b, counts = _check(activation, backprop, row_sample_ids, tokens_per_expert)
    ids = row_sample_ids.reshape(-1).long().to(a.device)
    if scale != 1.0:
        b = b * float(scale)

    n_experts = counts.numel()
    d_out, d_in = b.shape[-1], a.shape[-1]
    ws = weight_scale.to(a.dtype).to(a.device)
    if ws.dim() == 2:
        ws = ws.view(n_experts, d_out, d_in)

    out = torch.zeros(num_samples, dtype=torch.float64, device=a.device)
    offset = 0
    for e in range(n_experts):
        n = int(counts[e].item())
        if n == 0:
            continue
        sl = slice(offset, offset + n)
        a_e, b_e, ids_e = a[sl], b[sl], ids[sl]
        for sample in torch.unique(ids_e).tolist():
            m = ids_e == sample
            ai, bi = a_e[m], b_e[m]
            value = torch.zeros((), dtype=torch.float64, device=a.device)
            for row in range(0, d_out, row_tile):
                stop = min(row + row_tile, d_out)
                grad_tile = bi[:, row:stop].T @ ai
                value = value + (grad_tile * ws[e, row:stop]).square().sum(
                    dtype=torch.float64
                )
                del grad_tile
            out[sample] += value
        offset += n
    return out
