"""Paired dot/norm reductions in FP64 without materializing full FP64 tensor copies."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor


@torch.no_grad()
def native_parameter_stats(
    gradient: Tensor,
    reference: Any,
    scale: Any = None,
    *,
    tile_elements: int = 1 << 22,
    fused: bool = False,
) -> tuple[Tensor, Tensor]:
    """Compute FP64 ``(<P(g), q>, ||P(g)||^2)`` over native autograd with bounded tiles."""
    if gradient.shape != reference.shape or (
        scale is not None and scale.shape != gradient.shape
    ):
        raise ValueError("native oracle requires matching parameter shapes")
    if tile_elements < 1:
        raise ValueError("native oracle tile size must be positive")
    from torch.distributed.tensor import DTensor, Shard

    from contrastive_is.engine.reference_storage import CPUReferenceShard

    g = gradient.reshape(-1)
    dot = torch.zeros((), device=g.device, dtype=torch.float64)
    norm = torch.zeros_like(dot)
    dtype = torch.float64 if g.dtype == torch.float64 else torch.float32

    def accumulate(start: int, stop: int, q_tile: Tensor, s_tile: Tensor | None) -> None:
        value = g[start:stop].to(dtype)
        if s_tile is not None:
            value = value * s_tile.to(device=g.device, dtype=dtype)
        if fused:
            d, n = paired_stats(value, q_tile.to(device=g.device, dtype=dtype), fused=True)
            dot.add_(d[0])
            norm.add_(n[0])
            return
        value_d = value.double()
        dot.add_((value_d * q_tile.to(device=g.device, dtype=torch.float64)).sum())
        norm.add_(value_d.square().sum())

    if isinstance(reference, (DTensor, CPUReferenceShard)):
        import torch.distributed as dist

        mesh = reference.device_mesh
        if (
            mesh.ndim != 1
            or reference.placements != (Shard(0),)
            or (
                scale is not None
                and (
                    not isinstance(scale, DTensor)
                    or scale.device_mesh != mesh
                    or scale.placements != reference.placements
                )
            )
        ):
            return native_parameter_stats(
                gradient,
                reference.full_tensor(),
                scale.full_tensor() if isinstance(scale, DTensor) else scale,
                tile_elements=tile_elements,
                fused=fused,
            )
        q_local = reference.to_local().reshape(-1)
        s_local = scale.to_local().reshape(-1) if scale is not None else None
        ranks = dist.get_process_group_ranks(mesh.get_group())
        rows_per_shard = (reference.shape[0] + len(ranks) - 1) // len(ranks)
        row_elements = math.prod(reference.shape[1:])
        q_buffer = torch.empty(
            min(tile_elements, g.numel()), device=g.device, dtype=reference.dtype
        )
        s_buffer = torch.empty_like(q_buffer) if scale is not None else None
        for owner, global_rank in enumerate(ranks):
            offset = min(owner * rows_per_shard, reference.shape[0]) * row_elements
            length = (
                min(rows_per_shard, max(0, reference.shape[0] - owner * rows_per_shard))
                * row_elements
            )
            for start in range(0, length, tile_elements):
                count = min(tile_elements, length - start)
                q_buf = q_buffer[:count]
                s_buf = s_buffer[:count] if s_buffer is not None else None
                if dist.get_rank() == global_rank:
                    q_buf.copy_(q_local[start : start + count])
                    if s_buf is not None and s_local is not None:
                        s_buf.copy_(s_local[start : start + count])
                dist.broadcast(q_buf, src=global_rank, group=mesh.get_group())
                if s_buf is not None:
                    dist.broadcast(s_buf, src=global_rank, group=mesh.get_group())
                accumulate(offset + start, offset + start + count, q_buf, s_buf)
    else:
        q = reference.reshape(-1)
        s = scale.reshape(-1) if scale is not None else None
        for start in range(0, g.numel(), tile_elements):
            stop = min(start + tile_elements, g.numel())
            accumulate(
                start, stop, q[start:stop], s[start:stop] if s is not None else None
            )
    return dot, norm


def paired_stats(
    gradient: Tensor, reference: Tensor, *, groups: int = 1, fused: bool = False
) -> tuple[Tensor, Tensor]:
    """Compute grouped ``(<g, q>, ||g||^2)`` in FP64 (with optional Triton kernel)."""
    if groups < 1 or gradient.shape != reference.shape or gradient.numel() % groups:
        raise ValueError("paired statistics require matching shapes and groups")
    if (
        fused
        and gradient.is_cuda
        and reference.is_cuda
        and gradient.device == reference.device
        and gradient.dtype == reference.dtype == torch.float32
        and gradient.numel()
    ):
        return _fused(gradient, reference, groups)
    g = gradient.reshape(groups, -1).double()
    q = reference.reshape(groups, -1).to(device=gradient.device, dtype=torch.float64)
    return (g * q).sum(dim=1), g.square().sum(dim=1)


def _fused(gradient: Tensor, reference: Tensor, groups: int) -> tuple[Tensor, Tensor]:
    from contrastive_is.engine.samplers.reductions_triton import launch

    return launch(gradient.contiguous(), reference.contiguous(), groups)
