"""Per-sample autograd statistics for nonlinear small parameters (e.g. GDN A_log/dt_bias)."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor


@torch.enable_grad()
def per_sample_param_grads(
    params: Sequence[Tensor],
    sample_losses: Callable[[int], Tensor],
    num_samples: int,
) -> list[list[Tensor]]:
    """Compute ``grads[sample][param]`` via direct ``torch.autograd.grad``."""
    for p in params:
        if not p.requires_grad:
            raise ValueError(
                "per_sample_param_grads requires requires_grad=True parameters"
            )
    out: list[list[Tensor]] = []
    for i in range(num_samples):
        loss = sample_losses(i)
        grads = torch.autograd.grad(
            loss, tuple(params), allow_unused=True, retain_graph=True
        )
        out.append(
            [
                torch.zeros_like(p) if g is None else g.detach()
                for g, p in zip(grads, params, strict=True)
            ]
        )
    return out


@torch.no_grad()
def small_param_dot(
    grads: Sequence[Sequence[Tensor]],
    refs: Sequence[Tensor],
    *,
    scale: float = 1.0,
) -> Tensor:
    """Compute per-sample ``<G_i, R>`` summed over the supplied small parameters."""
    device = grads[0][0].device if grads and grads[0] else torch.device("cpu")
    out = torch.zeros(len(grads), dtype=torch.float64, device=device)
    for i, per_param in enumerate(grads):
        if len(per_param) != len(refs):
            raise ValueError(
                f"sample {i} has {len(per_param)} gradients vs {len(refs)} references"
            )
        total = torch.zeros((), dtype=torch.float64, device=device)
        for g, r in zip(per_param, refs, strict=True):
            if g.shape != r.shape:
                raise ValueError(
                    f"gradient {tuple(g.shape)} vs reference {tuple(r.shape)}"
                )
            total = total + (
                g.double() * r.to(device=device, dtype=torch.float64)
            ).sum()
        out[i] = total * scale
    return out


@torch.no_grad()
def small_param_norm2(
    grads: Sequence[Sequence[Tensor]],
    *,
    scales: Sequence[Tensor | None] | None = None,
    scale: float = 1.0,
) -> Tensor:
    """Compute per-sample ``||P(G_i)||^2`` summed over the supplied small parameters."""
    device = grads[0][0].device if grads and grads[0] else torch.device("cpu")
    out = torch.zeros(len(grads), dtype=torch.float64, device=device)
    for i, per_param in enumerate(grads):
        total = torch.zeros((), dtype=torch.float64, device=device)
        for j, g in enumerate(per_param):
            v = g.double() * scale
            if scales is not None and scales[j] is not None:
                v = v * scales[j].to(device=device, dtype=torch.float64)  # type: ignore[union-attr]
            total = total + v.square().sum()
        out[i] = total
    return out
