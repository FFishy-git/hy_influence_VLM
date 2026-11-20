"""Influence score by definition using per-sample torch.autograd.grad.

Computes exact per-sample preconditioned inner products and cosine similarities::

    g_i     = d(loss_i) / d(theta)
    P(g)    = g / (sqrt(v_hat) + eps)       (AdamW) or g (SGD)
    score_i = <P(g_i), q>
    cos_i   = <P(g_i), q> / (||P(g_i)|| * ||q||)

Because this materializes full parameter-shaped gradients one sample at a time,
it shares no hook or reassociation code with the Ghost collector and serves as
an independent numerical correctness gate.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass
class OracleResult:
    """Per-sample influence statistics and per-parameter inner-product terms."""

    score: Tensor
    gamma_norm: Tensor
    cosine: Tensor
    q_norm: float
    per_param: dict[str, Tensor] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.score.numel())


def preconditioner_from_v(
    v: Mapping[str, Tensor],
    eps: float,
    *,
    beta2: float | None = None,
    step: int | Mapping[str, int] | None = None,
) -> dict[str, Tensor]:
    """Compute AdamW coordinate scales ``1 / (sqrt(v_hat) + eps)``.

    Placement is ``sqrt(v_hat) + eps`` (not ``sqrt(v_hat + eps)``), matching
    PyTorch's ``AdamW`` denominator. When ``beta2`` and ``step`` are provided,
    bias correction ``v_hat = v / (1 - beta2 ** step)`` is applied first.
    """
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    scales: dict[str, Tensor] = {}
    for key, moment in v.items():
        val = moment.double()
        if beta2 is not None and step is not None:
            param_step = step[key] if isinstance(step, Mapping) else step
            if param_step < 1:
                raise ValueError(f"optimizer step for {key} must be >= 1, got {param_step}")
            correction = 1.0 - (beta2**param_step)
            val = val / correction
        scales[key] = 1.0 / (val.sqrt() + eps)
    return scales


@torch.enable_grad()
def per_sample_gradients(
    params: Mapping[str, Tensor],
    sample_loss: Callable[[int], Tensor],
    num_samples: int,
) -> list[dict[str, Tensor]]:
    """Differentiate each sample's scalar loss independently w.r.t. ``params``."""
    names = list(params)
    tensors = [params[n] for n in names]
    for name, param in zip(names, tensors, strict=True):
        if not param.requires_grad:
            raise ValueError(f"{name} does not require grad")

    out: list[dict[str, Tensor]] = []
    for i in range(num_samples):
        grads = torch.autograd.grad(
            sample_loss(i), tuple(tensors), allow_unused=True, retain_graph=True
        )
        out.append(
            {
                name: (torch.zeros_like(param) if g is None else g.detach())
                for name, g, param in zip(names, grads, tensors, strict=True)
            }
        )
    return out


@torch.no_grad()
def influence(
    grads: Sequence[Mapping[str, Tensor]],
    q: Mapping[str, Tensor],
    *,
    precond: Mapping[str, Tensor] | None = None,
    scale: float = 1.0,
) -> OracleResult:
    """Compute exact per-sample preconditioned dot products, norms, and cosines."""
    if not grads:
        raise ValueError("no samples")
    shared = [k for k in grads[0] if k in q]
    if not shared:
        raise ValueError("gradients and q share no parameter names")

    q_norm_sq = sum(float(q[k].double().square().sum()) for k in shared)
    q_norm = q_norm_sq**0.5

    n = len(grads)
    score = torch.zeros(n, dtype=torch.float64)
    gamma_norm_sq = torch.zeros(n, dtype=torch.float64)
    per_param: dict[str, Tensor] = {k: torch.zeros(n, dtype=torch.float64) for k in shared}

    for i, g in enumerate(grads):
        for k in shared:
            gi = g[k].double() * scale
            if precond is not None:
                gi = gi * precond[k].to(device=gi.device, dtype=torch.float64)
            contribution = float(
                (gi * q[k].to(device=gi.device, dtype=torch.float64)).sum().item()
            )
            score[i] += contribution
            per_param[k][i] = contribution
            gamma_norm_sq[i] += float(gi.square().sum().item())

    gamma_norm = gamma_norm_sq.sqrt()
    denom = gamma_norm * q_norm
    cosine = torch.where(denom > 0, score / denom, torch.zeros_like(score))
    return OracleResult(
        score=score,
        gamma_norm=gamma_norm,
        cosine=cosine,
        q_norm=q_norm,
        per_param=per_param,
    )


@torch.no_grad()
def reference_gradient(
    grads: Sequence[Mapping[str, Tensor]],
    *,
    scale: float = 1.0,
) -> dict[str, Tensor]:
    """Compute the mean gradient over a reference sample set."""
    if not grads:
        raise ValueError("no reference samples")
    out = {k: torch.zeros_like(v, dtype=torch.float64) for k, v in grads[0].items()}
    for g in grads:
        for k, v in g.items():
            out[k] += v.double()
    for k in out:
        out[k] *= scale / len(grads)
    return out


def max_relative_error(got: Tensor, want: Tensor) -> float:
    """Return ``max_i |got_i - want_i| / max(|want_i|, eps_tiny)``."""
    got_d, want_d = got.double(), want.double()
    denom = want_d.abs().clamp_min(torch.finfo(torch.float64).tiny)
    return float(((got_d - want_d).abs() / denom).max())


def rank_agreement(got: Tensor, want: Tensor) -> dict[str, float]:
    """Compute Spearman rank correlation, sign agreement, and top/bottom overlap."""
    n = got.numel()
    gr = got.double().argsort().argsort().double()
    wr = want.double().argsort().argsort().double()
    gr_c, wr_c = gr - gr.mean(), wr - wr.mean()
    denom = (gr_c.square().sum().sqrt() * wr_c.square().sum().sqrt()).clamp_min(1e-300)
    spearman = float((gr_c * wr_c).sum() / denom)

    k = max(1, min(int(n) // 2, 50))
    top_got = set(got.double().topk(k).indices.tolist())
    top_want = set(want.double().topk(k).indices.tolist())
    bot_got = set((-got.double()).topk(k).indices.tolist())
    bot_want = set((-want.double()).topk(k).indices.tolist())
    return {
        "spearman": spearman,
        "sign_agreement": float((got.sign() == want.sign()).double().mean()),
        "top_overlap": len(top_got & top_want) / k,
        "bottom_overlap": len(bot_got & bot_want) / k,
    }
