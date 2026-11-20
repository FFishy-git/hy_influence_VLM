"""Set-level parameter coverage classification and assertions for Ghost scoring."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import torch.nn as nn


class Kind(str, Enum):
    """Supported module/parameter kinds with exact Ghost or autograd samplers."""

    LINEAR = "linear"
    EMBEDDING = "embedding"
    LAYERNORM = "layernorm"
    RMSNORM = "rmsnorm"
    GATED_RMSNORM = "gated_rmsnorm"
    GROUPED_EXPERT = "grouped_expert"
    FUSED_EXPERTS_3D = "fused_experts_3d"
    CONV = "conv"
    SMALL_PARAM = "small_param"
    LM_HEAD = "lm_head"


@dataclass
class CoverageReport:
    """Set-level account of parameter coverage across a model."""

    by_kind: dict[str, list[str]] = field(default_factory=dict)
    excluded_by_scope: list[str] = field(default_factory=list)
    frozen: list[str] = field(default_factory=list)
    shared_parameters: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)

    @property
    def n_covered(self) -> int:
        return sum(len(v) for v in self.by_kind.values())

    def summary(self) -> str:
        lines = [f"  {'kind':18s} {'params':>8s}"]
        for kind, names in sorted(self.by_kind.items()):
            lines.append(f"  {kind:18s} {len(names):8d}")
        lines.append(f"  {'-- covered':18s} {self.n_covered:8d}")
        lines.append(f"  {'excluded (scope)':18s} {len(self.excluded_by_scope):8d}")
        lines.append(f"  {'frozen':18s} {len(self.frozen):8d}")
        lines.append(f"  {'UNSUPPORTED':18s} {len(self.unsupported):8d}")
        return "\n".join(lines)


def _mro_names(module: nn.Module) -> set[str]:
    return {cls.__name__ for cls in type(module).__mro__}


def _has_fused_experts(module: nn.Module) -> bool:
    projections = (getattr(module, name, None) for name in ("gate_up_proj", "down_proj"))
    return all(isinstance(param, nn.Parameter) and param.ndim == 3 for param in projections)


def _is_rmsnorm(module: nn.Module, mro: set[str]) -> bool:
    native_rmsnorm = getattr(nn, "RMSNorm", None)
    if native_rmsnorm is not None and isinstance(module, native_rmsnorm):
        return True
    return any("RMSNorm" in name for name in mro) and (
        hasattr(module, "variance_epsilon") or hasattr(module, "eps")
    )


def classify_module(module: nn.Module, name: str = "") -> Kind | None:
    """Return the sampler :class:`Kind` for a module owning direct parameters."""
    mro = _mro_names(module)

    if "ChunkWiseLinear" in mro:
        return Kind.LM_HEAD
    if "GroupedLinear" in mro:
        return Kind.GROUPED_EXPERT
    if _has_fused_experts(module):
        return Kind.FUSED_EXPERTS_3D
    for module_type, kind in (
        (nn.Linear, Kind.LINEAR),
        (nn.Embedding, Kind.EMBEDDING),
        (nn.LayerNorm, Kind.LAYERNORM),
    ):
        if isinstance(module, module_type):
            return kind
    if "MoeRMSNormGated" in mro or "RMSNormGated" in mro:
        return Kind.GATED_RMSNORM
    if _is_rmsnorm(module, mro):
        return Kind.RMSNORM
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        return Kind.CONV
    if "GatedDeltaNet" in mro or "MoEGate" in mro:
        return Kind.SMALL_PARAM
    return None


def build_coverage(
    model: nn.Module,
    *,
    in_scope: Callable[[str], bool],
    expected_frozen: Callable[[str], bool] | None = None,
    allow_shared_parameters: bool = False,
) -> CoverageReport:
    """Classify every trainable parameter in ``model`` and detect omissions."""
    report = CoverageReport()
    claimed: dict[int, str] = {}

    for mod_name, module in model.named_modules():
        direct = [
            (n, p)
            for n, p in module.named_parameters(recurse=False)
            if p is not None
        ]
        if not direct:
            continue
        kind = classify_module(module, mod_name)
        for pname, param in direct:
            full = f"{mod_name}.{pname}" if mod_name else pname
            if id(param) in claimed:
                report.shared_parameters.append(
                    f"{full} (shares storage with {claimed[id(param)]})"
                )
                if not allow_shared_parameters and param.requires_grad and in_scope(full):
                    report.unsupported.append(
                        f"{full}  (tied/shared parameter with {claimed[id(param)]}; "
                        "call untie_shared_parameters(model) before Ghost scoring)"
                    )
                continue
            if not param.requires_grad:
                report.frozen.append(full)
                claimed[id(param)] = full
                continue
            if not in_scope(full):
                report.excluded_by_scope.append(full)
                claimed[id(param)] = full
                continue
            if kind is None:
                report.unsupported.append(
                    f"{full}  (module type {type(module).__name__})"
                )
            else:
                report.by_kind.setdefault(kind.value, []).append(full)
            claimed[id(param)] = full

    for full, param in model.named_parameters():
        if id(param) not in claimed and param.requires_grad and in_scope(full):
            report.unsupported.append(f"{full}  (no owning module)")

    if expected_frozen is not None:
        for full in report.frozen:
            if not expected_frozen(full):
                report.unsupported.append(
                    f"{full}  (frozen but profile expects it to train)"
                )
    return report


def assert_coverage(report: CoverageReport) -> None:
    """Raise ``RuntimeError`` if any in-scope trainable parameter lacks a sampler."""
    if report.unsupported:
        raise RuntimeError(
            f"{len(report.unsupported)} trainable parameter(s) have no sampler:\n  "
            + "\n  ".join(report.unsupported[:20])
        )
