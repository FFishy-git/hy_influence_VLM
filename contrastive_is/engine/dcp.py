"""Checkpoint inspection, strict restoration, and AdamW second-moment scale loading.

Supports both PyTorch Distributed Checkpoint (DCP) directories (single-process
or multi-GPU FSDP2 ``DTensor``) and standard ``torch.optim.AdamW`` state dicts.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import Tensor
import torch.nn as nn

from contrastive_is.models.loader import (
    local_tensor,
    model_fingerprint,
    strip_checkpoint_wrappers,
)


def is_auxiliary_mtp_key(name: str) -> bool:
    return "mtp_block" in name.split(".")


def inspect_checkpoint(path: str | Path) -> tuple[dcp.FileSystemReader, Any]:
    """Validate a DCP directory's metadata and byte extents before reading payloads."""
    root = Path(path).resolve()
    reader = dcp.FileSystemReader(str(root))
    metadata = reader.read_metadata()
    if not metadata.storage_data or not metadata.state_dict_metadata:
        raise ValueError(f"empty DCP checkpoint: {root}")
    sizes: dict[Path, int] = {}
    targets: dict[str, Path] = {}
    for info in metadata.storage_data.values():
        if info.relative_path not in targets:
            relative = Path(info.relative_path)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("DCP storage path escapes checkpoint root")
            targets[info.relative_path] = (root / info.relative_path).resolve()
        target = targets[info.relative_path]
        if info.offset < 0 or info.length <= 0:
            raise ValueError("invalid DCP storage bounds")
        if target not in sizes:
            sizes[target] = target.stat().st_size
        if info.offset + info.length > sizes[target]:
            raise ValueError(f"truncated DCP storage: {target.name}")
    return reader, metadata


def save_dcp_checkpoint(
    checkpoint_dir: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> Path:
    """Save ``model`` and optional ``AdamW`` state as a canonical FQN-keyed DCP directory."""
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        get_optimizer_state_dict,
    )

    out = Path(checkpoint_dir)
    out.mkdir(parents=True, exist_ok=True)
    no_dist = not dist.is_initialized()
    options = StateDictOptions(
        full_state_dict=False, strict=True, ignore_frozen_params=False
    )
    if no_dist:
        model_sd = {
            strip_checkpoint_wrappers(k): v.detach()
            for k, v in model.state_dict().items()
        }
    else:
        model_sd = {
            strip_checkpoint_wrappers(k): v
            for k, v in get_model_state_dict(model, options=options).items()
        }

    payload: dict[str, Any] = dict(model_sd)
    if optimizer is not None:
        if no_dist:
            param_to_name = {
                id(p): strip_checkpoint_wrappers(n)
                for n, p in model.named_parameters()
            }
            raw_opt = optimizer.state_dict()
            opt_state: dict[str, Any] = {}
            opt_groups: list[dict[str, Any]] = []
            # Preserve group ordering and the optimizer's actual serialized IDs.
            idx_to_param: dict[int, Tensor] = {}
            for group, raw_group in zip(
                optimizer.param_groups, raw_opt["param_groups"], strict=True
            ):
                group_names: list[str] = []
                for p, raw_id in zip(group["params"], raw_group["params"], strict=True):
                    fqn = param_to_name[id(p)]
                    group_names.append(fqn)
                    idx_to_param[int(raw_id)] = p
                opt_groups.append(
                    {
                        k: (group_names if k == "params" else v)
                        for k, v in raw_group.items()
                    }
                )
            for raw_id, st in raw_opt["state"].items():
                p = idx_to_param[int(raw_id)]
                fqn = param_to_name[id(p)]
                step_val = st["step"]
                step_tensor = (
                    step_val.detach().float()
                    if torch.is_tensor(step_val)
                    else torch.tensor(float(step_val), dtype=torch.float32)
                )
                entry = dict(st)
                entry["step"] = step_tensor
                if "exp_avg_sq" in entry:
                    entry["exp_avg_sq"] = entry["exp_avg_sq"].detach().float()
                opt_state[fqn] = entry
            payload["optimizer"] = {"state": opt_state, "param_groups": opt_groups}
        else:
            opt_sd = get_optimizer_state_dict(model, optimizer, options=options)
            payload["optimizer"] = opt_sd

    writer = dcp.FileSystemWriter(str(out), single_file_per_rank=True)
    dcp.save(payload, storage_writer=writer, no_dist=no_dist)
    return out


def strict_restore(
    module: nn.Module,
    checkpoint_path: str | Path,
    *,
    reinitialize: Callable[[nn.Module], None] | None = None,
) -> dict[str, Any]:
    """Strictly restore ``module`` persistent state from a DCP checkpoint."""
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        set_model_state_dict,
    )

    no_dist = not dist.is_initialized()
    options = StateDictOptions(
        full_state_dict=False, strict=True, ignore_frozen_params=False
    )
    target = (
        {k: torch.empty_like(v) for k, v in module.state_dict().items()}
        if no_dist
        else get_model_state_dict(module, options=options)
    )
    reader, metadata = inspect_checkpoint(checkpoint_path)
    all_keys = set(metadata.state_dict_metadata)
    ignored_namespaces = (
        "optimizer.",
        "train_state.",
        "lr_scheduler.",
        "lr_schedulers.",
        "dataloader.",
        "rng_state.",
    )
    model_keys = {k for k in all_keys if not k.startswith(ignored_namespaces)}
    missing = set(target) - model_keys
    extra = {k for k in model_keys - set(target) if not is_auxiliary_mtp_key(k)}
    if missing or extra:
        raise ValueError(
            f"DCP persistent state mismatch: missing={sorted(missing)[:20]}, "
            f"extra={sorted(extra)[:20]}"
        )
    for key, tensor in target.items():
        stored = metadata.state_dict_metadata[key]
        if not hasattr(stored, "size") or tuple(stored.size) != tuple(tensor.shape):
            raise ValueError(f"DCP shape mismatch: {key}")
        if stored.properties.dtype != tensor.dtype:
            raise ValueError(
                f"DCP dtype mismatch: {key}: {stored.properties.dtype} != {tensor.dtype}"
            )
    dcp.load(target, storage_reader=reader, no_dist=no_dist)
    for key, tensor in target.items():
        local = local_tensor(tensor)
        if (
            local.is_floating_point() or local.is_complex()
        ) and not torch.isfinite(local).all():
            raise ValueError(f"nonfinite DCP model tensor: {key}")
    if no_dist:
        module.load_state_dict(target, strict=True)
    else:
        set_model_state_dict(module, target, options=options)

    before = model_fingerprint(module)
    if reinitialize is not None:
        reinitialize(module)
        if before != model_fingerprint(module):
            raise ValueError(
                "nonpersistent buffer initialization mutated persistent state"
            )
    return {
        "persistent_tensors": len(target),
        "frozen_parameters": sum(not p.requires_grad for p in module.parameters()),
        "excluded_mtp_keys": sorted(model_keys - set(target)),
        "strict": True,
        "theta_sha256": before,
        "storage_bounds_verified": True,
    }


def load_adamw_scales(
    params: Mapping[str, Any],
    checkpoint_path: str | Path,
    *,
    reference_mesh: Any = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Load bias-corrected AdamW preconditioners ``1 / (sqrt(v_hat) + eps)`` from DCP."""
    no_dist = not dist.is_initialized()
    reader, metadata = inspect_checkpoint(checkpoint_path)
    meta = metadata.state_dict_metadata
    group_keys = [k for k in meta if k.startswith("optimizer.param_groups.")]
    wanted = [
        k
        for k in group_keys
        if k.rsplit(".", 1)[-1]
        in (
            "params",
            "eps",
            "betas",
            "amsgrad",
            "maximize",
            "decoupled_weight_decay",
        )
    ]
    for name in params:
        wanted.append(f"optimizer.state.{name}.step")

    small: dict[str, Any] = {}
    for key in wanted:
        if key not in meta:
            raise ValueError(f"missing authoritative optimizer field: {key}")
        info = meta[key]
        small[key] = (
            torch.empty(tuple(info.size), dtype=info.properties.dtype)
            if hasattr(info, "size")
            else None
        )
    if not group_keys:
        raise ValueError("checkpoint has no optimizer groups")
    dcp.load(small, storage_reader=reader, no_dist=True)

    groups: dict[str, dict[str, Any]] = {}
    for key in group_keys:
        parts = key.split(".")
        groups.setdefault(parts[2], {})[parts[-1]] = small.get(key)

    membership: dict[str, tuple[float, float]] = {}
    for group in groups.values():
        names = group.get("params")
        eps = group.get("eps")
        betas = group.get("betas")
        if (
            not isinstance(names, (list, tuple))
            or eps is None
            or not isinstance(betas, (list, tuple))
            or len(betas) != 2
        ):
            raise ValueError("unresolved optimizer group membership/eps/betas")
        if group.get("amsgrad") or group.get("maximize"):
            raise ValueError(
                "only ordinary minimizing AdamW without AMSGrad is supported"
            )
        if group.get("decoupled_weight_decay") is False:
            raise ValueError("checkpoint declares coupled Adam weight decay")
        eps_f, beta2_f = float(eps), float(betas[1])
        if not math.isfinite(eps_f) or eps_f <= 0 or not 0 <= beta2_f < 1:
            raise ValueError("invalid AdamW eps or beta2")
        for name in names:
            if name in membership:
                raise ValueError(
                    f"optimizer parameter occurs in multiple groups: {name}"
                )
            membership[name] = (eps_f, beta2_f)

    tensors: dict[str, Any] = {}
    semantics: dict[str, dict[str, Any]] = {}
    for name, param in params.items():
        if name not in membership:
            raise ValueError(f"optimizer group does not name parameter: {name}")
        key = f"optimizer.state.{name}.exp_avg_sq"
        info = meta.get(key)
        if (
            info is None
            or tuple(info.size) != tuple(param.shape)
            or info.properties.dtype != torch.float32
        ):
            raise ValueError(f"missing/mismatched FP32 AdamW moment: {name}")
        step = float(small[f"optimizer.state.{name}.step"])
        if not math.isfinite(step) or step < 1 or not step.is_integer():
            raise ValueError(f"invalid optimizer step for {name}: {step}")
        eps_f, beta2_f = membership[name]
        correction = -math.expm1(step * math.log(beta2_f)) if beta2_f else 1.0
        semantics[name] = {
            "eps": eps_f,
            "beta2": beta2_f,
            "step": int(step),
            "bias_correction": correction,
        }
        if reference_mesh is None:
            tensors[key] = torch.empty_like(param, dtype=torch.float32)
        else:
            from torch.distributed.tensor import Replicate, Shard, empty

            tensors[key] = empty(
                tuple(param.shape),
                dtype=torch.float32,
                device_mesh=reference_mesh,
                placements=[Replicate()] * (reference_mesh.ndim - 1)
                + [Shard(0) if param.ndim else Replicate()],
            )

    dcp.load(tensors, storage_reader=reader, no_dist=no_dist)
    scales: dict[str, Any] = {}
    for name in params:
        value = tensors.pop(f"optimizer.state.{name}.exp_avg_sq")
        local = local_tensor(value)
        if not torch.isfinite(local).all() or (local < 0).any():
            raise ValueError(f"invalid AdamW second moment: {name}")
        hp = semantics[name]
        value.div_(hp["bias_correction"]).sqrt_().add_(hp["eps"]).reciprocal_()
        if not torch.isfinite(local_tensor(value)).all():
            raise ValueError(f"nonfinite AdamW scale: {name}")
        scales[name] = value
    return scales, semantics


def scales_from_adamw_optimizer(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    in_scope: Callable[[str], bool] | None = None,
) -> tuple[dict[str, Tensor], dict[str, dict[str, Any]]]:
    """Derive ``1 / (sqrt(v_hat) + eps)`` directly from an in-memory ``AdamW`` optimizer."""
    param_to_name = {
        id(p): strip_checkpoint_wrappers(n)
        for n, p in model.named_parameters()
        if p.requires_grad and (in_scope is None or in_scope(strip_checkpoint_wrappers(n)))
    }
    scales: dict[str, Tensor] = {}
    semantics: dict[str, dict[str, Any]] = {}
    for group in optimizer.param_groups:
        eps = float(group["eps"])
        beta2 = float(group["betas"][1])
        if group.get("amsgrad") or group.get("maximize"):
            raise ValueError("only standard minimizing AdamW without AMSGrad is supported")
        for p in group["params"]:
            if id(p) not in param_to_name:
                continue
            name = param_to_name[id(p)]
            st = optimizer.state.get(p)
            if not st or "exp_avg_sq" not in st:
                raise ValueError(f"missing AdamW exp_avg_sq state for {name}")
            step = int(float(st["step"]))
            if step < 1:
                raise ValueError(f"invalid optimizer step for {name}: {step}")
            v = st["exp_avg_sq"].detach().float().clone()
            if not torch.isfinite(v).all() or (v < 0).any():
                raise ValueError(f"invalid AdamW second moment for {name}")
            correction = -math.expm1(step * math.log(beta2)) if beta2 else 1.0
            v.div_(correction).sqrt_().add_(eps).reciprocal_()
            scales[name] = v.to(p.device)
            semantics[name] = {
                "eps": eps,
                "beta2": beta2,
                "step": step,
                "bias_correction": correction,
            }
    return scales, semantics
