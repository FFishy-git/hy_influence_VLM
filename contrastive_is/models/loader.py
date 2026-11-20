"""Generic PyTorch / HuggingFace model builders, FSDP2 sharding, and fingerprinting."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor


def local_tensor(value: Any) -> Tensor:
    """Extract the rank-local ``torch.Tensor`` from a ``DTensor`` or plain tensor."""
    return value.to_local() if hasattr(value, "to_local") else value


def strip_checkpoint_wrappers(name: str) -> str:
    """Canonicalize parameter/module names across activation-checkpoint wrappers."""
    return ".".join(
        part for part in name.split(".") if part != "_checkpoint_wrapped_module"
    )


def model_fingerprint(model: nn.Module) -> str:
    """Hash canonical full persistent state, independent of rank count or sharding.

    DTensor materialization is collective: every rank must call this function.
    Only one parameter or buffer is materialized at a time.
    """
    digest = hashlib.sha256()
    persistent_buffers = [
        (f"{mod_name}.{buf_name}" if mod_name else buf_name, buf)
        for mod_name, module in model.named_modules()
        for buf_name, buf in module.named_buffers(recurse=False)
        if buf is not None and buf_name not in module._non_persistent_buffers_set
    ]
    seen: set[int] = set()
    tensors = list(model.named_parameters()) + persistent_buffers
    for raw_name, tensor in sorted(tensors, key=lambda item: strip_checkpoint_wrappers(item[0])):
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        name = strip_checkpoint_wrappers(raw_name)
        full = tensor.detach()
        if hasattr(full, "full_tensor"):
            full = full.full_tensor()
        value = full.cpu().contiguous()
        header = json.dumps(
            [name, str(value.dtype), list(value.shape)], separators=(",", ":")
        ).encode("utf-8")
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def untie_shared_parameters(model: nn.Module) -> list[str]:
    """Clone shared ``nn.Parameter`` instances so each module owns a distinct tensor."""
    seen: dict[int, str] = {}
    untied: list[str] = []
    for mod_name, module in model.named_modules():
        for pname, param in list(module.named_parameters(recurse=False)):
            if param is None:
                continue
            full = f"{mod_name}.{pname}" if mod_name else pname
            if id(param) in seen:
                cloned = nn.Parameter(
                    param.detach().clone(), requires_grad=param.requires_grad
                )
                setattr(module, pname, cloned)
                untied.append(full)
            else:
                seen[id(param)] = full
    return untied


def apply_fsdp2(
    model: nn.Module,
    *,
    mesh: Any = None,
    mp_policy: Any = None,
    reshard_after_forward: bool = True,
) -> nn.Module:
    """Shard Transformer decoder/vision/audio layers and root module with PyTorch FSDP2.

    Safe to call on a CPU-resident ``model``: when ``mesh`` targets CUDA, each
    submodule is sharded and moved to the local GPU one block at a time without
    materializing the full unsharded model in GPU HBM.
    """
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    if mesh is None and dist.is_initialized():
        dev_type = "cuda" if torch.cuda.is_available() else "cpu"
        mesh = init_device_mesh(dev_type, (dist.get_world_size(),))

    if mp_policy is None:
        mp_policy = MixedPrecisionPolicy(reduce_dtype=torch.float32)

    for mod_name, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) > 0:
            if "audio_tower" in mod_name:
                continue
            first_cls = type(module[0]).__name__
            if any(
                tag in first_cls
                for tag in ("DecoderLayer", "Block", "EncoderLayer", "Layer")
            ):
                if all(
                    any(p.requires_grad for p in layer.parameters())
                    for layer in module
                ):
                    for layer in module:
                        fully_shard(
                            layer,
                            mesh=mesh,
                            mp_policy=mp_policy,
                            reshard_after_forward=reshard_after_forward,
                        )

    fully_shard(
        model,
        mesh=mesh,
        mp_policy=mp_policy,
        reshard_after_forward=reshard_after_forward,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model


def apply_profile_freeze(model: nn.Module, profile: Any) -> list[str]:
    """Freeze model parameters that ``profile.expected_to_lack_v`` marks as frozen."""
    frozen: list[str] = []
    if not getattr(profile, "freeze_flags", None):
        return frozen
    for raw_name, param in model.named_parameters():
        canon = strip_checkpoint_wrappers(raw_name)
        if profile.expected_to_lack_v(canon) and not canon.endswith(
            getattr(profile, "extra_no_v_suffixes", ())
        ):
            if param.requires_grad:
                param.requires_grad_(False)
                frozen.append(canon)
    return frozen


def load_hf_model(
    model_name_or_path: str | Path,
    *,
    torch_dtype: torch.dtype = torch.float32,
    attn_implementation: str = "eager",
    multimodal: bool = False,
    untie_embeddings: bool = True,
    profile: Any = None,
    device: torch.device | str | None = None,
) -> nn.Module:
    """Load a HuggingFace CausalLM or Multimodal VLM for fixed-checkpoint scoring."""
    import transformers

    kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "attn_implementation": attn_implementation,
        "low_cpu_mem_usage": True,
    }

    if multimodal:
        cfg = transformers.AutoConfig.from_pretrained(str(model_name_or_path))
        model_type = getattr(cfg, "model_type", "")
        if model_type == "qwen2_5_omni" and hasattr(
            transformers, "Qwen2_5OmniForConditionalGeneration"
        ):
            omni = transformers.Qwen2_5OmniForConditionalGeneration.from_pretrained(
                str(model_name_or_path), **kwargs
            )
            model = omni.thinker
            del omni
            gc.collect()
        elif model_type == "qwen3_omni_moe" and hasattr(
            transformers, "Qwen3OmniMoeForConditionalGeneration"
        ):
            omni = transformers.Qwen3OmniMoeForConditionalGeneration.from_pretrained(
                str(model_name_or_path), **kwargs
            )
            model = omni.thinker
            del omni
            gc.collect()
        else:
            auto_cls = getattr(
                transformers,
                "AutoModelForImageTextToText",
                getattr(transformers, "AutoModelForVision2Seq", None),
            )
            if auto_cls is None:
                raise RuntimeError(
                    "Installed transformers does not expose AutoModelForImageTextToText"
                )
            model = auto_cls.from_pretrained(str(model_name_or_path), **kwargs)
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            str(model_name_or_path), **kwargs
        )

    if untie_embeddings:
        untie_shared_parameters(model)
    if profile is not None:
        apply_profile_freeze(model, profile)
    if hasattr(model, "config") and model.config is not None:
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        text_cfg = getattr(model.config, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "use_cache"):
            text_cfg.use_cache = False
    model.eval()
    if device is not None:
        model = model.to(device)
    return model
