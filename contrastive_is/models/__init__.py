"""Model profiles, standalone MoE/norm building blocks, and model loaders."""
from importlib import import_module

from contrastive_is.models.profile import (
    DEFAULT_PROFILE,
    MOE_VLM_FROZEN_VISION_PROFILE,
    ModelProfile,
    get_profile,
    profile_names,
    register_profile,
)

__all__ = [
    "ChunkWiseLinear",
    "DEFAULT_PROFILE",
    "GatedDeltaNet",
    "GroupedLinear",
    "MOE_VLM_FROZEN_VISION_PROFILE",
    "MoEDispatcher",
    "ModelProfile",
    "MoeRMSNormGated",
    "RMSNorm",
    "apply_fsdp2",
    "eager_token_permute",
    "get_profile",
    "load_hf_model",
    "local_tensor",
    "model_fingerprint",
    "profile_names",
    "register_profile",
    "strip_checkpoint_wrappers",
    "untie_shared_parameters",
]


def __getattr__(name: str):
    if name in (
        "apply_fsdp2", "load_hf_model", "local_tensor", "model_fingerprint",
        "strip_checkpoint_wrappers", "untie_shared_parameters",
    ):
        return getattr(import_module("contrastive_is.models.loader"), name)
    if name in (
        "ChunkWiseLinear", "GatedDeltaNet", "GroupedLinear", "MoEDispatcher",
        "MoeRMSNormGated", "RMSNorm", "eager_token_permute",
    ):
        return getattr(import_module("contrastive_is.models.modules"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
