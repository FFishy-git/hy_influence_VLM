"""Model profiles defining scoring scope and expected optimizer-state coverage."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

_REGISTRY: dict[str, ModelProfile] = {}


@dataclass(frozen=True)
class ModelProfile:
    """Declarations for parameter scoring scope and expected frozen towers.

    Attributes:
        name: Profile identifier recorded in artifact provenance.
        description: Human-readable architecture/checkpoint summary.
        freeze_flags: Tower-level freeze settings (e.g. ``freeze_vision_encoder``).
        excluded_by_scope: Parameter-name substrings deliberately excluded from
            the influence inner product (e.g. auxiliary MTP heads).
        scope_rationale: Explanation recorded in provenance.
        extra_no_v_suffixes: Trainable/buffer suffixes expected to carry no
            AdamW ``exp_avg_sq`` state (e.g. load-balancing router biases).
    """

    name: str
    description: str
    freeze_flags: dict[str, bool] = field(default_factory=dict)
    excluded_by_scope: tuple[str, ...] = ()
    scope_rationale: str = ""
    extra_no_v_suffixes: tuple[str, ...] = ()
    _extra_predicates: tuple[Callable[[str], bool], ...] = field(default=(), repr=False)

    def in_scoring_scope(self, name: str) -> bool:
        """Return True if ``name`` participates in the influence inner product."""
        return not any(sub in name for sub in self.excluded_by_scope)

    def expected_to_lack_v(self, name: str) -> bool:
        """Return True if ``name`` is expected to have no AdamW second moment."""
        flags = self.freeze_flags

        if name.startswith(
            ("visual.", "vision_tower.", "model.visual.", "model.vision_tower.")
        ):
            is_adaptor = any(
                tag in name
                for tag in (
                    ".merger.",
                    ".merger_list.",
                    ".deepstack_merger_list.",
                    ".projector.",
                    ".multi_modal_projector.",
                )
            )
            if is_adaptor:
                return flags.get("freeze_vision_adaptor", False)
            return flags.get("freeze_vision_encoder", False)

        if name.startswith(("audio_tower.", "model.audio_tower.")):
            if ".adaptor." in name or ".projector." in name or ".proj" in name:
                return flags.get("freeze_audio_adaptor", False)
            return flags.get("freeze_audio_encoder", False)

        if self.extra_no_v_suffixes and name.endswith(self.extra_no_v_suffixes):
            return True

        if flags.get("freeze_llm", False) and name.startswith(
            ("model.", "language_model.", "lm_head.")
        ):
            return True

        return any(pred(name) for pred in self._extra_predicates)


def register_profile(profile: ModelProfile) -> ModelProfile:
    if profile.name in _REGISTRY:
        raise ValueError(f"profile {profile.name!r} is already registered")
    _REGISTRY[profile.name] = profile
    return profile


def get_profile(name: str) -> ModelProfile:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown profile {name!r}; registered: {sorted(_REGISTRY)}"
        ) from None


def profile_names() -> list[str]:
    return sorted(_REGISTRY)


DEFAULT_PROFILE = register_profile(
    ModelProfile(
        name="default",
        description="All trainable parameters included; auxiliary MTP heads excluded if present.",
        freeze_flags={},
        excluded_by_scope=("mtp_block.",),
        scope_rationale="Score main causal LM objective across all active trainable towers.",
        extra_no_v_suffixes=("e_score_correction_bias",),
    )
)

MOE_VLM_FROZEN_VISION_PROFILE = register_profile(
    ModelProfile(
        name="moe_vlm_frozen_vision",
        description="Multimodal MoE VLM with frozen vision/audio encoders and trainable vision adaptor + MoE LLM.",
        freeze_flags={
            "freeze_vision_encoder": True,
            "freeze_vision_adaptor": False,
            "freeze_audio_encoder": True,
            "freeze_audio_adaptor": True,
            "freeze_llm": False,
        },
        excluded_by_scope=("mtp_block.",),
        scope_rationale=(
            "Vision backbone is frozen while vision adaptor, optional audio tower, "
            "and MoE language model remain in the influence inner product."
        ),
        extra_no_v_suffixes=("e_score_correction_bias",),
    )
)
