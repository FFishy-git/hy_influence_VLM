"""Single-checkpoint contrastive reference building, verification, and scoring."""
from importlib import import_module

__all__ = [
    "build_contrastive_reference",
    "causal_lm_sample_losses",
    "extract_logits",
    "run_pipeline",
    "score_candidates",
    "verify_reference_dir",
]


def __getattr__(name: str):
    modules = {
        "causal_lm_sample_losses": "loss",
        "extract_logits": "loss",
        "run_pipeline": "pipeline",
        "build_contrastive_reference": "reference",
        "score_candidates": "score",
        "verify_reference_dir": "verify_reference",
    }
    if name in modules:
        return getattr(import_module(f"contrastive_is.workflow.{modules[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
