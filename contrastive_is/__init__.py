"""Standalone single-checkpoint contrastive influence scoring."""
from __future__ import annotations

__version__ = "0.2.0"


def __getattr__(name: str):
    if name in ("InfluenceCollector", "SampleStats"):
        from contrastive_is.engine import collector

        return getattr(collector, name)
    if name == "ModelProfile":
        from contrastive_is.models.profile import ModelProfile

        return ModelProfile
    if name == "build_contrastive_reference":
        from contrastive_is.workflow.reference import build_contrastive_reference

        return build_contrastive_reference
    if name == "score_candidates":
        from contrastive_is.workflow.score import score_candidates

        return score_candidates
    if name == "verify_reference_dir":
        from contrastive_is.workflow.verify_reference import verify_reference_dir

        return verify_reference_dir
    if name == "evaluate_correlation":
        from contrastive_is.workflow.correlation import evaluate_correlation

        return evaluate_correlation
    if name == "run_pipeline":
        from contrastive_is.workflow.pipeline import run_pipeline

        return run_pipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
