"""Definition-level per-sample autograd oracle for influence verification."""
from contrastive_is.oracle.definition import (
    OracleResult,
    influence,
    max_relative_error,
    per_sample_gradients,
    preconditioner_from_v,
    rank_agreement,
    reference_gradient,
)

__all__ = [
    "OracleResult",
    "influence",
    "max_relative_error",
    "per_sample_gradients",
    "preconditioner_from_v",
    "rank_agreement",
    "reference_gradient",
]
