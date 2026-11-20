"""Per-module Ghost inner-product and preconditioned norm samplers."""
from contrastive_is.engine.samplers.conv import conv_dot, conv_norm2
from contrastive_is.engine.samplers.embedding import (
    embedding_dot,
    embedding_norm2,
    embedding_preconditioned_norm2,
)
from contrastive_is.engine.samplers.grouped_expert import (
    grouped_expert_dot,
    grouped_expert_norm2,
    grouped_expert_preconditioned_norm2,
)
from contrastive_is.engine.samplers.grouped_expert_fast import (
    grouped_expert_dot_fast,
    grouped_expert_norm2_fast,
    grouped_expert_preconditioned_norm2_fast,
    grouped_expert_preconditioned_stats_fast,
    sharded_single_sample_stats,
)
from contrastive_is.engine.samplers.linear import (
    linear_dot,
    linear_norm2,
    linear_preconditioned_norm2,
    linear_preconditioned_stats,
)
from contrastive_is.engine.samplers.norm import (
    gated_rmsnorm_stats,
    layernorm_stats,
    rmsnorm_stats,
)
from contrastive_is.engine.samplers.small_param import (
    per_sample_param_grads,
    small_param_dot,
    small_param_norm2,
)

__all__ = [
    "conv_dot",
    "conv_norm2",
    "embedding_dot",
    "embedding_norm2",
    "embedding_preconditioned_norm2",
    "gated_rmsnorm_stats",
    "grouped_expert_dot",
    "grouped_expert_dot_fast",
    "grouped_expert_norm2",
    "grouped_expert_norm2_fast",
    "grouped_expert_preconditioned_norm2",
    "grouped_expert_preconditioned_norm2_fast",
    "grouped_expert_preconditioned_stats_fast",
    "layernorm_stats",
    "linear_dot",
    "linear_norm2",
    "linear_preconditioned_norm2",
    "linear_preconditioned_stats",
    "per_sample_param_grads",
    "rmsnorm_stats",
    "sharded_single_sample_stats",
    "small_param_dot",
    "small_param_norm2",
]
