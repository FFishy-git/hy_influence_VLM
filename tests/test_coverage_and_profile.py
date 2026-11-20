"""Parameter coverage classification, shared-parameter detection, and ModelProfile tests."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from contrastive_is.engine.coverage import Kind, assert_coverage, build_coverage, classify_module
from contrastive_is.models import (
    ChunkWiseLinear,
    DEFAULT_PROFILE,
    GroupedLinear,
    MOE_VLM_FROZEN_VISION_PROFILE,
    MoeRMSNormGated,
    RMSNorm,
    untie_shared_parameters,
)


class UnsupportedCustomModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.custom_weight = nn.Parameter(torch.randn(3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.custom_weight


def test_unsupported_module_fails_coverage_gate():
    model = nn.Sequential(nn.Linear(3, 3), UnsupportedCustomModule())
    report = build_coverage(model, in_scope=DEFAULT_PROFILE.in_scoring_scope)
    assert len(report.unsupported) == 1
    with pytest.raises(RuntimeError, match="no sampler"):
        assert_coverage(report)


def test_tied_weights_rejected_until_untied():
    class TiedLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(8, 4)
            self.lm_head = nn.Linear(4, 8, bias=False)
            self.lm_head.weight = self.embed.weight

    model = TiedLM()
    report = build_coverage(model, in_scope=DEFAULT_PROFILE.in_scoring_scope)
    with pytest.raises(RuntimeError, match="tied/shared parameter"):
        assert_coverage(report)

    untied = untie_shared_parameters(model)
    assert untied == ["lm_head.weight"]
    assert model.lm_head.weight is not model.embed.weight
    clean = build_coverage(model, in_scope=DEFAULT_PROFILE.in_scoring_scope)
    assert_coverage(clean)


def test_vlm_profile_distinguishes_frozen_vision_backbone_from_adaptor():
    p = MOE_VLM_FROZEN_VISION_PROFILE
    assert p.expected_to_lack_v("visual.blocks.0.attn.proj.weight") is True
    assert p.expected_to_lack_v("visual.merger.mlp.0.weight") is False
    assert p.in_scoring_scope("mtp_block.head.weight") is False
    assert p.in_scoring_scope("language_model.layers.0.mlp.weight") is True


@pytest.mark.parametrize("module, expected", [
    (nn.Linear(3, 3), Kind.LINEAR),
    (nn.Embedding(5, 3), Kind.EMBEDDING),
    (nn.LayerNorm(3), Kind.LAYERNORM),
    (nn.RMSNorm(3), Kind.RMSNORM),
    (RMSNorm(3), Kind.RMSNORM),
    (MoeRMSNormGated(3), Kind.GATED_RMSNORM),
    (ChunkWiseLinear(3, 5), Kind.LM_HEAD),
    (GroupedLinear(2, 3, 3), Kind.GROUPED_EXPERT),
    (nn.Conv1d(3, 3, 1), Kind.CONV),
    (nn.Identity(), None),
])
def test_classification_preserves_module_families(module, expected):
    assert classify_module(module) == expected


def test_fused_expert_classification_requires_both_3d_parameters():
    module = nn.Module()
    module.register_parameter("gate_up_proj", nn.Parameter(torch.ones(2, 3, 4)))
    assert classify_module(module) is None
    module.register_parameter("down_proj", nn.Parameter(torch.ones(2, 4, 3)))
    assert classify_module(module) == Kind.FUSED_EXPERTS_3D
    module.register_parameter("down_proj", nn.Parameter(torch.ones(4, 3)))
    assert classify_module(module) is None
