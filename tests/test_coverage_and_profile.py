"""Parameter coverage classification, shared-parameter detection, and ModelProfile tests."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from contrastive_is.engine.coverage import assert_coverage, build_coverage
from contrastive_is.models import (
    DEFAULT_PROFILE,
    MOE_VLM_FROZEN_VISION_PROFILE,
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
