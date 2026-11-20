"""JSONL validation, multimodal image/video processing, and sequence packing tests."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
import pytest
import torch

from contrastive_is.data import (
    SampleProcessor,
    load_candidate_jsonl,
    load_image,
    load_paired_reference_jsonl,
    pack_samples,
)


class DummyMultimodalProcessor:
    """Minimal HF-compatible processor fixture returning token IDs + pixel_values."""

    chat_template = None

    def __call__(
        self,
        *,
        text: list[str],
        images: list[Image.Image] | None = None,
        videos: list[list[Image.Image]] | None = None,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        tokens = [ord(word[0]) % 64 + 1 for word in text[0].split()]
        out: dict[str, torch.Tensor] = {
            "input_ids": torch.tensor([tokens], dtype=torch.long)
        }
        if images:
            arr = [
                torch.tensor(list(img.resize((4, 4)).getdata()), dtype=torch.float32)
                for img in images
            ]
            out["pixel_values"] = torch.stack(arr, dim=0)
        if videos:
            frames = [
                torch.tensor(list(f.resize((4, 4)).getdata()), dtype=torch.float32)
                for clip in videos
                for f in clip
            ]
            out["pixel_values_videos"] = torch.stack(frames, dim=0)
        return out


def test_paired_jsonl_rejects_mismatched_prompts_and_identical_answers(tmp_path: Path):
    bad_prompt = tmp_path / "bad_prompt.jsonl"
    bad_prompt.write_text(
        json.dumps(
            {
                "sample_id": "x1",
                "positive": {"prompt": "Q1", "response": "A1"},
                "negative": {"prompt": "Q2", "response": "A2"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="prompts/media differ"):
        load_paired_reference_jsonl(bad_prompt)

    same_ans = tmp_path / "same_ans.jsonl"
    same_ans.write_text(
        json.dumps(
            {
                "sample_id": "x2",
                "positive": {"prompt": "Q1", "response": "same"},
                "negative": {"prompt": "Q1", "response": "same"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="answers are identical"):
        load_paired_reference_jsonl(same_ans)


def test_multimodal_image_and_text_processing_and_packing(tmp_path: Path):
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (8, 8), color=(255, 0, 0)).save(img_path)
    loaded = load_image(img_path)
    assert loaded.size == (8, 8)

    cand_file = tmp_path / "cands.jsonl"
    rows = [
        {
            "sample_id": "img_cand",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(img_path)},
                        {"type": "text", "text": "What color is this"},
                    ],
                },
                {"role": "assistant", "content": "bright red square"},
            ],
        },
        {
            "sample_id": "txt_1",
            "messages": [
                {"role": "user", "content": "hello world"},
                {"role": "assistant", "content": "hi there friend"},
            ],
        },
        {
            "sample_id": "txt_2",
            "messages": [
                {"role": "user", "content": "count numbers"},
                {"role": "assistant", "content": "one two three"},
            ],
        },
    ]
    cand_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    records = load_candidate_jsonl(cand_file)
    assert [r.modality for r in records] == ["image", "text", "text"]

    proc = SampleProcessor(DummyMultimodalProcessor())
    tokenized = [proc(r.sample_id, r.payload, modality=r.modality) for r in records]
    assert "pixel_values" in tokenized[0].extra_inputs
    assert tokenized[0].supervised_tokens > 0

    # Multimodal sample gets its own single-sample pack; text samples pack together.
    packs = pack_samples(tokenized, max_pack_tokens=64)
    assert len(packs) == 2
    assert packs[0].sample_ids == ["img_cand"]
    assert packs[1].sample_ids == ["txt_1", "txt_2"]
    # Segment start tokens must be masked with -100 so shifted loss never crosses boundaries.
    for b in packs[1].boundaries[:-1]:
        assert int(packs[1].labels[0, b].item()) == -100
