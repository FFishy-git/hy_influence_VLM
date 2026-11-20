"""JSONL readers, HuggingFace text/multimodal processors, and sequence packing."""
from contrastive_is.data.jsonl import (
    CandidateRecord,
    PairedReferenceRecord,
    infer_modality,
    load_candidate_jsonl,
    load_paired_reference_jsonl,
)
from contrastive_is.data.processor import (
    PackedBatch,
    SampleProcessor,
    TokenizedSample,
    build_block_causal_mask,
    collate_packed_samples,
    decode_video_frames,
    load_image,
    pack_samples,
)
from contrastive_is.data.single_pass import (
    PassReport,
    assert_single_pass,
    check_single_pass,
)

__all__ = [
    "CandidateRecord",
    "PackedBatch",
    "PairedReferenceRecord",
    "PassReport",
    "SampleProcessor",
    "TokenizedSample",
    "assert_single_pass",
    "build_block_causal_mask",
    "check_single_pass",
    "collate_packed_samples",
    "decode_video_frames",
    "infer_modality",
    "load_candidate_jsonl",
    "load_image",
    "load_paired_reference_jsonl",
    "pack_samples",
]
