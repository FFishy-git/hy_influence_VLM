"""HuggingFace AutoTokenizer / AutoProcessor adapter and sequence packer.

Converts text, image, and video JSONL payloads into model-ready tensors with
supervised assistant ``labels`` (``-100`` on prompt/media tokens), supports
aspect-preserving image pixel caps for multi-image VLM inputs, and supports
packing multiple text documents into one sequence with exact causal isolation.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import io
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


@dataclass
class TokenizedSample:
    """Single tokenized sample with ``(T,)`` ``input_ids``, ``labels``, and optional media."""

    sample_id: str
    modality: str
    input_ids: Tensor
    labels: Tensor
    extra_inputs: dict[str, Any] = field(default_factory=dict)

    @property
    def num_tokens(self) -> int:
        return int(self.input_ids.numel())

    @property
    def supervised_tokens(self) -> int:
        return int((self.labels[1:] != -100).sum().item())


@dataclass
class PackedBatch:
    """Model-ready batch containing one or more complete samples with boundaries."""

    sample_ids: list[str]
    modalities: list[str]
    boundaries: list[int]
    input_ids: Tensor
    labels: Tensor
    position_ids: Tensor
    attention_mask_4d: Tensor | None
    cu_seqlens: Tensor
    extra_inputs: dict[str, Any] = field(default_factory=dict)

    @property
    def num_samples(self) -> int:
        return len(self.sample_ids)

    def to(
        self, device: torch.device | str, *, mask_dtype: torch.dtype = torch.float32
    ) -> PackedBatch:
        def _move(val: Any) -> Any:
            if isinstance(val, Tensor):
                return val.to(device)
            if isinstance(val, dict):
                return {k: _move(v) for k, v in val.items()}
            if isinstance(val, (list, tuple)):
                return type(val)(_move(v) for v in val)
            return val

        mask = (
            self.attention_mask_4d.to(device=device, dtype=mask_dtype)
            if self.attention_mask_4d is not None
            else None
        )
        return PackedBatch(
            sample_ids=list(self.sample_ids),
            modalities=list(self.modalities),
            boundaries=list(self.boundaries),
            input_ids=self.input_ids.to(device),
            labels=self.labels.to(device),
            position_ids=self.position_ids.to(device),
            attention_mask_4d=mask,
            cu_seqlens=self.cu_seqlens.to(device),
            extra_inputs=_move(self.extra_inputs),
        )

    def model_kwargs(self, *, use_4d_causal_mask: bool = True) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"input_ids": self.input_ids}
        # Only pass explicit 1-D packed position_ids when multiple samples are packed;
        # for single-sample batches, omitting position_ids allows multimodal VLMs
        # (e.g. Qwen2.5-VL / Qwen3-VL M-RoPE) to compute 3-D spatial-temporal positions.
        if self.num_samples > 1:
            kwargs["position_ids"] = self.position_ids
        if (
            use_4d_causal_mask
            and self.attention_mask_4d is not None
            and self.num_samples > 1
        ):
            kwargs["attention_mask"] = self.attention_mask_4d
        kwargs.update(self.extra_inputs)
        return kwargs


def _resize_to_max_pixels(img: Any, max_pixels: int | None) -> Any:
    if max_pixels is None or max_pixels <= 0:
        return img
    from PIL import Image

    w, h = img.size
    cur = w * h
    if cur <= max_pixels:
        return img
    scale = math.sqrt(max_pixels / float(cur))
    new_w = max(28, int(w * scale))
    new_h = max(28, int(h * scale))
    return img.resize((new_w, new_h), Image.Resampling.BICUBIC)


def load_image(path_or_image: Any, *, max_pixels: int | None = None) -> Any:
    """Load an RGB ``PIL.Image`` from a path, byte-slice dict, or existing image."""
    from PIL import Image

    per_img_cap = max_pixels
    if isinstance(path_or_image, Image.Image):
        return _resize_to_max_pixels(path_or_image.convert("RGB"), per_img_cap)

    if isinstance(path_or_image, dict):
        patch = Path(str(path_or_image["patch"]))
        if not patch.is_file():
            raise FileNotFoundError(f"image patch file not found: {patch}")
        if (
            per_img_cap is None
            and isinstance(path_or_image.get("max_pixels"), int)
            and path_or_image["max_pixels"] > 0
        ):
            per_img_cap = int(path_or_image["max_pixels"])
        start = int(path_or_image.get("start_num", 0))
        size = path_or_image.get("size")
        if start == 0 and (size is None or int(size) == patch.stat().st_size):
            with Image.open(patch) as img:
                rgb = img.convert("RGB")
        else:
            with patch.open("rb") as fh:
                fh.seek(start)
                blob = fh.read(int(size))
            with Image.open(io.BytesIO(blob)) as img:
                rgb = img.convert("RGB")
        return _resize_to_max_pixels(rgb, per_img_cap)

    path = Path(str(path_or_image))
    if not path.is_file():
        raise FileNotFoundError(f"image file not found: {path}")
    with Image.open(path) as img:
        rgb = img.convert("RGB")
    return _resize_to_max_pixels(rgb, per_img_cap)


def decode_video_frames(
    video_path: str | Path | dict[str, Any] | list[Any],
    *,
    max_frames: int = 16,
    target_fps: float = 2.0,
) -> list[Any]:
    """Stream-decode bounded RGB ``PIL.Image`` frames without holding full clips in RAM."""
    from PIL import Image

    if isinstance(video_path, list) and all(
        isinstance(f, Image.Image) for f in video_path
    ):
        return [f.convert("RGB") for f in video_path[:max_frames]]

    resolved = video_path["patch"] if isinstance(video_path, dict) else video_path
    path = Path(str(resolved))
    if not path.is_file():
        raise FileNotFoundError(f"video file not found: {path}")

    try:
        import av

        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            avg_rate = float(stream.average_rate) if stream.average_rate else 25.0
            stride = max(1, round(avg_rate / max(target_fps, 0.1)))
            sampled: list[Image.Image] = []
            for idx, frame in enumerate(container.decode(video=0)):
                if idx % stride == 0:
                    sampled.append(frame.to_image().convert("RGB"))
                    if len(sampled) >= max_frames * 4:
                        break
            if not sampled:
                raise ValueError(f"no decodable video frames in {path}")
            if len(sampled) > max_frames:
                indices = (
                    torch.linspace(0, len(sampled) - 1, steps=max_frames)
                    .long()
                    .tolist()
                )
                sampled = [sampled[i] for i in indices]
            return sampled
    except ImportError:
        from torchvision.io import read_video

        frames, _, _ = read_video(str(path), pts_unit="sec", output_format="TCHW")
        if frames.shape[0] == 0:
            raise ValueError(f"no decodable video frames in {path}")
        count = min(max_frames, frames.shape[0])
        indices = (
            torch.linspace(0, frames.shape[0] - 1, steps=count).long().tolist()
        )
        return [
            Image.fromarray(frames[i].permute(1, 2, 0).cpu().numpy()).convert("RGB")
            for i in indices
        ]


def _collect_media(
    messages: Sequence[dict[str, Any]],
    *,
    max_pixels: int | None = None,
    max_total_pixels: int | None = None,
    max_video_frames: int = 16,
    video_fps: float = 2.0,
) -> tuple[list[Any], list[list[Any]]]:
    image_specs: list[tuple[Any, int | None]] = []
    videos: list[list[Any]] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if (ptype == "image" or "image" in part) and part.get("image") is not None:
                part_cap = part.get("max_pixels")
                cap = (
                    min(max_pixels, int(part_cap))
                    if (max_pixels is not None and isinstance(part_cap, int))
                    else (max_pixels if max_pixels is not None else part_cap)
                )
                image_specs.append((part["image"], int(cap) if isinstance(cap, int) else None))
            elif (ptype == "video" or "video" in part) and part.get("video") is not None:
                frames = decode_video_frames(
                    part["video"],
                    max_frames=int(part.get("max_frames", max_video_frames)),
                    target_fps=float(part.get("fps", video_fps)),
                )
                videos.append(frames)

    n_imgs = len(image_specs)
    per_img_total_cap = (
        max(32768, max_total_pixels // n_imgs)
        if (max_total_pixels is not None and max_total_pixels > 0 and n_imgs > 0)
        else None
    )
    images: list[Any] = []
    for spec, cap in image_specs:
        eff_cap = (
            min(cap, per_img_total_cap)
            if (cap is not None and per_img_total_cap is not None)
            else (cap if cap is not None else per_img_total_cap)
        )
        images.append(load_image(spec, max_pixels=eff_cap))
    return images, videos


def _format_plain_chat(
    messages: Sequence[dict[str, Any]], *, include_final_assistant: bool
) -> str:
    turns = messages if include_final_assistant else messages[:-1]
    parts: list[str] = []
    for msg in turns:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "")
        if isinstance(content, list):
            chunks: list[str] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                kind = item.get("type", "text")
                if kind == "image":
                    chunks.append("<image>")
                elif kind == "video":
                    chunks.append("<video>")
                elif kind == "text":
                    chunks.append(str(item.get("text", "")))
            text = " ".join(c for c in chunks if c)
        else:
            text = str(content)
        parts.append(f"{role}: {text}".rstrip())
    if not include_final_assistant:
        parts.append("Assistant:")
    return "\n".join(parts)


class SampleProcessor:
    """Convert raw JSONL sample dicts into :class:`TokenizedSample` instances.

    Accepts either a HuggingFace ``AutoTokenizer`` (for text models) or an
    ``AutoProcessor`` (for image/video VLMs), or ``None`` when all inputs are
    pre-tokenized.
    """

    def __init__(
        self,
        processor_or_tokenizer: Any = None,
        *,
        max_seq_len: int = 32768,
        max_pixels: int | None = None,
        max_total_pixels: int | None = 2097152,
        max_video_frames: int = 16,
        video_fps: float = 2.0,
    ) -> None:
        self.processor = processor_or_tokenizer
        self.max_seq_len = max_seq_len
        self.max_pixels = max_pixels
        self.max_total_pixels = max_total_pixels
        self.max_video_frames = max_video_frames
        self.video_fps = video_fps

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str | Path,
        *,
        multimodal: bool = False,
        max_seq_len: int = 32768,
        max_pixels: int | None = None,
        max_total_pixels: int | None = 2097152,
        max_video_frames: int = 16,
        video_fps: float = 2.0,
    ) -> SampleProcessor:
        import transformers

        if multimodal:
            proc = transformers.AutoProcessor.from_pretrained(str(name_or_path))
        else:
            proc = transformers.AutoTokenizer.from_pretrained(str(name_or_path))
        return cls(
            proc,
            max_seq_len=max_seq_len,
            max_pixels=max_pixels,
            max_total_pixels=max_total_pixels,
            max_video_frames=max_video_frames,
            video_fps=video_fps,
        )

    def __call__(
        self, sample_id: str, payload: dict[str, Any], *, modality: str = "text"
    ) -> TokenizedSample:
        if "input_ids" in payload:
            ids = torch.tensor(payload["input_ids"], dtype=torch.long)
            labels = torch.tensor(
                payload.get("labels", payload["input_ids"]), dtype=torch.long
            )
            extra = {
                k: torch.as_tensor(v)
                for k, v in payload.items()
                if k
                not in (
                    "sample_id",
                    "modality",
                    "task_type",
                    "input_ids",
                    "labels",
                    "benchmark",
                )
                and isinstance(v, (list, Tensor))
            }
            return self._validate(sample_id, modality, ids, labels, extra)

        if self.processor is None:
            raise ValueError(
                f"Sample {sample_id!r} requires a tokenizer/processor because 'input_ids' is absent"
            )

        messages = payload.get("messages")
        if messages is None and "prompt" in payload and "response" in payload:
            user_content: Any = payload["prompt"]
            if "image" in payload and payload["image"] is not None:
                user_content = [
                    {"type": "image", "image": payload["image"]},
                    {"type": "text", "text": str(payload["prompt"])},
                ]
                modality = "image"
            elif "video" in payload and payload["video"] is not None:
                user_content = [
                    {"type": "video", "video": payload["video"]},
                    {"type": "text", "text": str(payload["prompt"])},
                ]
                modality = "video"
            messages = [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": str(payload["response"])},
            ]

        assert isinstance(messages, list) and len(messages) >= 2
        sys_prompt = payload.get("system_prompt")
        if (
            isinstance(sys_prompt, str)
            and sys_prompt.strip()
            and messages[0].get("role") != "system"
        ):
            messages = [{"role": "system", "content": sys_prompt}, *messages]

        images, videos = _collect_media(
            messages,
            max_pixels=self.max_pixels,
            max_total_pixels=self.max_total_pixels,
            max_video_frames=self.max_video_frames,
            video_fps=self.video_fps,
        )

        has_chat_template = getattr(self.processor, "chat_template", None) is not None
        if has_chat_template and hasattr(self.processor, "apply_chat_template"):
            prefix_text = self.processor.apply_chat_template(
                messages[:-1], tokenize=False, add_generation_prompt=True
            )
            full_text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        else:
            prefix_text = _format_plain_chat(messages, include_final_assistant=False)
            full_text = _format_plain_chat(messages, include_final_assistant=True)

        if images or videos:
            media_kwargs: dict[str, Any] = {"return_tensors": "pt"}
            if images:
                media_kwargs["images"] = images
            if videos:
                media_kwargs["videos"] = videos
            prefix_out = self.processor(text=[prefix_text], **media_kwargs)
            full_out = self.processor(text=[full_text], **media_kwargs)
        elif hasattr(self.processor, "tokenizer") or hasattr(
            self.processor, "vocab_size"
        ):
            tokenizer = getattr(self.processor, "tokenizer", self.processor)
            prefix_out = tokenizer(
                prefix_text, return_tensors="pt", add_special_tokens=True
            )
            full_out = tokenizer(
                full_text, return_tensors="pt", add_special_tokens=True
            )
        else:
            prefix_out = self.processor(text=[prefix_text], return_tensors="pt")
            full_out = self.processor(text=[full_text], return_tensors="pt")

        input_ids = full_out["input_ids"].reshape(-1).long()
        prefix_len = int(prefix_out["input_ids"].reshape(-1).numel())
        if prefix_len >= input_ids.numel():
            raise ValueError(
                f"Sample {sample_id!r} produced zero assistant tokens "
                f"(prefix_len={prefix_len}, full_len={input_ids.numel()})"
            )
        labels = input_ids.clone()
        labels[:prefix_len] = -100

        extra_inputs: dict[str, Any] = {}
        for k, v in full_out.items():
            if k in ("input_ids", "attention_mask", "token_type_ids"):
                continue
            extra_inputs[k] = v

        return self._validate(sample_id, modality, input_ids, labels, extra_inputs)

    def _validate(
        self,
        sample_id: str,
        modality: str,
        input_ids: Tensor,
        labels: Tensor,
        extra: dict[str, Any],
    ) -> TokenizedSample:
        if input_ids.ndim != 1 or labels.ndim != 1 or input_ids.shape != labels.shape:
            raise ValueError(
                f"Sample {sample_id!r}: expected matching 1-D input_ids and labels"
            )
        if input_ids.numel() > self.max_seq_len:
            raise ValueError(
                f"Sample {sample_id!r} length {input_ids.numel()} exceeds max_seq_len={self.max_seq_len}"
            )
        if not bool((labels[1:] != -100).any()):
            raise ValueError(f"Sample {sample_id!r} has zero supervised shifted tokens")
        return TokenizedSample(
            sample_id=sample_id,
            modality=modality,
            input_ids=input_ids,
            labels=labels,
            extra_inputs=extra,
        )


def build_block_causal_mask(
    boundaries: Sequence[int], *, dtype: torch.dtype = torch.float32
) -> Tensor:
    """Build a ``(1, 1, T, T)`` additive block-diagonal causal attention mask."""
    total = boundaries[-1]
    neg_inf = torch.finfo(dtype).min
    mask = torch.full((1, 1, total, total), neg_inf, dtype=dtype)
    for start, end in zip(boundaries, boundaries[1:]):
        length = end - start
        if length <= 0:
            continue
        causal = torch.tril(torch.ones((length, length), dtype=torch.bool))
        block = mask[0, 0, start:end, start:end]
        block.masked_fill_(causal, 0.0)
    return mask


def collate_packed_samples(
    samples: Sequence[TokenizedSample],
    *,
    build_4d_mask: bool = True,
) -> PackedBatch:
    """Combine one or more :class:`TokenizedSample` objects into a :class:`PackedBatch`."""
    if not samples:
        raise ValueError("cannot collate an empty sample list")
    if len(samples) > 1 and any(s.extra_inputs for s in samples):
        raise ValueError(
            "multimodal samples carrying media tensors must be collated one sample per batch"
        )

    boundaries = [0]
    id_parts: list[Tensor] = []
    label_parts: list[Tensor] = []
    pos_parts: list[Tensor] = []
    sample_ids: list[str] = []
    modalities: list[str] = []

    for sample in samples:
        length = sample.num_tokens
        boundaries.append(boundaries[-1] + length)
        id_parts.append(sample.input_ids)
        seg_labels = sample.labels.clone()
        seg_labels[0] = -100
        label_parts.append(seg_labels)
        pos_parts.append(torch.arange(length, dtype=torch.long))
        sample_ids.append(sample.sample_id)
        modalities.append(sample.modality)

    input_ids = torch.cat(id_parts, dim=0).unsqueeze(0)
    labels = torch.cat(label_parts, dim=0).unsqueeze(0)
    position_ids = torch.cat(pos_parts, dim=0).unsqueeze(0)
    cu_seqlens = torch.tensor(boundaries, dtype=torch.int32)
    mask_4d = (
        build_block_causal_mask(boundaries)
        if build_4d_mask and len(samples) > 1
        else None
    )
    extra = dict(samples[0].extra_inputs) if len(samples) == 1 else {}
    return PackedBatch(
        sample_ids=sample_ids,
        modalities=modalities,
        boundaries=boundaries,
        input_ids=input_ids,
        labels=labels,
        position_ids=position_ids,
        attention_mask_4d=mask_4d,
        cu_seqlens=cu_seqlens,
        extra_inputs=extra,
    )


def pack_samples(
    samples: Sequence[TokenizedSample],
    *,
    max_pack_tokens: int | None = None,
    build_4d_mask: bool = True,
) -> list[PackedBatch]:
    """Sequentially pack complete samples up to ``max_pack_tokens``."""
    if not samples:
        return []
    if max_pack_tokens is None or max_pack_tokens <= 0:
        return [collate_packed_samples([s], build_4d_mask=False) for s in samples]

    packs: list[PackedBatch] = []
    current: list[TokenizedSample] = []
    current_tokens = 0
    for sample in samples:
        if sample.num_tokens > max_pack_tokens:
            raise ValueError(
                f"Sample {sample.sample_id!r} ({sample.num_tokens} tokens) "
                f"exceeds max_pack_tokens={max_pack_tokens}"
            )
        if sample.extra_inputs:
            if current:
                packs.append(collate_packed_samples(current, build_4d_mask=build_4d_mask))
                current, current_tokens = [], 0
            packs.append(collate_packed_samples([sample], build_4d_mask=False))
            continue
        if current and current_tokens + sample.num_tokens > max_pack_tokens:
            packs.append(collate_packed_samples(current, build_4d_mask=build_4d_mask))
            current = [sample]
            current_tokens = sample.num_tokens
        else:
            current.append(sample)
            current_tokens += sample.num_tokens
    if current:
        packs.append(collate_packed_samples(current, build_4d_mask=build_4d_mask))
    return packs
