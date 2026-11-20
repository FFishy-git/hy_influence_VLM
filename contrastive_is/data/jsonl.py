"""JSONL readers and schema validators for paired references and candidates.

Supports three record schemas out of the box:
1. Chat / Multimodal messages (text, image, video), with absolute paths or paths
   relative to the JSONL file's parent directory::

       {"sample_id": "s1", "task_type": "qa", "messages": [
           {"role": "user", "content": [
               {"type": "image", "image": "images/img1.jpg"},
               {"type": "text", "text": "Describe this."}
           ]},
           {"role": "assistant", "content": "A blue triangle."}
       ]}

2. Prompt / response shorthand::

       {"sample_id": "s1", "prompt": "2+2=", "response": "4"}

3. Pre-tokenized IDs + labels::

       {"sample_id": "s1", "input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]}

Paired contrastive reference JSONL wraps two arms under ``"positive"`` and
``"negative"`` with identical user prompts/media and distinct assistant answers.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CandidateRecord:
    """Validated candidate sample record with content digest."""

    sample_id: str
    modality: str
    payload: dict[str, Any]
    row_sha256: str
    task_type: str | None = None


@dataclass(frozen=True)
class PairedReferenceRecord:
    """Validated contrastive reference pair ``(positive, negative)``."""

    sample_id: str
    modality: str
    positive: dict[str, Any]
    negative: dict[str, Any]
    benchmark: str
    row_sha256: str


def _canonical_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _resolve_media_value(val: Any, base_dir: Path | None) -> Any:
    if isinstance(val, dict):
        patch = val.get("patch")
        if isinstance(patch, str) and patch:
            p = Path(patch)
            if not p.is_absolute() and base_dir is not None:
                p = (base_dir / p).resolve()
            out = dict(val)
            out["patch"] = str(p)
            return out
        return val
    if isinstance(val, str) and val:
        if val.startswith("{"):
            parsed = json.loads(val)
            return _resolve_media_value(parsed, base_dir)
        p = Path(val)
        if not p.is_absolute() and base_dir is not None:
            return str((base_dir / p).resolve())
    return val


def _normalize_payload(payload: dict[str, Any], base_dir: Path | None) -> dict[str, Any]:
    """Normalize stringified messages, strip inactive null media keys, and resolve relative paths."""
    out = copy.deepcopy(payload)
    raw_messages = out.get("messages")
    if isinstance(raw_messages, str):
        out["messages"] = json.loads(raw_messages)

    messages = out.get("messages")
    if isinstance(messages, list):
        for turn in messages:
            if not isinstance(turn, dict):
                continue
            content = turn.get("content")
            if not isinstance(content, list):
                continue
            cleaned_parts: list[dict[str, Any]] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                part = dict(item)
                kind = part.get("type")
                for field in ("text", "image", "video", "audio", "other"):
                    if field != kind and part.get(field) in (None, ""):
                        part.pop(field, None)
                if kind == "image" or "image" in part:
                    part["image"] = _resolve_media_value(part["image"], base_dir)
                if kind == "video" or "video" in part:
                    part["video"] = _resolve_media_value(part["video"], base_dir)
                cleaned_parts.append(part)
            turn["content"] = cleaned_parts

    for top_key in ("image", "video"):
        if top_key in out and out[top_key] is not None:
            out[top_key] = _resolve_media_value(out[top_key], base_dir)
    return out


def infer_modality(payload: dict[str, Any]) -> str:
    """Infer ``text``, ``image``, or ``video`` from a sample payload."""
    explicit = payload.get("modality")
    if isinstance(explicit, str) and explicit in ("text", "image", "video"):
        return explicit
    has_image = False
    has_video = False
    messages = payload.get("messages", [])
    if isinstance(messages, str):
        messages = json.loads(messages)
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    ptype = part.get("type")
                    if (ptype == "video" or "video" in part) and part.get("video") not in (None, ""):
                        has_video = True
                    elif (ptype == "image" or "image" in part) and part.get("image") not in (None, ""):
                        has_image = True
    if payload.get("video") not in (None, ""):
        has_video = True
    if payload.get("image") not in (None, ""):
        has_image = True
    if has_video:
        return "video"
    if has_image:
        return "image"
    return "text"


def _validate_sample_payload(payload: dict[str, Any], context: str) -> None:
    if "input_ids" in payload:
        ids = payload["input_ids"]
        labels = payload.get("labels", ids)
        if not isinstance(ids, list) or len(ids) < 2:
            raise ValueError(f"{context}: pre-tokenized input_ids must have length >= 2")
        if not isinstance(labels, list) or len(labels) != len(ids):
            raise ValueError(f"{context}: labels must match input_ids length")
        if not any(lbl != -100 for lbl in labels[1:]):
            raise ValueError(f"{context}: at least one shifted label must be != -100")
        return

    if "prompt" in payload and "response" in payload:
        if not str(payload["response"]).strip():
            raise ValueError(f"{context}: response must be non-empty")
        return

    messages = payload.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(
            f"{context}: expected 'messages' (>=2 turns), 'prompt'/'response', or 'input_ids'"
        )
    if messages[-1].get("role") != "assistant":
        raise ValueError(f"{context}: final message turn must have role='assistant'")
    last_text = _extract_text(messages[-1].get("content"))
    if not last_text.strip():
        raise ValueError(f"{context}: assistant content must be non-empty")


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type", "text") == "text"
        )
    return ""


def _prompt_signature(payload: dict[str, Any]) -> Any:
    if "input_ids" in payload:
        labels = payload.get("labels", payload["input_ids"])
        sup_start = next(
            (i for i, v in enumerate(labels) if v != -100), len(labels)
        )
        return ("ids_prefix", payload["input_ids"][:sup_start])
    if "prompt" in payload:
        return ("prompt", payload["prompt"], payload.get("image"), payload.get("video"))
    messages = payload["messages"]
    return ("messages_prefix", payload.get("system_prompt", ""), messages[:-1])


def _answer_signature(payload: dict[str, Any]) -> Any:
    if "input_ids" in payload:
        labels = payload.get("labels", payload["input_ids"])
        return [v for v in labels[1:] if v != -100]
    if "response" in payload:
        return str(payload["response"])
    return _extract_text(payload["messages"][-1].get("content"))


def load_candidate_jsonl(
    path: str | Path, *, max_records: int | None = None
) -> list[CandidateRecord]:
    """Read and validate candidate JSONL records, enforcing unique IDs."""
    src = Path(path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"candidate JSONL not found: {src}")
    base_dir = src.parent
    seen: set[str] = set()
    records: list[CandidateRecord] = []
    with src.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            sample_id = obj.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(f"{src}:{line_no}: missing non-empty string 'sample_id'")
            if sample_id in seen:
                raise ValueError(f"{src}:{line_no}: duplicate sample_id {sample_id!r}")
            seen.add(sample_id)
            row_sha = _canonical_sha256(obj)
            norm = _normalize_payload(obj, base_dir)
            _validate_sample_payload(norm, f"{src}:{line_no} ({sample_id})")
            task_type = norm.get("task_type")
            records.append(
                CandidateRecord(
                    sample_id=sample_id,
                    modality=infer_modality(norm),
                    payload=norm,
                    row_sha256=row_sha,
                    task_type=str(task_type) if isinstance(task_type, str) and task_type else None,
                )
            )
            if max_records is not None and len(records) >= max_records:
                break
    if not records:
        raise ValueError(f"candidate JSONL is empty: {src}")
    return records


def load_paired_reference_jsonl(
    paths: str | Path | list[str | Path],
    *,
    max_records: int | None = None,
) -> list[PairedReferenceRecord]:
    """Read and validate paired contrastive ``(positive, negative)`` JSONL files."""
    file_list = (
        [Path(paths).resolve()]
        if isinstance(paths, (str, Path))
        else [Path(p).resolve() for p in paths]
    )
    seen: set[str] = set()
    records: list[PairedReferenceRecord] = []
    for src in file_list:
        if not src.is_file():
            raise FileNotFoundError(f"paired reference JSONL not found: {src}")
        base_dir = src.parent
        with src.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                sample_id = obj.get("sample_id")
                if not isinstance(sample_id, str) or not sample_id:
                    raise ValueError(
                        f"{src}:{line_no}: missing non-empty string 'sample_id'"
                    )
                if sample_id in seen:
                    raise ValueError(
                        f"{src}:{line_no}: duplicate sample_id {sample_id!r}"
                    )
                seen.add(sample_id)
                row_sha = _canonical_sha256(obj)
                pos_raw = obj.get("positive")
                neg_raw = obj.get("negative")
                if not isinstance(pos_raw, dict) or not isinstance(neg_raw, dict):
                    raise ValueError(
                        f"{src}:{line_no} ({sample_id}): expected 'positive' and 'negative' dicts"
                    )
                pos = _normalize_payload(pos_raw, base_dir)
                neg = _normalize_payload(neg_raw, base_dir)
                _validate_sample_payload(pos, f"{src}:{line_no} ({sample_id}.positive)")
                _validate_sample_payload(neg, f"{src}:{line_no} ({sample_id}.negative)")
                if _prompt_signature(pos) != _prompt_signature(neg):
                    raise ValueError(
                        f"{src}:{line_no} ({sample_id}): positive and negative prompts/media differ"
                    )
                if _answer_signature(pos) == _answer_signature(neg):
                    raise ValueError(
                        f"{src}:{line_no} ({sample_id}): positive and negative answers are identical"
                    )
                modality = obj.get("modality") or infer_modality(pos)
                records.append(
                    PairedReferenceRecord(
                        sample_id=sample_id,
                        modality=modality,
                        positive=pos,
                        negative=neg,
                        benchmark=str(obj.get("benchmark", src.stem)),
                        row_sha256=row_sha,
                    )
                )
                if max_records is not None and len(records) >= max_records:
                    return records
    if not records:
        raise ValueError("paired reference JSONL input is empty")
    return records
