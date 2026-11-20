#!/usr/bin/env python3
"""Export a multimodal dataset bundle from authorized private sources.

Supports:
- Deterministic random subsampling of reference pairs (``--num-pairs 200``) and
  stratified QA/Caption candidates (``--num-qa 100 --num-caption 100``).
- Optional aspect-preserving image downscaling + JPEG compression
  (``--max-image-pixels`` + ``--jpeg-quality``) so the entire dataset bundle fits
  in a small local bundle. Compression does not establish redistribution rights.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import random
import shutil
import threading
from typing import Any

import numpy as np
from PIL import Image


def _file_sha256(path: Path, *, start: int = 0, size: int | None = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        if start > 0:
            fh.seek(start)
        remaining = size
        while True:
            chunk_len = 1 << 20 if remaining is None else min(1 << 20, remaining)
            if chunk_len <= 0:
                break
            data = fh.read(chunk_len)
            if not data:
                break
            h.update(data)
            if remaining is not None:
                remaining -= len(data)
    return h.hexdigest()


def _detect_ext(path: Path, *, start: int = 0) -> str:
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"):
        return ".jpg" if suffix == ".jpeg" else suffix
    with path.open("rb") as fh:
        if start > 0:
            fh.seek(start)
        head = fh.read(16)
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    return ".jpg"


def _write_or_compress_job(
    task: tuple[Path, int, int | None, Path, int | None, int],
) -> None:
    src, start, size, dst, max_pixels, jpeg_quality = task
    if dst.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{threading.get_ident()}.tmp")

    if max_pixels is not None and max_pixels > 0:
        if start == 0 and (size is None or size == src.stat().st_size):
            with Image.open(src) as im:
                rgb = im.convert("RGB")
        else:
            assert size is not None
            with src.open("rb") as fh:
                fh.seek(start)
                blob = fh.read(size)
            with Image.open(io.BytesIO(blob)) as im:
                rgb = im.convert("RGB")
        w, h = rgb.size
        if w * h > max_pixels:
            scale = math.sqrt(max_pixels / float(w * h))
            rgb = rgb.resize(
                (max(28, int(w * scale)), max(28, int(h * scale))),
                Image.Resampling.BICUBIC,
            )
        rgb.save(tmp, format="JPEG", quality=jpeg_quality, optimize=True)
    elif start == 0 and (size is None or size == src.stat().st_size):
        shutil.copyfile(src, tmp)
    else:
        assert size is not None
        with src.open("rb") as rfh, tmp.open("wb") as wfh:
            rfh.seek(start)
            remaining = size
            while remaining > 0:
                buf = rfh.read(min(1 << 20, remaining))
                if not buf:
                    raise EOFError(f"unexpected EOF reading byte slice from {src}")
                wfh.write(buf)
                remaining -= len(buf)
    tmp.replace(dst)


def _parse_messages(raw: Any) -> list[dict[str, Any]]:
    msgs = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(msgs, list) or len(msgs) < 2:
        raise ValueError("expected >= 2 message turns")
    return msgs


def _export_reference_pairs(
    source_pairs: Path,
    out_dir: Path,
    *,
    num_pairs: int | None,
    seed: int,
    max_image_pixels: int | None,
    jpeg_quality: int,
    workers: int,
) -> tuple[int, int]:
    raw_rows = [
        json.loads(line)
        for line in source_pairs.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if num_pairs is not None and 0 < num_pairs < len(raw_rows):
        rng = random.Random(seed)
        chosen_indices = sorted(rng.sample(range(len(raw_rows)), num_pairs))
        raw_rows = [raw_rows[i] for i in chosen_indices]

    compress = max_image_pixels is not None and max_image_pixels > 0
    copy_map: dict[
        tuple[str, int, int | None], tuple[str, Path, int, int | None, Path]
    ] = {}
    exported_rows: list[dict[str, Any]] = []

    def _rewrite_arm(arm: dict[str, Any]) -> dict[str, Any]:
        msgs = _parse_messages(arm["messages"])
        out_msgs: list[dict[str, Any]] = []
        for turn in msgs:
            role = turn["role"]
            out_parts: list[dict[str, Any]] = []
            for item in turn["content"]:
                kind = item.get("type")
                if kind == "text":
                    out_parts.append({"type": "text", "text": str(item["text"])})
                elif kind == "image":
                    spec = item["image"]
                    if isinstance(spec, str):
                        src_p = Path(spec).resolve()
                        start, size = 0, None
                        max_px = item.get("max_pixels")
                    else:
                        src_p = Path(spec["patch"]).resolve()
                        start = int(spec.get("start_num", 0))
                        size = int(spec["size"]) if "size" in spec else None
                        max_px = spec.get("max_pixels", item.get("max_pixels"))
                    if not src_p.is_file():
                        raise FileNotFoundError(f"missing reference image: {src_p}")
                    key = (str(src_p), start, size)
                    if key not in copy_map:
                        digest = _file_sha256(src_p, start=start, size=size)[:20]
                        ext = ".jpg" if compress else _detect_ext(src_p, start=start)
                        rel = f"images/reference/{digest}{ext}"
                        copy_map[key] = (rel, src_p, start, size, out_dir / rel)
                    rel_path = copy_map[key][0]
                    part: dict[str, Any] = {"type": "image", "image": rel_path}
                    if isinstance(max_px, int) and max_px > 0 and not compress:
                        part["max_pixels"] = int(max_px)
                    out_parts.append(part)
                else:
                    raise ValueError(f"unsupported reference content type: {kind!r}")
            out_msgs.append({"role": role, "content": out_parts})
        res: dict[str, Any] = {"messages": out_msgs}
        sys_p = arm.get("system_prompt")
        if isinstance(sys_p, str) and sys_p.strip():
            res["system_prompt"] = sys_p
        return res

    for row in raw_rows:
        sid = str(row["sample_id"])
        pos = _rewrite_arm(row["positive"])
        neg = _rewrite_arm(row["negative"])
        exported_rows.append(
            {
                "sample_id": sid,
                "modality": "image",
                "benchmark": "image_contrastive_reference",
                "positive": pos,
                "negative": neg,
            }
        )

    dedup_tasks = {
        str(dst): (src, start, size, dst, max_image_pixels, jpeg_quality)
        for _, src, start, size, dst in copy_map.values()
    }
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(_write_or_compress_job, dedup_tasks.values()))

    pairs_out = out_dir / "reference_pairs.jsonl"
    pairs_out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in exported_rows),
        encoding="utf-8",
    )
    return len(exported_rows), len(dedup_tasks)


def _export_candidates_and_labels(
    source_qa: Path,
    source_caption: Path,
    source_labels: Path,
    source_media_dir: Path,
    out_dir: Path,
    *,
    num_qa: int | None,
    num_caption: int | None,
    seed: int,
    max_image_pixels: int | None,
    jpeg_quality: int,
    workers: int,
) -> tuple[int, int, int, dict[str, int]]:
    qa_rows = [
        json.loads(line)
        for line in source_qa.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cap_rows = [
        json.loads(line)
        for line in source_caption.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    lbl_rows = [
        json.loads(line)
        for line in source_labels.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    agent_input_path = source_media_dir / "AGENT_INPUT.jsonl"
    agent_by_blind = {
        r["blind_id"]: r
        for r in (
            json.loads(line)
            for line in agent_input_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    lbl_by_sid = {r["sample_id"]: r for r in lbl_rows}

    if {r["sample_id"] for r in qa_rows + cap_rows} != set(lbl_by_sid):
        raise ValueError("candidate IDs and label IDs do not match 1-to-1")

    if num_qa is not None and 0 < num_qa < len(qa_rows):
        rng_qa = random.Random(seed + 101)
        qa_idx = sorted(rng_qa.sample(range(len(qa_rows)), num_qa))
        qa_rows = [qa_rows[i] for i in qa_idx]

    if num_caption is not None and 0 < num_caption < len(cap_rows):
        rng_cap = random.Random(seed + 202)
        cap_idx = sorted(rng_cap.sample(range(len(cap_rows)), num_caption))
        cap_rows = [cap_rows[i] for i in cap_idx]

    cand_source: list[dict[str, Any]] = []
    for idx in range(max(len(qa_rows), len(cap_rows))):
        if idx < len(qa_rows):
            cand_source.append(qa_rows[idx])
        if idx < len(cap_rows):
            cand_source.append(cap_rows[idx])

    compress = max_image_pixels is not None and max_image_pixels > 0
    copy_map: dict[str, tuple[str, Path, int, int | None, Path]] = {}
    exported_candidates: list[dict[str, Any]] = []
    exported_labels: list[dict[str, Any]] = []
    axes = ("target_correctness", "target_completeness", "task_validity")

    for cand in cand_source:
        sid = str(cand["sample_id"])
        task_type = str(cand["task_type"])
        lbl = lbl_by_sid[sid]
        blind_id = lbl["blind_id"]
        agent_row = agent_by_blind[blind_id]

        orig_msgs = _parse_messages(cand["row"]["messages"])
        ag_msgs = _parse_messages(agent_row["messages"])
        ag_images = [
            it["image"]
            for m in ag_msgs
            for it in m["content"]
            if isinstance(it, dict) and it.get("type") == "image"
        ]
        img_cursor = 0

        out_msgs: list[dict[str, Any]] = []
        for turn in orig_msgs:
            role = turn["role"]
            out_parts: list[dict[str, Any]] = []
            for item in turn["content"]:
                kind = item.get("type")
                if kind == "text":
                    out_parts.append({"type": "text", "text": str(item["text"])})
                elif kind == "image":
                    rel_src = ag_images[img_cursor]
                    img_cursor += 1
                    src_p = (source_media_dir / rel_src).resolve()
                    if not src_p.is_file():
                        raise FileNotFoundError(f"missing candidate image: {src_p}")
                    key = str(src_p)
                    if key not in copy_map:
                        digest = _file_sha256(src_p)[:20]
                        ext = ".jpg" if compress else _detect_ext(src_p)
                        rel = f"images/candidates/{digest}{ext}"
                        copy_map[key] = (rel, src_p, 0, None, out_dir / rel)
                    part: dict[str, Any] = {
                        "type": "image",
                        "image": copy_map[key][0],
                    }
                    orig_spec = item.get("image")
                    max_px = (
                        orig_spec.get("max_pixels")
                        if isinstance(orig_spec, dict)
                        else item.get("max_pixels")
                    )
                    if isinstance(max_px, int) and max_px > 0 and not compress:
                        part["max_pixels"] = int(max_px)
                    out_parts.append(part)
                else:
                    raise ValueError(f"unsupported candidate content type: {kind!r}")
            out_msgs.append({"role": role, "content": out_parts})

        if img_cursor != len(ag_images):
            raise ValueError(f"image count mismatch on candidate {sid}")

        cand_out: dict[str, Any] = {
            "sample_id": sid,
            "modality": "image",
            "task_type": task_type,
            "messages": out_msgs,
        }
        sys_p = cand["row"].get("system_prompt")
        if isinstance(sys_p, str) and sys_p.strip():
            cand_out["system_prompt"] = sys_p
        exported_candidates.append(cand_out)

        raw_panel = lbl["labels"]
        judge_names = sorted(raw_panel.keys())
        panel_out: list[dict[str, Any]] = []
        valid_counts = {ax: 0 for ax in axes}
        axis_means: dict[str, float | None] = {}

        for j_idx, j_key in enumerate(judge_names, start=1):
            rec = raw_panel[j_key]
            status = "valid" if rec.get("status") in ("valid", "ok") else "invalid"
            l_dict = rec.get("label") or {}
            clean_scores: dict[str, float | None] = {}
            for ax in axes:
                val = l_dict.get(ax)
                if (
                    status == "valid"
                    and isinstance(val, (int, float))
                    and val in (0, 0.5, 1)
                ):
                    clean_scores[ax] = float(val)
                    valid_counts[ax] += 1
                else:
                    clean_scores[ax] = None
            panel_out.append(
                {
                    "judge": f"judge_{j_idx}",
                    "status": status,
                    **clean_scores,
                }
            )

        n_judges = len(judge_names)
        for ax in axes:
            vals = [p[ax] for p in panel_out if p[ax] is not None]
            axis_means[ax] = (
                float(np.mean(vals)) if len(vals) == n_judges and n_judges > 0 else None
            )

        exported_labels.append(
            {
                "sample_id": sid,
                "modality": "image",
                "task_type": task_type,
                "expected_judges": n_judges,
                "valid_judges": valid_counts,
                **axis_means,
                "judge_panel": panel_out,
            }
        )

    dedup_tasks = {
        str(dst): (src, start, size, dst, max_image_pixels, jpeg_quality)
        for _, src, start, size, dst in copy_map.values()
    }
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(_write_or_compress_job, dedup_tasks.values()))

    (out_dir / "candidates.jsonl").write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in exported_candidates
        ),
        encoding="utf-8",
    )
    (out_dir / "quality_labels.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in exported_labels),
        encoding="utf-8",
    )
    return (
        len(exported_candidates),
        len(dedup_tasks),
        len(exported_labels),
        {"qa": len(qa_rows), "caption": len(cap_rows)},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-pairs", type=Path, required=True, help="Source paired image JSONL")
    parser.add_argument("--source-qa", type=Path, required=True, help="Source QA candidate JSONL")
    parser.add_argument("--source-caption", type=Path, required=True, help="Source Caption candidate JSONL")
    parser.add_argument("--source-labels", type=Path, required=True, help="Source 5-judge labels JSONL")
    parser.add_argument("--source-media-dir", type=Path, required=True, help="Decoded candidate media directory")
    parser.add_argument(
        "--source-provenance", type=Path, required=True,
        help="JSON with sources (id/version/license/attribution) and redistribution status",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Target standalone dataset bundle directory")
    parser.add_argument("--num-pairs", type=int, default=None, help="Randomly sample N reference pairs (e.g. 200)")
    parser.add_argument("--num-qa", type=int, default=None, help="Randomly sample N QA candidates (e.g. 100)")
    parser.add_argument("--num-caption", type=int, default=None, help="Randomly sample N Caption candidates (e.g. 100)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed for sampling")
    parser.add_argument("--max-image-pixels", type=int, default=None, help="Resize images to <= N pixels and save JPEG")
    parser.add_argument("--jpeg-quality", type=int, default=75, help="JPEG quality when --max-image-pixels is set")
    parser.add_argument("--workers", type=int, default=16, help="Parallel worker threads")
    args = parser.parse_args()

    provenance = json.loads(args.source_provenance.read_text(encoding="utf-8"))
    sources = provenance.get("sources")
    if (
        provenance.get("redistribution") not in ("approved", "not_approved", "unknown")
        or not isinstance(sources, list) or not sources
        or any(
            not isinstance(source, dict)
            or any(not isinstance(source.get(key), str) or not source[key].strip()
                   for key in ("id", "version", "license", "attribution"))
            for source in sources
        )
    ):
        parser.error("source provenance must declare sources and redistribution status")
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"export output directory must be new/empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    n_pairs, n_ref_imgs = _export_reference_pairs(
        args.source_pairs.resolve(),
        out_dir,
        num_pairs=args.num_pairs,
        seed=args.seed,
        max_image_pixels=args.max_image_pixels,
        jpeg_quality=args.jpeg_quality,
        workers=args.workers,
    )
    n_cands, n_cand_imgs, n_lbls, breakdown = _export_candidates_and_labels(
        args.source_qa.resolve(),
        args.source_caption.resolve(),
        args.source_labels.resolve(),
        args.source_media_dir.resolve(),
        out_dir,
        num_qa=args.num_qa,
        num_caption=args.num_caption,
        seed=args.seed,
        max_image_pixels=args.max_image_pixels,
        jpeg_quality=args.jpeg_quality,
        workers=args.workers,
    )

    manifest = {
        "schema": "contrastive_is.dataset_bundle/v1",
        "name": out_dir.name,
        "provenance": provenance,
        "seed": args.seed,
        "max_image_pixels": args.max_image_pixels,
        "jpeg_quality": args.jpeg_quality if args.max_image_pixels else None,
        "reference_pairs": n_pairs,
        "unique_reference_images": n_ref_imgs,
        "candidates": n_cands,
        "candidate_breakdown": breakdown,
        "unique_candidate_images": n_cand_imgs,
        "quality_labels": n_lbls,
        "sha256": {
            "reference_pairs.jsonl": _file_sha256(out_dir / "reference_pairs.jsonl"),
            "candidates.jsonl": _file_sha256(out_dir / "candidates.jsonl"),
            "quality_labels.jsonl": _file_sha256(out_dir / "quality_labels.jsonl"),
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
