#!/usr/bin/env python3
"""Generate original geometric images and deterministic smoke-test quality labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw


def generate(out_dir: Path, *, count: int = 8) -> dict:
    if count < 2:
        raise ValueError("count must be at least 2")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"dataset output must be new/empty: {out_dir}")
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    pairs, candidates, labels = [], [], []
    colors = (("red", "#dc2626"), ("green", "#16a34a"), ("blue", "#2563eb"))
    for i in range(count):
        color, fill = colors[i % len(colors)]
        wrong_color = colors[(i + 1) % len(colors)][0]
        image = Image.new("RGB", (224, 224), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((40, 40, 184, 184), fill=fill)
        media = f"images/square_{i:03d}.png"
        image.save(out_dir / media)

        def messages(answer: str, *, caption: bool = False, media: str = media) -> list[dict]:
            return [
                {"role": "user", "content": [
                    {"type": "image", "image": media},
                    {"type": "text", "text": (
                        "Describe the image." if caption else "What color is the square?"
                    )},
                ]},
                {"role": "assistant", "content": answer},
            ]

        pairs.append({
            "sample_id": f"reference_{i:03d}",
            "positive": {"messages": messages(f"The square is {color}.")},
            "negative": {"messages": messages(f"The square is {wrong_color}.")},
        })
        task = "qa" if i % 2 == 0 else "caption"
        for correct in (True, False):
            sid = f"candidate_{i:03d}_{'correct' if correct else 'incorrect'}"
            answer_color = color if correct else wrong_color
            candidates.append({
                "sample_id": sid, "modality": "image", "task_type": task,
                "messages": messages(
                    f"A {answer_color} square on a white background.", caption=task == "caption"
                ),
            })
            labels.append({
                "sample_id": sid, "task_type": task,
                "target_correctness": float(correct),
                "target_completeness": 1.0, "task_validity": 1.0,
                "label_source": "deterministic_synthetic_ground_truth",
            })
    hashes = {}
    for name, rows in (
        ("reference_pairs.jsonl", pairs),
        ("candidates.jsonl", candidates),
        ("quality_labels.jsonl", labels),
    ):
        content = "".join(json.dumps(row) + "\n" for row in rows)
        (out_dir / name).write_text(content, encoding="utf-8")
        hashes[name] = hashlib.sha256(content.encode("utf-8")).hexdigest()
    manifest = {
        "schema": "contrastive_is.dataset_bundle/v1",
        "name": out_dir.name, "reference_pairs": count, "candidates": 2 * count,
        "quality_labels": 2 * count, "sha256": hashes,
        "source": "Locally generated geometric images; no external media",
        "purpose": "Pipeline smoke test only; not a real-data correlation benchmark",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path,
        default=Path(__file__).resolve().parents[2] / "datasets" / "synthetic_correlation",
    )
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(generate(args.out_dir, count=args.count), indent=2))


if __name__ == "__main__":
    main()
