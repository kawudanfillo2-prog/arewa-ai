"""Build deterministic train/validation JSONL manifests from clip folders.

Each clip folder is one source video. Split at clip level to prevent frames from the
same source video leaking into both train and validation.
"""
import argparse
import json
import random
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Root containing one frame folder per source video")
    parser.add_argument("--output", default="data/manifests")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-frames", type=int, default=8)
    args = parser.parse_args()
    if not 0.0 < args.val_fraction < 1.0:
        parser.error("--val-fraction must be between 0 and 1")
    root = Path(args.data)
    if not root.is_dir():
        parser.error(f"Dataset directory does not exist: {root}")
    clips = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        count = sum(p.suffix.lower() in IMAGE_EXTENSIONS for p in folder.iterdir() if p.is_file())
        if count >= args.min_frames:
            clips.append({
                "frames": str(folder.resolve()),
                "caption": folder.name.replace("_", " ").replace("-", " ")
            })
    if len(clips) < 2:
        parser.error("Need at least two valid clip folders for a train/validation split")
    random.Random(args.seed).shuffle(clips)
    val_count = max(1, round(len(clips) * args.val_fraction))
    val_count = min(val_count, len(clips) - 1)
    validation, training = clips[:val_count], clips[val_count:]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name, items in (("train.jsonl", training), ("val.jsonl", validation)):
        path = output / name
        path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items),
                        encoding="utf-8")
        print(f"{path}: {len(items)} clips")
    print("Split complete. Each source clip appears in exactly one split.")


if __name__ == "__main__":
    main()
