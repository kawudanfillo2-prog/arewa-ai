"""Create a tiny deterministic moving-shape dataset for AREWA AI smoke tests.

This is synthetic data for checking the data/training pipeline only. It is not
representative of real videos and cannot teach the model realistic motion.
"""
import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw


def make_dataset(output, clips=4, frames=8, size=64):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    captions = []
    for clip_index in range(clips):
        folder = output / f"toy_motion_{clip_index + 1:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        color = (
            70 + (clip_index * 37) % 160,
            80 + (clip_index * 61) % 150,
            90 + (clip_index * 83) % 140,
        )
        for frame_index in range(frames):
            image = Image.new("RGB", (size, size), (12, 18, 30))
            draw = ImageDraw.Draw(image)
            # Each clip follows a distinct deterministic trajectory.
            phase = 2.0 * math.pi * frame_index / frames
            center_x = int(size * (0.5 + 0.25 * math.sin(phase + clip_index)))
            center_y = int(size * (0.5 + 0.22 * math.cos(phase * (1 + clip_index % 2))))
            radius = max(4, size // 9)
            if clip_index % 2 == 0:
                draw.ellipse(
                    (center_x - radius, center_y - radius,
                     center_x + radius, center_y + radius),
                    fill=color,
                )
            else:
                draw.rectangle(
                    (center_x - radius, center_y - radius,
                     center_x + radius, center_y + radius),
                    fill=color,
                )
            # A fixed horizontal reference line makes frame changes visible.
            draw.line((4, size - 7, size - 4, size - 7), fill=(55, 65, 85), width=2)
            image.save(folder / f"{frame_index + 1:04d}.jpg", quality=92)
        captions.append({
            "frames": str(folder.resolve()),
            "caption": "a simple colored shape moving across a dark background",
        })
    manifest_dir = output.parent / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    train_path = manifest_dir / "train.jsonl"
    train_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in captions),
        encoding="utf-8",
    )
    print(f"Created {clips} synthetic clips x {frames} frames in {output}")
    print(f"Training manifest: {train_path}")
    print("Use only to smoke-test the pipeline; this does not train a useful video generator.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/toy_videos")
    parser.add_argument("--clips", type=int, default=4)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--size", type=int, default=64)
    args = parser.parse_args()
    if args.clips < 1 or args.frames < 2 or args.size < 16:
        parser.error("--clips must be >= 1, --frames >= 2, and --size >= 16")
    make_dataset(args.output, args.clips, args.frames, args.size)


if __name__ == "__main__":
    main()
