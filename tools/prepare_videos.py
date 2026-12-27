"""Extract evenly spaced frames from source videos for AREWA AI training.

Input: a directory of videos. Output: one folder per clip containing ordered JPG frames.
Requires OpenCV (opencv-python-headless).
"""

import argparse
import re
from pathlib import Path

import cv2


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def safe_name(value):
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip())
    return value.strip("_") or "clip"


def extract_video(video_path, output_dir, frame_count, image_size):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f"SKIP: cannot open {video_path}")
        return False

    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        capture.release()
        print(f"SKIP: no readable frames in {video_path}")
        return False

    indices = [round(i * (total - 1) / max(frame_count - 1, 1)) for i in range(frame_count)]
    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0

    for output_index, frame_index in enumerate(indices, start=1):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            continue
        height, width = frame.shape[:2]
        side = min(height, width)
        top = (height - side) // 2
        left = (width - side) // 2
        frame = frame[top:top + side, left:left + side]
        frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
        destination = output_dir / f"{output_index:04d}.jpg"
        if cv2.imwrite(str(destination), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
            written += 1

    capture.release()
    if written < frame_count:
        print(f"WARNING: {video_path.name}: wrote {written}/{frame_count} frames")
    else:
        print(f"OK: {video_path.name} -> {output_dir} ({written} frames)")
    return written >= frame_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Folder containing source videos")
    parser.add_argument("--output", default="data/videos", help="Output frame-folder dataset")
    parser.add_argument("--frames", type=int, default=8, help="Frames to sample per video")
    parser.add_argument("--size", type=int, default=64, help="Square frame size")
    args = parser.parse_args()

    if args.frames < 2 or args.size < 16:
        parser.error("--frames must be >= 2 and --size must be >= 16")

    source = Path(args.input)
    if not source.is_dir():
        parser.error(f"Input directory does not exist: {source}")

    videos = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if not videos:
        parser.error(f"No supported video files found in {source}")

    output_root = Path(args.output)
    successes = 0
    for video in videos:
        # Relative paths avoid collisions when source videos live in subfolders.
        relative = video.relative_to(source).with_suffix("")
        name = safe_name("_".join(relative.parts))
        if extract_video(video, output_root / name, args.frames, args.size):
            successes += 1

    print(f"Prepared {successes}/{len(videos)} videos in {output_root}")


if __name__ == "__main__":
    main()
