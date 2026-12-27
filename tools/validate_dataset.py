"""Validate AREWA AI frame folders and caption manifests before training."""
import argparse
import json
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def inspect_clip(folder, min_frames):
    issues = []
    if not folder.is_dir():
        return {"frames": 0, "issues": [f"missing frame directory: {folder}"]}
    files = sorted(p for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if len(files) < min_frames:
        issues.append(f"only {len(files)} frames; need at least {min_frames}")
    for path in files:
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as error:
            issues.append(f"unreadable image {path.name}: {error}")
    return {"frames": len(files), "issues": issues}


def validate_dataset(root, manifest, min_frames=8):
    root = Path(root).resolve()
    entries = []
    issues = []
    if manifest:
        manifest_path = Path(manifest)
        for line_number, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict) or not isinstance(item.get("caption"), str) or not item["caption"].strip():
                    raise ValueError("each entry needs a non-empty string caption")
                if not isinstance(item.get("frames"), str) or not item["frames"].strip():
                    raise ValueError("each entry needs a frames path")
                folder = Path(item["frames"])
                if not folder.is_absolute():
                    folder = root / folder
                entries.append((line_number, folder, item["caption"].strip()))
            except (json.JSONDecodeError, ValueError) as error:
                issues.append(f"{manifest_path}:{line_number}: {error}")
    else:
        entries = [(None, folder, folder.name.replace("_", " ").replace("-", " "))
                   for folder in sorted(root.iterdir()) if folder.is_dir()] if root.is_dir() else []
    if not entries and not issues:
        issues.append(f"no clip entries found under {root}")
    seen = set()
    clips_ok = 0
    total_frames = 0
    for line_number, folder, caption in entries:
        result = inspect_clip(folder, min_frames)
        total_frames += result["frames"]
        prefix = f"manifest line {line_number}: " if line_number is not None else ""
        issues.extend(prefix + issue for issue in result["issues"])
        if not result["issues"]:
            clips_ok += 1
        key = str(folder.resolve())
        if key in seen:
            issues.append(f"duplicate clip entry: {folder}")
        seen.add(key)
        if not caption:
            issues.append(f"empty caption for {folder}")
    return {
        "root": str(root),
        "clips": len(entries),
        "valid_clips": clips_ok,
        "frames": total_frames,
        "issues": issues,
        "ok": not issues,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/videos")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--min-frames", type=int, default=8)
    parser.add_argument("--report", default=None, help="Optional JSON report path")
    args = parser.parse_args()
    if args.min_frames < 1:
        parser.error("--min-frames must be at least 1")
    report = validate_dataset(args.data, args.manifest, args.min_frames)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(rendered + "\n", encoding="utf-8")
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
