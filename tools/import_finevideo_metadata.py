"""Convert FineVideo Explorer JSON metadata into a rights-review CSV.

This tool reads metadata only. It does not download video files, infer per-video
licences, or make the resulting rows training-ready. Human rights review is
required before any media is used for training or redistribution.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

FIELDS = [
    "path", "caption", "source_url", "license", "license_url",
    "creator", "attribution", "source_id", "metadata_path",
    "scene_count", "qa_count",
]


def _text(value: Any) -> str:
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, list):
        return " ".join(part for item in value if (part := _text(item)))
    if isinstance(value, dict):
        return _text(value.get("description", "")) or _text(value.get("title", ""))
    return ""


def make_caption(metadata: dict[str, Any]) -> str:
    """Build a concise caption from available title, description and storyline."""
    parts = []
    for value in (
        metadata.get("title"),
        metadata.get("description"),
        metadata.get("storylines", {}).get("description")
        if isinstance(metadata.get("storylines"), dict) else "",
    ):
        clean = _text(value)
        if clean and clean not in parts:
            parts.append(clean)

    scene_summaries = []
    for scene in metadata.get("scenes", []) or []:
        if not isinstance(scene, dict):
            continue
        title = _text(scene.get("title"))
        activities = [
            _text(item.get("description", ""))
            for item in (scene.get("activities", []) or [])
            if isinstance(item, dict)
        ]
        summary = title or "; ".join(item for item in activities if item)
        if summary and summary not in scene_summaries:
            scene_summaries.append(summary)
    if scene_summaries:
        parts.append("Scenes: " + "; ".join(scene_summaries[:8]))
    return " ".join(parts)


def load_metadata_file(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metadata = payload.get("content_metadata", payload)
    if not isinstance(metadata, dict):
        raise ValueError(f"{path}: content_metadata must be an object")
    return metadata


def build_rows(metadata_dir: Path, video_dir: Path | None = None) -> list[dict[str, Any]]:
    rows = []
    for metadata_path in sorted(metadata_dir.glob("*.json")):
        metadata = load_metadata_file(metadata_path)
        source_id = metadata_path.stem
        video_path = ""
        if video_dir is not None:
            candidate = video_dir / f"{source_id}.mp4"
            if candidate.is_file():
                video_path = str(candidate)
        rows.append({
            "path": video_path,
            "caption": make_caption(metadata),
            "source_url": f"https://www.youtube.com/watch?v={source_id}",
            # Deliberately blank: a dataset-level CC label is not proof of the
            # exact per-video licence, creator or attribution requirements.
            "license": "",
            "license_url": "",
            "creator": "",
            "attribution": "",
            "source_id": source_id,
            "metadata_path": str(metadata_path),
            "scene_count": len(metadata.get("scenes", []) or []),
            "qa_count": len(metadata.get("qAndA", []) or []),
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", required=True, type=Path)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("data/manifests/finevideo_rights_review.csv"))
    args = parser.parse_args()
    if not args.metadata_dir.is_dir():
        parser.error(f"Metadata directory does not exist: {args.metadata_dir}")
    rows = build_rows(args.metadata_dir, args.video_dir)
    if not rows:
        parser.error(f"No JSON metadata files found in {args.metadata_dir}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} metadata rows to {args.output}")
    print("Rights fields remain blank. Review each video's licence and attribution before use.")
    print("This metadata-only export is not a training manifest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
