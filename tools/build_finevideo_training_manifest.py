"""Build a training JSONL only from audited, rights-reviewed FineVideo rows.

The input must be the output of tools.audit_video_dataset.py. Every row must
have readable media, complete provenance/licence fields, and an extracted
frame folder. This tool does not download media or validate legal sufficiency.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

RIGHTS_FIELDS = ("source_url", "license", "license_url", "creator", "attribution", "source_id")


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip())
    return value.strip("_") or "clip"


def build_training_rows(audited_csv: Path, frames_root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with audited_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"path", "caption", "media_status", *RIGHTS_FIELDS}
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValueError("Audited manifest missing columns: " + ", ".join(missing))
        for line, item in enumerate(reader, start=2):
            for field in RIGHTS_FIELDS:
                if not (item.get(field) or "").strip():
                    raise ValueError(f"line {line}: missing rights/provenance field '{field}'")
            if item.get("media_status") != "ok":
                raise ValueError(f"line {line}: media_status must be 'ok'")
            if not (item.get("caption") or "").strip():
                raise ValueError(f"line {line}: caption is empty")
            video_value = (item.get("resolved_path") or item.get("path") or "").strip()
            video_path = Path(video_value)
            if not video_path.is_file():
                raise ValueError(f"line {line}: video file does not exist: {video_path}")
            folder = frames_root / safe_name(item["source_id"])
            if not folder.is_dir():
                raise ValueError(f"line {line}: extracted frame folder missing: {folder}")
            frame_files = sorted(
                p for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
            if len(frame_files) < 2:
                raise ValueError(f"line {line}: need at least 2 extracted frames in {folder}")
            rows.append({"frames": str(folder.resolve()), "caption": item["caption"].strip(),
                         "source_id": item["source_id"].strip()})
    if not rows:
        raise ValueError("No audited video rows found")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audited-csv", required=True, type=Path)
    parser.add_argument("--frames-root", required=True, type=Path)
    parser.add_argument("--output", default=Path("data/manifests/finevideo_train.jsonl"), type=Path)
    args = parser.parse_args()
    rows = build_training_rows(args.audited_csv, args.frames_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} rights-reviewed clip entries to {args.output}")
    print("Run dataset validation and split by source clip before training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
