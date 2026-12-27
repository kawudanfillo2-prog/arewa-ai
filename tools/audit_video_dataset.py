"""Audit a local video manifest before any AREWA AI training run.

Expected CSV columns:
path,caption,source_url,license,license_url,creator,attribution,source_id

This tool never downloads, uploads, or trains on media. It computes technical
metadata and checks that provenance/licensing fields are present.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2


REQUIRED_COLUMNS = (
    "path", "caption", "source_url", "license", "license_url",
    "creator", "attribution", "source_id",
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_video(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("OpenCV could not open video")
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if frames <= 0 or fps <= 0 or width <= 0 or height <= 0:
            raise ValueError("Video has invalid frame count, FPS, or dimensions")
        return {
            "frame_count": frames,
            "fps": round(fps, 4),
            "width": width,
            "height": height,
            "duration_seconds": round(frames / fps, 4),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    finally:
        capture.release()


def audit(manifest_path: Path) -> dict[str, Any]:
    base = manifest_path.parent.parent.parent
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    hash_to_rows: dict[str, list[int]] = defaultdict(list)

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing_columns = [name for name in REQUIRED_COLUMNS if name not in (reader.fieldnames or [])]
        if missing_columns:
            raise ValueError("Manifest missing columns: " + ", ".join(missing_columns))

        for line_number, source in enumerate(reader, start=2):
            row: dict[str, Any] = {"manifest_line": line_number, **source}
            for field in REQUIRED_COLUMNS:
                if not (source.get(field) or "").strip():
                    errors.append(f"line {line_number}: missing required field '{field}'")

            raw_path = Path((source.get("path") or "").strip())
            video_path = raw_path if raw_path.is_absolute() else (base / raw_path).resolve()
            row["resolved_path"] = str(video_path)
            if not video_path.is_file():
                errors.append(f"line {line_number}: video file not found: {video_path}")
                row["media_status"] = "missing"
            else:
                try:
                    row.update(inspect_video(video_path))
                    row["media_status"] = "ok"
                    hash_to_rows[row["sha256"]].append(line_number)
                except Exception as exc:  # report each bad clip, continue auditing
                    errors.append(f"line {line_number}: cannot inspect video: {exc}")
                    row["media_status"] = "unreadable"
            rows.append(row)

    duplicates = {digest: lines for digest, lines in hash_to_rows.items() if len(lines) > 1}
    for digest, lines in duplicates.items():
        errors.append(f"duplicate video content sha256={digest} at manifest lines {lines}")

    valid_rows = [row for row in rows if row.get("media_status") == "ok"]
    report = {
        "manifest": str(manifest_path),
        "total_entries": len(rows),
        "valid_videos": len(valid_rows),
        "missing_or_unreadable": len(rows) - len(valid_rows),
        "total_size_bytes": sum(int(row.get("size_bytes", 0)) for row in valid_rows),
        "total_duration_seconds": round(sum(float(row.get("duration_seconds", 0)) for row in valid_rows), 4),
        "unique_sha256_count": len(hash_to_rows),
        "duplicate_groups": duplicates,
        "errors": errors,
        "ready_for_manual_rights_review": not errors and bool(rows),
        "note": "Technical audit only; it does not verify that a licence is legally sufficient.",
        "videos": rows,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--report", type=Path, default=Path("runs/video_dataset_audit.json"))
    parser.add_argument("--output-manifest", type=Path, default=Path("runs/audited_video_manifest.csv"))
    args = parser.parse_args()

    try:
        report = audit(args.manifest)
    except Exception as exc:
        print(f"AUDIT ERROR: {exc}", file=sys.stderr)
        return 2

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    output_rows = report["videos"]
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(
        key for row in output_rows for key in row.keys()
    )) if output_rows else ["manifest_line", "path", "caption", "media_status"]
    with args.output_manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)

    print(json.dumps({key: report[key] for key in (
        "total_entries", "valid_videos", "missing_or_unreadable",
        "total_size_bytes", "total_duration_seconds", "errors",
    )}, indent=2))
    return 0 if report["ready_for_manual_rights_review"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
