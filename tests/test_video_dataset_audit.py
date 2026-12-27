import csv
from pathlib import Path

import cv2
import pytest

from tools.audit_video_dataset import audit


def make_video(path: Path) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (32, 24)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG writer is unavailable in this environment")
    try:
        for _ in range(5):
            writer.write(__import__("numpy").zeros((24, 32, 3), dtype="uint8"))
    finally:
        writer.release()


def test_audit_reports_video_metadata_and_rights_fields(tmp_path):
    video = tmp_path / "data" / "videos" / "sample.avi"
    video.parent.mkdir(parents=True)
    make_video(video)

    manifest = tmp_path / "data" / "manifests" / "source_manifest.csv"
    manifest.parent.mkdir(parents=True)
    fields = [
        "path", "caption", "source_url", "license", "license_url",
        "creator", "attribution", "source_id",
    ]
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "path": "data/videos/sample.avi",
            "caption": "A sample scene",
            "source_url": "https://example.org/video",
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "creator": "Test Creator",
            "attribution": "Test Creator, CC BY 4.0",
            "source_id": "sample-001",
        })

    result = audit(manifest)
    assert result["total_entries"] == 1
    assert result["valid_videos"] == 1
    assert result["missing_or_unreadable"] == 0
    assert result["videos"][0]["frame_count"] == 5
    assert result["videos"][0]["width"] == 32
    assert result["videos"][0]["height"] == 24
    assert len(result["videos"][0]["sha256"]) == 64
    assert result["ready_for_manual_rights_review"] is True


def test_audit_rejects_missing_provenance(tmp_path):
    manifest = tmp_path / "data" / "manifests" / "source_manifest.csv"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        "path,caption,source_url,license,license_url,creator,attribution,source_id\n"
        ",A scene,,,,,,\n",
        encoding="utf-8",
    )
    result = audit(manifest)
    assert result["ready_for_manual_rights_review"] is False
    assert any("missing required field" in error for error in result["errors"])
