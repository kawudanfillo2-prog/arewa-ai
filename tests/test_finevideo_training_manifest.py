import csv
from pathlib import Path

import pytest

from tools.build_finevideo_training_manifest import build_training_rows


def _write_csv(path: Path, row: dict):
    fields = ["path", "resolved_path", "caption", "media_status", "source_url", "license",
              "license_url", "creator", "attribution", "source_id"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)


def _valid_row(video: Path):
    return {
        "path": "relative/source/abc123.mp4", "resolved_path": str(video), "caption": "A person walking in a park.",
        "media_status": "ok", "source_url": "https://example.org/video",
        "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "creator": "Example creator", "attribution": "Video by Example creator",
        "source_id": "abc123",
    }


def test_build_training_rows_requires_audited_media_and_rights(tmp_path: Path):
    video = tmp_path / "abc123.mp4"
    video.write_bytes(b"placeholder")
    frames = tmp_path / "frames" / "abc123"
    frames.mkdir(parents=True)
    (frames / "0001.jpg").write_bytes(b"frame")
    (frames / "0002.jpg").write_bytes(b"frame")
    manifest = tmp_path / "audited.csv"
    _write_csv(manifest, _valid_row(video))

    rows = build_training_rows(manifest, frames.parent)
    assert len(rows) == 1
    assert rows[0]["caption"] == "A person walking in a park."
    assert rows[0]["source_id"] == "abc123"
    assert rows[0]["frames"] == str(frames.resolve())


def test_build_training_rows_blocks_missing_rights(tmp_path: Path):
    video = tmp_path / "abc123.mp4"
    video.write_bytes(b"placeholder")
    frames = tmp_path / "frames" / "abc123"
    frames.mkdir(parents=True)
    (frames / "0001.jpg").write_bytes(b"frame")
    (frames / "0002.jpg").write_bytes(b"frame")
    row = _valid_row(video)
    row["license"] = ""
    manifest = tmp_path / "audited.csv"
    _write_csv(manifest, row)

    with pytest.raises(ValueError, match="license"):
        build_training_rows(manifest, frames.parent)


def test_build_training_rows_blocks_unreadable_media(tmp_path: Path):
    video = tmp_path / "abc123.mp4"
    video.write_bytes(b"placeholder")
    frames = tmp_path / "frames" / "abc123"
    frames.mkdir(parents=True)
    (frames / "0001.jpg").write_bytes(b"frame")
    (frames / "0002.jpg").write_bytes(b"frame")
    row = _valid_row(video)
    row["media_status"] = "unreadable"
    manifest = tmp_path / "audited.csv"
    _write_csv(manifest, row)

    with pytest.raises(ValueError, match="media_status"):
        build_training_rows(manifest, frames.parent)
