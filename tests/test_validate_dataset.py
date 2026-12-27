import json

import numpy as np
from PIL import Image

from tools.validate_dataset import validate_dataset


def make_clip(root, name, count=3):
    folder = root / name
    folder.mkdir()
    for index in range(count):
        Image.fromarray(np.full((8, 8, 3), index, dtype=np.uint8)).save(folder / f"{index:03}.png")
    return folder


def test_validates_frame_folder(tmp_path):
    make_clip(tmp_path, "walking", 3)
    report = validate_dataset(tmp_path, None, min_frames=3)
    assert report["ok"] is True
    assert report["clips"] == 1
    assert report["frames"] == 3


def test_reports_short_clip(tmp_path):
    make_clip(tmp_path, "short", 1)
    report = validate_dataset(tmp_path, None, min_frames=2)
    assert report["ok"] is False
    assert "only 1 frames" in report["issues"][0]


def test_reads_caption_manifest_and_reports_missing_folder(tmp_path):
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(json.dumps({"frames": "missing", "caption": "a person"}) + "\n",
                        encoding="utf-8")
    report = validate_dataset(tmp_path, manifest, min_frames=2)
    assert report["clips"] == 1
    assert report["ok"] is False
    assert "missing frame directory" in report["issues"][0]
