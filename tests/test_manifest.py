import json
from pathlib import Path

from tools.build_manifest import IMAGE_EXTENSIONS


def test_manifest_extensions_are_image_types():
    assert ".jpg" in IMAGE_EXTENSIONS
    assert ".png" in IMAGE_EXTENSIONS


def test_manifest_jsonl_round_trip(tmp_path):
    item = {"frames": str(tmp_path / "clip_a"), "caption": "a person walking"}
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert loaded == item
