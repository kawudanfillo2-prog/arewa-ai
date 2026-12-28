import json
from pathlib import Path

from tools.import_finevideo_metadata import build_rows, make_caption


def test_make_caption_uses_title_description_storyline_and_scenes():
    metadata = {
        "title": "A walk",
        "description": "A person walks through a park.",
        "storylines": {"description": "A calm day outdoors."},
        "scenes": [{"title": "Walking", "activities": [{"description": "Walking on a path"}]}],
    }
    caption = make_caption(metadata)
    assert "A walk" in caption
    assert "A person walks through a park." in caption
    assert "A calm day outdoors." in caption
    assert "Walking" in caption


def test_build_rows_keeps_rights_fields_blank(tmp_path: Path):
    metadata_dir = tmp_path / "metadata"
    video_dir = tmp_path / "video"
    metadata_dir.mkdir()
    video_dir.mkdir()
    (metadata_dir / "abc123.json").write_text(json.dumps({
        "content_metadata": {
            "title": "Sample clip",
            "scenes": [{"title": "Opening"}],
            "qAndA": [{"question": "What?", "answer": "A sample."}],
        }
    }), encoding="utf-8")
    (video_dir / "abc123.mp4").write_bytes(b"not inspected by metadata importer")

    rows = build_rows(metadata_dir, video_dir)
    assert len(rows) == 1
    assert rows[0]["source_id"] == "abc123"
    assert rows[0]["path"].endswith("abc123.mp4")
    assert rows[0]["scene_count"] == 1
    assert rows[0]["qa_count"] == 1
    assert rows[0]["license"] == ""
    assert rows[0]["creator"] == ""
    assert rows[0]["attribution"] == ""


def test_build_rows_without_video_dir_is_metadata_only(tmp_path: Path):
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    (metadata_dir / "xyz.json").write_text(json.dumps({"title": "Title"}), encoding="utf-8")
    rows = build_rows(metadata_dir)
    assert rows[0]["path"] == ""
    assert rows[0]["source_url"].endswith("v=xyz")
