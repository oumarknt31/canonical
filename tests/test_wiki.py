"""Offline tests for corpus loading and wiki parsing."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from canonical import wiki  # noqa: E402


def test_load_pages_ignores_blank_lines_and_duplicate_titles(tmp_path, monkeypatch):
    directory = tmp_path / "naruto"
    directory.mkdir()
    page = {"title": "Chakra", "sections": []}
    (directory / "pages.jsonl").write_text("\n" + json.dumps(page) + "\n\n" + json.dumps(page) + "\n")
    monkeypatch.setattr(wiki, "ANIME_DIR", tmp_path)
    assert wiki.load_pages("naruto") == [page]
