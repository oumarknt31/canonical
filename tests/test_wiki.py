"""Offline tests for corpus loading and wiki parsing."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from canonical import wiki  # noqa: E402


def test_load_pages_ignores_blank_lines_and_duplicate_titles(tmp_path, monkeypatch):
    directory = tmp_path / "naruto"
    directory.mkdir()
    page = {"title": "Chakra", "sections": []}
    (directory / "pages.jsonl").write_text("\n" + json.dumps(page) + "\n\n" + json.dumps(page) + "\n")
    monkeypatch.setattr(wiki, "ANIME_DIR", tmp_path)
    assert wiki.load_pages("naruto") == [page]


def test_api_reports_mediawiki_errors(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"error": {"code": "badvalue", "info": "Invalid page"}}

    monkeypatch.setattr(wiki.SESSION, "get", lambda *args, **kwargs: Response())
    monkeypatch.setattr(wiki.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="Invalid page"):
        wiki._api("naruto", action="parse")


def test_nested_list_text_is_not_duplicated():
    html = ("<div class='mw-parser-output'><ul><li>One two three four five six seven eight nine ten "
            "<ul><li>eleven twelve thirteen fourteen fifteen sixteen</li></ul></li></ul></div>")
    sections = wiki.clean_sections(html)
    assert len(sections) == 1
    assert sections[0]["text"].count("eleven") == 1


def test_resume_adds_missing_final_newline(tmp_path, monkeypatch):
    directory = tmp_path / "naruto"
    directory.mkdir()
    old = {"query": "old", "title": "Old", "sections": []}
    (directory / "pages.jsonl").write_text(json.dumps(old))
    monkeypatch.setattr(wiki, "ANIME_DIR", tmp_path)
    monkeypatch.setattr(wiki, "ANIME", {"naruto": {"wiki": "naruto", "pages": ["old", "new"]}})
    monkeypatch.setattr(wiki, "resolve_title", lambda wiki_name, query: query)
    monkeypatch.setattr(wiki, "fetch_page", lambda wiki_name, title: {"title": title, "sections": []})
    wiki.fetch_anime("naruto", log=lambda *_: None)
    assert [page["title"] for page in wiki.load_pages("naruto")] == ["Old", "new"]
