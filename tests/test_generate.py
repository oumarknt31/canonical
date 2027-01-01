"""Offline tests for generation helpers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from canonical import generate  # noqa: E402


def test_retrieval_stops_at_cap(monkeypatch):
    class FakeIndex:
        calls = 0

        def search(self, query, k):
            self.calls += 1
            return [{"id": str(self.calls)}]

    index = FakeIndex()
    monkeypatch.setattr(generate.Index, "load", lambda anime: index)
    assert generate.retrieve_for("naruto", ["one", "two"], cap=1) == [{"id": "1"}]
    assert index.calls == 1
    assert generate.retrieve_for("naruto", ["one"], cap=0) == []
    assert index.calls == 1


def test_verifying_cs_claims_does_not_require_a_corpus_index(monkeypatch):
    def fail_if_loaded(anime):
        raise AssertionError("corpus index should not be loaded")

    monkeypatch.setattr(generate.Index, "load", fail_if_loaded)
    monkeypatch.setattr(generate.llm, "generate_json", lambda *args, **kwargs: {
        "verdicts": [{"i": 0, "verdict": "supported", "evidence": [], "note": ""}]
    })
    from canonical.config import load_card
    claims = [{"type": "cs", "text": "A stack is last in, first out."}]
    assert generate.verify_claims("naruto", load_card("stack"), claims)[0]["verdict"] == "supported"
    assert generate.verify_claims("naruto", load_card("stack"), []) == []
