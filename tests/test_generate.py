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
