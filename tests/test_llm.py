"""Offline tests for model selection and response handling."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from canonical import llm  # noqa: E402


def test_pick_does_not_return_models_that_do_not_match():
    assert llm._pick(["gemini-flash-lite"], ["flash"], ["lite"]) is None
    assert llm._pick(["gemini-pro"], ["flash"], []) is None
    assert llm._pick(["gemini-flash"], ["flash"], []) == "gemini-flash"


def test_empty_embedding_request_needs_no_model_or_api():
    assert llm.embed([]) == []


def test_cached_text_does_not_require_gemini_sdk(monkeypatch):
    monkeypatch.setattr(llm, "model_name", lambda: "cached-model")
    monkeypatch.setattr(llm.store, "cache_get", lambda key: "cached response")
    assert llm.generate("prompt", cache_only=True) == "cached response"


def test_cached_embeddings_do_not_require_gemini_sdk(monkeypatch):
    monkeypatch.setattr(llm, "embed_model_name", lambda: "cached-model")
    monkeypatch.setattr(llm.store, "embed_get", lambda key: [1.0, 2.0])
    assert llm.embed(["example"]) == [[1.0, 2.0]]
