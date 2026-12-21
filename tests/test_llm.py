"""Offline tests for model selection and response handling."""
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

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


def test_incomplete_embedding_batch_is_rejected(monkeypatch):
    types = SimpleNamespace(EmbedContentConfig=lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(genai=SimpleNamespace(types=types)))
    monkeypatch.setitem(sys.modules, "google.genai", SimpleNamespace(types=types))
    monkeypatch.setattr(llm, "embed_model_name", lambda: "model")
    monkeypatch.setattr(llm.store, "embed_get", lambda key: None)
    monkeypatch.setattr(llm, "_wait_embed_turn", lambda n: None)
    monkeypatch.setattr(llm, "client", lambda: SimpleNamespace(
        models=SimpleNamespace(embed_content=lambda **kwargs: SimpleNamespace(embeddings=[]))))
    with pytest.raises(llm.LLMError, match="Expected 1 embeddings, received 0"):
        llm.embed(["example"])


def test_parse_json_with_extra_prose_and_braces():
    assert llm.parse_json('Result: {"ok": true} (example {not json})') == {"ok": True}


def test_empty_embedding_vector_is_rejected(monkeypatch):
    types = SimpleNamespace(EmbedContentConfig=lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(genai=SimpleNamespace(types=types)))
    monkeypatch.setitem(sys.modules, "google.genai", SimpleNamespace(types=types))
    monkeypatch.setattr(llm, "embed_model_name", lambda: "model")
    monkeypatch.setattr(llm.store, "embed_get", lambda key: None)
    monkeypatch.setattr(llm, "_wait_embed_turn", lambda n: None)
    monkeypatch.setattr(llm, "client", lambda: SimpleNamespace(models=SimpleNamespace(
        embed_content=lambda **kwargs: SimpleNamespace(embeddings=[SimpleNamespace(values=[])]))))
    with pytest.raises(llm.LLMError, match="empty vector"):
        llm.embed(["example"])
