"""Thin Gemini wrapper: picks an available model, spaces calls under the free-tier rate limit,
retries on 429/5xx, returns parsed JSON, and caches every response in SQLite by a hash of
(model, system, prompt, sample). Re-running an experiment costs nothing and gives identical output.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time

from . import store
from .config import DATA, GEMINI_API_KEY, GEMINI_EMBED_MODEL, GEMINI_MODEL, GEMINI_RPM

# The auto-picked model names are remembered here so cached results stay usable offline.
CHOICE = DATA / "model_choice.json"


def _remember(kind: str, name: str) -> None:
    d = json.loads(CHOICE.read_text()) if CHOICE.exists() else {}
    d[kind] = name
    CHOICE.parent.mkdir(parents=True, exist_ok=True)
    CHOICE.write_text(json.dumps(d, indent=1))


def _recall(kind: str) -> str | None:
    return json.loads(CHOICE.read_text()).get(kind) if CHOICE.exists() else None


class LLMError(RuntimeError):
    pass


class DailyQuotaError(LLMError):
    """The free tier's per-day cap is used up; rerun after it resets (midnight Pacific)."""


_client = None
_model = GEMINI_MODEL or None
_embed_model = GEMINI_EMBED_MODEL or None
_last_call = 0.0
_rate_lock = threading.Lock()


def client():
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise LLMError("GEMINI_API_KEY is not set. Put it in canonical/.env (see .env.example).")
        from google import genai
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def _pick(names: list[str], prefer: list[str], avoid: list[str]) -> str | None:
    for p in prefer:
        for n in names:
            if p in n and not any(a in n for a in avoid):
                return n
    return None


def model_name() -> str:
    """Best available Flash text model for this key (override with GEMINI_MODEL)."""
    global _model
    if _model:
        return _model
    _model = _recall("text")
    if _model:
        return _model
    names = []
    for m in client().models.list():
        acts = getattr(m, "supported_actions", None) or []
        if "generateContent" in acts and "gemini" in m.name:
            names.append(m.name.removeprefix("models/"))
    # newest first by version number in the name
    def ver(n):
        v = re.findall(r"gemini-(\d+(?:\.\d+)?)", n)
        return float(v[0]) if v else 0.0
    names.sort(key=ver, reverse=True)
    _model = _pick(names, ["flash"], ["lite", "image", "tts", "audio", "live", "thinking", "preview", "exp"]) \
        or _pick(names, ["flash"], ["image", "tts", "audio", "live"])
    if not _model:
        raise LLMError("No Gemini text model available for this key.")
    _remember("text", _model)
    return _model


def embed_model_name() -> str:
    global _embed_model
    if _embed_model:
        return _embed_model
    _embed_model = _recall("embed")
    if _embed_model:
        return _embed_model
    names = [m.name.removeprefix("models/") for m in client().models.list()
             if "embedContent" in (getattr(m, "supported_actions", None) or [])]
    _embed_model = _pick(names, ["gemini-embedding", "text-embedding"], ["exp"]) or _pick(names, ["embedding"], [])
    if not _embed_model:
        raise LLMError("No Gemini embedding model available for this key.")
    _remember("embed", _embed_model)
    return _embed_model


def _wait_turn():
    global _last_call
    with _rate_lock:
        gap = 60.0 / max(GEMINI_RPM, 0.1)
        now = time.time()
        if now - _last_call < gap:
            time.sleep(gap - (now - _last_call))
        _last_call = time.time()


# Embedding free tier: 100 texts/min and 30K tokens/min, where every text in a batch counts.
# 50 texts (~9K tokens) every 40 s stays well under both; rejected bursts seem to count
# against the 1,000/day cap, so pacing them matters more than speed.
EMBED_BATCH = 50
EMBED_GAP_S = 40.0
_last_embed = 0.0


def _wait_embed_turn(n: int = EMBED_BATCH):
    """Space calls by batch size: a full batch waits EMBED_GAP_S, a single query about 1 s."""
    global _last_embed
    gap = EMBED_GAP_S * n / EMBED_BATCH
    with _rate_lock:
        now = time.time()
        if now - _last_embed < gap:
            time.sleep(gap - (now - _last_embed))
        _last_embed = time.time()


def _is_daily(msg: str) -> bool:
    """Free-tier per-day caps reset at midnight Pacific; retrying before then only wastes time."""
    return "PerDay" in msg or "per day" in msg.lower()


def _key(*parts) -> str:
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).hexdigest()


def generate(prompt: str, system: str = "", *, json_mode: bool = False, temperature: float = 0.7,
             sample: int = 0, cache_only: bool = False) -> str:
    """Text (or JSON text) from Gemini, cached. `sample` distinguishes repeated draws."""
    model = model_name()
    key = _key(model, system, prompt, json_mode, temperature, sample)
    hit = store.cache_get(key)
    if hit is not None:
        return hit
    if cache_only:
        raise LLMError("not cached")
    from google.genai import types

    cfg = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system or None,
        response_mime_type="application/json" if json_mode else None,
    )
    delay = 5.0
    for attempt in range(6):
        _wait_turn()
        try:
            r = client().models.generate_content(model=model, contents=prompt, config=cfg)
            text = r.text or ""
            if not text.strip():
                raise LLMError("empty response")
            store.cache_put(key, model, prompt, text)
            return text
        except Exception as e:  # rate limits and transient server errors: back off and retry
            msg = str(e)
            if _is_daily(msg):
                raise DailyQuotaError(msg[:500]) from e
            transient = any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE",
                                               "DEADLINE", "empty response", "overloaded"))
            if not transient or attempt == 5:
                raise LLMError(msg[:500]) from e
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise LLMError("unreachable")


def parse_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        return json.loads(text, strict=False)  # tolerate raw newlines/tabs inside strings
    except json.JSONDecodeError as original:
        decoder = json.JSONDecoder(strict=False)
        for i, char in enumerate(text):
            if char in "{[":
                try:
                    value, _ = decoder.raw_decode(text, i)
                    return value
                except json.JSONDecodeError:
                    continue
        raise original


def generate_json(prompt: str, system: str = "", **kw):
    """JSON from Gemini. A malformed reply (it happens with Flash-Lite) gets one fresh draw under a new cache key."""
    try:
        return parse_json(generate(prompt, system, json_mode=True, **kw))
    except json.JSONDecodeError:
        if kw.get("cache_only"):
            raise
        kw["sample"] = f"{kw.get('sample', 0)}-retry"
        return parse_json(generate(prompt, system, json_mode=True, **kw))


def embed(texts: list[str], task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Embeddings with a per-text cache, sent in paced batches (see EMBED_BATCH / EMBED_GAP_S)."""
    if not texts:
        return []
    model = embed_model_name()
    out: list = [None] * len(texts)
    todo = []
    for i, t in enumerate(texts):
        v = store.embed_get(_key(model, task, t))
        if v is None:
            todo.append(i)
        else:
            out[i] = v
    if not todo:
        return out
    from google.genai import types

    for s in range(0, len(todo), EMBED_BATCH):
        idx = todo[s:s + EMBED_BATCH]
        batch = [texts[i] for i in idx]
        delay = 60.0
        for attempt in range(6):
            _wait_embed_turn(len(batch))
            try:
                r = client().models.embed_content(model=model, contents=batch,
                                                  config=types.EmbedContentConfig(task_type=task))
                break
            except Exception as e:
                if _is_daily(str(e)):
                    raise DailyQuotaError(str(e)[:500]) from e
                transient = ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE", "DEADLINE",
                             "disconnected", "timed out", "Timeout", "Connection")
                if attempt == 5 or not any(s_ in str(e) for s_ in transient):
                    raise LLMError(str(e)[:500]) from e
                time.sleep(delay)
                delay = min(delay * 2, 60)
        if len(r.embeddings) != len(idx):
            raise LLMError(f"Expected {len(idx)} embeddings, received {len(r.embeddings)}")
        if any(not emb.values for emb in r.embeddings):
            raise LLMError("Embedding response contains an empty vector")
        for i, emb in zip(idx, r.embeddings):
            out[i] = list(emb.values)
            store.embed_put(_key(model, task, texts[i]), model, out[i])
    return out
