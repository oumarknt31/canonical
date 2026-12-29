"""Offline tests (no API key): features, fusion, citation rendering, card integrity."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from canonical.config import CARDS_DIR, TOPICS, load_card  # noqa: E402
from canonical.features import FEATURES, compute, heuristic_score  # noqa: E402
from canonical import retrieval  # noqa: E402
from canonical.retrieval import rrf, tokens  # noqa: E402

CHUNKS = [
    {"id": "naruto:shadow-clone-technique:0", "title": "Shadow Clone Technique", "heading": "Overview",
     "text": "The user creates clones that are real copies; when a clone is dispelled its experience returns to the user."},
    {"id": "naruto:rasengan:0", "title": "Rasengan", "heading": "Overview", "text": "A spinning sphere of chakra."},
]


def cand(holds="yes", cite=True, breaks="Clones do not form a call stack; the original never waits."):
    card = load_card("recursion")
    cid = [CHUNKS[0]["id"]] if cite else ["naruto:made-up:9"]
    return {
        "element": "Shadow Clone Technique", "summary": "Clones dispel and report back",
        "role_map": [{"role_id": r["id"], "anime": "a clone", "chunk_ids": cid} for r in card["roles"]],
        "relation_map": [{"relation_id": r["id"], "holds": holds,
                          "explanation": "the experience of each clone returns to the user when it is dispelled",
                          "chunk_ids": cid} for r in card["relations"]],
        "breaks": breaks,
        "canon_claims": [{"claim": "When a clone is dispelled its experience returns to the user", "chunk_ids": cid}],
        "self_score": 5,
    }


def test_cards_valid():
    for t in TOPICS:
        c = json.loads((CARDS_DIR / f"{t}.json").read_text())
        roles = {r["id"] for r in c["roles"]}
        assert len(c["quiz"]) == 5
        assert all(0 <= q["answer"] < len(q["choices"]) for q in c["quiz"])
        assert all(set(r["involves"]) <= roles for r in c["relations"])


def test_features_reward_structure_and_citations():
    card = load_card("recursion")
    good = compute(cand(), card, CHUNKS)
    shallow = compute(cand(holds="no", cite=False, breaks=""), card, CHUNKS)
    assert set(FEATURES) <= set(good)
    assert good["relation_holds"] == 1.0 and shallow["relation_holds"] == 0.0
    assert good["citation_valid"] == 1.0 and shallow["citation_valid"] == 0.0
    assert good["claim_support_lex"] > 0.6 and shallow["claim_support_lex"] == 0.0
    assert math.isnan(good["topic_sim"])  # semantic features need embeddings
    assert heuristic_score(good) > heuristic_score(shallow)


def test_features_report_incomplete_concept_cards():
    card = load_card("recursion")
    card["roles"] = []
    with pytest.raises(ValueError, match="at least one role and one relation"):
        compute(cand(), card, CHUNKS)


def test_rrf_prefers_agreement():
    assert rrf([["a", "b", "c"], ["b", "a", "d"]])[:2] in (["a", "b"], ["b", "a"])
    assert rrf([["x", "y"], ["y", "z"]])[0] == "y"
    assert rrf([["a", "a", "b"], ["b"]])[0] == "b"


def test_tokens_drop_stopwords():
    assert tokens("The Rasengan is a sphere of chakra") == ["rasengan", "sphere", "chakra"]


def test_bm25_rebuild_removes_old_embeddings(tmp_path, monkeypatch):
    anime_dir = tmp_path / "naruto"
    anime_dir.mkdir()
    np.save(anime_dir / "emb.npy", np.ones((2, 3)))
    monkeypatch.setattr(retrieval, "ANIME_DIR", tmp_path)
    monkeypatch.setattr(retrieval, "chunk_pages", lambda _: [CHUNKS[0]])

    retrieval.build_index("naruto", embed=False, log=lambda _: None)

    assert not (anime_dir / "emb.npy").exists()
    assert json.loads((anime_dir / "chunks.jsonl").read_text())["id"] == CHUNKS[0]["id"]


def test_missing_corpus_does_not_overwrite_index(tmp_path, monkeypatch):
    anime_dir = tmp_path / "naruto"
    anime_dir.mkdir()
    (anime_dir / "chunks.jsonl").write_text("existing index")
    monkeypatch.setattr(retrieval, "ANIME_DIR", tmp_path)
    monkeypatch.setattr(retrieval, "chunk_pages", lambda _: [])

    with pytest.raises(ValueError, match="fetch the corpus"):
        retrieval.build_index("naruto", embed=False, log=lambda _: None)
    assert (anime_dir / "chunks.jsonl").read_text() == "existing index"


def test_duplicate_chunk_ids_do_not_overwrite_index(tmp_path, monkeypatch):
    anime_dir = tmp_path / "naruto"
    anime_dir.mkdir()
    (anime_dir / "chunks.jsonl").write_text("existing index")
    monkeypatch.setattr(retrieval, "ANIME_DIR", tmp_path)
    monkeypatch.setattr(retrieval, "chunk_pages", lambda _: [CHUNKS[0], CHUNKS[0]])
    with pytest.raises(ValueError, match="Duplicate chunk IDs"):
        retrieval.build_index("naruto", embed=False, log=lambda _: None)
    assert (anime_dir / "chunks.jsonl").read_text() == "existing index"


def test_search_rejects_unknown_mode_and_handles_nonpositive_limit():
    index = retrieval.Index.__new__(retrieval.Index)
    with pytest.raises(ValueError, match="Unknown retrieval mode"):
        index.search("query", mode="typo")
    assert index.search("query", k=0) == []
    assert index.search("query", k=-1) == []


def test_index_rejects_mismatched_embeddings(tmp_path, monkeypatch):
    anime_dir = tmp_path / "naruto"
    anime_dir.mkdir()
    (anime_dir / "chunks.jsonl").write_text(json.dumps(CHUNKS[0]) + "\n")
    np.save(anime_dir / "emb.npy", np.ones((2, 3)))
    monkeypatch.setattr(retrieval, "ANIME_DIR", tmp_path)

    with pytest.raises(ValueError, match="does not match its chunks"):
        retrieval.Index("naruto")


@pytest.mark.parametrize("lines, message", [
    ("", "no chunks"),
    ((json.dumps(CHUNKS[0]) + "\n") * 2, "duplicate chunk IDs"),
])
def test_index_reports_invalid_chunk_files(tmp_path, monkeypatch, lines, message):
    anime_dir = tmp_path / "naruto"
    anime_dir.mkdir()
    (anime_dir / "chunks.jsonl").write_text(lines)
    monkeypatch.setattr(retrieval, "ANIME_DIR", tmp_path)
    with pytest.raises(ValueError, match=message):
        retrieval.Index("naruto")


def test_bm25_stopword_only_query_returns_no_results():
    index = retrieval.Index.__new__(retrieval.Index)
    assert index.bm25_rank("the and is") == []


def test_bm25_excludes_documents_without_matching_terms():
    index = retrieval.Index.__new__(retrieval.Index)
    index.chunks = CHUNKS
    index.bm25 = retrieval.BM25Okapi([
        tokens(f"{c['title']} {c['heading']} {c['text']}") for c in CHUNKS
    ])
    assert index.bm25_rank("unrelatedword") == []
    assert index.bm25_rank("rasengan") == [CHUNKS[1]["id"]]


def test_hybrid_search_requests_enough_candidates(monkeypatch):
    index = retrieval.Index.__new__(retrieval.Index)
    index.emb = np.ones((50, 1))
    index.by_id = {str(i): {"id": str(i)} for i in range(50)}
    monkeypatch.setattr(index, "bm25_rank", lambda query, k: list(index.by_id)[:k])
    monkeypatch.setattr(index, "dense_rank", lambda query, k: list(index.by_id)[:k])
    assert len(index.search("query", k=50)) == 50
