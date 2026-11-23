"""Fill in the embedding-based features (topic_sim, misconception_sim, claim_support_sem) for
candidates that were generated with --no-embed. Texts are de-duplicated across all candidates and
embedded once; progress is cached, so rerun after the daily quota resets until it reports done.

    .venv/bin/python scripts/backfill_semantic.py --count   # how many texts still need embedding
    .venv/bin/python scripts/backfill_semantic.py
"""
import argparse
import json
import math
import sys

import _path  # noqa: F401
from canonical import llm, store
from canonical.config import ROOT, load_card
from canonical.features import compute

TASK = "SEMANTIC_SIMILARITY"

ap = argparse.ArgumentParser()
ap.add_argument("--count", action="store_true", help="only report how many texts are left to embed")
a = ap.parse_args()

chunk_cache: dict[str, dict] = {}


def chunks_for(anime: str) -> dict:
    if anime not in chunk_cache:
        path = ROOT / "data" / "anime" / anime / "chunks.jsonl"
        chunk_cache[anime] = {c["id"]: c for c in map(json.loads, filter(str.strip, path.open()))}
    return chunk_cache[anime]


# Pass 1: run compute() with a recording embedder to collect every text it would need.
jobs, wanted = [], {}
for row in store.load_candidates():
    if not math.isnan(row["features"].get("topic_sim", math.nan)):
        continue
    card = load_card(row["topic"])
    by_id = chunks_for(row["anime"])
    chunks = [by_id[c] for c in row["data"]["chunk_ids"] if c in by_id]
    cand = row["data"]["cand"]
    jobs.append((row["id"], cand, card, chunks))

    def record(texts):
        for t in texts:
            wanted[t] = None
        return [[1.0]] * len(texts)

    compute(cand, card, chunks, embed=record)

texts = list(wanted)
missing = [t for t in texts if store.embed_get(llm._key(llm.embed_model_name(), TASK, t)) is None]
print(f"{len(jobs)} candidates need semantic features; {len(texts)} unique texts, {len(missing)} not yet embedded")
if a.count or not jobs:
    sys.exit(0)

# Pass 2: embed what is missing (paced and cached), then recompute and save the features.
try:
    vecs = dict(zip(texts, llm.embed(texts, TASK)))
except llm.DailyQuotaError:
    print("Daily embedding quota used up; progress is cached. Rerun after midnight Pacific.")
    sys.exit(3)

for cid, cand, card, chunks in jobs:
    store.update_features(cid, compute(cand, card, chunks, embed=lambda ts: [vecs[t] for t in ts]))
print(f"updated {len(jobs)} candidates")
