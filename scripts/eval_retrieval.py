"""Retrieval evaluation: Recall@5 and MRR for BM25 vs dense vs hybrid on hand-labelled queries.

data/retrieval_queries.csv columns: anime,query,relevant_titles   (titles separated by '|')
A hit = a retrieved chunk from one of the relevant pages. Pairwise MRR differences get a paired
bootstrap 95% CI (queries resampled), since 51 queries is a small sample.
"""
import json

import numpy as np

import pandas as pd

import _path  # noqa: F401
from canonical.config import DATA, RESULTS_DIR
from canonical.retrieval import Index

q = pd.read_csv(DATA / "retrieval_queries.csv")
res, per_query = {}, {}
have_dense = all(Index.load(a).emb is not None for a in q["anime"].unique())
if not have_dense:
    print("(no embeddings yet - run scripts/build_index.py with a key to evaluate dense and hybrid)")
for mode in (["bm25", "dense", "hybrid"] if have_dense else ["bm25"]):
    rec, mrr = [], []
    for _, r in q.iterrows():
        rel = set(t.strip() for t in str(r["relevant_titles"]).split("|"))
        hits = [c["title"] in rel for c in Index.load(r["anime"]).search(r["query"], k=10, mode=mode)]
        rec.append(float(any(hits[:5])))
        mrr.append(next((1.0 / (i + 1) for i, h in enumerate(hits) if h), 0.0))
    per_query[mode] = np.array(mrr)
    res[mode] = {"recall@5": sum(rec) / len(rec), "mrr": sum(mrr) / len(mrr), "n": len(rec)}
    print(f"{mode:7} Recall@5 {res[mode]['recall@5']:.3f}  MRR {res[mode]['mrr']:.3f}  (n={len(rec)})")
rng = np.random.default_rng(0)
modes = list(per_query)
for i, a in enumerate(modes):
    for b in modes[i + 1:]:
        d = per_query[b] - per_query[a]
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        res[f"mrr_diff_{b}_minus_{a}"] = {"mean": float(d.mean()), "ci95": [float(lo), float(hi)]}
        print(f"MRR {b} - {a}: {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
(RESULTS_DIR / "retrieval_eval.json").write_text(json.dumps(res, indent=1))
