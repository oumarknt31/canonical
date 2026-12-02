"""Pre-build every (anime, topic) lesson for the demo, checked (D) and plain (A), so the app
replays them from the cache with no API calls. Rerunning is cheap: finished calls are cached.

    .venv/bin/python scripts/cache_demo.py
"""
import sys

import _path  # noqa: F401
from canonical.config import ANIME, TOPICS
from canonical.llm import DailyQuotaError, LLMError
from canonical.pipeline import teach

failed = []
for an in ANIME:
    for t in TOPICS:
        for c in ("D", "A"):
            try:
                r = teach(an, t, c, sample=0)
            except DailyQuotaError:
                print("Daily quota used up; rerun after midnight Pacific.")
                sys.exit(3)
            except LLMError as e:
                failed.append(f"{an}|{t}|{c}")
                print(f"{an:7} {t:16} {c} FAILED {str(e)[:120]}", flush=True)
                continue
            k = r["check"]
            print(f"{an:7} {t:16} {c} canon {k['n_canon'] - k['canon_unsupported']}/{k['n_canon']} "
                  f"cs {k['n_cs'] - k['cs_contradicted']}/{k['n_cs']} "
                  f"{'rewritten' if r.get('first_draft') else ''} {r['seconds']}s", flush=True)
print("failed:", failed or "none")
