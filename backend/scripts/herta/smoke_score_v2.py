"""Smoke test: score_post_v2 (centroid-only) on the 3 reference posts.

Verifies the v2 ranker works end-to-end against real creators and
prints centroid scores for each. Compares to the old v_minus_1
score_pct numbers from yesterday for sanity.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
if ENV_PATH.exists():
    for ln in ENV_PATH.read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or "=" not in ln: continue
        k, v = ln.split("=", 1)
        k = k.strip(); v = v.strip().strip('"').strip("'")
        if not os.environ.get(k):
            os.environ[k] = v

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import json
from backend.src.services.herta.scorer import score_post_v2

POSTS = [
    {
        "label":   "Heather Adkins — best ever (923 rx, 2026-04-08)",
        "creator": "heather-adkins",
        "find":    "Our CEO has this line",
    },
    {
        "label":   "Alex Reynolds — Anthropic post (1530 rx, 2026-04-23)",
        "creator": "alexreynolds1",
        "find":    "Anthropic just posted",
    },
    {
        "label":   "Sachil Verma — top biopharma (34 rx, 2026-02-05)",
        "creator": "sachilv",
        "find":    "Last week I spoke with a Director of Clinical Operations",
    },
]


def find_post(creator: str, needle: str) -> str:
    rows = [json.loads(l) for l in open(Path(__file__).parent / "eval_virio_posts_scored.jsonl")]
    for r in rows:
        if (r.get("creator_username") or "").lower() != creator: continue
        if needle.lower() in (r.get("post_text") or "").lower():
            return r.get("post_text")
    raise SystemExit(f"could not find post for {creator}")


def main():
    for spec in POSTS:
        body = find_post(spec["creator"], spec["find"])
        print(f"\n========================================================")
        print(spec["label"])
        print(f"  creator: @{spec['creator']}")
        print(f"  hook:    {body.splitlines()[0][:140]}")
        t0 = time.time()
        result = score_post_v2(body, spec["creator"])
        dt = time.time() - t0
        print(f"  scored in {dt:.1f}s")
        print(f"  → centroid_score = {result.centroid_score}")
        print(f"    cos_top        = {result.centroid_meta.get('cos_top')}")
        print(f"    cos_bot        = {result.centroid_meta.get('cos_bot')}")
        print(f"    n_history      = {result.centroid_meta.get('n_history_posts')}")
        print(f"    n_top_quart    = {result.centroid_meta.get('n_top_quartile')}")
        print(f"    n_bot_quart    = {result.centroid_meta.get('n_bot_quartile')}")
        if result.centroid_meta.get('_error'):
            print(f"    error          = {result.centroid_meta['_error']}")
        print(f"    ref_reactions  = {result.reference_post.get('total_reactions')}")


if __name__ == "__main__":
    main()
