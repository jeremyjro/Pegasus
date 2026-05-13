"""One-shot v_minus_1 scoring of three reference posts the operator
called out: Heather Adkins' best-ever 'Our CEO has this line' post,
Alex Reynolds' Anthropic post, Sachil's top-engagement biopharma post.

Used to answer: are scores within-client only, or comparable across?
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
if ENV_PATH.exists():
    for ln in ENV_PATH.read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or "=" not in ln: continue
        k, v = ln.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import json
from backend.src.services.herta.scorer import score_post_v_minus_1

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
    raise SystemExit(f"could not find post for {creator} matching {needle!r}")


def main():
    for spec in POSTS:
        body = find_post(spec["creator"], spec["find"])
        print(f"\n========================================================")
        print(spec["label"])
        print(f"  creator: @{spec['creator']}")
        print(f"  hook:    {body.splitlines()[0][:140]}")
        print(f"  scoring (Irontomb+Aglaea, ~80-150s)...")
        sys.stdout.flush()
        result = score_post_v_minus_1(body, spec["creator"])
        print(f"  → score_pct       = {result.score_pct}")
        print(f"    hook_subscore   = {result.hook_features.get('hook_subscore')}")
        print(f"    body_subscore   = {result.body_features.get('body_subscore')}")
        print(f"    H_client        = {result.hook_features.get('H_client')}")
        print(f"    H_bank          = {result.hook_features.get('H_bank')}")
        print(f"    H_shape_penalty = {result.hook_features.get('H_shape_penalty')}")
        print(f"    aglaea_score    = {result.body_features.get('aglaea_score')}")
        print(f"    irontomb_sent   = {result.body_features.get('irontomb_gestalt_sentiment')}")
        print(f"    ref_reactions   = {result.reference_reactions}")


if __name__ == "__main__":
    main()
