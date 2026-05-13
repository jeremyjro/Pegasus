"""Slice cap=10 most-recent Virio-era posts per client from
``eval_virio_posts_scored.jsonl`` (which already has hook features).

Output is fed to ``run_critics.py`` to fill in Irontomb + Aglaea
features, then to ``eval_analyze_v_minus_1.py`` for the full
hook+body composite metric.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        default=Path(__file__).parent / "eval_virio_posts_scored.jsonl",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "eval_v_minus_1_cap10.jsonl",
    )
    p.add_argument("--cap", type=int, default=10)
    args = p.parse_args()

    rows = [json.loads(l) for l in args.in_path.open()]
    by_client: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        cu = (r.get("creator_username") or "").strip().lower()
        if cu:
            by_client[cu].append(r)

    sliced: list[dict] = []
    for handle, posts in by_client.items():
        # Sort by posted_at desc, take cap most-recent
        posts.sort(key=lambda r: (r.get("posted_at") or ""), reverse=True)
        sliced.extend(posts[:args.cap])

    with args.out.open("w") as f:
        for r in sliced:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"[slice] {len(rows)} → {len(sliced)} rows ({len(by_client)} clients × cap={args.cap}) → {args.out}")


if __name__ == "__main__":
    main()
