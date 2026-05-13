"""Slice a deterministic random subset out of training_sample.jsonl.

Used after the full 10k hook-feature extraction completes — we only
need ~1.5k rows for the critic-runner step (the cost-bottleneck), but
having all 10k hook-enriched is useful for future re-training without
re-querying Pinecone.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        default=Path(__file__).parent / "training_sample.jsonl",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "training_sample_1500.jsonl",
    )
    p.add_argument("--n", type=int, default=1500)
    p.add_argument("--min-chars", type=int, default=300,
                   help="extra post_text length floor (sampler already "
                        "applied 200; we tighten here for substance)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rows = [json.loads(line) for line in args.in_path.open()]
    print(f"[subset] loaded {len(rows):,} rows from {args.in_path}")

    # Apply minimum-chars filter (post-substance criterion).
    qualifying = [
        r for r in rows
        if len(r.get("post_text") or "") >= args.min_chars
    ]
    print(
        f"[subset] {len(qualifying):,} rows pass min-chars >= {args.min_chars} "
        f"({len(qualifying) / len(rows):.0%})"
    )

    if len(qualifying) <= args.n:
        sampled = qualifying
        print(f"[subset] using all qualifying rows (under target {args.n})")
    else:
        random.seed(args.seed)
        sampled = random.sample(qualifying, args.n)
        print(f"[subset] random sample of {len(sampled):,} rows")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in sampled:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"[subset] wrote {len(sampled)} rows to {args.out}")

    # Quick sanity stats
    rxs = sorted(r.get("total_reactions") or 0 for r in sampled)
    n = len(rxs)
    if n:
        def pct(p):
            return rxs[int(n * p)]
        print(
            f"[subset] reactions: p10={pct(0.1)} p50={pct(0.5)} "
            f"p90={pct(0.9)} max={rxs[-1]}"
        )
    creators = set(r.get("creator_username") or "" for r in sampled)
    print(f"[subset] unique creators: {len(creators):,}")


if __name__ == "__main__":
    main()
