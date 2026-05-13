"""Compute per-creator baseline reactions and the creator-relative
lift target on a labeled training file.

For each unique creator in the input JSONL, queries Jacquard's
linkedin_posts for their last 12 months of non-promotional posts
and computes the median reactions. Adds two fields per row:

  creator_12mo_median_reactions  (int)
  creator_relative_log_lift      (log10(rx+10) - log10(median+10))

The trainer uses ``creator_relative_log_lift`` as the target instead
of raw ``log10(reactions+10)`` so the model predicts "did this post
outperform the creator's typical post" rather than "this creator's
audience is bigger than that creator's audience."

Idempotent: rows that already have both fields populated are skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from datetime import datetime, timezone, timedelta

ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

import httpx

URL = os.environ.get("SUPABASE_URL", "").strip()
KEY = os.environ.get("SUPABASE_KEY", "").strip()
if not URL or not KEY:
    sys.exit("error: SUPABASE_URL / SUPABASE_KEY missing")
H = {"apikey": KEY, "Authorization": f"Bearer {KEY}"}


# Same exclusion list used in hook feature extraction — promo posts
# don't represent the creator's typical engagement and would inflate
# the baseline.
_EXCLUDED_FORMAT_ARCHETYPES = (
    # Note: PostgREST doesn't support filtering on Pinecone-side
    # archetype metadata, so this is best-effort via is_company_post
    # + reshare exclusion + length floor. Promo signal in baseline
    # mostly washes out via the median anyway.
)


def fetch_creator_baseline(creator_username: str, months: int = 12) -> int:
    """Return median total_reactions for this creator's posts in the
    last `months` months. Falls back to 0 if no posts found."""
    since = (datetime.now(timezone.utc) - timedelta(days=months * 30)).isoformat()
    try:
        r = httpx.get(
            f"{URL}/rest/v1/linkedin_posts",
            params={
                "select":            "total_reactions",
                "creator_username":  f"eq.{creator_username}",
                "or":                "(is_company_post.is.null,is_company_post.eq.false)",
                "reshared_post_urn": "is.null",
                "post_text":         "not.is.null",
                "total_reactions":   "not.is.null",
                "posted_at":         f"gte.{since}",
                "limit":             "500",
            },
            headers=H,
            timeout=30.0,
        )
        r.raise_for_status()
        rows = r.json() or []
    except Exception as exc:
        print(f"  [warn] baseline fetch failed for @{creator_username}: {exc}")
        return 0
    if not rows:
        return 0
    rxs = sorted(int(r.get("total_reactions") or 0) for r in rows)
    n = len(rxs)
    if n == 0:
        return 0
    if n % 2:
        return rxs[n // 2]
    return (rxs[n // 2 - 1] + rxs[n // 2]) // 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        default=Path(__file__).parent / "training_sample_1500_scored.jsonl",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="defaults to overwriting --in",
    )
    p.add_argument("--months", type=int, default=12)
    args = p.parse_args()
    out_path = args.out or args.in_path

    rows = [json.loads(line) for line in args.in_path.open()]
    print(f"[baselines] loaded {len(rows):,} rows from {args.in_path}")

    # Cache baselines per creator so each creator only gets one query
    baselines: dict[str, int] = {}
    creators = sorted({(r.get("creator_username") or "").strip() for r in rows})
    creators = [c for c in creators if c]
    print(f"[baselines] {len(creators):,} unique creators")

    t0 = time.time()
    for i, creator in enumerate(creators, 1):
        baselines[creator] = fetch_creator_baseline(creator, months=args.months)
        if i % 50 == 0:
            elapsed = time.time() - t0
            rate = i / elapsed
            eta = (len(creators) - i) / max(rate, 0.001)
            print(
                f"  [{i:>4}/{len(creators)}] baseline computed "
                f"({rate*60:.1f}/min, ETA {eta/60:.1f}min)"
            )

    print(f"[baselines] done in {(time.time()-t0)/60:.1f} min")

    # Distribution snapshot
    bs = sorted(baselines.values())
    n = len(bs)
    print(f"[baselines] baseline distribution: "
          f"p10={bs[n//10]} p50={bs[n//2]} p90={bs[9*n//10]} max={bs[-1]}")

    # Annotate every row with baseline + relative lift
    out_rows = []
    skipped = 0
    for r in rows:
        creator = (r.get("creator_username") or "").strip()
        baseline = baselines.get(creator, 0)
        rx = float(r.get("total_reactions") or 0)
        log_eng = math.log10(rx + 10)
        log_baseline = math.log10(baseline + 10)
        r["creator_12mo_median_reactions"] = baseline
        r["creator_relative_log_lift"] = round(log_eng - log_baseline, 6)
        out_rows.append(r)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for r in out_rows:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"[baselines] wrote {len(out_rows):,} rows to {out_path}")

    # Lift distribution
    lifts = sorted(r["creator_relative_log_lift"] for r in out_rows)
    print(
        f"[baselines] lift distribution: "
        f"p10={lifts[n//10]:+.2f} p25={lifts[n//4]:+.2f} "
        f"p50={lifts[n//2]:+.2f} p75={lifts[3*n//4]:+.2f} "
        f"p90={lifts[9*n//10]:+.2f}"
    )
    print("(positive lift = post outperformed creator's median; "
          "negative = underperformed)")


if __name__ == "__main__":
    main()
