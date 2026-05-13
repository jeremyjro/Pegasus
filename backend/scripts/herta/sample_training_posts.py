"""Herta v2 training sampler.

Pulls a random 10,000-post sample from `linkedin_posts` for the rubric
training pipeline. Source: Jacquard's bank (ylplirptcybuzxnecsgp,
~397k posts) which is a superset of the Amphoreus mirror; sampling
from Jacquard gives us coverage of both Virio-managed creators and
the wider LinkedIn bank in a single uniform random sample.

Filters (applied at query time):
  - posted_at >= now - 90d        (training window — recent only)
  - post_text not null            (skip blank rows)
  - total_reactions not null      (need the target)
  - is_company_post is null/false (skip corporate-account autoposts)
  - reshared_post_urn is null     (skip resharings — not voice signal)
  - post_text length >= 200       (skip drive-by one-liners)

Output: backend/scripts/herta/training_sample.jsonl
Each row: {provider_urn, creator_username, posted_at, total_reactions,
          total_comments, total_reposts, hook, post_text}

Sampling strategy: pull metadata (urn + reactions + posted_at) for
all qualifying rows in chunks of 1000, then randomly sample 10,000
URNs in memory, then batch-fetch full content. Avoids ORDER BY
random() which would tablescan + sort 397k rows.
"""

from __future__ import annotations

import os
import sys
import json
import random
import time
import argparse
from pathlib import Path
from datetime import datetime, timezone, timedelta

# Standard env loader — same shape as the rest of the scripts in this repo.
ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

import httpx


SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip()
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "").strip()
if not SUPABASE_URL or not SUPABASE_KEY:
    sys.exit("error: SUPABASE_URL / SUPABASE_KEY missing from env")

H = {"apikey": SUPABASE_KEY, "Authorization": f"Bearer {SUPABASE_KEY}"}


def fetch_metadata_chunk(
    since_iso: str, offset: int, page_size: int = 1000,
) -> list[dict]:
    """Pull a metadata-only slice (urn + reactions + posted_at)."""
    resp = httpx.get(
        f"{SUPABASE_URL}/rest/v1/linkedin_posts",
        params={
            "select":            "provider_urn,total_reactions,posted_at",
            "posted_at":         f"gte.{since_iso}",
            "post_text":         "not.is.null",
            "total_reactions":   "not.is.null",
            "or":                "(is_company_post.is.null,is_company_post.eq.false)",
            "reshared_post_urn": "is.null",
            "post_text_length":  "gte.200",
            "order":             "posted_at.desc",
            "offset":            str(offset),
            "limit":             str(page_size),
        },
        headers=H,
        timeout=60.0,
    )
    resp.raise_for_status()
    return resp.json() or []


def fetch_full_rows(urns: list[str]) -> list[dict]:
    """Batch-fetch full post records for a list of URNs.

    PostgREST `in.()` filter caps roughly at URL size limits; chunk by 100.
    """
    out: list[dict] = []
    for i in range(0, len(urns), 100):
        chunk = urns[i:i + 100]
        urn_filter = ",".join(f'"{u}"' for u in chunk)
        resp = httpx.get(
            f"{SUPABASE_URL}/rest/v1/linkedin_posts",
            params={
                "select":       (
                    "provider_urn,creator_username,posted_at,"
                    "total_reactions,total_comments,total_reposts,"
                    "hook,post_text"
                ),
                "provider_urn": f"in.({urn_filter})",
                "limit":        str(len(chunk)),
            },
            headers=H,
            timeout=60.0,
        )
        resp.raise_for_status()
        out.extend(resp.json() or [])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10_000, help="sample size")
    p.add_argument("--days", type=int, default=90, help="lookback window")
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "training_sample.jsonl",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)

    since_iso = (
        datetime.now(timezone.utc) - timedelta(days=args.days)
    ).isoformat()
    print(f"[sampler] window: posted_at >= {since_iso}")

    # Step 1: pull all qualifying metadata rows.
    metadata: list[dict] = []
    offset = 0
    page_size = 1000
    t0 = time.time()
    while True:
        chunk = fetch_metadata_chunk(since_iso, offset, page_size)
        if not chunk:
            break
        metadata.extend(chunk)
        if len(chunk) < page_size:
            break
        offset += page_size
        if offset % 10_000 == 0:
            print(
                f"[sampler] {offset:>6} metadata rows fetched "
                f"({time.time() - t0:.1f}s)"
            )
    print(
        f"[sampler] total qualifying rows: {len(metadata):,} "
        f"in {time.time() - t0:.1f}s"
    )

    if len(metadata) <= args.n:
        print(
            f"[sampler] fewer rows ({len(metadata)}) than requested "
            f"sample size ({args.n}) — using all qualifying rows"
        )
        sampled = metadata
    else:
        sampled = random.sample(metadata, args.n)
        print(f"[sampler] randomly sampled {len(sampled):,} URNs")

    # Step 2: batch-fetch full rows for the sampled URNs.
    urns = [r["provider_urn"] for r in sampled]
    print(f"[sampler] fetching full rows for {len(urns):,} URNs in chunks of 100...")
    t1 = time.time()
    rows = fetch_full_rows(urns)
    print(
        f"[sampler] fetched {len(rows):,} full rows "
        f"({len(rows) / max(1, len(urns)):.1%} of sampled) in "
        f"{time.time() - t1:.1f}s"
    )

    # Step 3: write JSONL.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")
    print(f"[sampler] wrote {len(rows):,} rows to {args.out}")

    # Quick stats so we know the distribution.
    rxs = sorted(r.get("total_reactions") or 0 for r in rows)
    n = len(rxs)
    if n:
        def pct(p):
            return rxs[int(n * p)]
        print(
            f"[sampler] reaction distribution: "
            f"min={rxs[0]}, p25={pct(0.25)}, p50={pct(0.50)}, "
            f"p75={pct(0.75)}, p90={pct(0.90)}, p99={pct(0.99)}, max={rxs[-1]}"
        )


if __name__ == "__main__":
    main()
