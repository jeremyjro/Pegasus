"""Pull every Virio-era post for every Virio-roster client.

For each user in Jacquard with ``first_post_date`` set, walks
``linkedin_posts`` and yields posts since that date with the same
filters used to build the training sample (length>=200, non-promo,
non-reshare, total_reactions populated). Writes one JSONL row per
post — same schema as ``training_sample.jsonl`` so it can be fed
directly to ``extract_hook_features.py`` without changes.

Output rows include ``creator_username`` and ``posted_at`` so the
downstream eval can group by client.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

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


def handle_of(linkedin_url: str) -> str | None:
    if "/in/" not in linkedin_url:
        return None
    return linkedin_url.split("/in/")[-1].rstrip("/").split("?")[0].lower()


def fetch_clients() -> list[tuple[str, str, str]]:
    """Return [(handle, agency_start_iso, display_name), ...]."""
    r = httpx.get(
        f"{URL}/rest/v1/users",
        params={
            "select":          "id,linkedin_url,first_post_date,first_name,last_name",
            "first_post_date": "not.is.null",
            "linkedin_url":    "not.is.null",
            "limit":           "500",
        },
        headers=H, timeout=30.0,
    )
    r.raise_for_status()
    out: list[tuple[str, str, str]] = []
    for u in r.json():
        h = handle_of((u.get("linkedin_url") or ""))
        fpd = (u.get("first_post_date") or "")[:10]
        if not (h and fpd):
            continue
        name = f"{u.get('first_name') or ''} {u.get('last_name') or ''}".strip()
        out.append((h, fpd, name or h))
    return out


def fetch_virio_era_posts(handle: str, since_iso: str, page_size: int = 1000) -> list[dict]:
    """Pull every post matching the training-sample filters since
    ``since_iso``. Paginates via PostgREST Range header."""
    all_rows: list[dict] = []
    offset = 0
    while True:
        r = httpx.get(
            f"{URL}/rest/v1/linkedin_posts",
            params={
                "select": (
                    "provider_urn,creator_username,post_text,hook,"
                    "total_reactions,total_comments,total_reposts,posted_at"
                ),
                "creator_username":  f"eq.{handle}",
                "or":                "(is_company_post.is.null,is_company_post.eq.false)",
                "reshared_post_urn": "is.null",
                "post_text":         "not.is.null",
                "total_reactions":   "not.is.null",
                "post_text_length":  "gte.200",
                "posted_at":         f"gte.{since_iso}",
                "order":             "posted_at.desc",
            },
            headers={
                **H,
                "Range-Unit": "items",
                "Range":      f"{offset}-{offset + page_size - 1}",
            },
            timeout=60.0,
        )
        r.raise_for_status()
        rows = r.json() or []
        if not rows:
            break
        all_rows.extend(rows)
        if len(rows) < page_size:
            break
        offset += page_size
    return all_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "eval_virio_posts.jsonl",
    )
    args = p.parse_args()

    clients = fetch_clients()
    print(f"[eval-pull] {len(clients)} Virio-roster clients")

    t0 = time.time()
    total = 0
    with args.out.open("w") as fh:
        for i, (handle, start, name) in enumerate(clients, 1):
            posts = fetch_virio_era_posts(handle, start)
            for row in posts:
                row["agency_start_iso"] = start
                fh.write(json.dumps(row, default=str) + "\n")
            total += len(posts)
            print(f"  [{i:>2}/{len(clients)}] @{handle:35s} {name:25s} +{len(posts)} posts  (running={total})")

    print(f"[eval-pull] wrote {total:,} posts to {args.out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
