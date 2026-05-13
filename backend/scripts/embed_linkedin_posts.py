#!/usr/bin/env python3
"""
One-shot backfill: embed every Jacquard ``linkedin_posts`` row into the
Amphoreus-owned ``post_embeddings`` table.

Design:
  - Source:  Jacquard Supabase (env ``SUPABASE_URL`` / ``SUPABASE_KEY``)
  - Target:  Amphoreus Supabase (env ``AMPHOREUS_SUPABASE_URL`` / ``AMPHOREUS_SUPABASE_KEY``)
  - Model:   ``text-embedding-3-small`` (1536 dims)
  - Batch:   100 inputs per OpenAI call, 200 rows per Supabase upsert
  - Paging:  keyset by ``id`` (no OFFSET)
  - Idempotent: skip rows already in ``post_embeddings``
  - Progress: prints every batch; full log at ``--log-file``

USAGE
-----
  python backend/scripts/embed_linkedin_posts.py                 # full backfill
  python backend/scripts/embed_linkedin_posts.py --limit 1000    # smoke test
  python backend/scripts/embed_linkedin_posts.py --resume        # skip embedded
  python backend/scripts/embed_linkedin_posts.py --incremental   # nightly refresh:
                                                                  #   only new rows
                                                                  #   since max(post_id)
  python backend/scripts/embed_linkedin_posts.py --dry-run       # count only

COST
----
  ~$4 one-time for all 390k rows at text-embedding-3-small rates.
  Incremental refresh is typically <$0.05/day depending on Jacquard's
  ingestion volume.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

# Load .env up-front so running this directly without uvicorn works
try:
    from dotenv import load_dotenv
    # Repo root .env
    _ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"
    if _ROOT_ENV.exists():
        load_dotenv(_ROOT_ENV)
except ImportError:
    pass

JACQUARD_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
JACQUARD_KEY = os.environ.get("SUPABASE_KEY", "")
AMPHOREUS_URL = os.environ.get("AMPHOREUS_SUPABASE_URL", "").rstrip("/")
AMPHOREUS_KEY = os.environ.get("AMPHOREUS_SUPABASE_KEY", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

EMBED_MODEL = "text-embedding-3-small"
EMBED_DIMS = 1536
OPENAI_MAX_INPUT_TOKENS = 8000  # model hard limit is 8191; leave margin
OPENAI_BATCH_SIZE = 100  # inputs per embeddings call
UPSERT_BATCH_SIZE = 200  # rows per Amphoreus upsert
PAGE_SIZE = 500  # rows per Jacquard select


def _check_env() -> None:
    missing = [
        name
        for name, val in [
            ("SUPABASE_URL", JACQUARD_URL),
            ("SUPABASE_KEY", JACQUARD_KEY),
            ("AMPHOREUS_SUPABASE_URL", AMPHOREUS_URL),
            ("AMPHOREUS_SUPABASE_KEY", AMPHOREUS_KEY),
            ("OPENAI_API_KEY", OPENAI_API_KEY),
        ]
        if not val
    ]
    if missing:
        sys.exit(f"Missing env vars: {', '.join(missing)}")


# ---------------------------------------------------------------------------
# Jacquard (source) — paginated read of linkedin_posts
# ---------------------------------------------------------------------------

def _jacquard_headers() -> dict[str, str]:
    return {
        "apikey": JACQUARD_KEY,
        "Authorization": f"Bearer {JACQUARD_KEY}",
        "Accept": "application/json",
    }


def fetch_linkedin_posts_page(
    after_id: str | None, page_size: int = PAGE_SIZE
) -> list[dict[str, Any]]:
    """Keyset-paginated read. Ordering by id ensures stable pagination.

    Retries on transient HTTP 5xx responses from Jacquard's PostgREST
    (we saw sporadic 500s during long backfills — statement timeouts,
    connection drops, upstream hiccups). Exponential backoff, max 5
    attempts. An unrecoverable failure still raises, so the caller can
    exit cleanly without corrupting state.
    """
    # format_archetype + topic_tags dropped 2026-04-22 (BL cleanup) —
    # hand-labeled taxonomies no longer mirrored; semantic embedding
    # captures structural signal directly from post_text.
    select_cols = (
        "id,creator_username,total_reactions,total_comments,engagement_score,"
        "posted_at,post_text"
    )
    params = {
        "select": select_cols,
        "post_text": "not.is.null",
        "order": "id.asc",
        "limit": str(page_size),
    }
    if after_id:
        params["id"] = f"gt.{after_id}"
    qs = urllib.parse.urlencode(params, safe=".:")
    url = f"{JACQUARD_URL}/rest/v1/linkedin_posts?{qs}"
    last_exc: Exception | None = None
    for attempt in range(5):
        req = urllib.request.Request(url, headers=_jacquard_headers())
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last_exc = e
            if e.code < 500 or attempt == 4:
                raise
            backoff = 2 ** attempt  # 1, 2, 4, 8, 16s
            logging.warning(
                "fetch_linkedin_posts_page(after=%s): HTTP %d on attempt %d, "
                "backing off %ds",
                after_id, e.code, attempt + 1, backoff,
            )
            time.sleep(backoff)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_exc = e
            if attempt == 4:
                raise
            backoff = 2 ** attempt
            logging.warning(
                "fetch_linkedin_posts_page(after=%s): %s on attempt %d, "
                "backing off %ds",
                after_id, e, attempt + 1, backoff,
            )
            time.sleep(backoff)
    # Unreachable — final attempt raises — but satisfy the type checker.
    raise last_exc or RuntimeError("unreachable")


def count_linkedin_posts() -> int:
    req = urllib.request.Request(
        f"{JACQUARD_URL}/rest/v1/linkedin_posts?select=id&limit=1",
        headers={**_jacquard_headers(), "Prefer": "count=exact"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        r.read()  # drain body
        crange = r.headers.get("Content-Range", "")
        # format: "0-0/<total>"
        if "/" in crange:
            return int(crange.split("/")[-1])
    return -1


# ---------------------------------------------------------------------------
# Amphoreus (target) — upsert to post_embeddings + dedup lookup
# ---------------------------------------------------------------------------

def _amphoreus_headers() -> dict[str, str]:
    return {
        "apikey": AMPHOREUS_KEY,
        "Authorization": f"Bearer {AMPHOREUS_KEY}",
        "Content-Type": "application/json",
    }


def fetch_already_embedded_ids(max_ids: int = 500_000) -> set[int]:
    """Return post_ids already in post_embeddings. One-shot at script start.

    Used only by ``--resume`` (slow for large tables; downloads every id).
    ``--incremental`` uses :func:`fetch_max_embedded_id` instead, which is
    O(1) and is the right choice for nightly cron runs.

    PostgREST caps a single response at ``max-rows`` (1000 on Supabase's
    default config). Previous implementation incremented ``offset`` by
    ``page=10000`` which was silently skipping 9/10 of the rows — the
    resume set was never complete. Fix: ask for 1000 per page, advance by
    the count actually returned, and use keyset pagination on ``post_id``
    to avoid quadratic offset cost.
    """
    ids: set[int] = set()
    page = 1000
    last_id = -1
    while True:
        # Keyset pagination: ask for rows with post_id > last_id. O(log n)
        # per page with an index on post_id (which is the PK) — so this is
        # fast even for 400k-row corpora.
        req = urllib.request.Request(
            f"{AMPHOREUS_URL}/rest/v1/post_embeddings?"
            f"select=post_id&post_id=gt.{last_id}&order=post_id.asc&limit={page}",
            headers=_amphoreus_headers(),
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            rows = json.loads(r.read().decode("utf-8"))
        if not rows:
            break
        ids.update(row["post_id"] for row in rows)
        last_id = rows[-1]["post_id"]
        if len(rows) < page:
            break
        if len(ids) >= max_ids:
            break
    return ids


def fetch_max_embedded_id() -> int | None:
    """Return the largest post_id currently in post_embeddings (or None if empty).

    Efficient watermark for incremental refresh — keyset-pagination the
    Jacquard side from here forward.
    """
    req = urllib.request.Request(
        f"{AMPHOREUS_URL}/rest/v1/post_embeddings?"
        "select=post_id&order=post_id.desc&limit=1",
        headers=_amphoreus_headers(),
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        rows = json.loads(r.read().decode("utf-8"))
    if not rows:
        return None
    return int(rows[0]["post_id"])


def upsert_embeddings(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    body = json.dumps(rows).encode("utf-8")
    req = urllib.request.Request(
        f"{AMPHOREUS_URL}/rest/v1/post_embeddings",
        data=body,
        method="POST",
        headers={
            **_amphoreus_headers(),
            "Prefer": "resolution=merge-duplicates,return=minimal",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            r.read()
    except urllib.error.HTTPError as e:
        body_err = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"upsert HTTP {e.code}: {body_err[:500]}") from e


# ---------------------------------------------------------------------------
# OpenAI — batch embeddings
# ---------------------------------------------------------------------------

def embed_batch(texts: list[str], attempts: int = 3) -> list[list[float]]:
    """One OpenAI embeddings call. Retries on transient failures."""
    body = json.dumps({"model": EMBED_MODEL, "input": texts}).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(attempts):
        req = urllib.request.Request(
            "https://api.openai.com/v1/embeddings",
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read().decode("utf-8"))
            return [d["embedding"] for d in data["data"]]
        except urllib.error.HTTPError as e:
            last_err = e
            # 429 rate limit or 5xx — exponential backoff
            if e.code in (429, 500, 502, 503, 504):
                wait = (2 ** attempt) * 5
                logging.warning(
                    "OpenAI HTTP %s (attempt %d/%d), sleeping %ds",
                    e.code, attempt + 1, attempts, wait
                )
                time.sleep(wait)
                continue
            raise
        except Exception as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"embed_batch failed after {attempts} attempts: {last_err}")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def _truncate_for_embedding(text: str) -> str:
    """Cheap char-based cap to stay under ~8000 tokens. 1 token ≈ 4 chars."""
    return text[: OPENAI_MAX_INPUT_TOKENS * 4]


def row_to_embedding_record(
    row: dict[str, Any], embedding: list[float]
) -> dict[str, Any]:
    return {
        "post_id": row["id"],
        "embedding": embedding,
        "post_text": row.get("post_text"),
        "reactions": row.get("total_reactions"),
        "comments": row.get("total_comments"),
        "engagement_score": row.get("engagement_score"),
        "creator_username": row.get("creator_username"),
        # format_archetype + topic_tags dropped 2026-04-22 (BL cleanup).
        "posted_at": row.get("posted_at"),
    }


def run(
    limit: int | None,
    resume: bool,
    incremental: bool,
    dry_run: bool,
    log_file: str | None,
) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
    )

    total = count_linkedin_posts()
    logging.info("Jacquard linkedin_posts total: %s", total)

    already: set[int] = set()
    after_id: int | None = None

    if incremental:
        # Cron-friendly path: no bulk set download, just watermark from
        # max(post_id) and keyset-paginate forward.
        max_id = fetch_max_embedded_id()
        logging.info("Incremental mode: resuming after max(post_id)=%s", max_id)
        after_id = max_id
    elif resume:
        logging.info("Fetching already-embedded post_ids for resume…")
        already = fetch_already_embedded_ids()
        logging.info("Already embedded: %d", len(already))

    if dry_run:
        logging.info("Dry run; stopping before any work.")
        return
    embedded_total = 0
    skipped_total = 0
    start = time.time()

    while True:
        rows = fetch_linkedin_posts_page(after_id)
        if not rows:
            break
        after_id = rows[-1]["id"]

        # drop rows with null id (Jacquard schema allows null ids in linkedin_posts)
        rows = [r for r in rows if r.get("id") is not None]
        # drop rows we've already embedded (resume)
        if already:
            rows = [r for r in rows if r["id"] not in already]
        # drop empty / tiny text
        rows = [r for r in rows if (r.get("post_text") or "").strip()]
        if not rows:
            continue

        # Chunk rows by OPENAI_BATCH_SIZE, embed, upsert
        for i in range(0, len(rows), OPENAI_BATCH_SIZE):
            chunk = rows[i : i + OPENAI_BATCH_SIZE]
            texts = [_truncate_for_embedding(r["post_text"]) for r in chunk]
            try:
                embeds = embed_batch(texts)
            except Exception as e:
                logging.error("Chunk embed failed, skipping %d rows: %s", len(chunk), e)
                skipped_total += len(chunk)
                continue

            records = [
                row_to_embedding_record(r, e) for r, e in zip(chunk, embeds)
            ]

            # Upsert in sub-batches
            for j in range(0, len(records), UPSERT_BATCH_SIZE):
                sub = records[j : j + UPSERT_BATCH_SIZE]
                try:
                    upsert_embeddings(sub)
                except Exception as e:
                    logging.error("Upsert failed for %d rows: %s", len(sub), e)
                    skipped_total += len(sub)
                    continue
                embedded_total += len(sub)

            elapsed = time.time() - start
            rate = embedded_total / elapsed if elapsed > 0 else 0
            logging.info(
                "progress: embedded=%d skipped=%d rate=%.1f/s last_id=%s",
                embedded_total, skipped_total, rate, after_id,
            )

            # stop on attempted rows, not just successful, so a broken upsert path
            # can't accidentally chew through the whole corpus during smoke tests
            attempted = embedded_total + skipped_total
            if limit and attempted >= limit:
                logging.info("Hit --limit %d (attempted=%d), stopping.", limit, attempted)
                return

        attempted = embedded_total + skipped_total
        if limit and attempted >= limit:
            logging.info("Hit --limit %d (attempted=%d), stopping.", limit, attempted)
            return

    elapsed = time.time() - start
    logging.info(
        "DONE — embedded=%d skipped=%d in %.1fs (%.1f/s)",
        embedded_total, skipped_total, elapsed,
        embedded_total / elapsed if elapsed > 0 else 0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="cap number of rows embedded (smoke test)")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip post_ids already in post_embeddings (full backfill, slow diff)",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="nightly refresh: start from max(post_id) in post_embeddings",
    )
    parser.add_argument("--dry-run", action="store_true", help="count only, no writes")
    parser.add_argument(
        "--log-file",
        default=str(Path(__file__).resolve().parent / "embed_linkedin_posts.log"),
    )
    args = parser.parse_args()

    if args.resume and args.incremental:
        sys.exit("--resume and --incremental are mutually exclusive")
    _check_env()
    run(
        limit=args.limit,
        resume=args.resume,
        incremental=args.incremental,
        dry_run=args.dry_run,
        log_file=args.log_file,
    )


if __name__ == "__main__":
    main()
