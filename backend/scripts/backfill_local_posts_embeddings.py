#!/usr/bin/env python3
"""One-shot embedding backfill for ``local_posts`` rows that predate the
dual-write embed path.

Every Stelle draft from now on gets embedded inline at insert/update
time (see ``backend/src/db/local.py::_mirror_embed_local_post_content``).
For rows written before that code landed, this script walks
``local_posts`` in Amphoreus Supabase and embeds any row where
``embedding IS NULL`` but ``content`` is non-empty.

Usage
-----
    # dry-run (just counts)
    python backend/scripts/backfill_local_posts_embeddings.py --dry-run

    # real run
    python backend/scripts/backfill_local_posts_embeddings.py

    # bound cost / impact (stop after N)
    python backend/scripts/backfill_local_posts_embeddings.py --limit 100

Requires env: ``AMPHOREUS_SUPABASE_URL``, ``AMPHOREUS_SUPABASE_KEY``,
``OPENAI_API_KEY``. Idempotent — re-runs skip rows already embedded.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="stop after N rows")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger("backfill_local_posts_embeddings")

    # Load .env + ensure repo is importable.
    try:
        from dotenv import load_dotenv
        for candidate in (
            Path(__file__).resolve().parents[2] / ".env",
            Path.cwd() / ".env",
        ):
            if candidate.exists():
                load_dotenv(candidate)
                break
    except Exception:
        pass

    try:
        repo_root = Path(__file__).resolve().parents[2]
    except IndexError:
        repo_root = Path("/app")
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from backend.src.db import amphoreus_supabase as _sb
    if not _sb.is_configured():
        sys.exit("AMPHOREUS_SUPABASE_URL / AMPHOREUS_SUPABASE_KEY not set.")

    client = _sb._get_client()
    if client is None:
        sys.exit("amphoreus_supabase client could not be constructed.")

    # Pull candidates: rows with content but no embedding.
    resp = (
        client.table("local_posts")
              .select("id, company, content")
              .is_("embedding", "null")
              .not_.is_("content", "null")
              .execute()
    )
    rows = [r for r in (resp.data or []) if (r.get("content") or "").strip()]
    logger.info("Found %d local_posts rows needing embedding", len(rows))
    if args.limit:
        rows = rows[: args.limit]
        logger.info("Limiting to %d", len(rows))
    if not rows:
        return 0

    if args.dry_run:
        for r in rows[:5]:
            logger.info("  sample: id=%s company=%s content_len=%d",
                        r["id"][:16], r.get("company"), len(r.get("content") or ""))
        logger.info("Dry run — no writes.")
        return 0

    embedded = 0
    skipped = 0
    for i, row in enumerate(rows, 1):
        emb = _sb.embed_text_for_local_post(row["content"])
        if emb is None:
            skipped += 1
            continue
        if _sb.set_local_post_embedding(row["id"], emb):
            embedded += 1
        else:
            skipped += 1
        if i % 10 == 0 or i == len(rows):
            logger.info("progress: %d/%d embedded=%d skipped=%d", i, len(rows), embedded, skipped)

    logger.info("Backfill done — embedded=%d skipped=%d", embedded, skipped)
    return 0


if __name__ == "__main__":
    sys.exit(main())
