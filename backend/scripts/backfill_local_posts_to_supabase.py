#!/usr/bin/env python3
"""One-time backfill: SQLite ``local_posts`` rows → Amphoreus Supabase.

Run once after deploying the dual-write changes to ``backend/src/db/local.py``.
Idempotent: upserts by ``id`` so re-runs are safe.

Usage
-----
    # Local dev
    python backend/scripts/backfill_local_posts_to_supabase.py

    # Against the Fly SQLite (run from your laptop; script SSHs in)
    python backend/scripts/backfill_local_posts_to_supabase.py --fly

    # Custom DB path
    python backend/scripts/backfill_local_posts_to_supabase.py --db /path/to/amphoreus.db

Requires env: ``AMPHOREUS_SUPABASE_URL``, ``AMPHOREUS_SUPABASE_KEY``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path


def _default_db_path() -> str:
    try:
        return str(Path(__file__).resolve().parents[2] / "data" / "amphoreus.db")
    except IndexError:
        return "./data/amphoreus.db"


def _unix_to_iso(ts) -> str | None:
    """SQLite stores created_at as unix float; Supabase wants ISO 8601."""
    if ts is None:
        return None
    try:
        return (
            datetime.fromtimestamp(float(ts), tz=timezone.utc)
            .isoformat()
            .replace("+00:00", "Z")
        )
    except Exception:
        return None


def _row_to_supabase(row: sqlite3.Row) -> dict:
    d = dict(row)
    ca = d.get("created_at")
    iso = _unix_to_iso(ca)
    if iso is not None:
        d["created_at"] = iso
    # Supabase doesn't care about None columns; supabase-py omits them.
    return {k: v for k, v in d.items() if v is not None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=_default_db_path())
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger("backfill_local_posts")

    # Load env so the Amphoreus client picks up its creds
    try:
        from dotenv import load_dotenv
        for candidate in (
            Path(args.db).resolve().parents[1] / ".env" if Path(args.db).exists() else None,
            Path(__file__).resolve().parents[2] / ".env",
            Path.cwd() / ".env",
        ):
            if candidate and candidate.exists():
                load_dotenv(candidate)
                break
    except Exception:
        pass

    # Ensure repo importable for the Supabase client module
    try:
        repo_root = Path(__file__).resolve().parents[2]
    except IndexError:
        repo_root = Path("/app")
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    db_path = Path(args.db)
    if not db_path.exists():
        sys.exit(f"SQLite db not found at {db_path}")

    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row

    try:
        rows = con.execute("SELECT * FROM local_posts ORDER BY created_at ASC").fetchall()
    except sqlite3.OperationalError as exc:
        sys.exit(f"local_posts table missing or unreadable: {exc}")
    finally:
        con.close()

    logger.info("Found %d rows in SQLite local_posts (at %s)", len(rows), db_path)
    if not rows:
        logger.info("Nothing to backfill.")
        return 0

    payload = [_row_to_supabase(r) for r in rows]
    logger.info("Sample row keys: %s", sorted(payload[0].keys()) if payload else "n/a")

    if args.dry_run:
        logger.info("Dry run — no writes.")
        return 0

    from backend.src.db import amphoreus_supabase as _sb
    if not _sb.is_configured():
        sys.exit(
            "AMPHOREUS_SUPABASE_URL / AMPHOREUS_SUPABASE_KEY not set; "
            "populate them in .env or the shell env first."
        )
    client = _sb._get_client()
    if client is None:
        sys.exit("supabase client could not be constructed; check creds.")

    upserted = 0
    skipped = 0
    for i in range(0, len(payload), args.batch_size):
        batch = payload[i : i + args.batch_size]
        try:
            resp = (
                client.table("local_posts")
                .upsert(batch, on_conflict="id")
                .execute()
            )
            upserted += len(resp.data or [])
        except Exception as exc:
            logger.warning(
                "batch %d-%d upsert failed: %s — continuing",
                i, i + len(batch), exc,
            )
            skipped += len(batch)
    logger.info("Backfill done — upserted=%d skipped=%d", upserted, skipped)
    return 0


if __name__ == "__main__":
    sys.exit(main())
