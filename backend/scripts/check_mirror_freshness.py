#!/usr/bin/env python3
"""Mirror freshness + schema-drift diagnostic.

Two pieces of information per mirrored table:

  1. **Freshness** — most recent ``_synced_at`` timestamp and row count
     in Amphoreus, compared to Jacquard's row count (when available).
     Flags tables that have lagged behind by > 5% (cosmetic threshold).
     Scoped tables (``linkedin_posts`` to tracked creators,
     ``linkedin_profiles`` to reactors) are labelled so their expected
     delta isn't confused with lag.
  2. **Schema drift** — columns present on the Jacquard source but
     missing on the Amphoreus mirror. Missing columns silently return
     ``None`` on SELECT * queries and HTTP 400 on explicit selects,
     so drift matters.

Safe — read-only, no mutations.

Usage
-----
    uv run --project backend python backend/scripts/check_mirror_freshness.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Mirror tables we care about. "*" means "compare all columns present
# in the first sample row". For scoped tables the row count delta is
# expected.
_TABLES = [
    ("user_companies",      False),  # full
    ("users",               False),
    ("meetings",            False),
    ("meeting_participants", False),
    ("linkedin_posts",      True),   # scoped
    ("linkedin_reactions",  True),
    ("linkedin_comments",   True),
    ("linkedin_profiles",   True),
    ("parallel_research_results", False),
    ("reports",             False),
    ("tone_references",     False),
    ("context_files",       False),
    ("drafts",              False),
    ("draft_comments",      False),
    ("draft_snapshots",     False),
    ("trigger_log",         False),
    ("company_events",      False),
    ("tasks",               False),
    ("slack_channels",      False),
]


def _row_count(client, table: str) -> int | None:
    try:
        r = client.table(table).select("*", count="exact", head=True).execute()
        return r.count
    except Exception:
        return None


def _sample_columns(client, table: str) -> set[str]:
    """Return the column names actually returned by ``SELECT * LIMIT 1``.
    Tables with zero rows return no shape info; we fall back to {} in
    that case, meaning we skip the drift check for empty tables.
    """
    try:
        r = client.table(table).select("*").limit(1).execute()
        rows = r.data or []
        if not rows:
            return set()
        return set(rows[0].keys())
    except Exception:
        return set()


def _max_synced_at(client, table: str) -> str | None:
    try:
        r = (
            client.table(table)
            .select("_synced_at")
            .order("_synced_at", desc=True)
            .limit(1)
            .execute()
        )
        rows = r.data or []
        return rows[0].get("_synced_at") if rows else None
    except Exception:
        return None


def main() -> int:
    logging.basicConfig(level=logging.WARNING)

    try:
        from dotenv import load_dotenv
        env_path = Path(__file__).resolve().parents[2] / ".env"
        if env_path.exists():
            load_dotenv(env_path)
    except ImportError:
        pass

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from backend.src.db.supabase_client import (
        get_amphoreus_supabase,
        get_jacquard_supabase,
    )

    amph = get_amphoreus_supabase()
    jcq = get_jacquard_supabase()

    print("=" * 78)
    print("  MIRROR FRESHNESS + SCHEMA DRIFT")
    print("=" * 78)
    print()
    print(
        f"  {'table':<28}  {'amph':>10}  {'jcq':>10}  {'delta%':>8}  "
        f"{'synced_at':<28}  note"
    )
    print(f"  {'-'*28}  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*28}  {'-'*20}")

    drift: list[tuple[str, set[str]]] = []
    for table, is_scoped in _TABLES:
        a_cnt = _row_count(amph, table)
        j_cnt = _row_count(jcq, table)
        synced = _max_synced_at(amph, table) or "—"

        delta = "—"
        note = ""
        if a_cnt is None:
            note = "missing from mirror"
        elif is_scoped:
            note = "scoped"
        elif j_cnt:
            pct = 100.0 * (a_cnt - j_cnt) / j_cnt
            delta = f"{pct:+.1f}%"
            if abs(pct) > 5:
                note = "lag > 5% — consider sync_now.py"

        print(
            f"  {table:<28}  "
            f"{(str(a_cnt) if a_cnt is not None else '—'):>10}  "
            f"{(str(j_cnt) if j_cnt is not None else '—'):>10}  "
            f"{delta:>8}  "
            f"{synced[:28]:<28}  {note}"
        )

        # Drift check: compare column sets. Skip if either side returned nothing.
        a_cols = _sample_columns(amph, table)
        j_cols = _sample_columns(jcq, table)
        if a_cols and j_cols:
            # Ignore our own bookkeeping columns on the mirror.
            missing = j_cols - a_cols - {"_source", "_synced_at"}
            if missing:
                drift.append((table, missing))

    if drift:
        print()
        print("SCHEMA DRIFT — columns in Jacquard source but missing from mirror:")
        for table, cols in drift:
            print(f"  {table}: {', '.join(sorted(cols))}")
        print()
        print("Fix: add the missing columns to")
        print("  backend/scripts/amphoreus_supabase_mirror_schema.sql,")
        print("apply the SQL in Supabase, then run scripts/sync_now.py to")
        print("repopulate.")
    else:
        print()
        print("No schema drift detected.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
