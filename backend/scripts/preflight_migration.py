#!/usr/bin/env python3
"""Pre-flight check: is the Amphoreus mirror ready to serve every
``get_supabase()`` caller we plan to migrate?

Reads the minimum columns each caller queries against the Amphoreus
mirror and reports pass/fail. If any column is missing from the mirror
schema, flipping that caller over to the mirror would silently start
returning ``None`` for that field — this script catches that before
the flip.

Also reports row count delta between the mirror and Jacquard for each
table, so we know how stale the mirror is.

Does NOT modify anything. Safe to run from anywhere.

Usage
-----
    uv run --project backend python backend/scripts/preflight_migration.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Dependency spec — every caller that currently uses get_supabase()
# ---------------------------------------------------------------------------

# Each entry: ``caller``, ``table``, ``columns`` (what the caller
# selects). Columns are the explicit SELECT list — if any column is
# missing from the Amphoreus mirror schema, the PostgREST query returns
# HTTP 400 instead of silently ``None``, which this script surfaces.

_CHECKS = [
    # backend/src/agents/stelle.py:1420 — FOC user LinkedIn username lookup
    {
        "caller": "stelle.linkedin_username_lookup",
        "table":  "users",
        "columns": ["id", "linkedin_url"],
    },
    # backend/src/lib/company_resolver.py:78 — slug → UUID resolver
    {
        "caller": "company_resolver",
        "table":  "user_companies",
        "columns": ["id", "name", "domains"],
    },
    # backend/src/api/routers/auth.py — /api/auth/profile lookup.
    # ``role`` + ``title`` columns dropped from the SELECT — phantom fields
    # that never existed in Jacquard either. ``role`` is now surfaced from
    # the CurrentUser auth context, not the users table.
    {
        "caller": "auth.profile",
        "table":  "users",
        "columns": ["id", "first_name", "last_name", "email", "company_id", "linkedin_url"],
    },
    # backend/src/api/routers/cs.py — CS dashboard: list clients.
    # ``gets_content`` / ``customer_type`` / ``title`` dropped — all phantom.
    # The real flag is ``posts_content``.
    {
        "caller": "cs.list_clients",
        "table":  "users",
        "columns": ["id", "first_name", "last_name", "email", "company_id", "posts_content"],
    },
    # backend/src/api/routers/cs.py:45 — CS dashboard: client posts
    {
        "caller": "cs.client_posts",
        "table":  "posts",
        "columns": ["id", "hook", "status", "post_date", "created_at"],
    },
    # backend/src/api/routers/ghostwriter.py:111 — company lookup
    {
        "caller": "ghostwriter.company_lookup",
        "table":  "user_companies",
        "columns": ["id", "name", "domains"],
    },
    # backend/src/services/linkedin_bank.py:25 — LinkedIn post retrieval
    {
        "caller": "linkedin_bank.posts",
        "table":  "linkedin_posts",
        "columns": ["post_text", "posted_at", "total_reactions", "total_comments", "engagement_score", "hook"],
    },
    # backend/src/services/linkedin_bank.py:53 — LinkedIn profile lookup
    {
        "caller": "linkedin_bank.profiles",
        "table":  "linkedin_profiles",
        "columns": ["*"],  # uses select("*") — skip column validation
    },
]


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def _check_table(client, table: str, columns: list[str]) -> dict:
    """Run a LIMIT 1 query on ``table`` selecting ``columns``. Returns
    a dict with ``ok`` + ``detail``.
    """
    col_str = ",".join(columns) if columns and columns != ["*"] else "*"
    try:
        resp = client.table(table).select(col_str).limit(1).execute()
        sample = (resp.data or [None])[0]
        return {"ok": True, "sample": sample}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:400]}


def _count(client, table: str) -> int | None:
    try:
        r = client.table(table).select("*", count="exact", head=True).execute()
        return r.count
    except Exception:
        return None


def main() -> int:
    logging.basicConfig(level=logging.WARNING)

    # Load repo-root .env so SUPABASE_* + AMPHOREUS_SUPABASE_* resolve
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

    print("=" * 72)
    print("  MIGRATION PREFLIGHT — Amphoreus mirror readiness")
    print("=" * 72)

    any_fail = False
    rows = []
    for spec in _CHECKS:
        caller, table, columns = spec["caller"], spec["table"], spec["columns"]
        amph_res = _check_table(amph, table, columns)
        jcq_res = _check_table(jcq, table, columns)

        amph_cnt = _count(amph, table)
        jcq_cnt = _count(jcq, table)

        status = "OK"
        note = ""
        if not amph_res["ok"]:
            status = "FAIL"
            note = amph_res.get("error", "")[:80]
            any_fail = True
        elif not jcq_res["ok"]:
            status = "OK (jacquard-side check failed — still safe to flip)"
            note = jcq_res.get("error", "")[:80]
        elif amph_cnt is not None and jcq_cnt and amph_cnt < jcq_cnt * 0.5:
            # linkedin_posts + linkedin_profiles are DELIBERATELY scoped
            # in the sync worker (tracked creators only, reactors only) —
            # not a bug. Everything else flagged at this ratio is worth a
            # look.
            if table in ("linkedin_posts", "linkedin_profiles"):
                status = "OK (scoped)"
                note = f"mirror {amph_cnt} rows (scoped to tracked creators/reactors)"
            else:
                status = "OK (stale)"
                note = f"mirror has {amph_cnt} rows vs jacquard {jcq_cnt} — sync first?"

        rows.append(
            {
                "caller": caller,
                "table": table,
                "status": status,
                "amph_rows": amph_cnt,
                "jcq_rows": jcq_cnt,
                "note": note,
            }
        )

    # Pretty print
    caller_w = max(len(r["caller"]) for r in rows)
    table_w = max(len(r["table"]) for r in rows)
    print()
    print(
        f"  {'caller'.ljust(caller_w)}  {'table'.ljust(table_w)}  "
        f"{'amph':>8}  {'jcq':>8}  status / note"
    )
    print(f"  {'-' * caller_w}  {'-' * table_w}  {'-' * 8}  {'-' * 8}  {'-' * 60}")
    for r in rows:
        amph_s = str(r["amph_rows"]) if r["amph_rows"] is not None else "?"
        jcq_s = str(r["jcq_rows"]) if r["jcq_rows"] is not None else "?"
        tail = r["status"] + ((": " + r["note"]) if r["note"] else "")
        print(
            f"  {r['caller'].ljust(caller_w)}  {r['table'].ljust(table_w)}  "
            f"{amph_s:>8}  {jcq_s:>8}  {tail}"
        )

    print()
    if any_fail:
        print("RESULT: FAIL — at least one caller cannot be migrated as-is.")
        print("        Inspect the errors above; add missing columns to the")
        print("        mirror schema (backend/scripts/amphoreus_supabase_mirror_schema.sql)")
        print("        and re-sync the affected table before flipping.")
        return 1
    print("RESULT: PASS — every caller's expected schema is present in the mirror.")
    print()
    print("To flip: see MIGRATION_RUNBOOK.md. Short version:")
    print("  1. Change each `get_supabase()` import to `get_amphoreus_supabase`.")
    print("  2. Leave the sync worker + embedder on get_jacquard_supabase.")
    print("  3. Deploy + smoke-test the flipped routes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
