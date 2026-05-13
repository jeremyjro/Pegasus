#!/usr/bin/env python3
"""On-demand mirror sync — run from your laptop.

Use case: a new client was onboarded (or a client profile changed) in
Jacquard and you don't want to wait for the next 8-hour cron cycle
before it shows up in Amphoreus.

Runs the same ``jacquard_mirror_sync.run_sync`` function the scheduled
cron uses. The result is logged to the Amphoreus ``sync_runs`` table
just like any scheduled run, with ``kind='on_demand'`` and
``triggered_by='<your-email>'``. Idempotent; safe to rerun.

Usage
-----
    # Sync everything
    uv run --project backend python backend/scripts/sync_now.py

    # Scope to one company (slug or UUID — slug is auto-resolved)
    uv run --project backend python backend/scripts/sync_now.py --company hume

    # Tag who triggered it (shows up in the sync_runs row)
    uv run --project backend python backend/scripts/sync_now.py --by "$(git config user.email)"

Requires env: SUPABASE_URL, SUPABASE_KEY, AMPHOREUS_SUPABASE_URL,
AMPHOREUS_SUPABASE_KEY (all present in repo-root .env).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--company",
        help="Scope to one company (slug like 'hume', or UUID). Omit to sync all.",
    )
    parser.add_argument(
        "--by",
        default="sync_now.py",
        help="Who triggered this (goes into sync_runs.triggered_by).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger("sync_now")

    # Load repo-root .env so credentials resolve when run as a laptop script.
    try:
        from dotenv import load_dotenv
        env_path = Path(__file__).resolve().parents[2] / ".env"
        if env_path.exists():
            load_dotenv(env_path)
        else:
            logger.warning(".env not found at %s — relying on shell env", env_path)
    except ImportError:
        pass

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    # Resolve the --company arg via the same helper the backend router uses.
    scope_company_id = None
    if args.company:
        try:
            from backend.src.lib.company_resolver import resolve_with_fallback
            scope_company_id = resolve_with_fallback(args.company)
            if not scope_company_id:
                sys.exit(f"Could not resolve company: {args.company!r}")
            logger.info("Scoped to company %s (resolved from %r)", scope_company_id, args.company)
        except Exception as exc:
            sys.exit(f"Company resolve failed: {exc}")
    else:
        logger.info("Running GLOBAL sync (all companies)")

    from backend.src.services.jacquard_mirror_sync import run_sync
    result = run_sync(
        kind="on_demand",
        scope_company_id=scope_company_id,
        triggered_by=args.by,
    )

    logger.info("=== sync complete ===")
    summary = {
        "status": result.status,
        "scope": result.scope,
        "rows_per_table": result.rows_per_table,
        "gcs_objects_copied": result.gcs_objects_copied,
        "error": result.error,
    }
    print(json.dumps(summary, indent=2))
    return 0 if result.status in ("completed", "completed_with_errors") else 1


if __name__ == "__main__":
    sys.exit(main())
