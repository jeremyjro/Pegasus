#!/usr/bin/env python3
"""One-time migration: local_posts.company: slug → (company_uuid, user_id).

After we canonicalize the company identifier to Jacquard's
``user_companies.id`` at write-time AND add a ``user_id`` column for
FOC-user disambiguation (Trimble-Heather vs Trimble-Mark, Commenda-Logan
vs Commenda-Sam), historical rows that were stamped with Amphoreus
legacy slugs need to be rewritten.

Plan:
  1. ``SELECT DISTINCT company FROM local_posts``
  2. For each value, ask :func:`resolve_to_company_and_user` to map it to
     ``(company_uuid, user_uuid_or_None)``.
  3. Rewrite matching rows in one transaction per target, setting BOTH
     ``company`` (to the UUID) and ``user_id`` (to the FOC user UUID
     when resolvable).
  4. Rows whose identifier doesn't resolve are left alone.

The migration is idempotent: rows already on UUID-only form (no
resolvable user) are updated in place only if the resolver produces a
user_id we didn't have. UUID-in + user_id-already-set → no-op.

USAGE
-----
    # Dry run against local SQLite
    python backend/scripts/migrate_local_posts_company_to_uuid.py --dry-run

    # Execute against local SQLite (default path ./data/amphoreus.db)
    python backend/scripts/migrate_local_posts_company_to_uuid.py

    # Execute against a specific database
    python backend/scripts/migrate_local_posts_company_to_uuid.py --db /data/sqlite/amphoreus.db
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sqlite3
import sys
from pathlib import Path


def _default_db_path() -> str:
    # Prefer the repo's data/amphoreus.db (local dev); Fly passes --db /data/sqlite/amphoreus.db.
    try:
        return str(Path(__file__).resolve().parents[2] / "data" / "amphoreus.db")
    except IndexError:
        return "./data/amphoreus.db"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=_default_db_path())
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    logger = logging.getLogger("migrate_local_posts")

    # Load env so resolver can hit Jacquard's Supabase (only needed in local dev;
    # Fly already has the creds in the process environment).
    try:
        from dotenv import load_dotenv
        here = Path(__file__).resolve()
        for candidate in (here.parents[2] / ".env", Path.cwd() / ".env"):
            if candidate.exists():
                load_dotenv(candidate)
                break
    except (ImportError, IndexError):
        pass

    # Ensure the repo is importable for resolver
    try:
        repo_root = Path(__file__).resolve().parents[2]
    except IndexError:
        repo_root = Path("/app")  # Fly image layout
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from backend.src.lib.company_resolver import resolve_to_company_and_user

    db_path = Path(args.db)
    if not db_path.exists():
        sys.exit(f"DB not found at {db_path}")
    logger.info("Migrating %s  (dry-run=%s)", db_path, args.dry_run)

    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    try:
        # local_posts.user_id must exist before this migration runs.
        cols = {row["name"] for row in con.execute("PRAGMA table_info(local_posts)")}
        if "user_id" not in cols:
            sys.exit(
                "local_posts.user_id column missing. Start the backend once "
                "so db/local.py's migration can add it, then re-run this "
                "script."
            )
        distinct_companies = [
            row[0]
            for row in con.execute(
                "SELECT DISTINCT company FROM local_posts WHERE company IS NOT NULL AND company != ''"
            ).fetchall()
        ]
    except sqlite3.OperationalError as exc:
        sys.exit(f"local_posts table not present or unreadable: {exc}")

    logger.info("Found %d distinct company identifiers in local_posts", len(distinct_companies))

    uuid_re = re.compile(
        r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
        re.IGNORECASE,
    )
    # plan entries: (source_company_value, target_company_uuid, target_user_id_or_None, row_count)
    plan: list[tuple[str, str, str | None, int]] = []
    unresolved: list[str] = []

    for ident in distinct_companies:
        company_uuid, user_id = resolve_to_company_and_user(ident)
        row_count = con.execute(
            "SELECT COUNT(*) FROM local_posts WHERE company = ?", (ident,)
        ).fetchone()[0]

        if company_uuid is None:
            unresolved.append(ident)
            logger.warning(
                "Could not resolve %r to a user_companies.id — leaving %d rows untouched",
                ident, row_count,
            )
            continue

        # No-op: already UUID-stamped AND user_id already matches (or
        # was never disambiguable). If ident is already the UUID and
        # no user_id would be inferred, don't rewrite.
        if uuid_re.match(ident) and ident.lower() == company_uuid.lower() and user_id is None:
            continue

        plan.append((ident, company_uuid, user_id, row_count))

    if not plan:
        logger.info("Nothing to migrate. All identifiers are already canonical or unresolvable.")
        if unresolved:
            logger.warning("Unresolved (kept as-is): %s", unresolved)
        return

    logger.info("Migration plan:")
    for src, dst_c, dst_u, n in plan:
        u_short = (dst_u[:8] + "…") if dst_u else "—"
        logger.info("  %-40r → company=%s  user_id=%-12s  (%d rows)", src, dst_c, u_short, n)

    if args.dry_run:
        logger.info("Dry run — no changes applied.")
        return

    total_updated = 0
    try:
        con.execute("BEGIN")
        for src, dst_c, dst_u, _ in plan:
            # Only overwrite user_id when resolver produced one — don't
            # wipe a previously-set user_id when the new resolve is None.
            if dst_u is not None:
                cur = con.execute(
                    "UPDATE local_posts SET company = ?, user_id = ? WHERE company = ?",
                    (dst_c, dst_u, src),
                )
            else:
                cur = con.execute(
                    "UPDATE local_posts SET company = ? WHERE company = ?",
                    (dst_c, src),
                )
            total_updated += cur.rowcount
        con.commit()
        logger.info(
            "Committed — %d rows rewritten across %d mappings",
            total_updated, len(plan),
        )
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


if __name__ == "__main__":
    main()
