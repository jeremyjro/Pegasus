#!/usr/bin/env python3
"""
Delete drafts from Jacquard's Supabase ``drafts`` table.

Use this when you need to purge a Stelle-inserted draft that the database
UI cannot delete (e.g. because production virio-api is missing the
``/api/user-publish/delete/:draftId`` route — a staging-vs-main deploy
gap that's unrelated to the Amphoreus integration).

Cleans up child rows (draft_snapshots, draft_comments, draft_yjs_updates,
image_requests, publish_jobs, tasks) before deleting the draft itself,
so we don't leave dangling references.

USAGE
-----

  # delete one draft by id (full UUID or unambiguous prefix)
  python backend/scripts/delete_jacquard_draft.py 4baaf75c

  # list drafts for a user so you can pick which to delete
  python backend/scripts/delete_jacquard_draft.py --user-slug weber-wong --list

  # delete EVERY draft for a user (destructive — prompts first)
  python backend/scripts/delete_jacquard_draft.py --user-slug weber-wong --all

  # skip the confirmation prompt (for scripting)
  python backend/scripts/delete_jacquard_draft.py 4baaf75c --yes

REQUIRES
--------

  DATABASE_COMPANY_ID (or pass --company-id)
  SUPABASE_URL + SUPABASE_KEY in environment

  On Fly: `fly ssh console -C "sh -c 'PYTHONPATH=/app python backend/scripts/delete_jacquard_draft.py ...'"`
  Locally: same env + path, run directly.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Let the script run from either repo root or the backend/ dir.
_THIS = Path(__file__).resolve()
_REPO_ROOT = _THIS.parents[2]
sys.path.insert(0, str(_REPO_ROOT))


# Tables that foreign-key back to ``drafts.id``. Some may not exist in every
# environment (staging vs main schema drift) — we try each one and tolerate
# "table not found" errors.
_CHILD_TABLES: tuple[tuple[str, str], ...] = (
    ("draft_snapshots", "draft_id"),
    ("draft_comments", "draft_id"),
    ("draft_yjs_updates", "draft_id"),
    ("draft_approvals", "draft_id"),
    ("image_requests", "draft_id"),
    ("publish_jobs", "draft_id"),
    ("tasks", "entity_id"),
)


def _resolve_ids(sb, company_id: str, user_id_filter: str | None, prefix_or_full: str) -> list[dict]:
    """Return matching rows for a single id / prefix. Never matches more than
    a small handful of rows — ambiguous prefixes are an error at the caller."""
    q = sb.table("drafts").select("id, title, status, scheduled_date, user_id").eq("user_id", user_id_filter) if user_id_filter else sb.table("drafts").select("id, title, status, scheduled_date, user_id")
    rows = q.execute().data or []
    matches = [r for r in rows if r["id"].startswith(prefix_or_full)]
    return matches


def _list_for_user(sb, user_id: str) -> list[dict]:
    return (
        sb.table("drafts")
        .select("id, title, status, scheduled_date, created_at")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .execute()
        .data
    ) or []


def _delete_one(sb, draft_id: str) -> dict:
    """Delete a single draft + its child rows. Returns counts per table."""
    counts: dict[str, int | str] = {}
    for table, col in _CHILD_TABLES:
        try:
            res = sb.table(table).delete().eq(col, draft_id).execute()
            counts[table] = len(res.data or [])
        except Exception as exc:  # noqa: BLE001 — table may not exist in schema
            msg = str(exc)
            counts[table] = f"(skipped: {msg[:60]})"
    try:
        res = sb.table("drafts").delete().eq("id", draft_id).execute()
        counts["drafts"] = len(res.data or [])
    except Exception as exc:  # noqa: BLE001
        counts["drafts"] = f"(failed: {exc})"
    return counts


def _confirm(message: str, yes: bool) -> bool:
    if yes:
        return True
    sys.stderr.write(f"{message} [y/N] ")
    sys.stderr.flush()
    ans = sys.stdin.readline().strip().lower()
    return ans in ("y", "yes")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Delete drafts from Jacquard's Supabase drafts table.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("USAGE")[1] if "USAGE" in (__doc__ or "") else "",
    )
    ap.add_argument(
        "draft_id",
        nargs="?",
        help="Draft id or unambiguous prefix (≥4 chars). Required unless --user-slug + --list/--all.",
    )
    ap.add_argument(
        "--company-id",
        default=os.environ.get("DATABASE_COMPANY_ID", "").strip(),
        help="database company UUID. Defaults to $DATABASE_COMPANY_ID.",
    )
    ap.add_argument(
        "--user-slug",
        default=None,
        help="Scope a prefix search or --list/--all to one FOC user.",
    )
    ap.add_argument(
        "--list",
        action="store_true",
        help="List drafts instead of deleting (requires --user-slug).",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="With --user-slug: delete EVERY draft for that user. Prompts unless --yes.",
    )
    ap.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Skip confirmation prompt.",
    )
    args = ap.parse_args(argv)

    # Set DATABASE_COMPANY_ID for jacquard_direct module imports that read it.
    if not args.company_id:
        ap.error(
            "company id is required: pass --company-id or set DATABASE_COMPANY_ID in env",
        )
    os.environ["DATABASE_COMPANY_ID"] = args.company_id

    try:
        from backend.src.agents import jacquard_direct as jd
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: cannot import jacquard_direct ({exc}).", file=sys.stderr)
        print("Check that SUPABASE_URL + SUPABASE_KEY are set.", file=sys.stderr)
        return 2

    sb = jd._sb()

    # Resolve user_id if --user-slug was given.
    user_id: str | None = None
    if args.user_slug:
        user = jd.resolve_user_by_slug(args.company_id, args.user_slug)
        if not user:
            print(f"ERROR: slug {args.user_slug!r} not found under company {args.company_id}", file=sys.stderr)
            return 3
        user_id = user.get("id") or None

    # --list mode
    if args.list:
        if not user_id:
            ap.error("--list requires --user-slug")
        rows = _list_for_user(sb, user_id)  # type: ignore[arg-type]
        print(f"{len(rows)} draft(s) for {args.user_slug}:")
        for r in rows:
            print(
                f"  {r['created_at']}  id={r['id'][:8]}  "
                f"sched={r.get('scheduled_date') or '(none)'}  "
                f"status={r['status']}  title={(r.get('title') or '')[:70]!r}"
            )
        return 0

    # --all mode
    if args.all:
        if not user_id:
            ap.error("--all requires --user-slug")
        rows = _list_for_user(sb, user_id)  # type: ignore[arg-type]
        if not rows:
            print(f"No drafts for {args.user_slug}. Nothing to delete.")
            return 0
        print(f"Would delete {len(rows)} draft(s) for {args.user_slug}:")
        for r in rows:
            print(f"  {r['id'][:8]}  {r.get('scheduled_date') or '(none)'}  {(r.get('title') or '')[:60]!r}")
        if not _confirm(f"Delete all {len(rows)} drafts?", args.yes):
            print("Aborted.")
            return 1
        total = 0
        for r in rows:
            counts = _delete_one(sb, r["id"])
            deleted = counts.get("drafts", 0)
            print(f"  {r['id'][:8]}: drafts={deleted}, children={ {k: v for k, v in counts.items() if k != 'drafts' and isinstance(v, int) and v > 0} }")
            if isinstance(deleted, int):
                total += deleted
        print(f"\nDone. Deleted {total} draft(s).")
        return 0

    # Single-id mode
    if not args.draft_id:
        ap.error("draft_id is required (or pass --list / --all with --user-slug)")
    if len(args.draft_id) < 4:
        ap.error("prefix too short — use at least 4 chars of the uuid")

    matches = _resolve_ids(sb, args.company_id, user_id, args.draft_id)
    if not matches:
        print(f"No draft matches id/prefix {args.draft_id!r}.", file=sys.stderr)
        return 4
    if len(matches) > 1:
        print(f"Prefix {args.draft_id!r} matches {len(matches)} drafts — be more specific:", file=sys.stderr)
        for m in matches:
            print(f"  {m['id']}  {(m.get('title') or '')[:70]!r}", file=sys.stderr)
        return 5

    hit = matches[0]
    print(f"Match:")
    print(f"  id          : {hit['id']}")
    print(f"  title       : {(hit.get('title') or '')[:120]!r}")
    print(f"  status      : {hit['status']}")
    print(f"  scheduled   : {hit.get('scheduled_date') or '(none)'}")
    print(f"  user_id     : {hit['user_id']}")

    if not _confirm("Delete this draft (and its snapshots/comments/jobs)?", args.yes):
        print("Aborted.")
        return 1

    counts = _delete_one(sb, hit["id"])
    print("\nDeleted:")
    for table, n in counts.items():
        print(f"  {table}: {n}")
    return 0 if counts.get("drafts") else 6


if __name__ == "__main__":
    raise SystemExit(main())
