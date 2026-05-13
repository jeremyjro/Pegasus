"""One-shot backfill: add `## Strategic fit` section to every existing
local_posts row's `why_post` field.

For each draft we call ``Castorice.analyze_strategic_fit(company,
content, user_id)``. If a non-empty note comes back we append it under
a ``## Strategic fit`` markdown header (separated from Stelle's
existing transcript-provenance text by ``---``). Posts whose client
has no Cyrene brief on file get skipped silently — running this script
again later will pick them up once briefs exist.

Idempotent: detects an existing ``## Strategic fit`` section and
replaces it rather than duplicating. Run as many times as you want.

Usage::

    set -a; source .env; set +a
    python -m backend.scripts.backfill_strategic_fit              # all rows
    python -m backend.scripts.backfill_strategic_fit --dry-run    # preview
    python -m backend.scripts.backfill_strategic_fit --company hensley-biostats
    python -m backend.scripts.backfill_strategic_fit --limit 5    # smoke test
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from typing import Any

logger = logging.getLogger("backfill_strategic_fit")

# Marker we use to detect / replace prior strategic-fit sections so the
# script is idempotent.
_STRATEGIC_FIT_HEADER = "## Strategic fit"

# Splits "<existing prose>\n\n---\n\n## Strategic fit\n\n<note>[\n\n---\n\n<more>]?"
# into (lead_prose, _section, _trailing). We rebuild as
# lead_prose + new_strategic_fit_section + trailing_after_first_strategic_fit.
_STRATEGIC_FIT_SPLIT_RE = re.compile(
    r"\n*-{3,}\n+##\s+Strategic\s+fit\s*\n+(.*?)(?=\n+-{3,}\n+##|\Z)",
    flags=re.DOTALL | re.IGNORECASE,
)


def _strip_existing_strategic_fit(why_post: str) -> str:
    """Remove any prior ``## Strategic fit`` section so we can write a
    fresh one. Handles both forms:

      <prose>\\n\\n---\\n\\n## Strategic fit\\n\\n<note>
      <prose>\\n\\n---\\n\\n## Strategic fit\\n\\n<note>\\n\\n---\\n\\n## Castorice fact-check\\n...
    """
    if _STRATEGIC_FIT_HEADER.lower() not in why_post.lower():
        return why_post
    # Remove the section in place; preserve sibling sections that
    # follow (## Castorice fact-check, ## Citations).
    cleaned = _STRATEGIC_FIT_SPLIT_RE.sub("", why_post)
    # Collapse stray double-separator artifacts left behind.
    cleaned = re.sub(r"\n{2,}-{3,}\n{2,}-{3,}\n{2,}", "\n\n---\n\n", cleaned)
    return cleaned.rstrip()


def _splice_strategic_fit(why_post: str, fit_note: str) -> str:
    """Return ``why_post`` with the new strategic-fit section inserted
    immediately after Stelle's lead prose (provenance) and before any
    ``## Castorice fact-check`` / ``## Citations`` sections that
    follow it.
    """
    base = _strip_existing_strategic_fit(why_post).rstrip()

    # If the post already has fact-check / citations sections, splice
    # the strategic-fit BEFORE them. Otherwise just append at the end.
    fact_check_marker = re.search(
        r"\n*-{3,}\n+##\s+(Castorice fact-check|Citations\b)",
        base,
        flags=re.IGNORECASE,
    )
    new_section = f"## {_STRATEGIC_FIT_HEADER.lstrip('# ').strip()}\n\n{fit_note.strip()}"

    if fact_check_marker:
        head = base[: fact_check_marker.start()].rstrip()
        tail = base[fact_check_marker.start():].lstrip("\n")
        return f"{head}\n\n---\n\n{new_section}\n\n---\n\n{tail}"

    if base:
        return f"{base}\n\n---\n\n{new_section}"
    return new_section


def _iter_posts(sb, company_filter: str | None, limit: int | None) -> list[dict[str, Any]]:
    q = sb.table("local_posts").select("id,company,user_id,content,why_post,status,title,created_at")
    if company_filter:
        # Allow either UUID or slug — local_posts.company is UUID-formatted
        # in production but legacy rows may carry slugs. Try both.
        if len(company_filter) == 36 and "-" in company_filter:
            q = q.eq("company", company_filter)
        else:
            from backend.src.lib.company_resolver import resolve_with_fallback
            uuid = resolve_with_fallback(company_filter)
            q = q.eq("company", uuid or company_filter)
    if limit:
        q = q.limit(limit)
    return q.order("created_at", desc=True).execute().data or []


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Print verdicts but don't write to Supabase.")
    parser.add_argument("--company", default=None,
                        help="Restrict to one company (slug or UUID).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Stop after this many rows (smoke test).")
    parser.add_argument("--sleep", type=float, default=0.5,
                        help="Seconds between Gemini calls (default 0.5).")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    from backend.src.db.amphoreus_supabase import _get_client
    from backend.src.agents.castorice import Castorice

    sb = _get_client()
    if sb is None:
        logger.error("No Supabase client — set AMPHOREUS_SUPABASE_URL/KEY.")
        return 1

    castorice = Castorice()
    rows = _iter_posts(sb, args.company, args.limit)
    logger.info("backfill: %d row(s) to process (dry_run=%s)", len(rows), args.dry_run)

    n_updated = 0
    n_skipped_no_brief = 0
    n_skipped_failed = 0
    n_already_done = 0  # only relevant on re-runs without idempotent splice

    for i, row in enumerate(rows, start=1):
        post_id = row["id"]
        company = row.get("company") or ""
        user_id = (row.get("user_id") or "").strip() or None
        content = (row.get("content") or "").strip()
        why_post = row.get("why_post") or ""
        title = (row.get("title") or "")[:60].replace("\n", " ")

        if not content:
            logger.info("[%d/%d] %s SKIP (no content)", i, len(rows), post_id)
            continue

        try:
            fit = castorice.analyze_strategic_fit(
                company_keyword=company,
                post_content=content,
                user_id=user_id,
            )
        except Exception as exc:
            logger.warning("[%d/%d] %s analyze_strategic_fit raised: %s",
                           i, len(rows), post_id, exc)
            n_skipped_failed += 1
            continue

        note = (fit.get("strategic_fit_note") or "").strip()
        if not note:
            logger.info("[%d/%d] %s SKIP (no brief / empty note) title=%r",
                        i, len(rows), post_id, title)
            n_skipped_no_brief += 1
            time.sleep(args.sleep)
            continue

        new_why = _splice_strategic_fit(why_post, note)

        if new_why == why_post:
            logger.info("[%d/%d] %s NOOP (already up to date) title=%r",
                        i, len(rows), post_id, title)
            n_already_done += 1
            time.sleep(args.sleep)
            continue

        # First line of the verdict is the headline ("Advances:..." or
        # "Does not fit..."). Log it for visibility.
        first_line = note.split("\n", 1)[0][:140]
        logger.info("[%d/%d] %s WRITE title=%r verdict=%r",
                    i, len(rows), post_id, title, first_line)

        if not args.dry_run:
            try:
                sb.table("local_posts").update({"why_post": new_why}).eq("id", post_id).execute()
                n_updated += 1
            except Exception as exc:
                logger.error("[%d/%d] %s update failed: %s", i, len(rows), post_id, exc)
                n_skipped_failed += 1
        else:
            n_updated += 1  # would-have-updated count

        time.sleep(args.sleep)

    logger.info(
        "backfill DONE: updated=%d  skipped(no_brief)=%d  skipped(failed)=%d  noop=%d",
        n_updated, n_skipped_no_brief, n_skipped_failed, n_already_done,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
