"""Bulk-refresh Cyrene briefs for every non-Virio FOC with transcripts.

For each qualifying (company, FOC) pair, calls
``backend.src.agents.cyrene.run_strategic_review(company, user_id=foc)``
sequentially. Logs progress to stdout (one line per run start/end) so
the operator can ``tail -f`` the file.

Skips FOCs whose latest brief is younger than ``--min-age-hours``
(default 12) — useful when a partial run was interrupted and you want
to resume without re-running the briefs that already landed.

Usage::

    fly ssh console -a amphoreus -C "bash -lc 'cd /app && python -m backend.scripts.cyrene_bulk_refresh > /tmp/cyrene_bulk.log 2>&1 &'"
    fly ssh console -a amphoreus -C "tail -f /tmp/cyrene_bulk.log"

Or locally (will fail without API keys configured)::

    python -m backend.scripts.cyrene_bulk_refresh --dry-run
"""

from __future__ import annotations

import argparse
import datetime as _dt
import logging
import sys
import time
from typing import Any

logger = logging.getLogger("cyrene_bulk_refresh")


def _build_candidates(min_transcripts: int) -> list[dict[str, Any]]:
    """Resolve every (company, FOC) candidate the script should refresh.

    Mirrors the survey logic from the operator console: a FOC qualifies
    iff ``users.posts_content=True`` AND the canonical
    ``get_client_transcripts(slug)`` returns ``>= min_transcripts``
    rows for the FOC's slug.
    """
    from backend.src.db.amphoreus_supabase import _get_client, get_client_transcripts

    sb = _get_client()
    if sb is None:
        raise RuntimeError("No Amphoreus Supabase client — env var missing.")

    cos = sb.table("user_companies").select("id,name").execute().data or []
    users = (
        sb.table("users")
          .select("id,first_name,last_name,company_id,posts_content,posts_per_month,email")
          .eq("posts_content", True)
          .execute()
          .data
        or []
    )

    from collections import defaultdict
    foc_by_co = defaultdict(list)
    for u in users:
        foc_by_co[u["company_id"]].append(u)

    # Skip Virio (we are Virio).
    virio_uuids = {c["id"] for c in cos if "virio" in (c.get("name") or "").lower()}

    candidates: list[dict[str, Any]] = []
    for c in sorted(cos, key=lambda x: (x.get("name") or "").lower()):
        cid = c["id"]
        if cid in virio_uuids:
            continue
        name = c.get("name") or "?"
        focs = foc_by_co.get(cid, [])
        if not focs:
            continue

        is_multi = len(focs) > 1
        slug_base = (
            name.lower()
                .replace(" ", "-")
                .replace(".", "")
                .replace("--", "-")
        )

        for foc in sorted(focs, key=lambda u: -(u.get("posts_per_month") or 0)):
            slug = (
                f"{slug_base}-{(foc.get('first_name') or '').lower()}"
                if is_multi else slug_base
            )
            try:
                txs = get_client_transcripts(slug, limit=200) or []
            except Exception:
                txs = []
            if len(txs) < min_transcripts:
                continue
            candidates.append({
                "company_uuid": cid,
                "company_name": name,
                "slug": slug,
                "is_multi": is_multi,
                "foc_id": foc["id"],
                "foc_name": f"{foc.get('first_name','')} {foc.get('last_name','')}".strip(),
                "foc_email": foc.get("email"),
                "n_transcripts": len(txs),
            })
    return candidates


def _has_recent_brief(company_uuid: str, foc_id: str, min_age_hours: float) -> bool:
    """True iff a brief exists for this (company, FOC) created within
    the last ``min_age_hours`` — used to skip already-fresh FOCs on
    resume."""
    if min_age_hours <= 0:
        return False
    from backend.src.db.amphoreus_supabase import _get_client
    sb = _get_client()
    if sb is None:
        return False
    cutoff = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(hours=min_age_hours)).isoformat()
    try:
        r = (sb.table("cyrene_briefs")
               .select("id,created_at")
               .eq("company", company_uuid)
               .eq("user_id", foc_id)
               .gte("created_at", cutoff)
               .order("created_at", desc=True)
               .limit(1)
               .execute())
        return bool(r.data)
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Print candidates but don't run Cyrene.")
    parser.add_argument("--min-transcripts", type=int, default=1,
                        help="Skip FOCs with fewer than N transcripts (default 1).")
    parser.add_argument("--min-age-hours", type=float, default=12,
                        help=(
                            "Skip FOCs whose latest brief is younger "
                            "than N hours. Resume-friendly. Default 12. "
                            "Set to 0 to force-refresh everyone."
                        ))
    parser.add_argument("--inter-run-sleep", type=float, default=5.0,
                        help="Seconds between runs (default 5).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Stop after this many runs (smoke test).")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )
    # Quiet down noisy library loggers — the operator wants progress,
    # not Supabase HTTP noise per call.
    for _noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(_noisy).setLevel(logging.WARNING)

    candidates = _build_candidates(min_transcripts=args.min_transcripts)
    logger.info("Survey: %d candidate FOCs (min_transcripts=%d)",
                len(candidates), args.min_transcripts)

    # Filter against existing fresh briefs.
    queue = []
    skipped_fresh = 0
    for c in candidates:
        if _has_recent_brief(c["company_uuid"], c["foc_id"], args.min_age_hours):
            skipped_fresh += 1
            logger.info("SKIP-FRESH  %s / %s — brief younger than %.1fh",
                        c["company_name"], c["foc_name"], args.min_age_hours)
            continue
        queue.append(c)

    if args.limit:
        queue = queue[: args.limit]

    logger.info("Queue: %d run(s) to do (skipped %d already-fresh)",
                len(queue), skipped_fresh)
    logger.info("Estimated wall-time: %.1f min (~5-15 min per run)",
                len(queue) * 10)

    if args.dry_run:
        for c in queue:
            multi = " (multi-FOC)" if c["is_multi"] else ""
            logger.info("WOULD RUN  %s / %s  slug=%s  txs=%d%s",
                        c["company_name"], c["foc_name"], c["slug"],
                        c["n_transcripts"], multi)
        return 0

    from backend.src.agents.cyrene import run_strategic_review

    n_ok = 0
    n_fail = 0
    for i, c in enumerate(queue, start=1):
        prefix = f"[{i}/{len(queue)}] {c['company_name']} / {c['foc_name']}"
        t0 = time.time()
        logger.info("%s START  slug=%s  user_id=%s  txs=%d",
                    prefix, c["slug"], c["foc_id"], c["n_transcripts"])
        try:
            brief = run_strategic_review(c["company_uuid"], user_id=c["foc_id"])
        except Exception as exc:
            n_fail += 1
            logger.exception("%s CRASH after %.0fs: %s",
                             prefix, time.time() - t0, exc)
            continue

        elapsed = time.time() - t0
        if isinstance(brief, dict) and brief.get("_error"):
            n_fail += 1
            logger.warning("%s FAIL after %.0fs: %s",
                           prefix, elapsed, brief.get("_error"))
        else:
            n_ok += 1
            n_themes = len((brief or {}).get("strategic_themes") or [])
            n_probes = len((brief or {}).get("topics_to_probe") or [])
            logger.info("%s OK after %.0fs  themes=%d probes=%d",
                        prefix, elapsed, n_themes, n_probes)

        if i < len(queue):
            time.sleep(args.inter_run_sleep)

    logger.info("Bulk refresh DONE: ok=%d fail=%d skipped_fresh=%d total=%d",
                n_ok, n_fail, skipped_fresh, len(candidates))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
