"""Ingest reviewer comments from Ordinal into ``draft_feedback``.

Context
-------
Ordinal exposes two comment endpoints per post:

  * ``GET /posts/{id}/comments``          — "standard" comments
                                            (post-wide reviewer notes)
  * ``GET /posts/{id}/inline-comments``   — inline, selection-anchored
                                            reviewer notes

Both surface client / content-engineer feedback left inside Ordinal's
review UI. Amphoreus's feedback system (``draft_feedback`` table) is
where that signal needs to land so the Cyrene rewrite path actually
sees it — otherwise every comment a reviewer leaves on Ordinal is lost
to the rest of the stack.

This module is **explicitly transitional**. Ordinal is being retired in
the coming weeks. While it's alive, polling its comment endpoints for
every draft we've pushed is the only way to close the feedback loop
without asking reviewers to stop using Ordinal overnight. Once Ordinal
shuts off, deleting this module + the ``ENABLE_ORDINAL_COMMENT_SYNC``
env flag removes it cleanly — the ``external_id`` column keeps the
historical rows queryable after the fact.

Design
------
* Iterate ``local_posts`` rows that have ``ordinal_post_id`` set and
  were created within ``_WINDOW_DAYS`` (default 30). Anything older is
  unlikely to get new reviewer comments and isn't worth polling for.
* For each, pull both comment endpoints via the Ordinal API key from
  ``ordinal_auth_rows.csv`` (resolved the same way Hyacinthia does).
* Upsert into ``draft_feedback`` on ``(draft_id, source, external_id)``
  — the partial unique index added in the schema migration. Re-running
  the sync never creates duplicates.

Entry points
------------
* :func:`ingest_for_draft`  — sync one draft (called manually, or
  wired into the push path if we want instant-latency feedback).
* :func:`ingest_all_recent` — cron entry; walks all eligible drafts.
* CLI: ``python -m backend.src.services.ordinal_comment_sync``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)


_ORDINAL_BASE = "https://app.tryordinal.com/api/v1"
_WINDOW_DAYS = 30


# ---------------------------------------------------------------------------
# Ordinal HTTP
# ---------------------------------------------------------------------------

def _api_key_for_company(company_keyword: str) -> str | None:
    """Re-use the company→api_key resolver from Stelle so this module
    benefits from the same shared-Ordinal-workspace routing (Trimble,
    Commenda). Returns None if the company can't be resolved — the
    caller logs and moves on."""
    try:
        from backend.src.agents.stelle import _get_ordinal_api_key
        return _get_ordinal_api_key(company_keyword)
    except Exception:
        return None


def _get(url: str, api_key: str, *, params: dict | None = None) -> dict | list | None:
    try:
        resp = httpx.get(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            params=params,
            timeout=15.0,
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        logger.debug("[ordinal_comments] GET %s failed: %s", url, exc)
        return None


# ---------------------------------------------------------------------------
# Shape normalisers — Ordinal's API response shapes vary slightly
# between endpoints. We look up common field names defensively.
# ---------------------------------------------------------------------------

def _pick(d: dict, *keys: str, default: Any = None) -> Any:
    for k in keys:
        v = d.get(k)
        if v not in (None, ""):
            return v
    return default


def _normalise_standard(post_id: str, raw: dict) -> dict | None:
    ext_id = _pick(raw, "id", "commentId", "uuid")
    # Ordinal's actual field for standard comments is ``message`` (verified
    # 2026-04-20 against /posts/{id}/comments). The other names are kept as
    # defensive fallbacks in case Ordinal ships a shape change before
    # retirement, or another caller sends a re-mapped payload.
    body = _pick(raw, "message", "content", "body", "text", "comment", default="")
    if not ext_id or not str(body).strip():
        return None
    # Ordinal nests the author in ``user.{firstName,lastName,email}``.
    # The flat keys are kept as fallbacks for shape variance.
    user_obj = raw.get("user") if isinstance(raw.get("user"), dict) else {}
    author_email = (
        _pick(raw, "authorEmail", "userEmail", "email")
        or user_obj.get("email")
    )
    author_name = (
        _pick(raw, "authorName", "userName", "author", "name")
        or " ".join(filter(None, [user_obj.get("firstName"), user_obj.get("lastName")])).strip()
        or None
    )
    created = _pick(raw, "createdAt", "created_at")
    return {
        "draft_id": post_id,
        "source": "ordinal",
        "body": str(body).strip(),
        "external_id": f"std:{ext_id}",
        "author_email": author_email,
        "author_name": author_name,
        "selection_start": None,
        "selection_end": None,
        "selected_text": None,
        # Preserve the Ordinal createdAt when available so the UI's
        # ordering roughly matches reviewer intent.
        "created_at": created,
    }


def _normalise_inline(post_id: str, raw: dict) -> list[dict]:
    """Turn one Ordinal inline-comment THREAD into 0..N ``draft_feedback`` rows.

    Shape Ordinal actually returns (verified 2026-04-21):

        {
          "id": "th_...",               -- thread id, not a comment id
          "highlightedText": "…",       -- anchor text for every reply
          "resolved": bool,
          "replies": [
            {"id": "cm_...", "message": "…",
             "user": {"firstName", "lastName", "email"},
             "createdAt": "…"},
            …
          ]
        }

    Earlier code assumed one ``inlineComment`` == one comment with
    ``message`` at the top level; top-level only has ``highlightedText``
    and a list of ``replies``. Every Ordinal inline comment is in fact
    a reply inside a thread, even the first one. We flatten: one
    ``draft_feedback`` row per reply, all sharing the thread's
    ``highlightedText`` as ``selected_text``.
    """
    thread_id = _pick(raw, "id", "inlineCommentId", "uuid")
    selected_text = _pick(
        raw, "highlightedText", "selectedText", "selection", "anchorText", "quote",
        default="",
    )
    replies = raw.get("replies")
    if not isinstance(replies, list):
        replies = []

    # Optional anchor offsets — Ordinal doesn't populate start/end on
    # the thread envelope we've seen, but we accept them if they ever
    # do. Otherwise the (quote, body) pair alone is enough signal for
    # Aglaea's consumption.
    start = _pick(raw, "startOffset", "selectionStart", "start")
    end   = _pick(raw, "endOffset",   "selectionEnd",   "end")

    out: list[dict] = []
    for reply in replies:
        if not isinstance(reply, dict):
            continue
        ext_id = _pick(reply, "id", "inlineCommentId", "uuid")
        body = _pick(reply, "message", "content", "body", "text", "comment", default="")
        if not ext_id or not str(body).strip():
            continue
        user_obj = reply.get("user") if isinstance(reply.get("user"), dict) else {}
        author_email = (
            _pick(reply, "authorEmail", "userEmail", "email")
            or user_obj.get("email")
        )
        author_name = (
            _pick(reply, "authorName", "userName", "author", "name")
            or " ".join(filter(None, [user_obj.get("firstName"), user_obj.get("lastName")])).strip()
            or None
        )
        created = _pick(reply, "createdAt", "created_at")
        out.append({
            "draft_id": post_id,
            "source": "ordinal",
            "body": str(body).strip(),
            # Namespaced with thread_id so reply ids stay unique even
            # across multiple Ordinal reply ids that happen to collide
            # in isolation, and so thread membership is greppable.
            "external_id": f"inline:{thread_id}:{ext_id}" if thread_id else f"inline:{ext_id}",
            "author_email": author_email,
            "author_name": author_name,
            "selection_start": int(start) if isinstance(start, int) else None,
            "selection_end":   int(end)   if isinstance(end,   int) else None,
            "selected_text":   (str(selected_text) if selected_text else None),
            "created_at": created,
        })
    return out


# ---------------------------------------------------------------------------
# Upsert
# ---------------------------------------------------------------------------

def _amph_client():
    from backend.src.db.amphoreus_supabase import _get_client, is_configured
    if not is_configured():
        return None
    return _get_client()


def _insert_new_rows(sb, draft_id: str, rows: list[dict]) -> int:
    """Insert only rows whose ``external_id`` isn't already in
    ``draft_feedback`` for this draft (source filter applied via the
    rows themselves — they all carry source='ordinal').

    PostgREST's ``upsert(on_conflict=...)`` won't bind to a *partial*
    unique index (Postgres-side 42P10), and we don't actually need
    UPDATE semantics — Ordinal comments are immutable from our
    perspective. So this does a cheap pre-fetch of existing
    external_ids and skips any row that's already mirrored. One
    extra round-trip per draft, no schema gymnastics.
    """
    if not rows:
        return 0
    incoming_ids = [r["external_id"] for r in rows if r.get("external_id")]
    if not incoming_ids:
        return 0
    try:
        existing = (
            sb.table("draft_feedback")
              .select("external_id")
              .eq("draft_id", draft_id)
              .eq("source", "ordinal")
              .in_("external_id", incoming_ids)
              .execute()
              .data
            or []
        )
    except Exception as exc:
        logger.debug("[ordinal_comments] pre-fetch failed (continuing): %s", exc)
        existing = []
    seen = {e.get("external_id") for e in existing}
    new_rows = [r for r in rows if r.get("external_id") and r["external_id"] not in seen]
    if not new_rows:
        return 0
    try:
        sb.table("draft_feedback").insert(new_rows).execute()
    except Exception as exc:
        logger.warning("[ordinal_comments] insert failed: %s", exc)
        return 0
    return len(new_rows)


# ---------------------------------------------------------------------------
# Per-draft + full-scan entry points
# ---------------------------------------------------------------------------

def ingest_for_draft(
    local_post_id: str,
    ordinal_post_id: str,
    company_keyword: str,
) -> dict[str, int]:
    """Sync both comment endpoints for a single draft. Returns counts
    so callers (CLI, cron) can log useful totals. Safe to call
    repeatedly — the upsert keys prevent duplicates.
    """
    sb = _amph_client()
    if sb is None:
        return {"standard": 0, "inline": 0, "skipped": 1}

    api_key = _api_key_for_company(company_keyword)
    if not api_key:
        logger.debug(
            "[ordinal_comments] no api_key for %s — skipping draft %s",
            company_keyword, local_post_id,
        )
        return {"standard": 0, "inline": 0, "skipped": 1}

    standard_rows: list[dict] = []
    inline_rows: list[dict] = []

    std_resp = _get(f"{_ORDINAL_BASE}/posts/{ordinal_post_id}/comments", api_key)
    if isinstance(std_resp, dict):
        for raw in std_resp.get("comments", []):
            norm = _normalise_standard(local_post_id, raw)
            if norm:
                standard_rows.append(norm)

    inl_resp = _get(f"{_ORDINAL_BASE}/posts/{ordinal_post_id}/inline-comments", api_key)
    if isinstance(inl_resp, dict):
        for raw in inl_resp.get("inlineComments", []):
            # _normalise_inline returns a LIST (one row per reply in the
            # thread), not a single row — Ordinal's inline-comment
            # endpoint wraps all replies under a thread envelope.
            inline_rows.extend(_normalise_inline(local_post_id, raw))

    written_std = _insert_new_rows(sb, local_post_id, standard_rows)
    written_inl = _insert_new_rows(sb, local_post_id, inline_rows)
    if written_std or written_inl:
        logger.info(
            "[ordinal_comments] draft=%s ordinal=%s  +%d standard, +%d inline",
            local_post_id, ordinal_post_id, written_std, written_inl,
        )
    return {"standard": written_std, "inline": written_inl, "skipped": 0}


def ingest_all_recent(*, window_days: int = _WINDOW_DAYS) -> dict[str, int]:
    """Cron entry. Walk all ``local_posts`` with ``ordinal_post_id``
    set and ``created_at`` within ``window_days``. Ingest each.
    """
    sb = _amph_client()
    if sb is None:
        logger.info("[ordinal_comments] amphoreus supabase not configured; skipping")
        return {"drafts_scanned": 0, "standard": 0, "inline": 0, "errors": 0}

    cutoff = (datetime.now(timezone.utc) - timedelta(days=window_days)).isoformat()
    try:
        rows = (
            sb.table("local_posts")
              .select("id, company, ordinal_post_id, created_at")
              .not_.is_("ordinal_post_id", "null")
              .gte("created_at", cutoff)
              .limit(500)
              .execute()
              .data
            or []
        )
    except Exception as exc:
        logger.warning("[ordinal_comments] local_posts fetch failed: %s", exc)
        return {"drafts_scanned": 0, "standard": 0, "inline": 0, "errors": 1}

    totals = {"drafts_scanned": 0, "standard": 0, "inline": 0, "errors": 0}
    for r in rows:
        lp_id = r.get("id")
        op_id = (r.get("ordinal_post_id") or "").strip()
        company = (r.get("company") or "").strip()
        if not (lp_id and op_id and company):
            continue
        totals["drafts_scanned"] += 1
        try:
            result = ingest_for_draft(lp_id, op_id, company)
            totals["standard"] += result.get("standard", 0)
            totals["inline"]   += result.get("inline", 0)
        except Exception as exc:
            logger.debug("[ordinal_comments] draft %s failed: %s", lp_id, exc)
            totals["errors"] += 1
    logger.info("[ordinal_comments] ingestion pass done: %s", totals)
    return totals


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-days", type=int, default=_WINDOW_DAYS)
    parser.add_argument("--draft-id", help="Sync just this local_posts.id")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    try:
        from dotenv import load_dotenv
        from pathlib import Path
        for cand in (Path.cwd() / ".env", Path(__file__).resolve().parents[3] / ".env"):
            if cand.exists():
                load_dotenv(cand)
                break
    except Exception:
        pass

    if args.draft_id:
        sb = _amph_client()
        if sb is None:
            print("amphoreus supabase not configured")
            sys.exit(1)
        row = (
            sb.table("local_posts")
              .select("id, company, ordinal_post_id")
              .eq("id", args.draft_id)
              .limit(1)
              .execute()
              .data
            or []
        )
        if not row:
            print(f"no local_posts row for {args.draft_id}")
            sys.exit(1)
        r = row[0]
        if not r.get("ordinal_post_id"):
            print(f"draft {args.draft_id} has no ordinal_post_id; nothing to sync")
            sys.exit(0)
        print(ingest_for_draft(r["id"], r["ordinal_post_id"], r["company"]))
        return

    print(ingest_all_recent(window_days=args.window_days))


if __name__ == "__main__":
    main()
