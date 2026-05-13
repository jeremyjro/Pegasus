"""Persistence layer for ``draft_convergence_log``.

Every ``get_reader_reaction`` (Irontomb) and ``check_client_comfort``
(Aglaea) call during a Stelle generation writes a row here. Joined
later — when publish + engagement data lands in ``linkedin_posts`` —
this is the convergence-trajectory dataset:

  * how many critic iterations a draft needed before it shipped
  * what each critic said at each step
  * which critic rejected, how often, and why
  * whether 6-iteration drafts outperform 1-iteration drafts in the tail

Nobody else produces this. A static ranking critic (Virio eng team) has
no inner loop to observe — its output is a single score per draft, not
a trajectory. This dataset is the evidence base for the
"keep-Stelle-creative, use-critics-as-vetoes" bet. Six months of rows
and we can measure convergence depth vs. published engagement and
settle whether the dual-critic coupling actually produces higher tails.

Design contract:

* **Fire-and-forget.** ``log_irontomb_call`` / ``log_aglaea_call``
  never raise and never affect the critic's return value. Any DB
  failure is swallowed at ``logger.debug``.
* **No prompt changes.** The critics return the same payload shape
  they returned before. This module reads what they already emit.
* **No coupling to session identity.** We key rows on the content
  hash. Post-hoc, when ``submit_draft`` runs, a backfill step sets
  ``local_post_id`` on matching rows by chaining the final draft's
  hash back through the ``_prior_reactions`` list. Until then rows
  live with ``local_post_id=NULL`` — they're still queryable.
* **No generation-time impact.** Insert is one small HTTP round-trip
  to Supabase, done synchronously after the critic has already
  returned its value to Stelle. Stelle's next turn doesn't wait on
  this write.
"""

from __future__ import annotations

import hashlib
import logging
import uuid as _uuid
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    """Stamped on every insert as ``logged_at``.

    The Supabase column has ``DEFAULT now()`` in the idempotent schema
    (see ``amphoreus_supabase_mirror_schema_addendum.sql``) so omitting
    this would also work in prod — but explicit client-side stamping
    means tests + local dev environments without the DEFAULT get sane
    timestamps too, and trajectory reconstruction by logged_at stays
    correct even if the DB clock skews.
    """
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Supabase client — reuses the Amphoreus mirror connection
# ---------------------------------------------------------------------------

def _amph():
    """Return the Amphoreus Supabase client, or None if not configured.

    We never raise from this module; unconfigured => silent no-op. This
    lets dev environments (no AMPHOREUS_SUPABASE_*) run generations
    without the convergence log polluting stderr.
    """
    try:
        from backend.src.db.amphoreus_supabase import _get_client, is_configured
        if not is_configured():
            return None
        return _get_client()
    except Exception:
        return None


def _fallback_hash(text: str) -> str:
    """Deterministic short hash of the draft text, used when the critic
    didn't stamp its response with ``_draft_hash`` (defensive — current
    code always stamps).
    """
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Public entry points — one per critic
# ---------------------------------------------------------------------------

def log_irontomb_call(
    company: str | None,
    draft_text: str,
    result: dict[str, Any],
) -> None:
    """Record one Irontomb ``get_reader_reaction`` call.

    ``result`` is the dict the critic returned, containing at least
    ``reaction``, ``anchor``, ``_draft_hash``, optionally ``_elapsed_s``
    and a ``_prior_reactions`` trajectory list. Iteration count comes
    from ``len(_prior_reactions) + 1`` so the first call on a draft is
    iteration 1, the second is 2, etc.
    """
    sb = _amph()
    if sb is None:
        return
    try:
        prior = result.get("_prior_reactions") or []
        iteration = (len(prior) if isinstance(prior, list) else 0) + 1
        row = {
            # id client-side — the table schema declares uuid PRIMARY KEY
            # but without DEFAULT gen_random_uuid(), so the DB won't fill
            # it for us. Generating here keeps the module independent
            # of any future ALTER TABLE.
            "id":         str(_uuid.uuid4()),
            "logged_at":  _now_iso(),
            "iteration":  iteration,
            "draft_hash": (result.get("_draft_hash") or _fallback_hash(draft_text))[:64],
            "critic":     "irontomb",
            "reaction":   (result.get("reaction") or "")[:1000],
            "anchor":     (result.get("anchor") or "")[:500],
            "elapsed_s":  _as_float(result.get("_elapsed_s")),
        }
        sb.table("draft_convergence_log").insert(row).execute()
    except Exception as exc:
        logger.debug(
            "[convergence_log] irontomb insert failed (non-fatal): %s", exc,
        )


def log_aglaea_call(
    company: str | None,
    draft_text: str,
    result: dict[str, Any],
) -> None:
    """Record one Aglaea ``check_client_comfort`` call.

    Aglaea doesn't carry a ``_prior_reactions`` chain, so iteration is
    left null. Downstream analysis reconstructs the chain by joining
    rows on ``draft_hash`` and ordering by ``logged_at``.
    """
    sb = _amph()
    if sb is None:
        return
    try:
        row = {
            "id":            str(_uuid.uuid4()),
            "logged_at":     _now_iso(),
            "iteration":     None,
            "draft_hash":    (result.get("_draft_hash") or _fallback_hash(draft_text))[:64],
            "critic":        "aglaea",
            "reaction":      (result.get("summary") or result.get("_error") or "")[:1000],
            "score":         _as_int(result.get("score")),
            "flagged_spans": result.get("flagged_spans") or [],
        }
        sb.table("draft_convergence_log").insert(row).execute()
    except Exception as exc:
        logger.debug(
            "[convergence_log] aglaea insert failed (non-fatal): %s", exc,
        )


# ---------------------------------------------------------------------------
# Backfill — link log rows to their local_posts row once the draft ships
# ---------------------------------------------------------------------------

def backfill_local_post_id(local_post_id: str, final_draft_text: str) -> None:
    """Link the entire iteration chain to ``local_post_id``.

    Called from ``submit_draft`` once a local_posts row is created. We
    set ``local_post_id`` on every log row with matching ``draft_hash``,
    regardless of critic. Doesn't link earlier-iteration rows (which
    had different content hashes) — that's a follow-up backfill we can
    do by walking ``_prior_reactions`` if the payload is preserved, or
    by temporal clustering (rows within N minutes with NULL
    local_post_id that share a critic session).
    """
    sb = _amph()
    if sb is None or not local_post_id or not final_draft_text:
        return
    try:
        final_hash = _fallback_hash(final_draft_text)
        sb.table("draft_convergence_log").update(
            {"local_post_id": local_post_id},
        ).is_("local_post_id", "null").eq("draft_hash", final_hash).execute()
    except Exception as exc:
        logger.debug(
            "[convergence_log] backfill failed for %s (non-fatal): %s",
            local_post_id, exc,
        )


# ---------------------------------------------------------------------------
# Coercion helpers — the critics are generous with types (cost is sometimes
# a float, sometimes a string "0.0"). Keep the column types clean.
# ---------------------------------------------------------------------------

def _as_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _as_int(v: Any) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Readers — demonstrates the data is reachable + shapes queries a future
# analysis can extend. Kept small on purpose: one function, one obvious
# question ("how did this published post converge?"), no prescriptive
# aggregations over the whole corpus.
# ---------------------------------------------------------------------------

def get_convergence_summary(local_post_id: str) -> dict[str, Any]:
    """Return the critic-iteration summary for one published draft.

    Shape::

        {
          "local_post_id":       "...",
          "irontomb_iterations": 3,
          "aglaea_iterations":   2,
          "total_elapsed_s":     12.4,
          "last_irontomb":       {"reaction": "...", "anchor": "...", "iteration": 3},
          "last_aglaea":         {"reaction": "...", "score": 8},
        }

    Returns ``{}`` (not None) when Supabase is unavailable or the post
    has no log rows — distinguishes "no data" from "failed to query".

    Why this exists: the log is write-only by default. Having one live
    reader proves the data is reachable, pins a concrete query shape
    future consumers can copy, and catches schema/index regressions
    before they accumulate six months of unqueryable rows.
    """
    sb = _amph()
    if sb is None or not local_post_id:
        return {}
    try:
        rows = (
            sb.table("draft_convergence_log")
              .select("critic, iteration, reaction, anchor, elapsed_s, score, logged_at")
              .eq("local_post_id", local_post_id)
              .order("logged_at", desc=False)
              .execute()
              .data
            or []
        )
    except Exception as exc:
        logger.debug(
            "[convergence_log] summary lookup failed for %s (non-fatal): %s",
            local_post_id, exc,
        )
        return {}

    if not rows:
        return {}

    irontomb_rows = [r for r in rows if r.get("critic") == "irontomb"]
    aglaea_rows   = [r for r in rows if r.get("critic") == "aglaea"]

    total_elapsed = sum((r.get("elapsed_s") or 0.0) for r in rows)

    def _last(subset: list[dict]) -> dict | None:
        return subset[-1] if subset else None

    last_i = _last(irontomb_rows)
    last_a = _last(aglaea_rows)

    return {
        "local_post_id":       local_post_id,
        "irontomb_iterations": len(irontomb_rows),
        "aglaea_iterations":   len(aglaea_rows),
        "total_elapsed_s":     round(float(total_elapsed), 2),
        "last_irontomb":       {
            "reaction":  (last_i.get("reaction") or "") if last_i else "",
            "anchor":    (last_i.get("anchor") or "") if last_i else "",
            "iteration": last_i.get("iteration") if last_i else None,
        } if last_i else None,
        "last_aglaea":         {
            "reaction": (last_a.get("reaction") or "") if last_a else "",
            "score":    last_a.get("score") if last_a else None,
        } if last_a else None,
    }
