"""Cyrene's inbox + action-item surface — write/read helpers for the
four Amphoreus-native tables that power the cyrene_runtime loop:

  * ``cyrene_events``         — unified event queue (Gmail/Slack/…)
  * ``cyrene_action_items``   — Cyrene's proposed tasks, with Slack refs
  * ``cyrene_articles``       — ingested URLs + cleaned body
  * ``cyrene_runtime_state``  — per-(company,user,key) throttle store

Every function mirrors the ``amphoreus_supabase`` pattern:
  * no-ops + log-warns when Supabase isn't configured
  * returns ``None`` / ``[]`` / ``False`` on failure, never raises
  * caller treats the falsy return as "not persisted, keep going"

The runtime's hot queries (``fetch_unprocessed_events`` and
``get_action_item_by_slack_ts``) are backed by indexes declared in
``backend/scripts/amphoreus_supabase_mirror_schema.sql``.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from backend.src.db.amphoreus_supabase import _get_client

logger = logging.getLogger(__name__)


def _iso(dt: datetime) -> str:
    """Normalize to UTC-aware ISO 8601 so Postgres timestamptz has a tz."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


# ---------------------------------------------------------------------------
# cyrene_events
# ---------------------------------------------------------------------------

def insert_event(
    *,
    source: str,
    source_event_id: str,
    occurred_at: datetime,
    company: Optional[str] = None,
    user_id: Optional[str] = None,
    sender: Optional[str] = None,
    sender_display: Optional[str] = None,
    subject: Optional[str] = None,
    body: Optional[str] = None,
    links: Optional[list[str]] = None,
    raw: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Upsert one event into the Cyrene inbox. Idempotent on
    ``(source, source_event_id)`` so Gmail/Slack pollers can safely
    re-insert the same upstream row without creating duplicates.

    Returns the stored row on success, ``None`` on failure.
    """
    sb = _get_client()
    if sb is None:
        return None
    payload: dict[str, Any] = {
        "source": source,
        "source_event_id": source_event_id,
        "occurred_at": _iso(occurred_at),
    }
    if company is not None:
        payload["company"] = company
    if user_id is not None:
        payload["user_id"] = user_id
    if sender is not None:
        payload["sender"] = sender
    if sender_display is not None:
        payload["sender_display"] = sender_display
    if subject is not None:
        payload["subject"] = subject
    if body is not None:
        payload["body"] = body
    if links is not None:
        payload["links"] = links
    if raw is not None:
        payload["raw"] = raw
    try:
        rows = (
            sb.table("cyrene_events")
            .upsert(payload, on_conflict="source,source_event_id")
            .execute()
            .data
        ) or []
        return rows[0] if rows else None
    except Exception as exc:
        logger.warning(
            "[cyrene_inbox] insert_event(%s,%s) failed: %s",
            source, source_event_id, exc,
        )
        return None


def fetch_unprocessed_events(limit: int = 50) -> list[dict[str, Any]]:
    """Oldest-first batch of events the runtime hasn't processed yet.
    Capped at ``limit`` (clamped 1..500). Empty list on failure / empty
    queue — callers treat both the same way.
    """
    sb = _get_client()
    if sb is None:
        return []
    try:
        return (
            sb.table("cyrene_events")
            .select("*")
            .is_("processed_at", "null")
            .order("occurred_at", desc=False)
            .limit(max(1, min(limit, 500)))
            .execute()
            .data
            or []
        )
    except Exception as exc:
        logger.warning("[cyrene_inbox] fetch_unprocessed_events failed: %s", exc)
        return []


def mark_event_processed(
    event_id: str, decision: dict[str, Any],
) -> bool:
    """Stamp processed_at=now + decision jsonb. Called by the runtime
    after Cyrene dispatches tools for an event. Returns True on success.
    """
    sb = _get_client()
    if sb is None:
        return False
    try:
        sb.table("cyrene_events").update({
            "processed_at": _iso(datetime.now(timezone.utc)),
            "cyrene_decision": decision,
        }).eq("id", event_id).execute()
        return True
    except Exception as exc:
        logger.warning(
            "[cyrene_inbox] mark_event_processed(%s) failed: %s", event_id, exc,
        )
        return False


def mark_event_skipped(event_id: str, reason: str) -> bool:
    """Convenience: processed with an explicit skip reason (no action
    items, no articles). Use this when Cyrene decides an event is noise
    rather than leaving it unprocessed (which the runtime will re-wake on).
    """
    return mark_event_processed(event_id, {"skipped": reason})


# ---------------------------------------------------------------------------
# cyrene_action_items
# ---------------------------------------------------------------------------

def insert_action_item(
    *,
    company: str,
    title: str,
    user_id: Optional[str] = None,
    reasoning: Optional[str] = None,
    urgency: Optional[str] = None,
    proposed_owner: Optional[str] = None,
    suggested_action: Optional[str] = None,
    related_draft_id: Optional[str] = None,
    source_event_ids: Optional[list[str]] = None,
) -> Optional[dict[str, Any]]:
    """Insert a new proposal row with status='proposed'. The Slack
    refs (``slack_channel``, ``slack_message_ts``) are stamped later
    via :func:`attach_slack_reference` once the DM actually posts.
    """
    sb = _get_client()
    if sb is None:
        return None
    payload: dict[str, Any] = {"company": company, "title": title}
    if user_id is not None:
        payload["user_id"] = user_id
    if reasoning is not None:
        payload["reasoning"] = reasoning
    if urgency is not None:
        payload["urgency"] = urgency
    if proposed_owner is not None:
        payload["proposed_owner"] = proposed_owner
    if suggested_action is not None:
        payload["suggested_action"] = suggested_action
    if related_draft_id is not None:
        payload["related_draft_id"] = related_draft_id
    if source_event_ids is not None:
        payload["source_event_ids"] = source_event_ids
    try:
        rows = (
            sb.table("cyrene_action_items").insert(payload).execute().data
        ) or []
        return rows[0] if rows else None
    except Exception as exc:
        logger.warning("[cyrene_inbox] insert_action_item(%s) failed: %s", title[:40], exc)
        return None


def attach_slack_reference(
    action_item_id: str, *, channel: str, message_ts: str,
) -> bool:
    """Stamp Slack post coordinates after the DM lands so the
    interactivity webhook can look the row up on button click.
    """
    sb = _get_client()
    if sb is None:
        return False
    try:
        sb.table("cyrene_action_items").update({
            "slack_channel": channel,
            "slack_message_ts": message_ts,
        }).eq("id", action_item_id).execute()
        return True
    except Exception as exc:
        logger.warning(
            "[cyrene_inbox] attach_slack_reference(%s) failed: %s",
            action_item_id, exc,
        )
        return False


def get_action_item_by_slack_ts(message_ts: str) -> Optional[dict[str, Any]]:
    """Reverse lookup used by the Slack button-click webhook. Returns
    the row or None if no proposal is registered against that ts.
    """
    sb = _get_client()
    if sb is None:
        return None
    try:
        rows = (
            sb.table("cyrene_action_items")
            .select("*")
            .eq("slack_message_ts", message_ts)
            .limit(1)
            .execute()
            .data
        ) or []
        return rows[0] if rows else None
    except Exception as exc:
        logger.warning(
            "[cyrene_inbox] get_action_item_by_slack_ts(%s) failed: %s",
            message_ts, exc,
        )
        return None


def resolve_action_item(
    action_item_id: str, *, status: str, note: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Transition to approved/rejected/done. Stamps ``resolved_at=now``.
    ``status`` is validated to the four known values so typos don't
    create silent garbage.
    """
    if status not in ("proposed", "approved", "rejected", "done"):
        logger.warning("[cyrene_inbox] resolve_action_item: bad status %r", status)
        return None
    sb = _get_client()
    if sb is None:
        return None
    update: dict[str, Any] = {
        "status": status,
        "resolved_at": _iso(datetime.now(timezone.utc)),
    }
    if note is not None:
        update["resolution_note"] = note
    try:
        rows = (
            sb.table("cyrene_action_items")
            .update(update)
            .eq("id", action_item_id)
            .execute()
            .data
        ) or []
        return rows[0] if rows else None
    except Exception as exc:
        logger.warning(
            "[cyrene_inbox] resolve_action_item(%s) failed: %s",
            action_item_id, exc,
        )
        return None


def list_recent_action_items(
    user_id: str, limit: int = 20,
) -> list[dict[str, Any]]:
    """Newest-first action items for a FOC user. Used by the runtime to
    prime Cyrene's context with her own recent proposals + the
    operator's accept/reject pattern (learning signal across wakes).
    """
    sb = _get_client()
    if sb is None:
        return []
    try:
        return (
            sb.table("cyrene_action_items")
            .select("*")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .limit(max(1, min(limit, 200)))
            .execute()
            .data
            or []
        )
    except Exception as exc:
        logger.warning(
            "[cyrene_inbox] list_recent_action_items(%s) failed: %s",
            user_id, exc,
        )
        return []


# ---------------------------------------------------------------------------
# cyrene_articles
# ---------------------------------------------------------------------------

def insert_article(
    *,
    company: str,
    url: str,
    user_id: Optional[str] = None,
    title: Optional[str] = None,
    text: Optional[str] = None,
    sent_by: Optional[str] = None,
    source_event_id: Optional[str] = None,
    fetch_status: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Upsert on ``(company, url)`` so the same link shared twice
    doesn't create dup rows. Returns the stored row.
    """
    sb = _get_client()
    if sb is None:
        return None
    payload: dict[str, Any] = {"company": company, "url": url}
    if user_id is not None:
        payload["user_id"] = user_id
    if title is not None:
        payload["title"] = title
    if text is not None:
        payload["text"] = text
    if sent_by is not None:
        payload["sent_by"] = sent_by
    if source_event_id is not None:
        payload["source_event_id"] = source_event_id
    if fetch_status is not None:
        payload["fetch_status"] = fetch_status
    try:
        rows = (
            sb.table("cyrene_articles")
            .upsert(payload, on_conflict="company,url")
            .execute()
            .data
        ) or []
        return rows[0] if rows else None
    except Exception as exc:
        logger.warning(
            "[cyrene_inbox] insert_article(%s, %s) failed: %s",
            company, url[:80], exc,
        )
        return None


def list_articles(company: str, limit: int = 50) -> list[dict[str, Any]]:
    """Newest-first articles for a client. Used by Cyrene / Stelle to
    surface what the client has been reading / sending.
    """
    sb = _get_client()
    if sb is None:
        return []
    try:
        return (
            sb.table("cyrene_articles")
            .select("*")
            .eq("company", company)
            .order("fetched_at", desc=True)
            .limit(max(1, min(limit, 500)))
            .execute()
            .data
            or []
        )
    except Exception as exc:
        logger.warning("[cyrene_inbox] list_articles(%s) failed: %s", company, exc)
        return []


# ---------------------------------------------------------------------------
# cyrene_runtime_state — throttles, cursors
# ---------------------------------------------------------------------------

def get_state(
    company: str, user_id: str, key: str,
) -> Optional[dict[str, Any]]:
    """Fetch a single state row's ``value`` jsonb. Returns ``None`` when
    unset — caller decides the default.
    """
    sb = _get_client()
    if sb is None:
        return None
    try:
        rows = (
            sb.table("cyrene_runtime_state")
            .select("value")
            .eq("company", company)
            .eq("user_id", user_id)
            .eq("key", key)
            .limit(1)
            .execute()
            .data
        ) or []
        if not rows:
            return None
        return rows[0].get("value")
    except Exception as exc:
        logger.warning(
            "[cyrene_inbox] get_state(%s,%s,%s) failed: %s",
            company, user_id, key, exc,
        )
        return None


def set_state(
    company: str, user_id: str, key: str, value: Any,
) -> bool:
    """Upsert a state row. ``value`` is persisted as jsonb — any
    JSON-serializable Python value (dict, list, str, int, bool, None) works.
    """
    sb = _get_client()
    if sb is None:
        return False
    try:
        sb.table("cyrene_runtime_state").upsert({
            "company": company,
            "user_id": user_id,
            "key": key,
            "value": value,
            "updated_at": _iso(datetime.now(timezone.utc)),
        }, on_conflict="company,user_id,key").execute()
        return True
    except Exception as exc:
        logger.warning(
            "[cyrene_inbox] set_state(%s,%s,%s) failed: %s",
            company, user_id, key, exc,
        )
        return False
