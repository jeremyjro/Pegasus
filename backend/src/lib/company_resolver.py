"""Canonical company/FOC-user identifier resolution.

Amphoreus's ``local_posts.company`` used to be stamped with whatever
identifier the caller happened to pass — a local slug ("innovocommerce"),
a Jacquard user_companies UUID ("3888886d-..."), an Amphoreus-invented
per-FOC-user pseudo-slug ("trimble-heather"), or a Jacquard FOC-user
slug ("heather-adkins"). That made the Posts-tab query fragile: drafts
written under one form were invisible when queried under another, and
two-person companies (Trimble, Commenda) collapsed into a single
company bucket with no way to tell whose draft was whose.

This module centralizes the normalization. Jacquard's model is mirrored:
  * company = user_companies.id (UUID)
  * user    = users.id (UUID)
  * drafts.user_id is the primary disambiguator; company is derivable
    via users.company_id.

The resolver exposes two entry points:
  * :func:`resolve_to_uuid` — company-only, for backward-compatible
    call sites that don't care about FOC user disambiguation.
  * :func:`resolve_to_company_and_user` — returns ``(company_uuid,
    user_uuid_or_None)``. Use this at every write site so rows are
    stamped with both columns; downstream Posts-tab queries can then
    filter by user_id for per-person views or by company for
    company-wide views.

Matching order for pseudo-slugs like "trimble-heather":
  1. Exact user.slug match (``heather-adkins`` — Jacquard canonical).
  2. First-name prefix: split the input on ``-``; look for a user in
     the resolved company whose ``first_name`` starts with any of the
     tokens. ``trimble-heather`` → Heather Adkins.
  3. No user match → returns ``(company_uuid, None)`` (company-wide).
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

_CACHE_TTL_SECONDS = 300  # 5 min; user_companies changes slowly
_cache: dict[str, tuple[Optional[str], float]] = {}
_cache_lock = threading.Lock()


def _is_uuid(s: str) -> bool:
    return bool(_UUID_RE.match(s.strip()))


def _normalize_slug(s: str) -> tuple[str, str, str]:
    """Return (lowered, first-token, flattened) forms for slug matching."""
    s = s.strip().lower()
    first = s.split("-", 1)[0] if "-" in s else s
    flat = re.sub(r"[^a-z0-9]+", "", s)
    return s, first, flat


def _lookup_in_user_companies(identifier: str) -> Optional[str]:
    """Query Jacquard's user_companies for a row matching ``identifier``.

    Strategy:
      1. exact match on flattened name (``name.lower().no_punct``)
      2. first-token appears in name flattened
      3. first-token appears in any domain flattened

    Prefers the tightest match.
    """
    try:
        from backend.src.db.supabase_client import get_amphoreus_supabase
        sb = get_amphoreus_supabase()
        rows = (
            sb.table("user_companies")
              .select("id, name, domains")
              .limit(500)
              .execute()
              .data
            or []
        )
    except Exception as exc:
        logger.warning(
            "[company_resolver] user_companies query failed for %r: %s",
            identifier, exc,
        )
        return None

    ident_lower, ident_first, ident_flat = _normalize_slug(identifier)

    best: Optional[dict] = None
    best_rank = 99
    for row in rows:
        name_flat = re.sub(r"[^a-z0-9]+", "", (row.get("name") or "").lower())
        domains_flat = "".join(
            re.sub(r"[^a-z0-9]+", "", (d or "").lower())
            for d in (row.get("domains") or [])
        )
        # Rank 1: flat name equals the slug flat form — exact match.
        if name_flat and name_flat == ident_flat:
            return row.get("id")
        # Rank 2: first token contained in name. Prefer shorter names
        # on ties — "Virio" beats "Virio - DEV" for identifier "virio"
        # because the DEV row is a staging artifact, not the canonical
        # company. Without this tiebreaker, iteration order of rows
        # silently picks the wrong row when both match at rank 2 (bug
        # fixed 2026-04-21: "virio-eric" → Virio-DEV instead of Virio).
        if ident_first and ident_first in name_flat:
            if best_rank > 2 or (
                best_rank == 2
                and len(row.get("name") or "") < len(best.get("name") or "" if best else "")
            ):
                best = row
                best_rank = 2
            continue
        # Rank 3: first token contained in any domain (same tiebreaker).
        if ident_first and ident_first in domains_flat:
            if best_rank > 3 or (
                best_rank == 3
                and len(row.get("name") or "") < len(best.get("name") or "" if best else "")
            ):
                best = row
                best_rank = 3

    if best is not None:
        return best.get("id")
    return None


def resolve_to_uuid(identifier: Optional[str]) -> Optional[str]:
    """Normalize a company identifier to its ``user_companies.id`` UUID.

    Parameters
    ----------
    identifier
        Either a Jacquard UUID or an Amphoreus-legacy slug. ``None`` or
        empty strings return ``None``.

    Returns
    -------
    str | None
        The UUID on success; ``None`` if the lookup fails (caller decides
        fall-back policy).
    """
    if not identifier:
        return None
    key = identifier.strip().lower()
    if not key:
        return None

    # UUID → passthrough (preserve original case to keep canonical form).
    if _is_uuid(identifier):
        return identifier.strip()

    now = time.time()
    with _cache_lock:
        entry = _cache.get(key)
        if entry is not None:
            uuid, expires = entry
            if expires > now:
                return uuid

    uuid = _lookup_in_user_companies(identifier)
    with _cache_lock:
        _cache[key] = (uuid, now + _CACHE_TTL_SECONDS)
    if uuid is None:
        logger.info(
            "[company_resolver] no user_companies row matched identifier %r",
            identifier,
        )
    return uuid


def resolve_with_fallback(identifier: Optional[str]) -> Optional[str]:
    """Resolve to UUID, or fall back to the raw identifier if unresolvable.

    Use this on the READ side during the migration window where some
    historical rows may still carry slug identifiers. Writers should
    always use :func:`resolve_to_uuid` (strict) so new rows are
    uniformly UUID-stamped.
    """
    if not identifier:
        return None
    uuid = resolve_to_uuid(identifier)
    return uuid if uuid is not None else identifier.strip()


def _lookup_foc_user(
    company_uuid: str,
    identifier: str,
) -> Optional[str]:
    """Find the FOC user within ``company_uuid`` that ``identifier``
    refers to. Returns the Jacquard users.id UUID or None.

    Matching order:
      1. users.slug exact match (``heather-adkins``)
      2. Any dash-separated token of the input matches the start of
         ``first_name`` case-insensitively (``trimble-heather`` →
         Heather). Required because Amphoreus's pseudo-slugs were
         ``<company-prefix>-<first-name>`` and don't map 1:1 to
         Jacquard's ``users.slug``.
      3. Same token check against ``last_name`` as a tie-breaker.
    """
    try:
        from backend.src.agents.jacquard_direct import list_foc_users
        users = list_foc_users(company_uuid) or []
    except Exception as exc:
        logger.debug(
            "[company_resolver] list_foc_users(%s) failed: %s",
            company_uuid, exc,
        )
        return None

    if not users:
        return None

    ident_lower = identifier.strip().lower()
    tokens = [t for t in ident_lower.split("-") if t]

    # Rank 1: exact users.slug match
    for u in users:
        if (u.get("slug") or "").lower() == ident_lower:
            return u.get("id")

    # Rank 2: token matches start of first_name
    for tok in tokens:
        for u in users:
            fn = (u.get("first_name") or "").lower()
            if fn and fn.startswith(tok):
                return u.get("id")

    # Rank 3: token matches start of last_name
    for tok in tokens:
        for u in users:
            ln = (u.get("last_name") or "").lower()
            if ln and ln.startswith(tok):
                return u.get("id")

    return None


def resolve_to_company_and_user(
    identifier: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    """Resolve an identifier to ``(company_uuid, user_uuid_or_None)``.

    ``identifier`` may be:
      * a bare company slug (``innovocommerce``)      → (company_uuid, None)
      * a company UUID                                 → (identifier, None)
      * a Jacquard users.slug (``heather-adkins``)     → (company_uuid, user_uuid)
      * an Amphoreus pseudo-slug (``trimble-heather``) → (company_uuid, user_uuid)

    Returns ``(None, None)`` if nothing resolves. Callers decide
    whether a None company is fatal.
    """
    if not identifier:
        return None, None

    # 1. Company UUID passthrough — no user.
    if _is_uuid(identifier):
        return identifier.strip(), None

    # 2. Company lookup from the identifier as-is. If that works AND
    #    the identifier has no extra tokens past the company prefix,
    #    it's a company-only reference.
    company_uuid = resolve_to_uuid(identifier)

    # 2a. Try: strip the first hyphen-separated token, treat the rest
    # as a user ref. ``trimble-heather`` → company lookup on
    # ``trimble``, user lookup on ``heather``. This catches the
    # Amphoreus-invented pseudo-slugs.
    if "-" in identifier:
        head, tail = identifier.split("-", 1)
        head_uuid = resolve_to_uuid(head)
        if head_uuid is not None:
            user_uuid = _lookup_foc_user(head_uuid, tail)
            if user_uuid is not None:
                return head_uuid, user_uuid

    # 3. If the full-identifier company lookup worked, try to also
    # disambiguate a user within it (handles cases where the input
    # was a full users.slug like ``heather-adkins``).
    if company_uuid:
        user_uuid = _lookup_foc_user(company_uuid, identifier)
        return company_uuid, user_uuid

    return None, None


def clear_cache() -> None:
    """Drop the in-memory cache (tests / after migrations)."""
    with _cache_lock:
        _cache.clear()
