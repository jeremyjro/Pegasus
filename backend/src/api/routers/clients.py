"""Clients router — dropdown list of FOC-user-scoped slugs.

Source of truth is the Jacquard mirror in Amphoreus Supabase — one entry
per FOC user (``users.posts_content=true``), joined to ``user_companies``
for the company name. That's how Jacquard itself thinks about clients
(per-person, not per-workspace), so the Amphoreus UI mirrors it.

Virio teammates are Jacquard users too (``is_internal=true``), and are
structurally identical to external customer FOCs — same schema, same
``posts_content`` flag, same shape. They're included in the dropdown so
content engineers can practice against Virio-team personas (Marghi
drafting for Melissa, Yichen for Jeremy, etc.). They're tagged
``is_internal=true`` in the response so the UI can visually separate
them. External customers sort first; Virio teammates trail.

Slug shape: ``{kebab(company.name)}-{first-name-lower}``, so
``Trimble + Heather`` → ``trimble-heather`` (matches Amphoreus's legacy
pseudo-slug convention, still accepted by
``company_resolver.resolve_to_company_and_user``). Solo-FOC companies
also pick up the first-name suffix — ``InnovoCommerce + Sachil`` →
``innovocommerce-sachil`` — so every entry in the dropdown is a single
person.

The old CSV-backed path (``memory/ordinal_auth_rows.csv``) is kept as a
fallback when the mirror is unreachable, so local dev without mirror
credentials still shows *something*. It's never the primary source.

Ordinal auth (the api_key + profile_id used at push time) is still
resolved from the CSV, but by ``company_id`` UUID — see
``hyacinthia._get_api_key_for_client`` and ``vortex.resolve_profile_id``.
That means two FOCs under the same Jacquard company (Trimble, Commenda)
push to the same Ordinal workspace, which is how Ordinal actually
models auth.
"""

from __future__ import annotations

import logging
import re

from fastapi import APIRouter, Request

from backend.src.db import vortex

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/clients", tags=["clients"])


def _kebab(s: str) -> str:
    """Kebab-case a company name for slug use. ``Hume AI`` → ``hume-ai``."""
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-")


def _build_slug(company_name: str, first_name: str) -> str:
    co = _kebab(company_name)
    fn = re.sub(r"[^a-z0-9]+", "", (first_name or "").lower())
    if co and fn:
        return f"{co}-{fn}"
    return co or fn


def _list_from_mirror() -> list[dict] | None:
    """Return ``[{slug, display_name, company_name, company_id, user_id}]``
    pulled from the Amphoreus mirror. Returns None (not []) when the
    mirror is unreachable so the caller can fall back to CSV — an empty
    list from the mirror is a legitimate "no tracked creators yet"
    answer and must NOT trigger the fallback.
    """
    try:
        from backend.src.db.amphoreus_supabase import _get_client, is_configured
    except Exception:
        return None
    if not is_configured():
        return None

    try:
        sb = _get_client()
        users = (
            sb.table("users")
              .select("id, company_id, first_name, last_name, is_internal")
              .eq("posts_content", True)
              .limit(500)
              .execute()
              .data
            or []
        )
    except Exception as exc:
        logger.warning("[clients] mirror users fetch failed: %s", exc)
        return None

    if not users:
        return []

    company_ids = sorted({u["company_id"] for u in users if u.get("company_id")})
    try:
        companies = (
            sb.table("user_companies")
              .select("id, name")
              .in_("id", company_ids)
              .execute()
              .data
            or []
        )
    except Exception as exc:
        logger.warning("[clients] mirror user_companies fetch failed: %s", exc)
        return None
    company_name_by_id = {c["id"]: (c.get("name") or "").strip() for c in companies}

    # Detect first-name collisions within a company so we can suffix a
    # last-name initial to disambiguate, without forcing every slug
    # everywhere else to grow.
    from collections import Counter
    firstname_counts_by_company: dict[str, Counter] = {}
    for u in users:
        cid = u.get("company_id")
        fn = (u.get("first_name") or "").lower().strip()
        if not cid or not fn:
            continue
        firstname_counts_by_company.setdefault(cid, Counter())[fn] += 1

    out: list[dict] = []
    for u in users:
        cid = u.get("company_id")
        cname = company_name_by_id.get(cid, "")
        if not cname:
            continue
        fn = (u.get("first_name") or "").strip()
        ln = (u.get("last_name") or "").strip()
        if not fn:
            continue
        slug = _build_slug(cname, fn)
        if not slug:
            continue
        # First-name collision inside same company? Append last-initial.
        counts = firstname_counts_by_company.get(cid)
        if counts and counts.get(fn.lower(), 0) > 1 and ln:
            slug = f"{slug}{re.sub(r'[^a-z0-9]', '', ln[0].lower())}"
        out.append({
            "slug": slug,
            "display_name": f"{fn} {ln}".strip(),
            "company_name": cname,
            "company_id": cid,
            "user_id": u.get("id"),
            "is_internal": bool(u.get("is_internal")),
        })
    # External customers first, Virio team last, each block alpha-sorted.
    out.sort(key=lambda r: (
        1 if r.get("is_internal") else 0,
        r["company_name"].lower(),
        r["display_name"].lower(),
    ))
    return out


def _list_from_csv_fallback() -> list[dict]:
    """Legacy source: ``memory/ordinal_auth_rows.csv`` provider_org_slugs.
    One entry per CSV row; no FOC-user metadata."""
    rows = vortex.list_ordinal_companies()
    seen: set[str] = set()
    out: list[dict] = []
    for row in rows:
        slug = (row.get("provider_org_slug") or "").strip()
        if slug and slug not in seen:
            seen.add(slug)
            out.append({
                "slug": slug,
                "display_name": slug,
                "company_name": slug,
                "company_id": (row.get("company_id") or "").strip() or None,
                "user_id": None,
            })
    out.sort(key=lambda r: r["slug"])
    return out


@router.get("")
async def list_clients(request: Request):
    """Return one entry per tracked FOC user (dropdown rows).

    ACL is applied last — admins see everything; scoped users see only
    the slugs their ACL row allows.
    """
    entries = _list_from_mirror()
    if entries is None:
        logger.info("[clients] mirror unreachable, falling back to CSV")
        entries = _list_from_csv_fallback()

    # Filter by ACL. Middleware has already populated request.state.user and
    # request.state.user_is_admin; admins bypass the filter.
    user = getattr(request.state, "user", None)
    is_admin = bool(getattr(request.state, "user_is_admin", False))
    if user is not None and not is_admin:
        acl = request.app.state.acl
        allowed = set(acl.filter_clients(user.email, [e["slug"] for e in entries]))
        entries = [e for e in entries if e["slug"] in allowed]

    # Response shape: existing frontend only reads `slug`; the richer
    # fields are additive for future UI work (company label, avatars,
    # etc.).
    return {
        "clients": [
            {
                "slug": e["slug"],
                "display_name": e.get("display_name"),
                "company_name": e.get("company_name"),
                "is_internal": bool(e.get("is_internal", False)),
            }
            for e in entries
        ]
    }
