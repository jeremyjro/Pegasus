"""Client Progress Report API — generates presentation-ready reports for client video calls.

Covers:
  1. Account progress in the last N weeks (posts published, engagement metrics)
  2. Content strategy applied (topics, formats, performance intelligence, learned directives)
  3. Strategy shifts for upcoming weeks (analyst findings, data-driven recommendations)

Endpoints:
  GET /api/report/{company}          — JSON report data
  GET /api/report/{company}/html     — HTML as JSON: {"html": "..."}
  GET /api/report/{company}/view     — HTML directly for browser rendering
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import urllib.request
import urllib.error
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse

from backend.src.core.events import done_event, error_event, status_event
from backend.src.services import job_manager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/report", tags=["report"])

# ---------------------------------------------------------------------------
# Ordinal API helpers
# ---------------------------------------------------------------------------

_API_BASE = "https://app.tryordinal.com/api/v1"


def _load_ordinal_keys() -> dict[str, tuple[str, str]]:
    """Returns {slug: (company_id, api_key)} from ordinal_auth_rows.csv."""
    from backend.src.db import vortex
    csv_path = vortex.MEMORY_ROOT / "ordinal_auth_rows.csv"
    if not csv_path.exists():
        # Fallback: try openclaw workspace secrets
        csv_path = Path.home() / ".openclaw" / "workspace" / "secrets" / "ordinal-keys.csv"
    keys: dict[str, tuple[str, str]] = {}
    if csv_path.exists():
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                slug = row.get("provider_org_slug") or row.get("slug", "")
                keys[slug] = (row.get("company_id", ""), row.get("api_key", ""))
    return keys


def _clean_ordinal_markup(text: str) -> str:
    """Strip Ordinal's LinkedIn mention markup: @[Name](urn:li:...) → Name."""
    import re
    return re.sub(r"@\[([^\]]+)\]\([^)]+\)", r"\1", text)


def _reward_label(reward: float) -> str:
    """Translate z-scored reward into client-friendly performance label."""
    if reward > 1.0:
        return "well above average"
    elif reward > 0.3:
        return "above average"
    elif reward > -0.3:
        return "near average"
    elif reward > -1.0:
        return "below average"
    else:
        return "well below average"


def _ordinal_get(endpoint: str, api_key: str) -> dict | list | None:
    url = f"{_API_BASE}{endpoint}"
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read(), strict=False)
    except Exception as e:
        logger.warning("Ordinal API error for %s: %s", endpoint, e)
        return None


def _fetch_all_posts(api_key: str) -> list[dict]:
    posts: list[dict] = []
    cursor = None
    while True:
        ep = "/posts?limit=100"
        if cursor:
            ep += f"&cursor={cursor}"
        data = _ordinal_get(ep, api_key)
        if not data or isinstance(data, list):
            break
        batch = data.get("posts", [])
        posts.extend(batch)
        if data.get("hasMore") and data.get("nextCursor"):
            cursor = data["nextCursor"]
        else:
            break
    return posts


def _extract_profile_id(posts: list[dict]) -> str | None:
    for p in posts:
        profile = (p.get("linkedIn") or {}).get("profile") or {}
        pid = profile.get("id")
        if pid:
            return pid
    return None


def _extract_profile_name(posts: list[dict]) -> str:
    for p in posts:
        profile = (p.get("linkedIn") or {}).get("profile") or {}
        name = profile.get("name")
        if name:
            return name
    return "Unknown"


def _fetch_analytics(api_key: str, profile_id: str, start: str, end: str) -> list[dict]:
    data = _ordinal_get(
        f"/analytics/linkedin/{profile_id}/posts?startDate={start}&endDate={end}",
        api_key,
    )
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get("posts", [])
    return []


def _fetch_followers(api_key: str, profile_id: str, start: str, end: str) -> list[dict]:
    """Daily follower snapshots from Ordinal.

    Each element: ``{"followerCount": int, "recordedAt": ISO8601 str}``.
    """
    data = _ordinal_get(
        f"/analytics/linkedin/{profile_id}/followers?startDate={start}&endDate={end}",
        api_key,
    )
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get("followers") or data.get("data") or []
    return []


# ---------------------------------------------------------------------------
# Amphoreus data helpers
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_observations(company: str) -> list[dict]:
    try:
        from backend.src.db.local import initialize_db, ruan_mei_load
        initialize_db()
        state = ruan_mei_load(company)
    except Exception:
        state = None
    return (state or {}).get("observations", [])


def _parse_ts(ts_str: str) -> datetime | None:
    if not ts_str:
        return None
    try:
        return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Report data assembly
# ---------------------------------------------------------------------------

def _resolve_creator_username_for_report(company: str) -> str | None:
    """Pick the LinkedIn handle for the report's target creator.

    Delegates to ``stelle._resolve_linkedin_username`` which already
    handles: per-FOC slug → Jacquard users.linkedin_url; company slug
    + single FOC → that FOC's handle; multi-FOC → None; legacy disk
    fallback for pre-migration clients. Same resolution everything
    else in the cloud pipeline uses — guarantees the report, Stelle
    generation, and the draft matcher all target the same person.
    """
    try:
        from backend.src.agents.stelle import _resolve_linkedin_username
        return _resolve_linkedin_username(company)
    except Exception:
        return None


def _build_engager_section(company: str) -> dict | None:
    """Engager distribution from Amphoreus mirror.

    Sources (cloud-only, no disk, no SQLite):
      * ``linkedin_posts`` — get this creator's post URNs
      * ``linkedin_reactions`` — who reacted to those posts
      * ``linkedin_profiles`` — profile metadata per reactor

    The mirror's ``linkedin_profiles`` doesn't carry an ``icp_score``
    column (that was a legacy SQLite concept). We compute a coarse
    profile-enrichment split instead — "profiled" vs "unknown" —
    which is still the signal the progress-report HTML uses for a
    bar chart. True ICP segmentation happens in
    :func:`_build_icp_prospects` via the top-N list, not here.

    Returns ``None`` when no reactions exist or the creator isn't
    resolvable.
    """
    try:
        from backend.src.db.amphoreus_supabase import _get_client, is_configured
        if not is_configured():
            return None
        sb = _get_client()
        if sb is None:
            return None

        username = _resolve_creator_username_for_report(company)
        if not username:
            return None

        # Step 1: posts by this creator
        post_rows = (
            sb.table("linkedin_posts")
              .select("provider_urn")
              .eq("creator_username", username)
              .eq("is_company_post", False)
              .limit(500)
              .execute()
              .data
            or []
        )
        urns = [r["provider_urn"] for r in post_rows if r.get("provider_urn")]
        if not urns:
            return None

        # Step 2: reactions to those posts. PostgREST IN-clause URL-length
        # cap kicks in around ~200 URNs; chunk defensively.
        _CHUNK = 150
        reactor_urns: list[str] = []
        for i in range(0, len(urns), _CHUNK):
            resp = (
                sb.table("linkedin_reactions")
                  .select("provider_profile_urn")
                  .in_("provider_post_urn", urns[i:i + _CHUNK])
                  .limit(5000)
                  .execute()
                  .data
                or []
            )
            reactor_urns.extend(
                r["provider_profile_urn"] for r in resp
                if r.get("provider_profile_urn")
            )
        if not reactor_urns:
            return None
        reactor_urns = sorted(set(reactor_urns))

        # Step 3: profile enrichment lookup. Use ``headline`` +
        # ``positions_text`` presence as a proxy for "we have enough
        # signal to treat this reactor as a prospect candidate" — those
        # reactors flow to _build_icp_prospects for top-N ranking.
        profiled: set[str] = set()
        for i in range(0, len(reactor_urns), _CHUNK):
            resp = (
                sb.table("linkedin_profiles")
                  .select("provider_urn, headline, positions_text")
                  .in_("provider_urn", reactor_urns[i:i + _CHUNK])
                  .execute()
                  .data
                or []
            )
            for r in resp:
                if (r.get("headline") or r.get("positions_text") or "").strip():
                    profiled.add(r["provider_urn"])

        # Buckets: "icp_match" = reactor with enriched profile (we have
        # enough context to consider them a prospect); "non_icp" = no
        # profile data available; "orbit" and "internal" = 0 until we
        # wire in proper ICP scoring + a team-member flag.
        total = len(reactor_urns)
        icp_like = len(profiled)
        dist = {
            "icp_match": icp_like,
            "non_icp": total - icp_like,
            "internal": 0,
            "orbit": 0,
            "total": total,
            "segments": {},
        }
        if dist["total"] == 0:
            return None
        return {"distribution": dist, "pie_svg": None}
    except Exception as e:
        logger.warning("[report] engager section failed for %s: %s", company, e)
        return None


def _build_icp_prospects(company: str, top_n: int = 20, user_id: str | None = None) -> dict | None:
    """Ranked list of ICP prospects with cold messaging guidance.

    Cloud-native: queries Amphoreus mirror for this creator's reactions,
    ranks reactors by (icp_score, engagement frequency), joins
    ``linkedin_profiles`` for the name/headline/company/title, then
    makes a single Claude CLI call (Max plan) for the per-prospect
    reason + approach.

    Drops the old SQLite ``post_engagers`` path (doesn't exist on Fly)
    and the ``icp_definition_path`` disk JSON — the ICP summary comes
    from Cyrene's Supabase brief instead.
    """
    try:
        from backend.src.db.amphoreus_supabase import (
            _get_client, is_configured, get_latest_cyrene_brief,
        )
        if not is_configured():
            return None
        sb = _get_client()
        if sb is None:
            return None

        username = _resolve_creator_username_for_report(company)
        if not username:
            return None

        # 1) creator's post URNs
        post_rows = (
            sb.table("linkedin_posts")
              .select("provider_urn")
              .eq("creator_username", username)
              .eq("is_company_post", False)
              .limit(500)
              .execute()
              .data
            or []
        )
        urns = [r["provider_urn"] for r in post_rows if r.get("provider_urn")]
        if not urns:
            return None

        # 2) aggregate reactor counts over those posts
        _CHUNK = 150
        from collections import Counter as _Counter
        reactor_count: _Counter = _Counter()
        for i in range(0, len(urns), _CHUNK):
            resp = (
                sb.table("linkedin_reactions")
                  .select("provider_profile_urn")
                  .in_("provider_post_urn", urns[i:i + _CHUNK])
                  .limit(5000)
                  .execute()
                  .data
                or []
            )
            for r in resp:
                if r.get("provider_profile_urn"):
                    reactor_count[r["provider_profile_urn"]] += 1
        if not reactor_count:
            return None

        # 3) Rank by engagement frequency, top ~4x the final cap so we
        # can filter to ICP-match within. Pulls profiles for the
        # overfetch slice to avoid sending a useless one to Claude.
        candidate_urns = [u for u, _ in reactor_count.most_common(top_n * 4)]

        profiles_by_urn: dict[str, dict] = {}
        for i in range(0, len(candidate_urns), _CHUNK):
            resp = (
                sb.table("linkedin_profiles")
                  .select(
                      "provider_urn, first_name, last_name, headline, "
                      "positions_text, location_full, profile_url, username"
                  )
                  .in_("provider_urn", candidate_urns[i:i + _CHUNK])
                  .execute()
                  .data
                or []
            )
            for p in resp:
                profiles_by_urn[p["provider_urn"]] = p

        prospects: list[dict] = []
        for urn in candidate_urns:
            p = profiles_by_urn.get(urn) or {}
            # Skip reactors we don't have profile enrichment for —
            # headline/positions is the minimum signal needed to make
            # the prospect row useful to the operator.
            if not (p.get("headline") or p.get("positions_text")):
                continue
            full_name = (
                " ".join(filter(None, [p.get("first_name"), p.get("last_name")])).strip()
                or p.get("username")
                or "(unknown)"
            )
            # No icp_score column yet — use engagement_count as the
            # stand-in ranking signal. Downstream consumers (report HTML
            # + Claude annotation) treat mean_icp_score as a float, so
            # normalize engagements into a 0-1 pseudo-score where >=4
            # engagements maps to 1.0.
            eng = reactor_count[urn]
            pseudo_score = min(1.0, eng / 4.0)
            prospects.append({
                "engager_urn": urn,
                "name": full_name,
                "headline": p.get("headline") or "",
                "current_company": "",  # not in mirror schema
                "title": "",             # not in mirror schema
                "location": p.get("location_full") or "",
                "positions_text": p.get("positions_text") or "",
                "profile_url": p.get("profile_url") or "",
                "mean_icp_score": pseudo_score,
                "engagement_count": eng,
            })
            if len(prospects) >= top_n:
                break
        if not prospects:
            return None

        # 4) ICP description comes from the Cyrene brief (Supabase).
        # FOC-scoped read when user_id provided — never falls back to
        # company-wide briefs (policy-incorrect at multi-FOC clients).
        # If no brief exists, return the ranked list raw — still useful
        # without the per-prospect Claude annotation.
        icp_desc = ""
        try:
            brief = get_latest_cyrene_brief(
                company,
                user_id=user_id,
                strict_user_only=bool(user_id),
            ) or {}
            # Cyrene's schema has evolved; try common field names in
            # priority order and concatenate the first match.
            for k in ("icp_exposure_assessment", "icp_summary", "icp_definition"):
                v = brief.get(k)
                if v:
                    icp_desc = v if isinstance(v, str) else json.dumps(v)
                    break
        except Exception:
            pass

        if not icp_desc:
            return {"prospects": prospects}

        profile_block = []
        for i, p in enumerate(prospects):
            parts = [f"Name: {p.get('name', 'Unknown')}"]
            if p.get("headline"):
                parts.append(f"Headline: {p['headline']}")
            if p.get("current_company"):
                parts.append(f"Company: {p['current_company']}")
            if p.get("title"):
                parts.append(f"Title: {p['title']}")
            if p.get("location"):
                parts.append(f"Location: {p['location']}")
            parts.append(f"ICP Score: {p.get('mean_icp_score', 0):.2f}")
            parts.append(f"Engaged with {p.get('engagement_count', 1)} posts")
            profile_block.append(f"{i + 1}. {' | '.join(parts)}")

        prompt = (
            "You are a B2B sales strategist. Below is our Ideal Customer Profile (ICP) "
            "and a ranked list of LinkedIn users who have engaged with our client's posts.\n\n"
            f"ICP DEFINITION:\n{icp_desc}\n\n"
            f"PROSPECTS (ranked by ICP fit and engagement frequency):\n"
            f"{chr(10).join(profile_block)}\n\n"
            "For each numbered prospect, output a JSON array where each element has:\n"
            '  "reason": a 1-sentence explanation of WHY they match the ICP '
            "(reference their specific role, company, or industry)\n"
            '  "approach": a 1-2 sentence cold messaging angle our client could use '
            "(be specific to the person's background, reference the content they engaged with)\n\n"
            "Output ONLY the JSON array, no markdown fences, no extra text.\n"
            "Example: [{\"reason\": \"VP of Ops at a mid-market SaaS — exact ICP seniority and vertical\", "
            "\"approach\": \"Reference the post they reacted to about scaling ops, ask about their "
            'team\'s biggest bottleneck this quarter"}]'
        )

        from backend.src.mcp_bridge.claude_cli import use_cli as _use_cli, cli_single_shot as _cli_ss
        if _use_cli():
            raw_txt = _cli_ss(prompt, model="sonnet", max_tokens=2000, timeout=120)
            if raw_txt is None:
                raise RuntimeError("CLI single-shot returned None for ICP prospect annotations")
            raw = raw_txt.strip()
        else:
            import anthropic
            client = anthropic.Anthropic()
            resp = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=2000,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = resp.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

        try:
            annotations = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("[report] Failed to parse ICP prospect annotations for %s", company)
            annotations = []

        for i, p in enumerate(prospects):
            if i < len(annotations):
                p["reason"] = annotations[i].get("reason", "")
                p["approach"] = annotations[i].get("approach", "")

        return {
            "prospects": prospects,
            "icp_definition_summary": icp_desc[:200],
        }

    except Exception as e:
        logger.warning("[report] ICP prospects generation failed for %s: %s", company, e)
        return None


def _build_content_directions(company: str, cutoff: datetime | None = None) -> dict | None:
    """Ranked top posts — best overall + best in the current period.

    Client-facing, so no underperformer list. The goal is to showcase what
    worked; the bottom of the distribution is already implicit in the
    reward z-scores and doesn't need to be named.
    """
    try:
        observations = _load_observations(company)
        scored = [o for o in observations if o.get("status") in ("scored", "finalized")]
        if len(scored) < 3:
            return None

        def _post_entry(o: dict) -> dict:
            body = o.get("posted_body") or o.get("post_body") or ""
            hook = body.split("\n")[0][:120].strip()
            raw = o.get("reward", {}).get("raw_metrics") or {}
            return {
                "hook": _clean_ordinal_markup(hook),
                "impressions": raw.get("impressions", 0),
                "reactions": raw.get("reactions", 0),
                "comments": raw.get("comments", 0),
                "performance": _reward_label(o.get("reward", {}).get("immediate", 0)),
                "posted_at": (o.get("posted_at") or "")[:10],
            }

        def _top_n_by(pool: list[dict], metric: str, n: int = 3) -> list[dict]:
            def _sort_key(o: dict) -> float:
                if metric == "reward":
                    return float(o.get("reward", {}).get("immediate", 0) or 0)
                raw = o.get("reward", {}).get("raw_metrics") or {}
                return float(raw.get(metric, 0) or 0)
            return [
                _post_entry(o)
                for o in sorted(pool, key=_sort_key, reverse=True)[:n]
            ]

        metrics = ["reward", "impressions", "reactions", "comments"]

        recent: list[dict] = []
        if cutoff is not None:
            recent = [
                o for o in scored
                if (_parse_ts(o.get("posted_at", "")) or datetime.min.replace(tzinfo=timezone.utc))
                >= cutoff
            ]

        return {
            "total_scored": len(scored),
            # Default view kept for backward-compat with older prompt versions.
            "top_posts": _top_n_by(scored, "reward"),
            "top_posts_current_period": _top_n_by(recent, "reward") if recent else [],
            # Multi-sort lists for the renderer to offer as views.
            "top_overall_by": {m: _top_n_by(scored, m) for m in metrics},
            "top_current_by": (
                {m: _top_n_by(recent, m) for m in metrics} if recent else {}
            ),
        }
    except Exception as e:
        logger.debug("Content directions failed for %s: %s", company, e)
        return None


def _build_report(company: str, weeks: int = 2, user_id: str | None = None) -> dict:
    """Amphoreus-mirror-first progress report.

    Data sources — all from Amphoreus Supabase, no disk, no SQLite,
    no Ordinal API:

      * ``linkedin_posts``     → per-post engagement (creator_username
                                 scoped) for current + prior window
      * ``linkedin_reactions`` → who reacted, joined to linkedin_profiles
                                 for ICP scoring (see _build_engager_section)
      * ``linkedin_profiles``  → engager identity + icp_score for the
                                 ICP distribution + prospects sections
      * ``cyrene_briefs``      → strategic context (content priorities,
                                 avoid list, ICP assessment, DM targets)
      * ``local_posts``        → Amphoreus-generated drafts scheduled
                                 for future publication (upcoming feed)

    Dropped from the legacy report (no cloud source available):

      * Ordinal analytics (impressions, follower series) — Ordinal is
        being retired and impressions aren't mirrored
      * ruan_mei observations — SQLite table doesn't exist on Fly
      * learned_directives.json / content_landscape.json / prediction_
        accuracy.json / calibration_report.json — all disk-only files
        produced by pipelines that haven't been cloud-ported yet

    Output shape intentionally matches the legacy dict key-for-key so
    the HTML generator renders unchanged; dropped sections are simply
    ``None`` / empty / absent.
    """
    from backend.src.db.amphoreus_supabase import (
        _get_client, is_configured, get_latest_cyrene_brief,
    )

    today = date.today()
    now_utc = datetime.now(timezone.utc)
    cutoff = datetime(today.year, today.month, today.day, tzinfo=timezone.utc) - timedelta(weeks=weeks)
    prior_cutoff = cutoff - timedelta(weeks=weeks)

    username = _resolve_creator_username_for_report(company) or ""
    profile_name = username or company

    # Early-exit shell when Supabase isn't reachable — return a valid
    # but empty shape so the HTML generator doesn't crash.
    if not (is_configured() and username):
        return _empty_report(company, profile_name, weeks, today, now_utc)
    sb = _get_client()
    if sb is None:
        return _empty_report(company, profile_name, weeks, today, now_utc)

    # --- Pull published linkedin_posts for this creator ---
    # One query covering the whole window-of-interest (2*weeks back) so
    # we split into current + prior locally without a second round-trip.
    try:
        post_rows = (
            sb.table("linkedin_posts")
              .select("provider_urn,post_text,hook,posted_at,total_reactions,total_comments,total_reposts,engagement_score,is_outlier")
              .eq("creator_username", username)
              .eq("is_company_post", False)
              .gte("posted_at", prior_cutoff.isoformat())
              .order("posted_at", desc=False)
              .limit(500)
              .execute()
              .data
            or []
        )
    except Exception as exc:
        logger.warning("[report] linkedin_posts fetch failed for %s: %s", company, exc)
        post_rows = []

    def _row_to_entry(r: dict) -> dict:
        ts = _parse_ts(r.get("posted_at") or "")
        hook = r.get("hook") or (r.get("post_text") or "").split("\n", 1)[0][:120]
        return {
            "date": ts.isoformat() if ts else "",
            "date_display": ts.strftime("%a %b %d") if ts else "",
            "title": _clean_ordinal_markup(hook or "(untitled)"),
            "hook": _clean_ordinal_markup(hook),
            # impressions aren't mirrored — omit rather than fake it.
            "impressions": None,
            "likes": int(r.get("total_reactions") or 0),
            "comments": int(r.get("total_comments") or 0),
            "reposts": int(r.get("total_reposts") or 0),
            "engagement_rate_pct": (
                f"{(r.get('engagement_score') or 0) / 100:.2f}"
                if r.get("engagement_score") else "—"
            ),
            "is_outlier": bool(r.get("is_outlier")),
            "_ts": ts,
        }

    entries = [_row_to_entry(r) for r in post_rows]
    published = [e for e in entries if e["_ts"] and e["_ts"] >= cutoff]
    prior_published = [e for e in entries if e["_ts"] and prior_cutoff <= e["_ts"] < cutoff]

    for e in entries:
        e.pop("_ts", None)  # strip internal sort key before returning

    published.sort(key=lambda x: x["date"])

    total_likes = sum(p["likes"] for p in published)
    total_comments = sum(p["comments"] for p in published)
    total_reposts = sum(p["reposts"] for p in published)
    n_published = len(published)

    prior_likes = sum(p["likes"] for p in prior_published)
    prior_comments = sum(p["comments"] for p in prior_published)
    prior_count = len(prior_published)

    # --- Period-over-period (reactions-centric since impressions aren't mirrored) ---
    period_comparison = None
    if prior_count > 0 and n_published > 0:
        prior_avg_react = prior_likes / max(prior_count, 1)
        cur_avg_react = total_likes / max(n_published, 1)
        react_change = (
            (cur_avg_react - prior_avg_react) / prior_avg_react * 100
            if prior_avg_react > 0 else 0.0
        )
        period_comparison = {
            "prior_period": f"{prior_cutoff.strftime('%b %d')} – {cutoff.strftime('%b %d')}",
            "prior_posts": prior_count,
            "prior_avg_impressions": None,  # not mirrored
            "prior_avg_reactions": round(prior_avg_react, 1),
            "prior_avg_comments": round(prior_comments / max(prior_count, 1), 1),
            "avg_reactions_change_pct": f"{react_change:+.0f}%",
            "avg_impressions_change_pct": None,
            "posts_change": n_published - prior_count,
        }

    # --- Window performance (best + worst from the window) ---
    window_performance = None
    if published:
        best = max(published, key=lambda p: p["likes"])
        worst = min(published, key=lambda p: p["likes"])
        window_performance = {
            "summary": (
                f"Published {n_published} post{'s' if n_published != 1 else ''} "
                f"over the last {weeks} week{'s' if weeks != 1 else ''} — "
                f"{total_likes} reactions, {total_comments} comments."
            ),
            "best": {
                "performance": "top engagement in window",
                "impressions": None,
                "hook": best.get("hook") or "",
                "reactions": best["likes"],
            },
            "worst": {
                "performance": "lowest engagement in window",
                "impressions": None,
                "hook": worst.get("hook") or "",
                "reactions": worst["likes"],
            },
        }

    # --- Content directions (top posts by reactions, cloud-only) ---
    content_directions = None
    if entries:
        ranked = sorted(entries, key=lambda e: e["likes"], reverse=True)
        def _entry_summary(e: dict) -> dict:
            return {
                "hook": e.get("hook") or "",
                "impressions": None,
                "reactions": e["likes"],
                "comments": e["comments"],
                "performance": "outlier" if e.get("is_outlier") else "",
                "posted_at": (e.get("date") or "")[:10],
            }
        current_window = [e for e in ranked if e["date"] and e["date"] >= cutoff.isoformat()]
        content_directions = {
            "total_scored": len(entries),
            "top_posts": [_entry_summary(e) for e in ranked[:3]],
            "top_posts_current_period": [_entry_summary(e) for e in current_window[:3]],
            "top_overall_by": {
                "reactions": [_entry_summary(e) for e in ranked[:3]],
                "comments":  [_entry_summary(e) for e in sorted(entries, key=lambda x: x["comments"], reverse=True)[:3]],
            },
            "top_current_by": {
                "reactions": [_entry_summary(e) for e in current_window[:3]],
            },
        }

    # --- Cyrene strategic brief (Supabase) ---
    # Strict FOC-scoped read when user_id provided — never falls back
    # to a company-wide brief, because those are strategically useless
    # at multi-FOC clients (2026-04-22 policy).
    cyrene_brief: dict | None = None
    try:
        cyrene_brief = get_latest_cyrene_brief(
            company,
            user_id=user_id,
            strict_user_only=bool(user_id),
        )
    except Exception as exc:
        logger.debug(
            "[report] cyrene brief fetch failed for %s (user=%s): %s",
            company, user_id, exc,
        )

    # Cyrene's brief is now free-form prose (2026-04-22 BL cleanup:
    # the rigid {content_priorities, content_avoid, stelle_timing,
    # icp_exposure_assessment} schema was prescribing the shape of
    # strategic thinking in advance and limiting what Opus-40-turn
    # Cyrene could express). The report surfaces the prose as-is plus
    # the two structured fields we kept (dm_targets, next_run_trigger).
    # Legacy-schema field lookups stay as fallbacks so pre-migration
    # briefs still render.
    brief_prose = ""
    dm_targets_for_report: list[dict] = []
    if cyrene_brief:
        brief_prose = (cyrene_brief.get("prose") or "").strip()
        if not brief_prose:
            # Legacy schema fallback — stitch old structured fields
            # into a prose-shaped fragment so older briefs render.
            legacy_parts: list[str] = []
            if cyrene_brief.get("icp_exposure_assessment"):
                legacy_parts.append(f"**ICP exposure**: {cyrene_brief['icp_exposure_assessment']}")
            if cyrene_brief.get("content_priorities"):
                legacy_parts.append(
                    "**Emphasize**: " + "; ".join(cyrene_brief["content_priorities"][:5])
                )
            if cyrene_brief.get("content_avoid"):
                legacy_parts.append(
                    "**Avoid**: " + "; ".join(cyrene_brief["content_avoid"][:3])
                )
            if cyrene_brief.get("stelle_timing"):
                legacy_parts.append(f"**Timing**: {cyrene_brief['stelle_timing']}")
            brief_prose = "\n\n".join(legacy_parts)
        dm_targets_for_report = (cyrene_brief.get("dm_targets") or [])[:5]

    # --- All-time context (mirror-wide for this creator) ---
    all_time = None
    try:
        at_rows = (
            sb.table("linkedin_posts")
              .select("total_reactions,total_comments,total_reposts,engagement_score,is_outlier")
              .eq("creator_username", username)
              .eq("is_company_post", False)
              .limit(2000)
              .execute()
              .data
            or []
        )
        if at_rows:
            n = len(at_rows)
            avg_react = sum((r.get("total_reactions") or 0) for r in at_rows) / n
            avg_comm  = sum((r.get("total_comments")  or 0) for r in at_rows) / n
            outliers  = sum(1 for r in at_rows if r.get("is_outlier"))
            all_time = {
                "total_tracked": n,
                "total_scored": n,
                "avg_impressions": None,  # not mirrored
                "avg_reactions": round(avg_react),
                "reward_min": None,
                "reward_max": None,
                "reward_mean": None,
                "avg_comments": round(avg_comm, 1),
                "outlier_count": outliers,
            }
    except Exception as exc:
        logger.debug("[report] all-time aggregate failed for %s: %s", company, exc)

    # --- Upcoming (Amphoreus local_posts with scheduled_date) ---
    upcoming: list[dict] = []
    try:
        from backend.src.lib.company_resolver import resolve_with_fallback
        company_uuid = resolve_with_fallback(company) or company
        up_rows = (
            sb.table("local_posts")
              .select("id,title,scheduled_date,status")
              .eq("company", company_uuid)
              .not_.is_("scheduled_date", "null")
              .gte("scheduled_date", today.isoformat())
              .order("scheduled_date", desc=False)
              .limit(50)
              .execute()
              .data
            or []
        )
        for r in up_rows:
            sd = r.get("scheduled_date") or ""
            try:
                ts = datetime.fromisoformat(sd).replace(tzinfo=timezone.utc) if "T" in sd else datetime.fromisoformat(sd + "T00:00:00+00:00")
            except Exception:
                ts = None
            upcoming.append({
                "date": sd,
                "date_display": ts.strftime("%a %b %d") if ts else sd,
                "title": (r.get("title") or "(untitled)")[:120],
                "status": r.get("status") or "scheduled",
            })
    except Exception as exc:
        logger.debug("[report] upcoming fetch failed for %s: %s", company, exc)

    # --- Engager ICP + prospects (mirror-based helpers) ---
    engager_section = _build_engager_section(company)
    icp_prospects = _build_icp_prospects(company, top_n=5, user_id=user_id)

    # Minimal learning_status — only sections with a cloud source.
    learning_status: dict = {}
    if cyrene_brief:
        learning_status["cyrene_brief"] = {
            "computed_at": cyrene_brief.get("_computed_at") or cyrene_brief.get("created_at"),
            "turns_used": cyrene_brief.get("_turns_used"),
            "cost_usd": cyrene_brief.get("_cost_usd"),
            "prose_chars": len(brief_prose),
            "n_dm_targets": len(cyrene_brief.get("dm_targets") or []),
        }

    return {
        "company": company,
        "profile_name": profile_name,
        "weeks": weeks,
        "period_start": (today - timedelta(weeks=weeks)).isoformat(),
        "period_end": today.isoformat(),
        "generated_at": now_utc.isoformat(),
        "posts_published": published,
        "period_totals": {
            "count": n_published,
            "avg_impressions": None,   # not mirrored
            "avg_reactions": round(total_likes / max(n_published, 1), 1),
            "avg_comments":  round(total_comments / max(n_published, 1), 1),
            "avg_reposts":   round(total_reposts / max(n_published, 1), 1),
        },
        "upcoming": upcoming,
        "period_comparison": period_comparison,
        "followers": None,  # not mirrored; Ordinal-only field retired
        "strategy_applied": {
            "window_performance": window_performance,
            "content_directions": content_directions,
            "writing_rules": [],    # learned_directives was disk-only; dropped
        },
        "strategy_shifts": {
            "brief_prose": brief_prose,
            "dm_targets": dm_targets_for_report,
        },
        "content_strategy": None,   # content_landscape.json was disk-only
        "learning_status": learning_status,
        "all_time": all_time,
        "engager_icp": engager_section,
        "icp_prospects": icp_prospects,
    }


def _empty_report(
    company: str,
    profile_name: str,
    weeks: int,
    today: date,
    now_utc: datetime,
) -> dict:
    """Shell return for when the mirror is unreachable or the creator
    can't be resolved. Keeps the HTML generator stable by returning
    the full key set with empty values."""
    return {
        "company": company,
        "profile_name": profile_name,
        "weeks": weeks,
        "period_start": (today - timedelta(weeks=weeks)).isoformat(),
        "period_end": today.isoformat(),
        "generated_at": now_utc.isoformat(),
        "posts_published": [],
        "period_totals": {"count": 0, "avg_impressions": None, "avg_reactions": 0, "avg_comments": 0, "avg_reposts": 0},
        "upcoming": [],
        "period_comparison": None,
        "followers": None,
        "strategy_applied": {"window_performance": None, "content_directions": None, "writing_rules": []},
        "strategy_shifts": {"brief_prose": "", "dm_targets": []},
        "content_strategy": None,
        "learning_status": {},
        "all_time": None,
        "engager_icp": None,
        "icp_prospects": None,
    }


def _build_strategy_report_section(company: str) -> dict | None:
    """Build a content strategy summary for the progress report.

    Shows: strategic context, upcoming plan (next 2 weeks), content gaps,
    learning agenda, and funnel mix.
    """
    from backend.src.db import vortex as P

    plan_path = P.memory_dir(company) / "content_landscape.json"
    if not plan_path.exists():
        plan_path = P.memory_dir(company) / "content_strategy_plan.json"
    if not plan_path.exists():
        return None

    try:
        strategy = json.loads(plan_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    ctx = strategy.get("strategic_context", {})
    weekly_plan = strategy.get("weekly_plan", [])
    gaps = strategy.get("content_gaps", [])
    agenda = strategy.get("learning_agenda", {})
    funnel = strategy.get("funnel_mix", {})

    upcoming_weeks = []
    for week in weekly_plan[:2]:
        slots_summary = []
        for slot in week.get("slots", []):
            slots_summary.append({
                "slot": slot.get("slot"),
                "objective": slot.get("objective"),
                "topic": slot.get("topic"),
                "format": slot.get("format"),
                "funnel_stage": slot.get("funnel_stage"),
                "source_material_status": slot.get("source_material_status"),
            })
        upcoming_weeks.append({
            "week": week.get("week"),
            "week_of": week.get("week_of"),
            "theme": week.get("theme"),
            "learning_objective": week.get("week_learning_objective"),
            "slots": slots_summary,
        })

    return {
        "generated_at": strategy.get("generated_at"),
        "n_scored": strategy.get("n_scored"),
        "strategic_context": ctx,
        "upcoming_weeks": upcoming_weeks,
        "content_gaps": [
            {"gap": g.get("gap"), "severity": g.get("severity")}
            for g in gaps[:5]
        ],
        "learning_agenda": agenda,
        "funnel_mix": funnel,
    }


# ---------------------------------------------------------------------------
# HTML report generation
# ---------------------------------------------------------------------------

_REPORT_HTML_SYSTEM = """\
You are a designer creating a clean, presentation-ready client progress report for a video call.

Your job is to convert structured report data into a minimal, visually clear HTML page that can
be shared on screen during a client meeting. It must look polished and be easy to absorb.

CONTENT RULES
  Include:
    1. Masthead: client name, "Progress Report", date range, generated date
    2. Posts Published: table or card list with date, title, impressions, likes, comments, engagement rate.
       Period totals below: posts published, avg impressions/post, avg reactions/post, avg comments/post.
       Show PER-POST AVERAGES, not totals — averages let the client compare periods of
       different post counts without anchoring on volume.
    2a. Follower Growth (if `followers` data is present): one full-width card with
        four compact stat tiles in a row (grid-template-columns: repeat(4, 1fr), gap 12px):
          - Current followers (large number, e.g. "5,219")
          - Net change this period (e.g. "+349" with ↑ green / ↓ red / → grey arrow)
          - % change this period (e.g. "+7.2%", same arrow/color)
          - Prior period net change (smaller, muted, e.g. "Prior period: +124 (+2.6%)") —
            omit this tile if `prior_period_net_change` is null.
        Below the tiles, render an inline-SVG sparkline line chart of
        `followers.window_series` (date → count). SVG spec:
          - viewBox="0 0 640 120", width=100%, max-width 640px, stroke #0d6e4f stroke-width 2
            fill none, with a soft gradient fill below the line (#0d6e4f at 20% opacity → 0)
          - Thin 1px #e5e7eb baseline. No axes, no gridlines, no tick marks.
          - Small text labels at the line's first and last points showing those counts
            (11px, #6b7280), anchored so they don't collide with the edges.
        Card title: "Follower Growth". If `net_change` > 0 use an emerald left-border (4px
        #0d6e4f); if < 0 use red #dc2626; if 0 use neutral #6b7280.
    3. Upcoming Posts: single column of rows, one post per row. Each row is a full-width
       flex div with: date on the left (monospace, #6b7280), title in the middle (flex-1,
       text-stone-800), status badge on the right. No grid, no cards, no multi-column layout.
       Separate rows with a 1px #f0f0f0 divider.
    4. Period Comparison & Charts (if period_comparison data is available):
       a) Metrics comparison table: two columns ("This Period" vs "Prior Period") with rows
          for Posts Published, Avg Impressions/Post, Avg Reactions/Post, Avg Comments/Post.
          Use ↑ green or ↓ red arrows with percentage change next to each metric.
          All engagement rows are PER-POST AVERAGES, not totals.

       b) Grouped bar chart (inline SVG, no JS): side-by-side bars for This Period vs Prior Period
          across 3 metrics: Avg Impressions/Post, Avg Reactions/Post, Avg Comments/Post.
          SVG spec:
          - Render the chart title as an HTML element ABOVE the SVG (a <div> or <h4>,
            14px bold, 8px margin-bottom) — NOT inside the SVG. This prevents any
            collision with the in-SVG legend.
          - viewBox="0 0 480 220", width="100%", max-width 480px
          - 3 groups, each with 2 bars (prior=steel blue #4e79a7, current=emerald #0d6e4f)
          - Bar width 32px, gap between pair 6px, gap between groups 32px
          - Scale bars relative to max value across all 6 bars
          - Max bar height 130px, baseline y=170
          - Metric labels centred below each group (11px, #6b7280)
          - Value labels above each bar (10px, matching bar colour), rotated 0°
          - Legend in the top-right corner of the SVG only: small coloured squares
            + labels for Prior / This Period. Place at roughly x=340, y=16. There
            is NO title inside the SVG, so the legend has room to breathe.
          - No axes lines except a thin baseline (1px #d1d5db)
          - Title text: "Engagement Metrics: This Period vs Prior Period" (in the
            HTML element above the SVG, not in the SVG itself).
          - If a value is 0, omit the bar (height 0)


    5. Content Strategy Applied:
       - Window performance summary (plain-English: "above/near/below your average")
       - Content Performance (if strategy_applied.content_directions is present):
         Title: "Best Performing Posts"
         Frame as: "Out of {total_scored} published posts, here is what worked —
         measured by real engagement."

         Directly below the title and above the subsections, render a small
         explanatory callout (12.5px, #374151, light background #f9fafb, 12px
         padding, border-radius 6px, margin-bottom 12px) with this exact text
         verbatim so clients can understand what "Overall Score" means:

         "Your Overall Score is calibrated against your own history, not a
         cross-client benchmark. For each post we take four signals — how many
         people it reached (impressions), how many engaged at all (reactions),
         how deeply they engaged (comments and reposts count more than
         reactions), and how well-matched the audience was to your ideal
         customer profile — and measure how each one compares to your baseline
         for that signal. A post is 'above your baseline' when it beat your own
         rolling average, not an industry one. We then combine those four
         measurements into a single score, weighting more heavily whichever
         signals have historically been the best predictor of your own next
         post's performance. A positive score means the post outperformed
         what's typical for you; a negative score means it landed below."

         Show up to TWO subsections (omit either if its lists are empty):
           a) "Best in Current Period" — uses top_current_by (dict of 4 sort keys)
           b) "Best Overall" — uses top_overall_by (dict of 4 sort keys)

         Each subsection is a CSS-only tabbed view over four sort keys:
         ``reward`` (show as "Overall Score"), ``impressions``, ``reactions``,
         ``comments``. Default tab: ``reward``.

         Implement tabs using hidden radio inputs + labels (NO JavaScript):
           <input type="radio" id="bp-current-reward" name="bp-current" checked hidden>
           <input type="radio" id="bp-current-impressions" name="bp-current" hidden>
           ...
           <div class="bp-tabs">
             <label for="bp-current-reward">Overall Score</label>
             <label for="bp-current-impressions">Impressions</label>
             <label for="bp-current-reactions">Reactions</label>
             <label for="bp-current-comments">Comments</label>
           </div>
           <div class="bp-panel" data-tab="reward">...</div>
           ... (one panel per sort key) ...
         Use CSS `:checked ~ .bp-panel[data-tab="..."] { display: block }`
         with all panels `display: none` by default. Use DIFFERENT input
         name groups for current-period and overall so the two subsections
         can be toggled independently.
         Style the labels like a simple segmented control: border-radius 6px,
         border 1px #e5e7eb, padding 4px 12px, font-size 12px, hover bg
         #f3f4f6, checked state bg #0d6e4f with white text. Use the adjacent
         sibling CSS combinator to style the checked label.

         For each post entry inside a panel:
           · The hook text (bold, 14px)
           · Raw metrics in a row: Impressions · Reactions · Comments
           · Performance label badge (green shades for above average)
           · Posted date in muted 12px text
         Do NOT show underperformers, bottom posts, or any negative-framing
         comparison. The reward z-scores already capture relative performance
         implicitly.
       - Writing style the system has learned for this client: bullet list of rules,
         no source attribution on any item. Section title: "How Stelle and I Write for You".
         Do NOT say "from your feedback", "from your approved posts", or any other
         source label — just the rule text itself.
    6. Strategy Shifts:
       - High-confidence insights (bullet list with claim — already cleaned of
         statistical jargon, ready for client display)
    6a. Content Strategy Roadmap (if content_strategy data is present):
       Title: "Content Roadmap — Next 2 Weeks"
       Show the strategic context (strengths, gaps, learning state) as a brief
       summary paragraph. Then show the upcoming 2 weeks as a simple table or
       card list: for each week, show theme and for each slot: topic, format,
       objective (exploit/explore badge), and source material status. Keep it
       compact. If content_gaps exist, show them as a "Gaps to Address" list.
       If learning_agenda exists, show hypotheses being tested. Frame as
       "Here is what we are strategically planning and testing."
    7. System Learning Status (the core value prop):
       Layout: a vertical STACK of full-width rows — NOT a grid, NOT side-by-side
       cards. Each item below that applies gets its own full-width row. Use
       `display: flex; flex-direction: column; gap: 10px;`. Each row: white
       background, border 1px #e5e7eb, border-radius 8px, padding 14px 16px.
       Row structure: a short label (13px uppercase tracked, #6b7280) on one
       line, then the value/explanation below it (15px, #1a1a2a). Keep rows
       compact — no wasted vertical space, no nested cards inside rows.
       Items (include each only if data supports it):
       - Prediction accuracy: if available, show Spearman correlation between
         our predictions and actual outcomes, with a plain-English interpretation
         ("our model predicted 12 posts and ranked them with 0.25 correlation
         to actual outcomes — the system is learning what works for you")
       - Model readiness: show whether the system can reliably rank draft ideas.
         If not ready, show what's needed ("15 more posts to reach reliable prediction")
       - Embedding model (if learning_status.embedding_model is present): show how
         many posts are embedded. Frame as "The system has mapped {posts_embedded}
         posts into a continuous content space, enabling it to identify what works
         without imposing fixed categories."
       - Observation coverage: how many posts the system has learned from.
         Frame as "the more we publish, the smarter the system gets"
       - Learning trajectory: is accuracy improving? "When we started 6 weeks ago,
         predictions were random. Now they rank posts at 0.25 correlation."
       - If no prediction data exists yet, show a SINGLE full-width card: "Prediction
         tracking activates with the next batch of posts. Each post teaches the
         system what works for your audience."
    7. ICP Audience Quality (if engager_icp data is present):
       Title: "Audience Quality — ICP Engager Breakdown"

       Directly below the title and above the chart, render a small explanatory
       callout (12.5px, #374151, light background #f9fafb, 12px padding,
       border-radius 6px, margin-bottom 12px) with this exact text verbatim so
       clients understand what the ICP score and match rate mean:

       "Your ICP Score measures how well-matched each person who engaged with a
       post is to your ideal audience — an audience we infer from your own
       transcripts, not from a pre-filled industry taxonomy. For every reactor
       or commenter, we read their LinkedIn profile (role, company, title,
       location) and compare it against the raw material you've shared about
       who you're trying to reach. Each engager gets a continuous score from 0
       (clearly off-target) to 1 (closely matches the audience you described).
       A post's 'ICP Match Rate' is the average of those per-engager scores.
       Because the definition of 'who matches' comes straight from your
       transcripts, the score updates naturally as you talk more about your
       target buyer — there are no segment buckets to maintain."

       Embed ``engager_icp.pie_svg`` verbatim inside a wrapping container:
         <div class="audience-pie">{pie_svg}</div>
       The pre-rendered SVG has hard-coded width/height attrs. Override them
       with CSS so the chart fills the card's horizontal span:
         .audience-pie { width: 100%; padding: 16px; }
         .audience-pie svg {
             width: 100% !important;
             height: auto !important;
             max-width: none !important;
             display: block;
         }
       The card itself should be full-width (same as every other section card —
       no fixed max-width narrower than 900px, no float, no inline-block). Do
       NOT place the pie side-by-side with the legend; the pie gets the full
       width of the card and the legend sits BELOW it.
       Below the SVG, show a small legend table: four rows (ICP Match / Non-ICP /
       Internal / Orbit), each with count and percentage. Use the same accent
       colors as the pie slices:
       ICP Match = #3DBA78, Non-ICP = #B0B8C4, Internal = #7EC8E3, Orbit = #B39DDB.
       If ``engager_icp.distribution.segments`` is non-empty, add a compact horizontal
       bar list below the table showing each segment name and its count (no chart,
       just flex rows with a green bar proportional to the max segment count,
       max-width 120px, height 8px, border-radius 4px).
       Frame the section as analyst context, not a performance verdict.

    8. ICP Outreach Prospects (if icp_prospects data is present):
       Title: "High-Value Prospects — ICP Engagers for Outreach"
       Show a numbered table/card list of the top prospects, ranked by their composite score.
       For each prospect show:
         - Name (bold), headline, company, and location in a compact layout
         - ICP Score as a small badge (green gradient: 0.9+ = dark green, 0.7-0.9 = emerald, 0.5-0.7 = teal)
         - Engagement count: "Engaged with N posts" in muted text
         - "Why they're ICP": the reason field in italic, #374151
         - "Suggested approach": the approach field in a light green (#f0faf5) callout box
       Show all provided prospects (already capped at 5). Use compact rows — this section
       should be information-dense, not spacious. Each row should be a thin card with 12px padding.
       Frame as "People already engaging with your content who match your ideal buyer profile."

    9. All-Time Context: small stat cards (total posts, avg impressions, avg reactions, reward range)

  Exclude:
    - No raw JSON, no technical jargon about z-scores or bandits for the client
    - Translate rewards into plain language: positive = above average, negative = below average
    - No mentions of "bandit", "z-scored" — use "content strategy testing" or "performance score"

DESIGN RULES
  - Single self-contained HTML file — all CSS in one <style> block, zero external dependencies
  - Font stack: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif
  - Max-width 900px, centred, white background, generous padding
  - Body text: 15px / 1.6 line-height; all text #1a1a2a
  - Color palette:
      Primary sections: white cards with subtle border #e5e7eb, border-radius 8px
      Accent emerald: #0d6e4f (positive/improving)
      Accent red: #dc2626 (negative/declining)
      Accent navy: #1a5a8a (neutral/informational)
      Muted text: #6b7280
      Light backgrounds: #f9fafb, #f0faf5 (green tint), #fef2f2 (red tint)
  - Section headers: 18px bold, with a thin colored left border (4px)
  - Tables: clean, no heavy borders, alternating row shading #f9fafb, header in #f3f4f6
  - Status badges: small rounded pills — Scheduled=#dbeafe/#1e40af, ForReview=#fef3c7/#92400e,
    Finalized=#d1fae5/#065f46, InProgress=#e0e7ff/#3730a3, Posted=#d1fae5/#065f46
  - Stat cards: grid of 3-4, subtle shadow (0 1px 3px rgba(0,0,0,0.08))
  - Trend arrows: ↑ green for improving, → grey for stable, ↓ red for declining
  - Separators: 1px solid #f0f0f0, 24px vertical margin
  - @media print: page-break-inside avoid on cards and tables, reduce padding
  - NO JavaScript. NO animations. NO images. NO external fonts.

Output ONLY the complete HTML document — nothing before <!DOCTYPE html>, nothing after </html>.
"""

_REPORT_HTML_USER = """\
Convert the following client progress report data into the presentation HTML described in your instructions.

Client name: {profile_name}
Period: {period_start} to {period_end}
Generated: {generated_at}

---

{report_json}
"""


def _generate_report_html(report_data: dict) -> str | None:
    """Use Claude to convert the report data into presentation HTML."""
    user_msg = _REPORT_HTML_USER.format(
        profile_name=report_data["profile_name"],
        period_start=report_data["period_start"],
        period_end=report_data["period_end"],
        generated_at=report_data["generated_at"],
        report_json=json.dumps(report_data, indent=2, default=str),
    )

    from backend.src.mcp_bridge.claude_cli import use_cli as _use_cli, cli_single_shot as _cli_ss
    if _use_cli():
        # 32k HTML output can take several minutes. Generous timeout.
        html_txt = _cli_ss(
            user_msg,
            system_prompt=_REPORT_HTML_SYSTEM,
            model="sonnet",
            max_tokens=32768,
            timeout=900,
        )
        if html_txt is None:
            raise RuntimeError("CLI single-shot returned None for report HTML generation")
        html = html_txt.strip()
        if not html:
            raise RuntimeError("CLI returned empty text for report HTML")
    else:
        try:
            import anthropic
        except ImportError:
            logger.error("anthropic not installed, cannot generate HTML report")
            return None
        # Despite using messages.stream, this call waits for the final
        # message before returning — so the CLI single-shot is a clean
        # drop-in under CLI mode. The stream context manager here is
        # just for timeout / memory reasons, not browser-side SSE.
        try:
            from backend.src.mcp_bridge.claude_cli import use_cli as _use_cli, cli_single_shot as _cli_ss
        except ImportError:
            _use_cli = lambda: False  # type: ignore
            _cli_ss = None             # type: ignore

        if _use_cli() and _cli_ss is not None:
            # 32K output token budget + Opus-tier prompt can easily hit
            # multiple minutes. Give it 10 minutes before timing out.
            html = (_cli_ss(
                user_msg,
                system_prompt=_REPORT_HTML_SYSTEM,
                model="sonnet",
                max_tokens=32768,
                timeout=600,
            ) or "").strip()
            if not html:
                raise RuntimeError("CLI returned empty HTML for report")
        else:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                return None
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(
                model="claude-sonnet-4-6",
                max_tokens=32768,
                system=_REPORT_HTML_SYSTEM,
                messages=[{"role": "user", "content": user_msg}],
            ) as stream:
                response = stream.get_final_message()
            if not response.content:
                raise RuntimeError(
                    f"Anthropic returned no content blocks (stop_reason={response.stop_reason})"
                )
            first = response.content[0]
            text = getattr(first, "text", None)
            if not text:
                raise RuntimeError(
                    f"Anthropic returned a non-text block {type(first).__name__} "
                    f"(stop_reason={response.stop_reason})"
                )
            html = text.strip()
        if not html:
            raise RuntimeError(
                f"Anthropic returned empty text (stop_reason={response.stop_reason})"
            )
    # Em dashes read as AI-generated; replace with commas unconditionally.
    html = html.replace("\u2014", ",")
    if "<!DOCTYPE" not in html[:200] and "<html" not in html[:200]:
        logger.warning("Report HTML looks malformed (first 120 chars: %r)", html[:120])
    return html


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/{company}")
async def get_report(
    company: str,
    weeks: int = Query(default=2, ge=1, le=12),
    userId: str | None = Query(default=None),
):
    """Get the full progress report as JSON.

    ``userId`` scopes the Cyrene-brief read to one FOC user — required
    in spirit for multi-FOC clients (per-user briefs only; no
    company-wide fallback).
    """
    import asyncio
    uid = (userId or "").strip() or None
    try:
        return await asyncio.to_thread(_build_report, company, weeks, uid)
    except Exception as e:
        logger.exception("Report generation failed for %s (user=%s)", company, uid)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{company}/html")
async def get_report_html(
    company: str,
    weeks: int = Query(default=2, ge=1, le=12),
    userId: str | None = Query(default=None),
):
    """Get the progress report as HTML (JSON-wrapped)."""
    import asyncio
    uid = (userId or "").strip() or None

    def _run():
        report = _build_report(company, weeks, uid)
        return _generate_report_html(report)

    html = await asyncio.to_thread(_run)
    if not html:
        raise HTTPException(status_code=500, detail="HTML generation failed")
    return {"html": html}


@router.get("/{company}/view", response_class=HTMLResponse)
async def view_report_html(
    company: str,
    weeks: int = Query(default=2, ge=1, le=12),
    userId: str | None = Query(default=None),
):
    """Serve the progress report HTML directly for browser rendering."""
    import asyncio
    uid = (userId or "").strip() or None

    def _run():
        report = _build_report(company, weeks, uid)
        return _generate_report_html(report)

    html = await asyncio.to_thread(_run)
    if not html:
        raise HTTPException(status_code=500, detail="HTML generation failed")
    return HTMLResponse(content=html)


# ---------------------------------------------------------------------------
# Job-based report generation (streams progress, caches HTML to file)
# ---------------------------------------------------------------------------


def _rendered_report_path(company: str):
    from backend.src.db import vortex
    return vortex.memory_dir(company) / "progress_report.html"


def _run_report_job(
    job_id: str,
    company: str,
    weeks: int,
    user_id: str | None = None,
) -> None:
    """Background worker: builds report, renders HTML, writes to disk.

    ``user_id`` (optional) scopes the Cyrene brief read to one FOC.

    Progress is emitted via ``job_manager.emit_event``; the final
    ``done`` event carries the URL path the frontend should load.
    """
    try:
        _scope = f"user={user_id}" if user_id else "company-wide"
        job_manager.emit_event(
            job_id,
            status_event(f"Aggregating {weeks} weeks of data for {company} ({_scope})…"),
        )
        report = _build_report(company, weeks, user_id)

        job_manager.emit_event(
            job_id, status_event("Rendering presentation HTML (Opus, ~3-4 min)…")
        )
        html = _generate_report_html(report)
        if not html:
            raise RuntimeError("HTML generation returned empty")

        out_path = _rendered_report_path(company)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html, encoding="utf-8")

        rendered_url = f"/api/report/{company}/rendered"
        job_manager.set_status(job_id, "completed", output=rendered_url)
        job_manager.emit_event(job_id, done_event(rendered_url))
    except Exception as e:
        logger.exception("[report] job %s failed for %s", job_id, company)
        job_manager.set_status(job_id, "failed", error=str(e))
        job_manager.emit_event(job_id, error_event(str(e)[:500]))


@router.post("/{company}/generate")
async def generate_report_job(
    company: str,
    weeks: int = Query(default=2, ge=1, le=12),
    userId: str | None = Query(default=None),
):
    """Kick off a progress-report job. Returns ``{job_id}``; stream
    progress via ``GET /api/report/stream/{job_id}`` and fetch the
    rendered HTML via the URL in the done event.

    ``userId`` scopes the Cyrene-brief portion of the report to one
    FOC — per-user briefs only; no company-wide fallback (policy for
    multi-FOC clients as of 2026-04-22).
    """
    uid = (userId or "").strip() or None
    job_id = job_manager.create_job(
        client_slug=company,
        agent="progress-report",
        prompt=f"weeks={weeks} user_id={uid}",
        creator_id=None,
    )
    job_manager.run_in_background(
        job_id,
        target=_run_report_job,
        args=(job_id, company, weeks, uid),
    )
    return {"job_id": job_id, "status": "pending", "user_id": uid}


@router.get("/stream/{job_id}")
async def stream_report_job(job_id: str, after_id: int = 0):
    from backend.src.db.local import get_run
    if not job_manager.get_job(job_id) and not get_run(job_id):
        raise HTTPException(status_code=404, detail="Job not found")

    return StreamingResponse(
        job_manager.sse_stream(job_id, timeout=3600, heartbeat_interval=15, after_id=after_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/{company}/rendered", response_class=HTMLResponse)
async def get_rendered_report(company: str):
    """Serve the most recently generated progress-report HTML file."""
    path = _rendered_report_path(company)
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="No rendered report yet — POST /{company}/generate first",
        )
    return HTMLResponse(content=path.read_text(encoding="utf-8"))
