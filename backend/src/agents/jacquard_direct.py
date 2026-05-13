"""Direct-access reads of Jacquard-shape data from the Amphoreus mirror + GCS.

Historically this module queried Jacquard's Supabase project directly via
``backend/src/db/supabase_client.get_supabase()``. It now reads from the
**Amphoreus-owned mirror** of that schema (same table names + shapes;
hourly sync in ``backend/src/services/jacquard_mirror_sync.py``). Agents
read from the mirror's dedicated Supabase project so the Amphoreus
read path and the Jacquard write path can scale and evolve on their
own operational tracks.

Transcript bodies in ``meetings.gcs_transcript_url`` still live in
Jacquard's GCS bucket; we continue to fetch them with the service-account
creds in ``GCS_CREDENTIALS_B64`` (the mirror stores the URL but not the
blob). Amphoreus-uploaded transcripts write ``transcript_text`` inline,
so they don't need a GCS fetch.

What this module provides, matched to Jacquard's workspace endpoints:

- ``list_foc_users(company_id)``          → slugs of FOC users in a company
- ``fetch_meeting_transcripts(user_id, email, is_internal)``
                                          → per-meeting ``{filename, content}``.
                                            Content fetched from GCS when
                                            ``gcs_transcript_url`` is set,
                                            else from inline ``transcript_text``.
- ``fetch_parallel_research(company_id, user_id)``
                                          → company + person research files.
- ``fetch_icp_data(user)``                → posts/reactions/comments/
                                            profiles/work_experiences/client_info
                                            as JSON blobs.
- ``fetch_latest_icp_report(company_id, user_id)``
                                          → the most recent ICP report JSON.
- ``fetch_context_files(company_id)``     → account.md (generated) +
                                            uploaded brand docs. File bodies
                                            come from ``extracted_text`` or
                                            GCS at ``gcs_url``.
- ``fetch_tone_references(user_id)``      → style/voice reference files.
- ``fetch_edit_history(user_id, limit)``  → published drafts with earliest
                                            snapshot + final text + comments
                                            (the feedback signal).
- ``fetch_published_posts(user_id)``      → drafts with status='published'.
- ``fetch_trigger_log(company_id)``       → trigger_log + company_events
                                            merged chronologically.
- ``fetch_tasks(company_id)``             → pending review / task rows.

Every function returns plain Python dicts/lists matching the shapes
Jacquard's workspace-builder.ts produces. Drop-in compatible when we
want to swap an HTTP call for a direct call.

Credentials:
- ``GCS_CREDENTIALS_B64``: base64-encoded service account JSON (for
  downloading transcript blobs that still live in Jacquard's GCS bucket).
- ``GCS_BUCKET``: default bucket name (fallback: ``lino-meeting-transcripts``).
- ``AMPHOREUS_SUPABASE_URL`` / ``AMPHOREUS_SUPABASE_KEY``: the Amphoreus
  mirror project. Agent reads hit these tables, never Jacquard's directly.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

MAX_MEETING_TRANSCRIPTS = 5   # same default as Jacquard


def is_direct_configured() -> bool:
    """True when we have everything for GCS + Amphoreus-mirror direct reads.

    When True, callers can skip Jacquard's virio-api entirely. When False,
    fall back to the HTTP workspace client (``database_client``).
    """
    return bool(
        os.environ.get("GCS_CREDENTIALS_B64", "").strip()
        and os.environ.get("AMPHOREUS_SUPABASE_URL", "").strip()
        and os.environ.get("AMPHOREUS_SUPABASE_KEY", "").strip()
    )


# ---------------------------------------------------------------------------
# GCS client (lazy, memoized)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _gcs_storage_client():
    """Singleton google-cloud-storage client authed from ``GCS_CREDENTIALS_B64``.

    Decodes the base64 JSON once, feeds it to ``service_account.Credentials``.
    No filesystem write — keeps the key out of /tmp.
    """
    from google.cloud import storage
    from google.oauth2 import service_account

    b64 = os.environ.get("GCS_CREDENTIALS_B64", "").strip()
    if not b64:
        raise RuntimeError("GCS_CREDENTIALS_B64 is not set")

    # Strip optional surrounding quotes (some env parsers keep them).
    b64 = b64.strip('"').strip("'")
    try:
        info = json.loads(base64.b64decode(b64).decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"GCS_CREDENTIALS_B64 could not be decoded: {exc}") from exc

    creds = service_account.Credentials.from_service_account_info(info)
    return storage.Client(project=info.get("project_id"), credentials=creds)


_GS_URL_RE = re.compile(r"^gs://([^/]+)/(.+)$")


def _parse_gcs_url(url: str) -> tuple[str, str] | None:
    """Parse ``gs://bucket/path`` → ``(bucket, path)``; None if malformed."""
    if not url:
        return None
    match = _GS_URL_RE.match(url.strip())
    if not match:
        return None
    return match.group(1), match.group(2)


def download_gcs_text(gcs_url: str, timeout: float = 30.0) -> str | None:
    """Download a GCS object as UTF-8 text, or None on any failure.

    Matches Jacquard's ``gcs.downloadText`` semantics — silent failure
    (returns None) rather than raising, so callers can treat missing
    blobs as "no content" without a try/except at every call site.
    """
    parsed = _parse_gcs_url(gcs_url)
    if not parsed:
        logger.debug("[jacquard_direct] malformed gcs_url: %r", gcs_url)
        return None
    bucket_name, blob_path = parsed
    try:
        client = _gcs_storage_client()
        blob = client.bucket(bucket_name).blob(blob_path)
        buf = io.BytesIO()
        blob.download_to_file(buf, timeout=timeout)
        return buf.getvalue().decode("utf-8", errors="replace")
    except Exception as exc:
        logger.debug("[jacquard_direct] GCS download failed (%s): %s", gcs_url, exc)
        return None


# ---------------------------------------------------------------------------
# Supabase client — the Amphoreus mirror of Jacquard's schema
# ---------------------------------------------------------------------------

def _sb():
    """Return the Amphoreus mirror Supabase client.

    All agent context reads (meetings, posts, reactions, comments,
    profiles, drafts, triggers, tasks, research, context files, tone
    refs) go through the Amphoreus-owned mirror — never Jacquard's
    database directly. The mirror schema is defined in
    ``backend/scripts/amphoreus_supabase_mirror_schema.sql``; hourly
    sync is in ``backend/src/services/jacquard_mirror_sync.py``.
    """
    from backend.src.db.amphoreus_supabase import _get_client
    sb = _get_client()
    if sb is None:
        raise RuntimeError(
            "Amphoreus Supabase client not configured. "
            "Set AMPHOREUS_SUPABASE_URL and AMPHOREUS_SUPABASE_KEY."
        )
    return sb


# ---------------------------------------------------------------------------
# FOC users (company_id → list of users with slug)
# ---------------------------------------------------------------------------

def _slugify_user(first: str | None, last: str | None) -> str:
    name = " ".join(filter(None, [first, last])).lower()
    slug = re.sub(r"[^a-z0-9]+", "-", name).strip("-")
    return slug


def list_foc_users(company_id: str) -> list[dict[str, Any]]:
    """Return the FOC users for a company.

    Each dict: ``{id, email, first_name, last_name, is_internal, linkedin_url,
    company_id, company_name, posts_per_month, posts_content, slug}``.

    ``posts_content`` is critical — multi-FOC safety guards in the
    ghostwriter endpoint and submit_draft filter the returned list by
    this flag to determine whether a company is single- or multi-FOC.
    Omitting it caused every guard to silently evaluate to "zero
    posting FOCs" → "proceed as company-wide" → orphan drafts landed
    (Trimble 2026-04-22 incident). The column MUST stay in the select.
    """
    if not company_id:
        return []
    sb = _sb()
    users = (
        sb.table("users")
        .select(
            "id, email, first_name, last_name, is_internal, linkedin_url, "
            "company_id, posts_per_month, posts_content"
        )
        .eq("company_id", company_id)
        .execute()
        .data
        or []
    )
    # Pull the company name once for all users in this company.
    company_row = (
        sb.table("user_companies")
        .select("id, name, assigned_am")
        .eq("id", company_id)
        .limit(1)
        .execute()
        .data
        or []
    )
    company_name = company_row[0].get("name") if company_row else ""
    out: list[dict[str, Any]] = []
    for u in users:
        out.append({
            **u,
            "slug": _slugify_user(u.get("first_name"), u.get("last_name")),
            "company_name": company_name,
        })
    return out


def resolve_user_by_slug(company_id: str, slug: str) -> dict[str, Any] | None:
    """Find the FOC user in ``company_id`` whose slug matches."""
    for u in list_foc_users(company_id):
        if u.get("slug") == slug:
            return u
    return None


# ---------------------------------------------------------------------------
# Meetings / transcripts  (Supabase + GCS)
# ---------------------------------------------------------------------------

_MEETING_COLUMNS = (
    "provider_transcript_id, name, start_time, duration_seconds, "
    "gcs_transcript_url, transcript_text, recorded_by, _storage_path"
)


def _download_from_amph_storage(storage_path: str) -> str | None:
    """Fetch a transcript body from Amphoreus Supabase Storage.

    ``storage_path`` is stored by :func:`backend.src.services.jacquard_mirror_sync._copy_transcript_bodies`
    in the shape ``"{bucket}/{path}"`` (e.g. ``"transcripts/jacquard/<meeting_id>"``).
    We split on the first ``/`` to recover the arguments for
    ``supabase.storage.from_(bucket).download(path)``.

    Returns the decoded UTF-8 body, or None on any failure — callers
    treat None as "fall through to the GCS fallback" so a transient
    storage hiccup never blocks a generation run.
    """
    if not storage_path or "/" not in storage_path:
        return None
    bucket, _, path = storage_path.partition("/")
    if not (bucket and path):
        return None
    try:
        sb = _sb()
    except Exception:
        return None
    try:
        body = sb.storage.from_(bucket).download(path)
    except Exception as exc:
        logger.debug(
            "[jacquard_direct] amph storage fetch %s failed: %s", storage_path, exc,
        )
        return None
    if body is None:
        return None
    try:
        return body.decode("utf-8", errors="replace") if isinstance(body, (bytes, bytearray)) else str(body)
    except Exception:
        return None


#: Email-suffix allowlist for "this participant represents Virio or its
#: own tooling, not a client." Covers:
#:   * ``@virio.ai`` and any ``@<sub>.virio.ai`` (``lino@marketing.virio.ai``)
#:   * ``@fireflies.ai`` (Fireflies.ai notetakers invite their own bot user)
#:   * ``@resource.calendar.google.com`` — Google Calendar room resources
#:     that show up in participant lists but aren't real people.
#: Everything else is presumed client-facing. Add new tooling domains
#: here as they appear (Otter, Read.ai, Fathom, etc.).
_NON_CLIENT_EMAIL_SUFFIXES: tuple[str, ...] = (
    "@virio.ai",
    ".virio.ai",
    "@fireflies.ai",
    "@resource.calendar.google.com",
)

#: Name-substring check for participants with EMPTY email (Recall / Fireflies
#: bots often join with a name only). Case-insensitive.
_NON_CLIENT_NAME_SUBSTRINGS: tuple[str, ...] = (
    "fireflies",        # "Fireflies.ai Notetaker Jeremy"
    "notetaker",
    "virio interview",  # "Virio Interview Notetaker"
    "lino",             # "Lino (Virio)"
)


def _is_client_participant(email: str | None, name: str | None) -> bool:
    """Return True iff this participant is treated as client-facing.

    Anyone at a Virio domain or known tooling domain → non-client.
    Anyone with empty email but a bot-flavoured name → non-client.
    Everything else → client.
    """
    e = (email or "").strip().lower()
    n = (name or "").strip().lower()
    if e:
        for suffix in _NON_CLIENT_EMAIL_SUFFIXES:
            if e.endswith(suffix):
                return False
        return True
    # No email. Fall back to name-pattern heuristic for known bot shapes.
    if n and any(sub in n for sub in _NON_CLIENT_NAME_SUBSTRINGS):
        return False
    # No email, no bot-shaped name — ambiguous, but safer to treat as client
    # (erring on the side of excluding the meeting for internal users).
    return True


#: Max meetings per ``.in_()`` batch to stay well under PostgREST's
#: default 1000-row response cap. With ~10 participants per meeting on
#: average, 80 meetings per batch ≈ 800 rows — plenty of headroom.
#: Previously this function issued a single ``.in_()`` across every
#: meeting id, which hit the 1000-row ceiling on active internal users
#: (Melissa had 281 meetings → 1000+ participants → 63 meetings were
#: silently dropped from the response → the client-detection filter
#: missed them and client meetings leaked into internal-user Stelle
#: runs). Chunking fixes the truncation.
_EXCLUDE_CHUNK = 80


def _exclude_client_meetings(transcript_ids: list[str]) -> set[str]:
    """For internal users — find meetings where any participant is client-facing,
    and exclude those. Mirrors Jacquard's excludeClientMeetings.

    NOTE on the ``is_internal`` column: this used to do
    ``select("provider_transcript_id, is_internal")``, which 400'd because
    neither Jacquard nor the Amphoreus mirror has an ``is_internal``
    column on ``meeting_participants`` — it was a phantom reference that
    only fired when an internal user triggered a Stelle run. We now
    classify participants via :func:`_is_client_participant`, which uses
    email domain + a bot-name fallback for participants with empty email
    (Fireflies / Lino / Virio-invited notetakers).

    Chunked ``.in_()`` batches to work around PostgREST's 1000-row
    default response cap. A single query across hundreds of meeting
    ids truncated participants mid-list → some meetings returned zero
    rows → the classifier saw no clients → client meetings leaked.
    """
    if not transcript_ids:
        return set()
    sb = _sb()
    client_ids: set[str] = set()
    for i in range(0, len(transcript_ids), _EXCLUDE_CHUNK):
        chunk = transcript_ids[i : i + _EXCLUDE_CHUNK]
        try:
            rows = (
                sb.table("meeting_participants")
                .select("provider_transcript_id, email, name")
                .in_("provider_transcript_id", chunk)
                .execute()
                .data
                or []
            )
        except Exception as exc:
            logger.warning(
                "[_exclude_client_meetings] chunk %d-%d (%d ids) failed: %s",
                i, i + len(chunk), len(chunk), exc,
            )
            continue
        for r in rows:
            pid = r.get("provider_transcript_id")
            if not pid:
                continue
            if _is_client_participant(r.get("email"), r.get("name")):
                client_ids.add(pid)
    return client_ids


def _meeting_filename(row: dict[str, Any]) -> str:
    """``2026-04-15-call-with-X.md`` — matches Jacquard's filename convention."""
    start = row.get("start_time") or ""
    date_part = start[:10] if start else "unknown-date"
    name = (row.get("name") or "untitled").strip()
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "untitled"
    return f"{date_part}-{slug}.md"


def _meeting_content(row: dict[str, Any]) -> str:
    """Return the transcript body with a metadata header.

    Fetch order:
      1. Inline ``transcript_text`` — Amphoreus-uploaded pastes, already
         joined with the row. Zero extra I/O.
      2. Amphoreus Supabase Storage at ``_storage_path`` — populated by
         :func:`_copy_transcript_bodies` on the 8h mirror sync. Fast,
         same-infra call, no external creds required. **This is the
         primary production path as of 2026-04-23** — 99%+ of meetings
         have been migrated off Jacquard's GCS.
      3. Sentinel empty-string ``_storage_path=""`` — the sync tried
         and the GCS body was 404 / the URL was empty. No content
         available; skip to stub without wasting another GCS round-trip.
      4. GCS fallback at ``gcs_transcript_url`` — for rows the mirror
         sync hasn't copied yet (new ingest within the last 8h). Slow
         (cross-cloud) and requires ``GCS_CREDENTIALS_B64``; logged as
         a WARNING so we can measure whether any reads actually need
         this path. In steady state it should be ≤ the last cron
         window's worth of new ingest.
      5. Stub — nothing available.
    """
    header_lines = [
        f"# {row.get('name') or 'Untitled meeting'}",
        "",
        f"_start_time: {row.get('start_time')}_",
    ]
    if row.get("duration_seconds"):
        header_lines.append(f"_duration_seconds: {row['duration_seconds']}_")
    header_lines.append("")

    inline = row.get("transcript_text")
    if inline:
        return "\n".join(header_lines) + inline

    storage_path = row.get("_storage_path")
    if storage_path:
        # Non-empty path → real body in Amphoreus Supabase Storage.
        body = _download_from_amph_storage(storage_path)
        if body is not None:
            return "\n".join(header_lines) + body
    elif storage_path == "":
        # Sentinel: sync attempted, body is gone or URL was empty.
        # Don't bother with GCS — we already know it's unavailable.
        return "\n".join(header_lines) + "_(transcript unavailable — body not recovered by mirror sync)_"

    # Last-resort Jacquard-GCS fallback. Only hits for rows ingested
    # since the last 8h mirror cycle. If this fires often, the cron
    # isn't running / completing — investigate upstream.
    gcs = row.get("gcs_transcript_url")
    if gcs:
        logger.warning(
            "[jacquard_direct] transcript read fell through to Jacquard GCS "
            "for %s — mirror sync hasn't copied this one yet. Normal for "
            "freshly-ingested meetings; suspect the cron if persistent.",
            row.get("provider_transcript_id", "?"),
        )
        body = download_gcs_text(gcs)
        if body is not None:
            return "\n".join(header_lines) + body

    return "\n".join(header_lines) + "_(transcript unavailable)_"


def fetch_meeting_transcripts(
    user_id: str,
    email: str | None,
    is_internal: bool = False,
) -> list[dict[str, str]]:
    """Return up to ``MAX_MEETING_TRANSCRIPTS`` meeting transcripts the user
    participated in (or recorded, as fallback). Shape mirrors
    ``fetchMeetingTranscripts`` in Jacquard's data-gathering.ts.

    Internal-user branch (``is_internal=True``): agents writing content
    FOR a Virio teammate shouldn't pull generic Virio team meetings they
    sat in on (content eng syncs, product demos, other teammates'
    interviews) — those aren't personal content material, they're just
    meetings the person happened to attend. The only transcripts that
    belong in an internal user's workspace are Amphoreus-uploaded rows
    explicitly TAGGED for them via ``calendar_attendees.amphoreus_user_id``
    — i.e. the paste/upload path that content engineers use to drop a
    real Tribbie-captured interview OF that internal user.
    External users (our FOC clients) keep the original participant-join
    behaviour — they should see every call they were on.
    """
    if not user_id:
        return []
    sb = _sb()

    transcript_ids: list[str] = []
    transcript_id_set: set[str] = set()

    if is_internal:
        # Only Amphoreus-tagged uploads for this specific internal user.
        try:
            rows = (
                sb.table("meetings")
                .select("provider_transcript_id")
                .eq("_source", "amphoreus")
                .contains("calendar_attendees", {"amphoreus_user_id": user_id})
                .execute()
                .data
                or []
            )
        except Exception as exc:
            logger.warning(
                "[fetch_meeting_transcripts] internal-user amphoreus lookup failed: %s",
                exc,
            )
            rows = []
        for r in rows:
            pid = r.get("provider_transcript_id")
            if pid and pid not in transcript_id_set:
                transcript_id_set.add(pid)
                transcript_ids.append(pid)
    elif email:
        # External / client FOC: every meeting they were a participant in.
        rows = (
            sb.table("meeting_participants")
            .select("provider_transcript_id")
            .eq("email", email)
            .execute()
            .data
            or []
        )
        for r in rows:
            pid = r.get("provider_transcript_id")
            if pid and pid not in transcript_id_set:
                transcript_id_set.add(pid)
                transcript_ids.append(pid)

    # Client-meeting exclusion + recorded_by fallback are ONLY for
    # external users. The internal-user branch above already scoped to
    # Amphoreus-tagged uploads — running the client-filter here would
    # flag the operator stub (``dev@localhost`` / operator emails that
    # don't match the Virio suffix) and wrongly remove the upload; the
    # ``recorded_by`` fallback would then resurface any Virio-internal
    # meeting the user happened to record. Both paths contradict the
    # "only Amphoreus-tagged uploads for this internal user" contract.
    client_meeting_ids: set[str] | None = None
    if not is_internal and transcript_ids:
        # External FOC: filter out meetings where any participant looks
        # like a bot/internal (currently a no-op but kept symmetric for
        # future asymmetric filtering).
        pass

    meetings: list[dict[str, Any]] = []
    if transcript_ids:
        # Amphoreus-uploaded rows (pastes, Tribbie-dumped transcripts) don't
        # carry ``start_time`` — it's a Jacquard meeting-recorder field.
        # Order by ``created_at`` for the internal-user branch so recent
        # pastes win. For external users, use ``start_time`` but put NULLs
        # FIRST so freshly-pasted uploads surface above the 5-row LIMIT —
        # otherwise Andrew's Stelle run (15+ real Hume calls) silently
        # drops the new interview paste we just added.
        order_col = "created_at" if is_internal else "start_time"
        q = (
            sb.table("meetings")
            .select(_MEETING_COLUMNS)
            .in_("provider_transcript_id", transcript_ids)
        )
        if is_internal:
            q = q.order(order_col, desc=True)
        else:
            # Pastes (NULL start_time) come first; real meetings follow
            # by start_time desc.
            q = q.order(order_col, desc=True, nullsfirst=True)
        meetings = (
            q.limit(MAX_MEETING_TRANSCRIPTS)
            .execute()
            .data
            or []
        )

    # External-user fallback: meetings they recorded themselves. NEVER
    # applied to internal users — they should only see explicitly-tagged
    # uploads. An internal user with zero Amphoreus uploads gets zero
    # transcripts, which is the correct "no personal content yet" signal.
    if not meetings and not is_internal:
        meetings = (
            sb.table("meetings")
            .select(_MEETING_COLUMNS)
            .eq("recorded_by", user_id)
            .order("start_time", desc=True)
            .limit(MAX_MEETING_TRANSCRIPTS)
            .execute()
            .data
            or []
        )

    out: list[dict[str, str]] = []
    for m in meetings:
        # Only keep meetings that have either inline text or a GCS URL —
        # otherwise the file body would just be a stub.
        if not m.get("transcript_text") and not m.get("gcs_transcript_url"):
            continue
        out.append({"filename": _meeting_filename(m), "content": _meeting_content(m)})
    return out


# ---------------------------------------------------------------------------
# Parallel research
# ---------------------------------------------------------------------------

def fetch_parallel_research(company_id: str, user_id: str) -> list[dict[str, str]]:
    """Return company-research + person-research files if present."""
    if not company_id and not user_id:
        return []
    sb = _sb()
    files: list[dict[str, str]] = []

    if company_id:
        rows = (
            sb.table("parallel_research_results")
            .select("output, created_at")
            .eq("company_id", company_id)
            .eq("research_type", "company")
            .is_("error", "null")
            .order("created_at", desc=True)
            .limit(1)
            .execute()
            .data
            or []
        )
        if rows:
            output = rows[0].get("output")
            content = output if isinstance(output, str) else json.dumps(output or {}, indent=2)
            files.append({"filename": "company-research.md", "content": content})

    if user_id:
        rows = (
            sb.table("parallel_research_results")
            .select("output, created_at")
            .eq("user_id", user_id)
            .eq("research_type", "person")
            .is_("error", "null")
            .order("created_at", desc=True)
            .limit(1)
            .execute()
            .data
            or []
        )
        if rows:
            output = rows[0].get("output")
            content = output if isinstance(output, str) else json.dumps(output or {}, indent=2)
            files.append({"filename": "person-research.md", "content": content})

    return files


# ---------------------------------------------------------------------------
# Context files (company-scoped brand docs + auto-generated account.md)
# ---------------------------------------------------------------------------

def fetch_context_files(
    company_id: str,
    user: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Return the context/ directory contents for a user.

    - ``account.md`` — auto-generated {name, company, posts_per_month, slack channels}.
    - Every ``context_files`` row for this company that is either:
        * tagged to ``user.id`` (per-FOC upload), or
        * company-wide (``user_id IS NULL`` — Jacquard-mirrored rows +
          legacy Amphoreus uploads made before per-FOC scoping).
      Content from ``extracted_text`` if present, else downloaded
      from GCS.

    Shared-slug companies (Trimble heather+mark etc.) each see their
    own user-tagged uploads plus the shared pool, never each other's
    teammate-specific docs.
    """
    if not company_id:
        return []
    sb = _sb()

    out: list[dict[str, str]] = []

    # account.md
    if user:
        name = " ".join(filter(None, [user.get("first_name"), user.get("last_name")]))
        slack_rows = (
            sb.table("slack_channels")
            .select("provider_id, name, type")
            .eq("foc_user_id", user.get("id"))
            .execute()
            .data
            or []
        )
        slack_lines = [
            f"Slack channel: {ch.get('provider_id')} ({ch.get('name')})"
            for ch in slack_rows
        ]
        account_lines = [f"# {name}", f"Company: {user.get('company_name', '')}"]
        if user.get("posts_per_month"):
            account_lines.append(f"Posts per month target: {user['posts_per_month']}")
        account_lines.extend(slack_lines)
        out.append({"filename": "account.md", "content": "\n".join(account_lines)})

    # Uploaded context files, filtered to this FOC + company-wide rows.
    query = (
        sb.table("context_files")
        .select("filename, extracted_text, gcs_url")
        .eq("company_id", company_id)
    )
    target_user_id = (user or {}).get("id") if user else None
    if target_user_id:
        query = query.or_(f"user_id.eq.{target_user_id},user_id.is.null")
    files = query.execute().data or []
    for f in files:
        filename = f.get("filename") or "untitled.txt"
        content = f.get("extracted_text")
        if not content and f.get("gcs_url"):
            content = download_gcs_text(f["gcs_url"]) or ""
        out.append({"filename": filename, "content": content or ""})

    return out


# ---------------------------------------------------------------------------
# ICP engagement data
# ---------------------------------------------------------------------------

def _linkedin_username_from_url(url: str | None) -> str | None:
    """Extract 'lukasheuer' from 'https://www.linkedin.com/in/lukasheuer/' etc."""
    if not url:
        return None
    match = re.search(r"/in/([^/?#]+)", url)
    if not match:
        return None
    return match.group(1).strip().lower()


def fetch_icp_data(user: dict[str, Any]) -> dict[str, str]:
    """Return the engagement/ directory as ``{filename: json_content_str}``.

    Files: ``posts.json``, ``reactions.json``, ``comments.json``,
    ``profiles.json``, ``client_info.json``.

    Every blob is JSON-serialized. Callers expect strings and parse themselves.
    Missing data yields empty arrays rather than erroring.

    Column schema matches Jacquard's actual linkedin_posts / linkedin_reactions /
    linkedin_comments / linkedin_profiles tables (real column names, not the
    ones I guessed from Jacquard's workspace-builder reads).
    """
    files: dict[str, str] = {}
    if not user or not user.get("linkedin_url"):
        return files

    sb = _sb()
    user_id = user.get("id")
    linkedin_url = user.get("linkedin_url")
    username = _linkedin_username_from_url(linkedin_url)

    # Posts authored by this user — joined on creator_username.
    # Using select("*") to tolerate Jacquard's evolving schema. The
    # previously-enumerated Amphoreus-side enrichment columns
    # (engagement_score, is_outlier, quality_score, topic_tags,
    # hook_type, format_archetype, is_tofu/mofu/bofu, abm_category,
    # target_persona, hook, tone) don't all exist in current
    # Jacquard and trigger "JSON could not be generated" 400s. Same
    # schema-drift fix we applied to fetch_tasks.
    posts = (
        sb.table("linkedin_posts")
        .select("*")
        .eq("creator_username", username or "")
        .order("posted_at", desc=True)
        .limit(200)
        .execute()
        .data
        or []
    )
    files["posts.json"] = json.dumps(posts, default=str, indent=2)

    # Reactions + comments are keyed by provider_post_urn, not numeric id.
    # Chunked for the same URL-length reason as profiles below — safer
    # in case the 200-post cap is ever raised.
    post_urns = [p.get("provider_urn") for p in posts if p.get("provider_urn")]
    _POST_URN_CHUNK = 100

    def _fetch_chunked_in(table: str, col: str, values: list[str], limit: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i in range(0, len(values), _POST_URN_CHUNK):
            batch = values[i : i + _POST_URN_CHUNK]
            try:
                page = (
                    sb.table(table)
                    .select("*")
                    .in_(col, batch)
                    .limit(limit)
                    .execute()
                    .data
                    or []
                )
            except Exception as e:
                logger.warning(
                    "[jacquard_direct] %s chunk %d-%d failed: %s",
                    table, i, i + len(batch), e,
                )
                continue
            out.extend(page)
        return out

    reactions = _fetch_chunked_in("linkedin_reactions", "provider_post_urn", post_urns, 5000) if post_urns else []
    files["reactions.json"] = json.dumps(reactions, default=str, indent=2)

    comments = _fetch_chunked_in("linkedin_comments", "provider_post_urn", post_urns, 2000) if post_urns else []
    files["comments.json"] = json.dumps(comments, default=str, indent=2)

    # Reactor + commenter profiles — join on provider_urn.
    # Chunked because `.in_()` bakes the entire list into the query
    # string of a single GET, and a popular user's engager set
    # (thousands of URNs, each ~45 chars URL-encoded) blows past
    # Supabase/PostgREST's URL length limit and the server returns
    # "JSON could not be generated" / 400. 100 URNs per chunk keeps
    # each URL well under the limit with room to spare.
    engager_urns = sorted({
        *(r.get("provider_profile_urn") for r in reactions if r.get("provider_profile_urn")),
        *(c.get("provider_profile_urn") for c in comments if c.get("provider_profile_urn")),
    })

    profiles: list[dict[str, Any]] = []
    _PROFILE_CHUNK = 100
    for i in range(0, len(engager_urns), _PROFILE_CHUNK):
        batch = engager_urns[i : i + _PROFILE_CHUNK]
        try:
            page = (
                sb.table("linkedin_profiles")
                .select("*")
                .in_("provider_urn", batch)
                .execute()
                .data
                or []
            )
        except Exception as e:
            # One bad batch shouldn't kill the whole engagement/
            # listing — log and move on. The agent will still get
            # the posts/reactions/comments blobs.
            logger.warning(
                "[jacquard_direct] linkedin_profiles chunk %d-%d failed: %s",
                i, i + len(batch), e,
            )
            continue
        profiles.extend(page)
    files["profiles.json"] = json.dumps(profiles, default=str, indent=2)

    files["client_info.json"] = json.dumps({
        "user_id": user_id,
        "name": " ".join(filter(None, [user.get("first_name"), user.get("last_name")])),
        "email": user.get("email"),
        "linkedin_url": linkedin_url,
        "linkedin_username": username,
        "company_name": user.get("company_name"),
        "is_internal": user.get("is_internal"),
        "n_posts_tracked": len(posts),
        "n_reactions_tracked": len(reactions),
        "n_comments_tracked": len(comments),
        "n_unique_engagers": len(engager_urns),
    }, default=str, indent=2)

    return files


# ---------------------------------------------------------------------------
# ICP report (latest)
# ---------------------------------------------------------------------------

def fetch_latest_icp_report(company_id: str, user_id: str) -> dict[str, str] | None:
    """Return the most recent ICP report as ``{filename, content}`` or None.

    Real schema: ``reports`` table has {id, company_id, user_id, run_id,
    report_type, result_json, pdf_gcs_url, csv_gcs_url, title, summary,
    status, created_at, completed_at}. We filter to report_type='icp' and
    status='completed', grab the most recent, serialize result_json.
    """
    if not company_id or not user_id:
        return None
    sb = _sb()
    try:
        rows = (
            sb.table("reports")
            .select("id, report_type, result_json, title, summary, status, completed_at")
            .eq("company_id", company_id)
            .eq("user_id", user_id)
            .eq("report_type", "icp")
            .eq("status", "completed")
            .order("completed_at", desc=True)
            .limit(1)
            .execute()
            .data
            or []
        )
    except Exception as exc:
        logger.debug("[jacquard_direct] fetch_latest_icp_report: %s", exc)
        return None
    if not rows:
        return None
    row = rows[0]
    body = row.get("result_json")
    if isinstance(body, (dict, list)):
        body = json.dumps(body, default=str, indent=2)
    return {
        "filename": f"icp-report-{(row.get('id') or '')[:8]}.json",
        "content": body or "",
    }


# ---------------------------------------------------------------------------
# Tone references
# ---------------------------------------------------------------------------

def fetch_tone_references(user_id: str) -> list[dict[str, str]]:
    """Per-user style/voice exemplars.

    Real schema: tone_references has {id, user_id, source_type, url, raw_text,
    note, preferred, calibration_pair}. No filename column — we synthesize one.
    """
    if not user_id:
        return []
    sb = _sb()
    rows = (
        sb.table("tone_references")
        .select("id, source_type, url, raw_text, note, preferred, created_at")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .limit(50)
        .execute()
        .data
        or []
    )
    out: list[dict[str, str]] = []
    for i, r in enumerate(rows, 1):
        source = r.get("source_type") or "tone"
        marker = "preferred" if r.get("preferred") else source
        filename = f"{i:02d}-{marker}-{(r.get('id') or '')[:8]}.md"
        lines = [f"# Tone reference {i}: {marker}"]
        if r.get("url"):
            lines.append(f"_source_url: {r['url']}_")
        if r.get("note"):
            lines.append(f"\n**Note:** {r['note']}")
        lines.append("")
        lines.append(r.get("raw_text") or "")
        out.append({"filename": filename, "content": "\n".join(lines)})
    return out


# ---------------------------------------------------------------------------
# Draft edit history  (feedback signal)
# ---------------------------------------------------------------------------

def fetch_edit_history(user_id: str, limit: int = 50) -> list[dict[str, Any]]:
    """Return published drafts with their earliest snapshot + final content +
    operator comments, rendered into markdown. Mirrors the ``edits/`` mount
    in Jacquard's workspace-builder (the feedback signal Stelle reads to
    learn how operators revise her output).
    """
    if not user_id:
        return []
    sb = _sb()
    drafts = (
        sb.table("drafts")
        .select("id, title, content, created_at, updated_at")
        .eq("user_id", user_id)
        .eq("status", "published")
        .order("updated_at", desc=True)
        .limit(limit)
        .execute()
        .data
        or []
    )

    out: list[dict[str, Any]] = []
    for d in drafts:
        draft_id = d.get("id")
        snaps = (
            sb.table("draft_snapshots")
            .select("content_preview, created_at, edit_count, word_count_delta")
            .eq("draft_id", draft_id)
            .order("created_at", desc=False)
            .limit(50)
            .execute()
            .data
            or []
        )
        comments = (
            sb.table("draft_comments")
            .select(
                "id, user_id, selection_start, selection_end, selected_text, "
                "content, resolved, parent_comment_id, created_at"
            )
            .eq("draft_id", draft_id)
            .order("created_at", desc=False)
            .limit(200)
            .execute()
            .data
            or []
        )
        first_snap = snaps[0].get("content_preview") if snaps else ""
        date_str = (d.get("updated_at") or d.get("created_at") or "")[:10]
        title = d.get("title") or "untitled"
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "untitled"
        filename = f"{date_str}-{slug}-{draft_id}.md"

        lines: list[str] = [
            f"# {title}",
            "",
            f"_draft_id: {draft_id}_",
            f"_published: {d.get('updated_at')}_",
            "",
            "## Original (earliest snapshot)",
            "",
            first_snap or "_(no snapshot recorded)_",
            "",
            "## Final (published)",
            "",
            d.get("content") or "",
            "",
            "## Review comments",
            "",
        ]
        if not comments:
            lines.append("_No operator comments on this draft._")
        else:
            for c in comments:
                author_id = c.get("user_id") or "unknown"
                when = c.get("created_at")
                sel = (c.get("selected_text") or "")[:80]
                resolved = " _(resolved)_" if c.get("resolved") else ""
                header = f"- {author_id} @ {when}{resolved}"
                if sel:
                    header += f' — inline on "{sel}"'
                lines.append(header)
                body = (c.get("content") or "").split("\n")
                lines.extend(f"    {bl}" for bl in body)
                lines.append("")

        out.append({"filename": filename, "content": "\n".join(lines)})
    return out


# ---------------------------------------------------------------------------
# Published posts
# ---------------------------------------------------------------------------

def build_post_history_digest(user: dict[str, Any], top_n: int = 10) -> str:
    """Render the client's top-N posts by reactions as a single markdown
    file — Stelle's primary "what works for this audience" signal.

    Replaces the old memory/<company>/post-history.md that used to come
    from ruan_mei's scored observations. Same semantic: the best-performing
    past posts, with full text + raw engagement numbers + per-reaction
    breakdown, so Stelle can learn patterns from evidence without us
    pre-digesting into categorical tags.
    """
    if not user or not user.get("linkedin_url"):
        return (
            "# Post history\n\n"
            "(no LinkedIn URL configured for this user — engagement data unavailable)\n"
        )
    sb = _sb()
    username = _linkedin_username_from_url(user.get("linkedin_url"))
    if not username:
        return "# Post history\n\n(could not parse username from linkedin_url)\n"

    try:
        # select("*") — Jacquard's schema evolves independently and the
        # old narrow select (hook/engagement_score/topic_tags/hook_type/
        # format_archetype etc. — Amphoreus-side enrichment columns) 400s
        # when any one is missing. Code below defensively `.get()`s every
        # field so extra columns are harmless.
        posts = (
            sb.table("linkedin_posts")
            .select("*")
            .eq("creator_username", username)
            .order("total_reactions", desc=True)
            .limit(top_n)
            .execute()
            .data
            or []
        )
    except Exception as exc:
        logger.warning("[jacquard_direct] build_post_history_digest failed: %s", exc)
        return f"# Post history\n\n(fetch failed: {exc})\n"

    if not posts:
        return "# Post history\n\n(no scored posts for this user yet)\n"

    name = " ".join(filter(None, [user.get("first_name"), user.get("last_name")])) or username

    lines: list[str] = []
    lines.append(f"# Post history — {name} — top {len(posts)} performers")
    lines.append("")
    lines.append(
        f"These are the {len(posts)} highest-reacted posts from this user's "
        f"LinkedIn history, sorted by total_reactions. Use them to learn what "
        f"structures, topics, and tones land with this audience. Full text is "
        f"included — NOT a summary — so you can see what actually worked."
    )
    lines.append("")
    lines.append("Per-reaction breakdown: `like / love / support / insight / celebrate / funny`.")
    lines.append("")

    for i, p in enumerate(posts, 1):
        posted = (p.get("posted_at") or "")[:10]
        reacts = p.get("total_reactions") or 0
        comms = p.get("total_comments") or 0
        reps = p.get("total_reposts") or 0
        breakdown = (
            f"{p.get('like_reactions') or 0}/"
            f"{p.get('love_reactions') or 0}/"
            f"{p.get('support_reactions') or 0}/"
            f"{p.get('insight_reactions') or 0}/"
            f"{p.get('celebrate_reactions') or 0}/"
            f"{p.get('funny_reactions') or 0}"
        )
        outlier_mark = " 🔥 OUTLIER" if p.get("is_outlier") else ""
        eng_score = p.get("engagement_score")

        lines.append(f"## {i}. {reacts} reactions · {comms} comments · {reps} reposts · {posted}{outlier_mark}")
        lines.append("")
        lines.append(f"- reaction breakdown: `{breakdown}`")
        if eng_score is not None:
            lines.append(f"- engagement_score (Jacquard): `{eng_score}`")
        tags = p.get("topic_tags") or []
        if tags:
            lines.append(f"- topic_tags: `{tags}`")
        ht = p.get("hook_type")
        fa = p.get("format_archetype")
        if ht or fa:
            lines.append(f"- hook_type: `{ht}` · format: `{fa}`")
        if p.get("post_url"):
            lines.append(f"- link: {p['post_url']}")
        lines.append("")
        lines.append("```")
        lines.append(p.get("post_text") or "")
        lines.append("```")
        lines.append("")

    return "\n".join(lines)


def fetch_profile_md(user: dict[str, Any]) -> str | None:
    """Render the user's LinkedIn profile as markdown.

    Replaces the old memory/<company>/profile.md (which came from APImaestro).
    Source: linkedin_profiles row matched by username.
    """
    username = _linkedin_username_from_url(user.get("linkedin_url"))
    if not username:
        return None
    sb = _sb()
    try:
        # select("*") — schema drift protection. See
        # build_post_history_digest for the same reasoning. The renderer
        # below reads every field with ``.get()`` so absent columns are
        # a non-event.
        rows = (
            sb.table("linkedin_profiles")
            .select("*")
            .eq("username", username)
            .limit(1)
            .execute()
            .data
            or []
        )
    except Exception as exc:
        logger.debug("[jacquard_direct] fetch_profile_md: %s", exc)
        return None
    if not rows:
        return None
    p = rows[0]
    name = " ".join(filter(None, [p.get("first_name"), p.get("last_name")])) or username

    lines: list[str] = [
        f"# {name}",
        "",
        f"_username: {p.get('username')}_",
        f"_last_updated: {p.get('last_updated_at')}_",
        "",
    ]
    if p.get("headline"):
        lines.extend(["## Headline", "", p["headline"], ""])
    if p.get("location_full"):
        lines.extend(["## Location", "", p["location_full"], ""])
    counts = []
    if p.get("follower_count") is not None:
        counts.append(f"followers: {p['follower_count']}")
    if p.get("connection_count") is not None:
        counts.append(f"connections: {p['connection_count']}")
    if p.get("total_posts") is not None:
        counts.append(f"total posts: {p['total_posts']}")
    if counts:
        lines.extend(["## Counts", "", " · ".join(counts), ""])
    if p.get("about"):
        lines.extend(["## About", "", p["about"], ""])
    if p.get("positions_text"):
        lines.extend(["## Positions", "", p["positions_text"], ""])
    if p.get("skills"):
        lines.extend(["## Skills", "", json.dumps(p["skills"], indent=2), ""])
    return "\n".join(lines)


def fetch_published_posts(user_id: str, limit: int = 100) -> list[dict[str, str]]:
    """Posts the user has published on LinkedIn. Status-filtered drafts table."""
    if not user_id:
        return []
    sb = _sb()
    rows = (
        sb.table("drafts")
        .select("id, title, content, scheduled_date, updated_at")
        .eq("user_id", user_id)
        .eq("status", "published")
        .order("updated_at", desc=True)
        .limit(limit)
        .execute()
        .data
        or []
    )
    out: list[dict[str, str]] = []
    for d in rows:
        draft_id = d.get("id")
        title = d.get("title") or "untitled"
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "untitled"
        filename = f"{(d.get('scheduled_date') or d.get('updated_at') or '')[:10]}-{slug}-{draft_id}.md"
        out.append({
            "filename": filename,
            "content": f"# {title}\n\n{d.get('content') or ''}",
        })
    return out


# ---------------------------------------------------------------------------
# Trigger log + company events  (conversation history replay)
# ---------------------------------------------------------------------------

def fetch_trigger_log(company_id: str, limit: int = 500) -> str:
    """Return ``trigger_log`` + ``company_events`` for this company merged
    chronologically, as newline-delimited JSON (matches Jacquard's
    ``conversations/trigger-log.jsonl`` mount).
    """
    if not company_id:
        return ""
    sb = _sb()
    trigger = (
        sb.table("trigger_log")
        .select("*")
        .eq("company_id", company_id)
        .order("created_at", desc=False)
        .limit(limit)
        .execute()
        .data
        or []
    )
    events = (
        sb.table("company_events")
        .select("*")
        .eq("company_id", company_id)
        .order("created_at", desc=False)
        .limit(limit)
        .execute()
        .data
        or []
    )
    merged = sorted(
        trigger + events,
        key=lambda r: r.get("created_at") or "",
    )
    return "\n".join(json.dumps(r, default=str) for r in merged)


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

def fetch_tasks(company_id: str, limit: int = 50) -> list[dict[str, Any]]:
    """Open review tasks for a company — what the CE queue is currently chewing.

    Uses ``select("*")`` rather than a column allowlist because Jacquard's
    tasks schema has evolved (no ``resolved_at`` column; added ``title``,
    ``detail``, ``priority``, ``entity_type``, ``entity_id``). Matching
    Jacquard's own ``services/tasks.ts::getPendingTasks`` which does the
    same thing keeps us schema-forward-compatible.
    """
    if not company_id:
        return []
    sb = _sb()
    rows = (
        sb.table("tasks")
        .select("*")
        .eq("company_id", company_id)
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
        .data
        or []
    )
    return rows



# ---------------------------------------------------------------------------
# Workspace population — used by CLI mode, where Claude CLI's native
# filesystem tools read local disk instead of going through
# ``database_client``. We pre-fetch everything into a local directory
# laid out the way the DATABASE_DIRECTIVES prompt describes so Stelle sees
# the same paths whether she's running direct-API or CLI.
# ---------------------------------------------------------------------------


def _write_files(base: "Path", items: list[dict[str, str]]) -> int:
    """Write each {filename, content} into base. Returns count written."""
    from pathlib import Path as _P
    base = _P(base)
    if not items:
        return 0
    base.mkdir(parents=True, exist_ok=True)
    n = 0
    for item in items:
        name = (item.get("filename") or "").strip()
        content = item.get("content") or ""
        if not name:
            continue
        # Filesystem-safe: strip any path separators from the source
        # filename per defensive input handling.
        safe = name.replace("/", "_").replace("\\", "_")
        (base / safe).write_text(content, encoding="utf-8")
        n += 1
    return n


def populate_lineage_workspace(
    root: "Path",
    company_id: str,
    target_user_slug: str | None = None,
) -> dict[str, int]:
    """Pre-populate ``root`` with Jacquard's workspace data so a CLI-mode
    Stelle can read it via Claude CLI's native filesystem tools.

    Layout matches Jacquard's workspace-builder.ts mounts so Stelle's
    database-mode prompt directives work unchanged:

        {user-slug}/transcripts/*.md
        {user-slug}/research/*.md
        {user-slug}/engagement/*.json
        {user-slug}/context/*.md
        {user-slug}/reports/*.json
        {user-slug}/edits/*.md
        {user-slug}/tone/*.md
        {user-slug}/posts/published/*.md
        conversations/trigger-log.jsonl

    Args:
        root: workspace directory. Created if missing.
        company_id: Jacquard ``user_companies.id`` UUID.
        target_user_slug: if provided, only that user's subtree is
            populated (USER-TARGETED mode). Otherwise all FOC users of
            the company are populated (COMPANY-WIDE mode).

    Returns: dict of per-mount file counts for logging/debugging.
    """
    from pathlib import Path as _P
    root = _P(root)
    root.mkdir(parents=True, exist_ok=True)

    users = list_foc_users(company_id)
    if target_user_slug:
        users = [u for u in users if u.get("slug") == target_user_slug]
    if not users:
        raise RuntimeError(
            f"No FOC users found for company_id={company_id} "
            f"(target_slug={target_user_slug!r})"
        )

    counts: dict[str, int] = {}

    def _safe(key: str, fn, *a, **kw):
        """Run a fetcher; on any failure, log + return empty. Keeps a
        schema drift or permissions issue in ONE mount from poisoning
        the whole workspace."""
        try:
            return fn(*a, **kw)
        except Exception as exc:
            logger.warning("[populate_lineage_workspace] %s failed: %s", key, exc)
            counts[key] = 0
            return None

    for user in users:
        slug = user.get("slug") or "unknown"
        user_root = root / slug
        is_internal = bool(user.get("is_internal"))

        # Transcripts — the big one, GCS-backed. Already scoped for
        # internal users inside fetch_meeting_transcripts (returns only
        # Amphoreus-tagged uploads for is_internal=True).
        items = _safe(
            f"{slug}/transcripts",
            fetch_meeting_transcripts,
            user.get("id", ""),
            user.get("email"),
            is_internal,
        )
        counts[f"{slug}/transcripts"] = _write_files(user_root / "transcripts", items or [])

        # Research — Jacquard "parallel_research" rows are CLIENT
        # company/person dossiers (e.g. research on Hume for Andrew).
        # They describe the company we're writing FOR, which makes them
        # irrelevant for internal users (we're not ghostwriting Virio
        # for a Virio client). Skip to avoid leaking bogus context into
        # Stelle's prompt — she'd try to fit "Virio" into a
        # parallel_research frame that was written for a completely
        # different account.
        if not is_internal:
            items = _safe(
                f"{slug}/research",
                fetch_parallel_research, company_id, user.get("id", ""),
            )
            counts[f"{slug}/research"] = _write_files(user_root / "research", items or [])
        else:
            counts[f"{slug}/research"] = 0

        # Context (account.md + uploaded brand docs). Safe for internal
        # users — fetch_context_files returns context scoped to the
        # user's own company (which for internal users IS Virio).
        items = _safe(
            f"{slug}/context",
            fetch_context_files, company_id, user,
        )
        counts[f"{slug}/context"] = _write_files(user_root / "context", items or [])

        # Engagement — ICP-analysis rollups over engager profiles. The
        # ICP scoring pipeline runs only on Jacquard-client workflows;
        # internal users have no ICP data. Skip.
        if not is_internal:
            eng_files = _safe(f"{slug}/engagement", fetch_icp_data, user) or {}
            if eng_files:
                eng_dir = user_root / "engagement"
                eng_dir.mkdir(parents=True, exist_ok=True)
                for fname, content in eng_files.items():
                    (eng_dir / fname).write_text(content, encoding="utf-8")
                counts[f"{slug}/engagement"] = len(eng_files)
            else:
                counts.setdefault(f"{slug}/engagement", 0)
        else:
            counts[f"{slug}/engagement"] = 0

        # Latest ICP report — same rationale as Engagement: no ICP
        # report exists for internal users.
        if not is_internal:
            report = _safe(
                f"{slug}/reports", fetch_latest_icp_report, company_id, user.get("id", ""),
            )
            if report:
                rpt_dir = user_root / "reports"
                rpt_dir.mkdir(parents=True, exist_ok=True)
                (rpt_dir / report["filename"]).write_text(report["content"], encoding="utf-8")
                counts[f"{slug}/reports"] = 1
            else:
                counts.setdefault(f"{slug}/reports", 0)
        else:
            counts[f"{slug}/reports"] = 0

        # Tone references
        items = _safe(
            f"{slug}/tone", fetch_tone_references, user.get("id", ""),
        )
        counts[f"{slug}/tone"] = _write_files(user_root / "tone", items or [])

        # Edit history (feedback signal)
        items = _safe(
            f"{slug}/edits", fetch_edit_history, user.get("id", ""), limit=50,
        )
        counts[f"{slug}/edits"] = _write_files(user_root / "edits", items or [])

        # Published posts
        items = _safe(
            f"{slug}/posts/published", fetch_published_posts, user.get("id", ""), limit=100,
        )
        counts[f"{slug}/posts/published"] = _write_files(
            user_root / "posts" / "published", items or [],
        )

        # post-history.md — top-N performers with full text + engagement.
        # This is Stelle's critical "what works for this audience" signal.
        digest = _safe(f"{slug}/post-history.md", build_post_history_digest, user, top_n=10)
        if digest:
            (user_root / "post-history.md").write_text(digest, encoding="utf-8")
            counts[f"{slug}/post-history.md"] = 1

        # profile.md — LinkedIn profile rendered as markdown.
        prof = _safe(f"{slug}/profile.md", fetch_profile_md, user)
        if prof:
            (user_root / "profile.md").write_text(prof, encoding="utf-8")
            counts[f"{slug}/profile.md"] = 1

    # Shared: trigger log
    conv_dir = root / "conversations"
    conv_dir.mkdir(parents=True, exist_ok=True)
    trigger_log = fetch_trigger_log(company_id)
    (conv_dir / "trigger-log.jsonl").write_text(trigger_log, encoding="utf-8")
    # One file, regardless of how many JSONL rows it contains. Using
    # ``splitlines()`` here would double-count (Virio had a 1000-row
    # trigger log that inflated the "N files loaded" metric by ~1000×),
    # making the log scary for no reason — the caller does
    # ``sum(counts.values())`` to report a total.
    counts["conversations/trigger-log.jsonl"] = 1

    return counts
