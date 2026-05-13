"""Mirror API — on-demand Jacquard→Amphoreus sync + transcript upload/list.

Surfaces:

  POST /api/mirror/sync                — trigger a full sync (admin-only)
  POST /api/mirror/sync?company=X      — scope to one company
  GET  /api/mirror/sync-runs           — recent sync run history
  POST /api/mirror/transcripts         — operator uploads a new transcript
                                         (multipart; body → Supabase
                                         Storage, row → mirror
                                         ``meetings`` with
                                         ``_source='amphoreus'``)
  POST /api/mirror/transcripts/paste   — operator pastes raw text; stored
                                         the same way as an upload.
  GET  /api/mirror/transcripts         — list all transcripts visible for
                                         a company. Merges Jacquard-
                                         sourced rows (via the
                                         meetings → participants → users
                                         join) with Amphoreus-sourced
                                         uploads (via the
                                         ``calendar_attendees`` blob).

All endpoints are scoped to admins (checked via the ACL). Writes land
in the Amphoreus mirror only, preserving the one-way sync contract
(Jacquard source → Amphoreus mirror).

The read paths (Stelle/Cyrene/Irontomb/Castorice/Tribbie) are still
wired to Jacquard directly. That switch is a follow-up.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/mirror", tags=["mirror"])


# ---------------------------------------------------------------------------
# Auth helper
# ---------------------------------------------------------------------------

def _require_admin(request: Request) -> str:
    """Return the authed admin email or 403. Uses the same ACL wiring the
    rest of the backend uses."""
    user = getattr(request.state, "user", None)
    is_admin = bool(getattr(request.state, "user_is_admin", False))
    if user is None:
        # Dev bypass — nothing to enforce
        return "dev@local"
    if not is_admin:
        raise HTTPException(status_code=403, detail="admin-only")
    return user.email


# ---------------------------------------------------------------------------
# POST /api/mirror/sync
# ---------------------------------------------------------------------------

@router.post("/sync")
async def trigger_sync(request: Request, company: str | None = None):
    """Trigger an on-demand sync. Returns immediately; sync runs in the
    background. Check progress at ``GET /api/mirror/sync-runs``.

    Query params:
        company (optional): UUID to scope the sync to one company.
                            Omit to sync everything.
    """
    email = _require_admin(request)

    # Resolve company identifier (accept slug or UUID) using the same
    # canonicalizer the Posts tab uses.
    scope_company_id: Optional[str] = None
    if company:
        from backend.src.lib.company_resolver import resolve_with_fallback
        scope_company_id = resolve_with_fallback(company)

    loop = asyncio.get_running_loop()

    def _go():
        from backend.src.services.jacquard_mirror_sync import run_sync
        return run_sync(
            kind="on_demand",
            scope_company_id=scope_company_id,
            triggered_by=email,
        )

    # Fire and forget — caller polls /sync-runs for status.
    asyncio.create_task(loop.run_in_executor(None, _go))
    return {
        "status": "started",
        "scope": scope_company_id or "global",
        "triggered_by": email,
    }


@router.get("/sync-runs")
async def list_sync_runs(request: Request, limit: int = 20):
    """Recent sync runs ordered by started_at desc."""
    _require_admin(request)
    from backend.src.db.amphoreus_supabase import _get_client
    sb = _get_client()
    if sb is None:
        return {"runs": [], "error": "amphoreus supabase not configured"}
    resp = (
        sb.table("sync_runs")
          .select("*")
          .order("started_at", desc=True)
          .limit(max(1, min(limit, 200)))
          .execute()
    )
    return {"runs": resp.data or []}


# ---------------------------------------------------------------------------
# POST /api/mirror/transcripts — operator upload
# ---------------------------------------------------------------------------

_ALLOWED_CONTENT_TYPES = {
    "text/plain", "text/markdown", "text/x-markdown",
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",  # .docx
    "application/msword",                                                       # .doc
    "audio/mpeg", "audio/wav", "audio/mp4", "audio/x-m4a",
    "video/mp4", "video/quicktime",
    "application/octet-stream",  # catch-all — operators sometimes upload raw
}

_MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB; Supabase Storage Pro supports far more


# Content types we know how to extract inline transcript_text from. Anything
# else (audio/video/unknown binary) is uploaded blob-only; the body stays in
# Storage and only becomes readable once a transcription step runs.
_TEXT_CONTENT_TYPES = frozenset({
    "text/plain",
    "text/markdown",
    "text/x-markdown",
    "text/vtt",
    "text/srt",
    "application/x-subrip",
    "application/json",
    "application/octet-stream",   # we still try UTF-8 decode as a best effort
})

# Extensions that strongly imply text even when the browser sends a generic
# content-type (Chrome often uploads .md as application/octet-stream).
_TEXT_EXTENSIONS = frozenset({
    ".txt", ".md", ".markdown", ".vtt", ".srt", ".json", ".csv", ".log",
})

# Cap on how much extracted text we inline into ``meetings.transcript_text``.
# Postgres ``text`` has no hard limit, but oversized rows make PostgREST calls
# slow. 5 MB is roughly a 3-hour Zoom transcript; anything bigger stays blob-only.
_MAX_INLINE_TEXT_BYTES = 5 * 1024 * 1024


def _extract_transcript_text(body: bytes, content_type: str, filename: str) -> str | None:
    """Best-effort inline-text extraction for an Amphoreus upload.

    Returns the decoded/extracted UTF-8 string on success, or ``None`` if the
    payload is binary we don't know how to read (audio/video/unknown blob).
    Callers write the return value into ``meetings.transcript_text`` so readers
    that don't know about our Supabase Storage path still see the transcript
    inline — matching Jacquard's ``transcript_text``-or-``gcs_transcript_url``
    contract.

    Strategies:
      * ``application/pdf`` → extract page text via pypdf.
      * Known text content types or known text file extensions → decode as UTF-8.
      * Anything else → ``None`` (audio/video stays blob-only).

    Never raises — extraction failures log and return None so the upload still
    succeeds even if this best-effort decode trips on a malformed file.
    """
    ct = (content_type or "").lower()
    ext = _extension_of(filename)

    if ct == "application/pdf" or ext == ".pdf":
        try:
            import io as _io
            import pypdf  # type: ignore[import-not-found]
            reader = pypdf.PdfReader(_io.BytesIO(body))
            pages = []
            for p in reader.pages:
                try:
                    pages.append(p.extract_text() or "")
                except Exception:
                    pages.append("")
            text = "\n\n".join(pages).strip()
            return text or None
        except Exception:
            logger.exception("[mirror/transcripts] pdf extract failed (%s)", filename)
            return None

    if ct in _TEXT_CONTENT_TYPES or ct.startswith("text/") or ext in _TEXT_EXTENSIONS:
        try:
            text = body.decode("utf-8", errors="replace").strip()
            return text or None
        except Exception:
            logger.exception("[mirror/transcripts] utf-8 decode failed (%s)", filename)
            return None

    # Images → Claude Haiku multimodal description, stored as text so
    # downstream agents can reason about the image content without
    # needing a per-inference multimodal path. Failure falls through to
    # return None, same as audio/video — the blob is still saved to
    # Storage, just invisible to text-only readers.
    if ct.startswith("image/"):
        try:
            from backend.src.services.image_describer import (
                describe_image,
                is_image_content_type,
            )
            if is_image_content_type(ct):
                description = describe_image(body, ct, filename=filename)
                if description:
                    # Marker line so operators / audit logs can see at
                    # a glance this row's text came from the describer
                    # rather than from actual OCR or user-written content.
                    return (
                        "[image: AI-generated description of the uploaded "
                        f"image, model=claude-haiku]\n\n{description}"
                    )
        except Exception:
            logger.exception(
                "[mirror/transcripts] image describe failed (%s, %s)",
                filename, content_type,
            )

    return None


def _extension_of(name: str) -> str:
    """Lowercase extension (with leading dot) or empty."""
    idx = name.rfind(".")
    return name[idx:].lower() if idx >= 0 else ""


# ---------------------------------------------------------------------------
# Shared helper — insert an Amphoreus-owned transcript
# ---------------------------------------------------------------------------

def _insert_amphoreus_transcript(
    sb: Any,
    *,
    company_uuid: str,
    user_email: str,
    description: str,
    body: bytes,
    filename: str,
    content_type: str,
    user_id: str | None = None,
    meeting_subtype: str | None = None,
) -> dict[str, Any]:
    """Write a new Amphoreus-sourced transcript to Storage + ``meetings``.

    Shared by both the multipart upload path and the paste-text path so
    the two flows stay byte-identical at the Supabase row level. Returns
    the response payload the API hands back to callers.

    Layout:
      * file body       → Supabase Storage bucket ``transcripts``,
                          path ``amphoreus/{meeting_id}/{filename}``
      * metadata row    → ``meetings`` with ``_source='amphoreus'``
      * stub participant → ``meeting_participants`` so joins work

    ``calendar_attendees`` (jsonb) is our free-form escape hatch for
    fields ``meetings`` doesn't have columns for:
      - amphoreus_description   (operator-supplied label)
      - amphoreus_filename      (original filename)
      - amphoreus_content_type
      - amphoreus_company_id    (direct company lookup; Jacquard rows
                                 join through participants→users)
      - amphoreus_user_id       (optional: FOC user the upload is about)
      - amphoreus_uploaded_by   (operator email; shown in the UI)
    """
    meeting_id = f"amphoreus-{uuid.uuid4()}"
    bucket_name = "transcripts"
    safe_name = (filename or "upload.bin").replace("/", "_")[:200]
    storage_path = f"amphoreus/{meeting_id}/{safe_name}"

    try:
        sb.storage.from_(bucket_name).upload(
            path=storage_path,
            file=body,
            file_options={"content-type": content_type, "upsert": "true"},
        )
    except Exception as exc:
        logger.exception("[mirror/transcripts] storage upload failed")
        raise HTTPException(status_code=500, detail=f"storage upload failed: {exc}")

    now_iso = datetime.now(timezone.utc).isoformat()

    # Best-effort inline text extraction so readers that only know the
    # Jacquard contract (transcript_text OR gcs_transcript_url) still get
    # the body. Large decoded payloads stay blob-only in Storage.
    extracted = _extract_transcript_text(body, content_type, safe_name)
    inline_text: str | None = None
    if extracted is not None:
        encoded_len = len(extracted.encode("utf-8"))
        if encoded_len <= _MAX_INLINE_TEXT_BYTES:
            inline_text = extracted
        else:
            logger.info(
                "[mirror/transcripts] extracted text %d bytes exceeds inline cap; "
                "keeping blob-only for %s",
                encoded_len, safe_name,
            )

    metadata_blob: dict[str, Any] = {
        "amphoreus_description":   description,
        "amphoreus_filename":      safe_name,
        "amphoreus_content_type":  content_type,
        "amphoreus_company_id":    company_uuid,
        "amphoreus_uploaded_by":   user_email,
        "amphoreus_has_inline":    inline_text is not None,
    }
    if user_id:
        metadata_blob["amphoreus_user_id"] = user_id
    # meeting_subtype distinguishes high-signal interviews from lower-
    # signal syncs for downstream consumers (Stelle preferring
    # interviews when context is tight; operators scanning the
    # Transcripts tab at a glance). Set only when the caller opts in;
    # absent on generic uploads.
    if meeting_subtype:
        metadata_blob["amphoreus_meeting_subtype"] = meeting_subtype

    row: dict[str, Any] = {
        "provider_transcript_id": meeting_id,
        "name":                   safe_name or (description[:80] if description else "Upload"),
        "transcript_text":        inline_text,  # None for audio/video/unextractable
        "gcs_transcript_url":     None,         # body lives in our Storage, not GCS
        "calendar_attendees":     metadata_blob,
        "created_at":             now_iso,
        "updated_at":             now_iso,
        "_source":                "amphoreus",
        "_storage_path":          f"{bucket_name}/{storage_path}",
    }

    try:
        sb.table("meetings").insert(row).execute()
    except Exception as exc:
        # Best-effort rollback — drop the file we just uploaded.
        try:
            sb.storage.from_(bucket_name).remove([storage_path])
        except Exception:
            pass
        logger.exception("[mirror/transcripts] meetings insert failed")
        raise HTTPException(status_code=500, detail=f"meetings insert failed: {exc}")

    # Stub participant rows so participant-joined queries (including
    # ``jacquard_direct.fetch_meeting_transcripts`` + the Jacquard-side
    # list query in GET /transcripts) surface this transcript.
    #
    # We insert up to TWO rows:
    #   1. ``operator`` — the user who uploaded (for audit).
    #   2. ``target`` — when ``user_id`` is set, the FOC user this
    #      transcript is ABOUT. Without this, Stelle runs for that FOC
    #      query ``meeting_participants.email = <foc_email>`` and miss
    #      the row entirely (the operator's email isn't the FOC's). This
    #      was the "paste is invisible to Stelle" bug.
    participant_rows: list[dict[str, Any]] = [
        {
            "provider_transcript_id": meeting_id,
            "name":                   "operator",
            "email":                  user_email,
            "invite_response":        None,
            "was_diarized":           False,
            "created_at":             now_iso,
            "_source":                "amphoreus",
        }
    ]
    if user_id:
        try:
            _u = (
                sb.table("users")
                  .select("email")
                  .eq("id", user_id)
                  .limit(1)
                  .execute()
                  .data
                or []
            )
            target_email = (_u[0].get("email") if _u else "") or ""
            if target_email and target_email.strip().lower() != (user_email or "").strip().lower():
                participant_rows.append({
                    "provider_transcript_id": meeting_id,
                    "name":                   "target",
                    "email":                  target_email,
                    "invite_response":        None,
                    "was_diarized":           False,
                    "created_at":             now_iso,
                    "_source":                "amphoreus",
                })
        except Exception:
            logger.debug(
                "[mirror/transcripts] target-email lookup failed (non-fatal)",
                exc_info=True,
            )
    try:
        sb.table("meeting_participants").insert(participant_rows).execute()
    except Exception:
        logger.debug(
            "[mirror/transcripts] participant stub insert failed (non-fatal)",
            exc_info=True,
        )

    logger.info(
        "[mirror/transcripts] inserted meeting_id=%s company=%s by=%s size=%d path=%s",
        meeting_id, company_uuid, user_email, len(body), storage_path,
    )

    return {
        "id":           meeting_id,
        "company_id":   company_uuid,
        "storage_path": f"{bucket_name}/{storage_path}",
        "size_bytes":   len(body),
        "filename":     safe_name,
        "description":  description,
        "source":       "amphoreus",
    }


def _get_configured_sb() -> Any:
    """Return the Amphoreus Supabase client or raise 503."""
    from backend.src.db.amphoreus_supabase import _get_client, is_configured
    if not is_configured():
        raise HTTPException(status_code=503, detail="Amphoreus Supabase not configured")
    sb = _get_client()
    if sb is None:
        raise HTTPException(status_code=503, detail="Amphoreus Supabase client unavailable")
    return sb


# ---------------------------------------------------------------------------
# Context-file insert — sibling of _insert_amphoreus_transcript.
# Routes uploads that aren't actually calls (articles, briefings, notes)
# into Jacquard's ``context_files`` table so Stelle sees them under
# ``<slug>/context/`` instead of in ``<slug>/transcripts/``. Stops the
# transcript-shaped reader from choking on non-dialogue content.
# ---------------------------------------------------------------------------

_CONTEXT_KINDS = {"article", "briefing", "notes"}
_TRANSCRIPT_KINDS = {"transcript", "call"}
_ALL_UPLOAD_KINDS = _CONTEXT_KINDS | _TRANSCRIPT_KINDS


def _insert_amphoreus_context_file(
    sb: Any,
    *,
    company_uuid: str,
    user_email: str,
    description: str,
    body: bytes,
    filename: str,
    content_type: str,
    kind: str,
    user_id: str | None = None,
) -> dict[str, Any]:
    """Write a non-transcript upload into ``context_files`` with
    ``_source='amphoreus'``. Body lives in Supabase Storage (bucket
    ``transcripts``, path ``amphoreus-context/{row_id}/{filename}`` —
    we re-use the transcripts bucket to avoid a second bucket's worth
    of RLS policy setup). Text-extractable content is ALSO stored
    inline in ``extracted_text`` so Stelle's ``context/<filename>``
    reader sees it without a follow-up fetch.

    The ``description`` and ``kind`` are stashed into a generic
    payload slot on the row. ``context_files`` has no free-form JSONB
    column, so we prefix the filename with ``[{kind}] `` — ugly but
    visible in every listing without a schema change. Downside: shows
    up in Stelle's `list_directory("<slug>/context/")` output literally
    as ``[article] tri-voice-notes.md``. Acceptable for the MVP; drop
    the prefix by adding a JSONB metadata column when we feel like it.
    """
    row_id = str(uuid.uuid4())
    bucket_name = "transcripts"
    safe_name = (filename or "upload.bin").replace("/", "_")[:200]
    # Stelle reads list_directory strictly by filename; encode the
    # kind + description in the filename so both are visible inline.
    display_name = f"[{kind}] {safe_name}"
    storage_path = f"amphoreus-context/{row_id}/{safe_name}"

    try:
        sb.storage.from_(bucket_name).upload(
            path=storage_path,
            file=body,
            file_options={"content-type": content_type, "upsert": "true"},
        )
    except Exception as exc:
        logger.exception("[mirror/context] storage upload failed")
        raise HTTPException(status_code=500, detail=f"storage upload failed: {exc}")

    # Inline text extraction, same best-effort logic as the transcript
    # path. Audio/video/binary-that-didn't-decode stays blob-only.
    extracted = _extract_transcript_text(body, content_type, safe_name)
    inline_text: str | None = None
    if extracted is not None:
        encoded_len = len(extracted.encode("utf-8"))
        if encoded_len <= _MAX_INLINE_TEXT_BYTES:
            inline_text = extracted

    # ``context_files.uploaded_by`` is a UUID FK to users.id on
    # Jacquard's side. Amphoreus operators aren't in that table, so we
    # leave it NULL for our own uploads. The real attribution (the
    # operator's email + description) is embedded in the ``filename``
    # prefix and logged at INFO below, which is enough to trace.
    row: dict[str, Any] = {
        "id":              row_id,
        "company_id":      company_uuid,
        # ``user_id`` scopes the context to a specific FOC at this
        # company. NULL = company-wide (legacy, Jacquard-mirrored rows
        # keep this shape). Amphoreus uploads through the
        # ``/api/mirror/transcripts`` endpoint pass the FOC's user_id
        # so shared-slug companies (Trimble heather+mark etc.) don't
        # leak one teammate's docs into the other's context window.
        "user_id":         user_id,
        "filename":        display_name,
        "content_type":    content_type,
        "extracted_text":  inline_text,
        "gcs_url":         f"supabase://{bucket_name}/{storage_path}",
        "size_bytes":      len(body),
        "uploaded_by":     None,
        "created_at":      datetime.now(timezone.utc).isoformat(),
        "_source":         "amphoreus",
    }

    try:
        sb.table("context_files").insert(row).execute()
    except Exception as exc:
        # If the SQL migration for ``user_id`` hasn't been applied in
        # this environment yet, PostgREST returns PGRST204 for the
        # unknown column. Retry without ``user_id`` so the upload still
        # lands (as company-wide) — and log a loud warning so operators
        # notice the migration is pending.
        msg = str(exc)
        if "user_id" in msg and ("PGRST204" in msg or "column" in msg.lower()):
            logger.warning(
                "[mirror/context] context_files.user_id column missing; "
                "retrying insert without per-FOC scoping. Run the SQL "
                "migration from amphoreus_supabase_mirror_schema_addendum.sql "
                "to enable per-FOC context scoping."
            )
            retry_row = {k: v for k, v in row.items() if k != "user_id"}
            try:
                sb.table("context_files").insert(retry_row).execute()
            except Exception as retry_exc:
                try:
                    sb.storage.from_(bucket_name).remove([storage_path])
                except Exception:
                    pass
                logger.exception("[mirror/context] context_files insert failed (retry also failed)")
                raise HTTPException(status_code=500, detail=f"context_files insert failed: {retry_exc}")
        else:
            # Rollback the Storage write so we don't strand an orphan blob.
            try:
                sb.storage.from_(bucket_name).remove([storage_path])
            except Exception:
                pass
            logger.exception("[mirror/context] context_files insert failed")
            raise HTTPException(status_code=500, detail=f"context_files insert failed: {exc}")

    logger.info(
        "[mirror/context] inserted kind=%s id=%s company=%s by=%s size=%d path=%s",
        kind, row_id, company_uuid, user_email, len(body), storage_path,
    )
    return {
        "id":           row_id,
        "company_id":   company_uuid,
        "storage_path": f"{bucket_name}/{storage_path}",
        "size_bytes":   len(body),
        "filename":     display_name,
        "description":  description,
        "kind":         kind,
        "source":       "amphoreus",
        "target":       "context_files",
    }


def _route_amphoreus_upload(
    sb: Any,
    *,
    kind: str,
    company_uuid: str,
    user_email: str,
    description: str,
    body: bytes,
    filename: str,
    content_type: str,
    user_id: str | None = None,
    meeting_subtype: str | None = None,
) -> dict[str, Any]:
    """Dispatch an Amphoreus upload to the right table based on ``kind``.

    * ``transcript`` / ``call`` → ``meetings`` (the dialogue-shaped mount
      Stelle expects at ``<slug>/transcripts/``).
    * ``article`` / ``briefing`` / ``notes`` → ``context_files`` (the
      free-form reference mount at ``<slug>/context/``).

    Unknown kinds raise 400. Default is ``transcript`` at the endpoint
    level so old clients that don't send ``kind`` keep working.
    """
    k = (kind or "transcript").strip().lower()
    if k not in _ALL_UPLOAD_KINDS:
        raise HTTPException(
            status_code=400,
            detail=f"unknown kind={k!r}; expected one of {sorted(_ALL_UPLOAD_KINDS)}",
        )
    if k in _CONTEXT_KINDS:
        return _insert_amphoreus_context_file(
            sb,
            company_uuid=company_uuid,
            user_email=user_email,
            description=description,
            body=body,
            filename=filename,
            content_type=content_type,
            kind=k,
            user_id=user_id,
        )
    # transcript / call → meetings path
    return _insert_amphoreus_transcript(
        sb,
        company_uuid=company_uuid,
        user_email=user_email,
        description=description,
        body=body,
        filename=filename,
        content_type=content_type,
        user_id=user_id,
        meeting_subtype=meeting_subtype,
    )


@router.post("/transcripts")
async def upload_transcript(
    request: Request,
    company: str = Form(...),
    user_id: str | None = Form(default=None),
    description: str = Form(default=""),
    kind: str = Form(default="transcript"),
    meeting_subtype: str | None = Form(default=None),
    file: UploadFile = File(...),
):
    """Upload a document into the mirror.

    ``kind`` controls which Stelle mount the upload surfaces through:
      * ``transcript`` / ``call``        → ``meetings`` → ``<slug>/transcripts/``
      * ``article`` / ``briefing`` / ``notes`` → ``context_files`` → ``<slug>/context/``

    Default is ``transcript`` so pre-`kind` callers keep working, but
    the UI should always pass an explicit value. Routes are resolved
    by :func:`_route_amphoreus_upload`.

    Rows are NEVER synced back to Jacquard — one-way mirror posture.

    Form fields:
      company      (required)  — slug or UUID; resolved via company_resolver
      user_id      (optional)  — FOC user UUID, if the upload is about
                                 a specific user (only used for transcripts)
      description  (optional)  — free-text metadata the operator writes
      kind         (optional)  — transcript|call|article|briefing|notes
      file         (required)  — the document body
    """
    email = _require_admin(request)

    # Use the full company-and-user resolver so pseudo-slugs like
    # ``hume-andrew`` stamp the row with Andrew's FOC user_id too. An
    # explicit form-field ``user_id`` wins if present.
    from backend.src.lib.company_resolver import resolve_to_company_and_user
    company_uuid, resolved_user_id = resolve_to_company_and_user(company)
    if not company_uuid:
        raise HTTPException(status_code=400, detail=f"Could not resolve company: {company!r}")
    effective_user_id = user_id or resolved_user_id

    body = await file.read()
    if not body:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(body) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({len(body)} bytes > {_MAX_UPLOAD_BYTES})",
        )

    content_type = (file.content_type or "application/octet-stream").lower()
    if content_type not in _ALLOWED_CONTENT_TYPES:
        logger.info(
            "[mirror/transcripts] accepting unlisted content-type %s (%d bytes)",
            content_type, len(body),
        )

    sb = _get_configured_sb()
    return _route_amphoreus_upload(
        sb,
        kind=kind,
        company_uuid=company_uuid,
        user_email=email,
        description=description,
        body=body,
        filename=(file.filename or "upload.bin"),
        content_type=content_type,
        user_id=effective_user_id,
        meeting_subtype=meeting_subtype,
    )


# ---------------------------------------------------------------------------
# POST /api/mirror/transcripts/paste — operator paste text
# ---------------------------------------------------------------------------


class PasteTranscriptRequest(BaseModel):
    company: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1, max_length=500)
    text: str = Field(..., min_length=1)
    user_id: str | None = None
    kind: str = Field(
        default="transcript",
        description="transcript|call → meetings; article|briefing|notes → context_files",
    )
    # Optional finer-grained tag for transcripts. Local Tribbie uploads
    # use this to mark content-interview transcripts (high-signal,
    # direct from client) vs sync recordings (ops check-ins, lower
    # content-generation signal). Ignored when kind routes to
    # context_files. Valid values: content_interview | sync | other.
    meeting_subtype: str | None = None


@router.post("/transcripts/paste")
async def paste_transcript(request: Request, req: PasteTranscriptRequest):
    """Paste raw text as an Amphoreus-sourced upload.

    Same routing rules as :func:`upload_transcript` — ``kind`` decides
    whether the paste lands in ``meetings`` (dialogue mount) or
    ``context_files`` (reference mount). Kept separate from the
    multipart endpoint so the UX doesn't juggle form parts.
    """
    email = _require_admin(request)

    # Resolve company AND (when the slug is a pseudo-slug like
    # ``hume-andrew``) the FOC user_id it refers to. An explicit
    # ``user_id`` in the request body wins if present.
    from backend.src.lib.company_resolver import resolve_to_company_and_user
    company_uuid, resolved_user_id = resolve_to_company_and_user(req.company)
    if not company_uuid:
        raise HTTPException(
            status_code=400,
            detail=f"Could not resolve company: {req.company!r}",
        )
    effective_user_id = req.user_id or resolved_user_id

    body = req.text.encode("utf-8")
    if len(body) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Text too large ({len(body)} bytes > {_MAX_UPLOAD_BYTES})",
        )

    # Synthesise a filename so the row looks like an upload to readers.
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"paste-{ts}.md"

    sb = _get_configured_sb()
    return _route_amphoreus_upload(
        sb,
        kind=req.kind,
        company_uuid=company_uuid,
        user_email=email,
        description=req.description,
        body=body,
        filename=filename,
        content_type="text/markdown",
        user_id=effective_user_id,
        meeting_subtype=req.meeting_subtype,
    )


# ---------------------------------------------------------------------------
# POST /api/mirror/transcripts/paste-image — operator pastes an image
# ---------------------------------------------------------------------------
#
# When the Transcripts textarea intercepts a clipboard ``image/*`` item
# (screenshot, copy-paste from Figma/Slack/Loom/etc.), the frontend
# POSTs the image blob + target company here. We:
#   1. Upload the blob to Supabase Storage (same bucket as context files)
#   2. Generate an AI description via :mod:`image_describer`
#   3. Write a ``context_files`` row with ``_source='amphoreus'``,
#      ``user_id`` scoped to the current FOC
#   4. Return a small reference blob the frontend inserts inline into
#      the textarea at the cursor position
#
# The returned ``marker_text`` is the exact string the frontend should
# paste into the textarea — formatted so downstream readers (agents,
# grep, preview) can see "there's an image here, and this is what it
# showed". Agents reading the final pasted transcript from the
# ``meetings`` row see both the surrounding user-written text AND
# the reference marker inline — so the image isn't orphaned from its
# context even though its bytes live in a sibling ``context_files`` row.


class PasteImageRequest(BaseModel):
    company: str = Field(..., min_length=1)
    # Browsers always supply PNG for screenshot clipboard. Other image
    # types arrive through drag-and-drop rather than paste, so we keep
    # the validation loose — image_describer will refuse unsupported
    # types and we just skip the description step.
    content_type: str = Field(..., min_length=1, max_length=100)
    # Base64-encoded image bytes. We accept base64 over JSON rather
    # than multipart so the paste handler doesn't have to juggle FormData
    # for what is conceptually a lightweight inline upload.
    image_base64: str = Field(..., min_length=1)
    # Optional operator-chosen filename; otherwise we synthesise one
    # from timestamp + content type.
    filename: str | None = None
    # Optional free-text description the operator typed alongside the
    # image (e.g. "this is the new homepage hero screenshot"). Gets
    # stored with the row so it shows in the transcripts list.
    description: str | None = None
    user_id: str | None = None


@router.post("/transcripts/paste-image")
async def paste_image(request: Request, req: PasteImageRequest):
    """Paste a single image into the Amphoreus mirror as a context_files row.

    Returns ``{id, storage_path, marker_text, description}`` where
    ``marker_text`` is the markdown reference the frontend should
    insert into the textarea at the cursor so the pasted text keeps
    its link to the image.
    """
    email = _require_admin(request)

    from backend.src.lib.company_resolver import resolve_to_company_and_user
    company_uuid, resolved_user_id = resolve_to_company_and_user(req.company)
    if not company_uuid:
        raise HTTPException(
            status_code=400,
            detail=f"Could not resolve company: {req.company!r}",
        )
    effective_user_id = req.user_id or resolved_user_id

    # Decode base64 payload. Strip any data-URL prefix the browser
    # might have included (``data:image/png;base64,<payload>``) before
    # decoding — be lenient with inputs since this is copy-paste ergonomics.
    import base64
    payload = req.image_base64
    if payload.startswith("data:"):
        comma = payload.find(",")
        if comma >= 0:
            payload = payload[comma + 1:]
    try:
        body = base64.b64decode(payload, validate=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"image_base64 decode failed: {exc}")
    if not body:
        raise HTTPException(status_code=400, detail="empty image payload")
    if len(body) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image too large ({len(body)} bytes > {_MAX_UPLOAD_BYTES})",
        )

    ct = (req.content_type or "image/png").strip().lower()
    # Work out a filename + extension consistent with the content type
    # so when operators browse the list later, the row looks like
    # ``paste-image-20260421T183012Z.png`` — human-scannable.
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    default_ext = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/gif": ".gif",
        "image/webp": ".webp",
    }.get(ct, ".bin")
    filename = (req.filename or f"paste-image-{ts}{default_ext}").strip() or f"paste-image-{ts}{default_ext}"

    description = (req.description or "pasted image").strip()[:500]

    sb = _get_configured_sb()
    row = _insert_amphoreus_context_file(
        sb,
        company_uuid=company_uuid,
        user_email=email,
        description=description,
        body=body,
        filename=filename,
        content_type=ct,
        kind="notes",              # pasted images land under context/notes
        user_id=effective_user_id,
    )

    # The marker text is what the frontend will insert into the textarea
    # so the surrounding text keeps a readable reference to the image.
    # Format: markdown-style image embed whose URL is the supabase://
    # storage path we just wrote. Agents reading the textarea content
    # see the marker inline; operators reading the UI see a familiar
    # markdown syntax.
    storage_path = row.get("storage_path") or ""
    marker_text = (
        f"![{filename}](supabase://{storage_path})"
        if storage_path
        else f"![{filename}]()"
    )

    return {
        "id":            row.get("id"),
        "company_id":    row.get("company_id"),
        "storage_path":  storage_path,
        "filename":      row.get("filename") or filename,
        "description":   description,
        "marker_text":   marker_text,
        "size_bytes":    row.get("size_bytes") or len(body),
        "target":        "context_files",
        "source":        "amphoreus",
    }


# ---------------------------------------------------------------------------
# GET /api/mirror/transcripts — unified list (Jacquard + Amphoreus)
# ---------------------------------------------------------------------------

_MAX_USERS_PER_COMPANY = 500        # bounds the "emails" IN-list size
_MAX_TRANSCRIPT_IDS    = 2000       # bounds the "provider_transcript_id" IN-list size
# PostgREST serialises .in_() values into the URL query string and craps
# out with a 400 "JSON could not be generated / Bad Request" once the URL
# gets long enough. Empirically Virio (~1000 transcripts across 19 FOCs)
# trips this. Chunk the IN-list to stay under the limit.
_MEETINGS_LOOKUP_CHUNK = 100
_MEETING_SELECT        = (
    "provider_transcript_id, name, gcs_transcript_url, calendar_attendees, "
    "created_at, start_time, duration_seconds, _source, _storage_path"
)


def _shape_row(row: dict[str, Any]) -> dict[str, Any]:
    """Project a raw ``meetings`` row into the unified list shape."""
    attendees = row.get("calendar_attendees") or {}
    if not isinstance(attendees, dict):
        attendees = {}
    source = row.get("_source") or "jacquard"
    return {
        "id":               row.get("provider_transcript_id"),
        "name":             row.get("name") or "(untitled)",
        "source":           source,
        "mount":            "transcripts",     # meetings row → transcripts/ mount
        "created_at":       row.get("created_at"),
        "start_time":       row.get("start_time"),
        "duration_seconds": row.get("duration_seconds"),
        "description":      attendees.get("amphoreus_description") if source == "amphoreus" else None,
        "filename":         attendees.get("amphoreus_filename")    if source == "amphoreus" else None,
        "uploaded_by":      attendees.get("amphoreus_uploaded_by") if source == "amphoreus" else None,
        # meeting_subtype is only ever populated on Amphoreus-sourced
        # rows (Tribbie-local uploads tag it). Jacquard-sourced rows
        # have no equivalent tag today.
        "meeting_subtype":  attendees.get("amphoreus_meeting_subtype") if source == "amphoreus" else None,
    }


def _shape_context_row(row: dict[str, Any]) -> dict[str, Any]:
    """Project an Amphoreus-uploaded ``context_files`` row into the same
    list shape as meetings. ``mount='context'`` discriminates for the UI;
    duration_seconds / start_time don't apply and are null."""
    return {
        "id":               str(row.get("id") or ""),
        "name":             row.get("filename") or "(untitled)",
        "source":           row.get("_source") or "jacquard",
        "mount":            "context",          # context_files row → context/ mount
        "created_at":       row.get("created_at"),
        "start_time":       None,
        "duration_seconds": None,
        "description":      None,
        "filename":         row.get("filename"),
        "uploaded_by":      row.get("uploaded_by"),
        # ``user_id`` NULL = shared across the company (Jacquard-mirrored
        # or legacy). Set = FOC-specific. Frontend uses this to render
        # a "shared" vs "for <foc>" badge so operators can tell at a
        # glance whether a context file is visible to other teammates.
        "user_id":          row.get("user_id"),
        "meeting_subtype":  None,                # N/A for context files
    }


def _list_amphoreus_rows(
    sb: Any,
    company_uuid: str,
    limit: int,
    *,
    user_id: str | None = None,
) -> list[dict[str, Any]]:
    """Amphoreus-uploaded transcripts, matched via the jsonb company tag.

    When ``user_id`` is supplied (per-FOC view), further filters to rows
    tagged for that specific FOC (``amphoreus_user_id`` matches). Legacy
    uploads without a ``user_id`` tag are hidden from per-FOC views —
    they're visible only in the company-wide fallback.
    """
    filter_blob: dict[str, Any] = {"amphoreus_company_id": company_uuid}
    if user_id:
        filter_blob["amphoreus_user_id"] = user_id
    resp = (
        sb.table("meetings")
          .select(_MEETING_SELECT)
          .eq("_source", "amphoreus")
          .contains("calendar_attendees", filter_blob)
          .order("created_at", desc=True)
          .limit(max(1, min(limit, 500)))
          .execute()
    )
    return resp.data or []


def _list_amphoreus_context_rows(
    sb: Any,
    company_uuid: str,
    limit: int,
    *,
    user_id: str | None = None,
) -> list[dict[str, Any]]:
    """Amphoreus-uploaded context_files rows for this company.

    Per-FOC scoping: when ``user_id`` is passed, we return rows tagged
    to that FOC PLUS any with ``user_id IS NULL`` (company-wide /
    legacy uploads made before per-FOC scoping existed). When no
    ``user_id`` is passed the list is unfiltered — every context row
    under the company — which is the correct behaviour for genuinely
    company-wide views.
    """
    try:
        query = (
            sb.table("context_files")
              .select("id, filename, content_type, size_bytes, uploaded_by, user_id, created_at, _source")
              .eq("_source", "amphoreus")
              .eq("company_id", company_uuid)
        )
        if user_id:
            query = query.or_(f"user_id.eq.{user_id},user_id.is.null")
        resp = (
            query.order("created_at", desc=True)
                 .limit(max(1, min(limit, 500)))
                 .execute()
        )
    except Exception as exc:
        logger.debug("[mirror/transcripts] amphoreus context_files list skipped: %s", exc)
        return []
    return resp.data or []


def _list_jacquard_rows(
    sb: Any,
    company_uuid: str,
    limit: int,
    *,
    user_id: str | None = None,
) -> list[dict[str, Any]]:
    """Jacquard-sourced transcripts via three-hop join.

    Per-FOC view (``user_id`` provided): hop 1 resolves just that one
    user's email; only transcripts where the user was a participant
    surface. This is what the transcripts UI wants — Heather should see
    her calls, not Mark's, even though they share Trimble.

    Company-wide view (``user_id=None``): hop 1 fetches every user in
    the company. Used when the URL is a bare company UUID rather than
    an FOC pseudo-slug.

    Hops (no FKs in the mirror, so we walk by hand):
      1. users.email WHERE (id = :user_id) OR (company_id = :company_uuid)
      2. meeting_participants.provider_transcript_id WHERE email IN (:emails)
      3. meetings.* WHERE provider_transcript_id IN (:transcript_ids) — chunked

    All hops are bounded to stop a runaway company (huge user roster or
    huge meeting history) from making the list endpoint hang.
    """
    # Hop 1: users → email(s). Per-FOC lookup is a single-row PK match;
    # company-wide lookup fans out to the full roster.
    if user_id:
        users_resp = (
            sb.table("users")
              .select("email")
              .eq("id", user_id)
              .limit(1)
              .execute()
        )
    else:
        users_resp = (
            sb.table("users")
              .select("email")
              .eq("company_id", company_uuid)
              .limit(_MAX_USERS_PER_COMPANY)
              .execute()
        )
    emails = [u["email"] for u in (users_resp.data or []) if u.get("email")]
    if not emails:
        return []

    # Hop 2: participants → transcript ids. ``in_`` on up to 500 emails is fine
    # for PostgREST; if we ever exceed that, chunk here.
    parts_resp = (
        sb.table("meeting_participants")
          .select("provider_transcript_id")
          .in_("email", emails)
          .limit(_MAX_TRANSCRIPT_IDS)
          .execute()
    )
    transcript_ids = sorted({
        p["provider_transcript_id"]
        for p in (parts_resp.data or [])
        if p.get("provider_transcript_id")
    })
    if not transcript_ids:
        return []

    # Hop 3: meetings. Chunk the IN-list — large companies (e.g. Virio's
    # ~1000 transcripts across 19 teammates) overflow PostgREST's URL
    # length and return a 400. We'll slice-to-limit after the sort.
    collected: list[dict[str, Any]] = []
    for i in range(0, len(transcript_ids), _MEETINGS_LOOKUP_CHUNK):
        chunk = transcript_ids[i : i + _MEETINGS_LOOKUP_CHUNK]
        chunk_resp = (
            sb.table("meetings")
              .select(_MEETING_SELECT)
              .in_("provider_transcript_id", chunk)
              .execute()
        )
        collected.extend(chunk_resp.data or [])
    return collected


def _dedupe_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep one row per provider_transcript_id. Prefer ``_source='amphoreus'``."""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        key = r.get("provider_transcript_id")
        if not key:
            continue
        existing = out.get(key)
        if existing is None:
            out[key] = r
            continue
        if existing.get("_source") != "amphoreus" and r.get("_source") == "amphoreus":
            out[key] = r
    return list(out.values())


def _sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Newest first, using start_time when available, else created_at."""
    def key(r: dict[str, Any]) -> str:
        return r.get("start_time") or r.get("created_at") or ""
    return sorted(rows, key=key, reverse=True)


@router.get("/transcripts")
async def list_uploaded_transcripts(
    request: Request,
    company: str,
    limit: int = 100,
):
    """List all transcripts visible for ``company`` in the Amphoreus mirror.

    Merges:
      * Amphoreus-uploaded rows (``_source='amphoreus'``) matched via
        the ``calendar_attendees.amphoreus_company_id`` tag.
      * Jacquard-synced rows (``_source='jacquard'``) matched via the
        ``meetings → meeting_participants → users.company_id`` join.

    Each row is projected into a unified shape the UI can render
    without caring which side it came from. Deduped on PK, newest first.
    """
    _require_admin(request)

    # Per-FOC scoping: `virio-eric` → (virio_company_uuid, eric_user_uuid).
    # When the slug identifies a user, narrow both lists to that FOC so
    # Eric only sees calls he was actually a participant on, and uploads
    # tagged for him. Bare UUIDs fall through to company-wide.
    from backend.src.lib.company_resolver import (
        resolve_to_company_and_user,
        resolve_with_fallback,
    )
    company_uuid, user_id = resolve_to_company_and_user(company)
    if not company_uuid:
        # Last-ditch: accept bare UUIDs / unresolvable slugs as-is so
        # the page at least renders company-wide.
        company_uuid = resolve_with_fallback(company)
    if not company_uuid:
        raise HTTPException(
            status_code=400,
            detail=f"Could not resolve company: {company!r}",
        )

    from backend.src.db.amphoreus_supabase import _get_client
    sb = _get_client()
    if sb is None:
        return {"company_id": company_uuid, "transcripts": []}

    # Is this FOC an internal Virio teammate? Jacquard-recorded calls for
    # internal FOCs are almost entirely "teammate-with-external-client"
    # work calls — those transcripts belong to the external client's
    # view, not to the Virio teammate's content-generation view. So for
    # internal FOCs we show only Amphoreus-uploaded material (which is
    # where interview-of-Melissa, strategy docs, etc. should live).
    is_internal_foc = False
    if user_id:
        try:
            _u = (
                sb.table("users")
                  .select("is_internal")
                  .eq("id", user_id)
                  .limit(1)
                  .execute()
                  .data
                or []
            )
            is_internal_foc = bool(_u and _u[0].get("is_internal"))
        except Exception:
            logger.debug("[mirror/transcripts] is_internal lookup failed; treating as external")

    try:
        amph_rows = _list_amphoreus_rows(sb, company_uuid, limit, user_id=user_id)
    except Exception as exc:
        logger.exception("[mirror/transcripts] amphoreus list failed")
        raise HTTPException(status_code=500, detail=f"amphoreus list failed: {exc}")

    if is_internal_foc:
        jacq_rows: list[dict[str, Any]] = []
        logger.info(
            "[mirror/transcripts] internal FOC %s — skipping Jacquard rows",
            user_id,
        )
    else:
        try:
            jacq_rows = _list_jacquard_rows(sb, company_uuid, limit, user_id=user_id)
        except Exception:
            # Don't fail the whole list if the Jacquard join hiccups — surface
            # what we have and log. The UI still shows Amphoreus uploads.
            logger.exception("[mirror/transcripts] jacquard list failed; continuing with amphoreus-only")
            jacq_rows = []

    # Amphoreus-uploaded context_files (articles / briefings / notes).
    # Company-scoped — no per-FOC filter — since context is shared across
    # the company's FOCs. Shaped with mount='context' so the UI can
    # render the routing badge.
    amph_context_rows = _list_amphoreus_context_rows(sb, company_uuid, limit, user_id=user_id)

    merged  = _dedupe_rows(amph_rows + jacq_rows)
    ordered = _sort_rows(merged)
    shaped  = [_shape_row(r) for r in ordered]
    shaped += [_shape_context_row(r) for r in amph_context_rows]
    # Re-sort the combined shape by time so recent context uploads
    # interleave correctly with recent meetings.
    shaped.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    shaped = shaped[: max(1, min(limit, 500))]

    return {"company_id": company_uuid, "transcripts": shaped}


# ---------------------------------------------------------------------------
# DELETE /api/mirror/transcripts/{id} — admin-only cleanup for misuploads
# ---------------------------------------------------------------------------

@router.delete("/transcripts/{transcript_id}")
async def delete_uploaded_transcript(request: Request, transcript_id: str):
    """Delete an Amphoreus-uploaded transcript by ``provider_transcript_id``.

    Safety rails:
      * Admin-only (``_require_admin``).
      * Refuses to delete Jacquard-sourced rows — those are authoritative
        in Jacquard and would just re-materialise on the next mirror
        cycle, so deleting them here is at best pointless and at worst
        confusing. Content engineers who accidentally uploaded to the
        wrong client get this path; mis-synced Jacquard rows need to be
        fixed upstream.

    Deletes in this order (soft-fail on the storage side so a missing
    blob doesn't block the row delete):
      1. Supabase Storage blob at ``_storage_path``
      2. ``meeting_participants`` rows for this transcript
      3. ``meetings`` row

    Returns ``{deleted: true, id, storage_removed: bool}`` on success.
    """
    email = _require_admin(request)
    sb = _get_configured_sb()

    # Try meetings first (transcript mount). If not found, fall through
    # to context_files (context mount). Operators using the trash icon
    # don't know or care which table the upload landed in.
    try:
        resp = (
            sb.table("meetings")
              .select("provider_transcript_id, _source, _storage_path, calendar_attendees")
              .eq("provider_transcript_id", transcript_id)
              .limit(1)
              .execute()
        )
    except Exception as exc:
        logger.exception("[mirror/transcripts] delete: meetings lookup failed")
        raise HTTPException(status_code=500, detail=f"lookup failed: {exc}")

    rows = resp.data or []
    if rows:
        row = rows[0]
        if (row.get("_source") or "").lower() != "amphoreus":
            raise HTTPException(
                status_code=400,
                detail=(
                    "refusing to delete a Jacquard-sourced row; "
                    "fix the source in Jacquard and let the mirror resync."
                ),
            )

        storage_removed = False
        storage_path_full = (row.get("_storage_path") or "").strip()
        if storage_path_full:
            if "/" in storage_path_full:
                bucket_name, key = storage_path_full.split("/", 1)
            else:
                bucket_name, key = "transcripts", storage_path_full
            try:
                sb.storage.from_(bucket_name).remove([key])
                storage_removed = True
            except Exception:
                logger.warning(
                    "[mirror/transcripts] storage delete failed for %s (non-fatal)",
                    storage_path_full, exc_info=True,
                )

        try:
            sb.table("meeting_participants").delete().eq(
                "provider_transcript_id", transcript_id
            ).execute()
        except Exception:
            logger.debug(
                "[mirror/transcripts] participant delete failed (non-fatal)",
                exc_info=True,
            )

        try:
            sb.table("meetings").delete().eq(
                "provider_transcript_id", transcript_id
            ).execute()
        except Exception as exc:
            logger.exception("[mirror/transcripts] meetings delete failed")
            raise HTTPException(status_code=500, detail=f"meetings delete failed: {exc}")

        logger.info(
            "[mirror/transcripts] deleted meetings id=%s by=%s storage_removed=%s",
            transcript_id, email, storage_removed,
        )
        return {"deleted": True, "id": transcript_id, "storage_removed": storage_removed, "mount": "transcripts"}

    # Not in meetings — try context_files (article / briefing / notes).
    try:
        ctx_rows = (
            sb.table("context_files")
              .select("id, _source, gcs_url")
              .eq("id", transcript_id)
              .limit(1)
              .execute()
              .data
            or []
        )
    except Exception as exc:
        logger.exception("[mirror/transcripts] delete: context_files lookup failed")
        raise HTTPException(status_code=500, detail=f"lookup failed: {exc}")
    if not ctx_rows:
        raise HTTPException(status_code=404, detail="not found in meetings or context_files")
    ctx = ctx_rows[0]
    if (ctx.get("_source") or "").lower() != "amphoreus":
        raise HTTPException(
            status_code=400,
            detail="refusing to delete a Jacquard-sourced context_files row; fix upstream.",
        )

    storage_removed = False
    gcs_url = (ctx.get("gcs_url") or "").strip()
    # Amphoreus-uploaded context files store the Supabase Storage path as
    # ``supabase://transcripts/<key>``. Parse it out if present.
    if gcs_url.startswith("supabase://"):
        rest = gcs_url[len("supabase://"):]
        if "/" in rest:
            bucket_name, key = rest.split("/", 1)
            try:
                sb.storage.from_(bucket_name).remove([key])
                storage_removed = True
            except Exception:
                logger.warning(
                    "[mirror/context] storage delete failed for %s (non-fatal)",
                    gcs_url, exc_info=True,
                )

    try:
        sb.table("context_files").delete().eq("id", transcript_id).execute()
    except Exception as exc:
        logger.exception("[mirror/context] context_files delete failed")
        raise HTTPException(status_code=500, detail=f"context_files delete failed: {exc}")

    logger.info(
        "[mirror/context] deleted context_files id=%s by=%s storage_removed=%s",
        transcript_id, email, storage_removed,
    )
    return {"deleted": True, "id": transcript_id, "storage_removed": storage_removed, "mount": "context"}
