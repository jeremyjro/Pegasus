"""Interview API — Tribbie live interview companion.

Two audio-input architectures, selected by the ``audio_source`` field
on the start request:

* ``audio_source='browser'`` (default) — browser captures system audio
  via ``getDisplayMedia`` + mic via ``getUserMedia``, resamples to 16
  kHz Int16 mono in an AudioWorklet, and pushes frames over a
  WebSocket at ``/api/interview/audio/{job_id}``. No local install,
  works from cyrene.fly.dev on any modern Chrome/Edge. This is the
  production path.

* ``audio_source='blackhole'`` — backend opens a sounddevice
  ``InputStream`` on the local BlackHole device. Legacy path for
  operators still running the agent locally; fails fast with a
  helpful error if BlackHole isn't installed.
"""

import logging

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend.src.services import job_manager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/interview", tags=["interview"])


class StartSessionRequest(BaseModel):
    company: str
    client_name: str | None = None
    # "browser" (default, production) or "blackhole" (legacy local dev).
    audio_source: str = "browser"
    # Which FOC user this interview is for. Required in spirit for
    # multi-FOC clients — Tribbie loads a Cyrene brief to bootstrap
    # the interview, and at multi-FOC companies the brief must be
    # user-specific (company-wide briefs average across divergent
    # roles and are strategically useless). Missing userId at a
    # multi-FOC company → Tribbie runs without a brief (legacy
    # behavior); callers should always pass it.
    userId: str | None = None


class StopSessionRequest(BaseModel):
    job_id: str
    company: str


class TrashTranscriptRequest(BaseModel):
    path: str


@router.get("/devices")
async def list_devices():
    """
    List available audio input devices.
    The frontend uses this to detect whether BlackHole is installed and to show
    the setup guide if it is not.
    """
    try:
        from backend.src.agents.tribbie import list_audio_devices
        devices = list_audio_devices()
        has_blackhole = any(d["is_blackhole"] for d in devices)
        return {"devices": devices, "has_blackhole": has_blackhole}
    except Exception as e:
        logger.warning("[Interview] Could not query audio devices: %s", e)
        return {"devices": [], "has_blackhole": False, "error": str(e)}


@router.post("/start")
async def start_session(req: StartSessionRequest):
    """Start a live Tribbie capture session. Returns job_id for SSE streaming.

    When ``audio_source='browser'`` (the production path), we create + register
    a :class:`WebSocketAudioSource` *before* the worker thread starts, so the
    browser can open the audio WS the moment it has the ``job_id`` without
    racing the thread's ``wait_for_connection`` call.
    """
    job_id = job_manager.create_job(
        client_slug=req.company,
        agent="tribbie",
        prompt=f"Live interview session — {req.client_name or req.company}",
        creator_id=None,
    )

    # Pre-register the audio source for browser-capture sessions so the
    # frontend can connect the WS immediately after getting back job_id.
    audio_mode = (req.audio_source or "browser").strip().lower()
    if audio_mode == "browser":
        from backend.src.agents.tribbie import register_audio_source
        register_audio_source(job_id)

    user_id = (req.userId or "").strip() or None

    def _run(jid: str, company: str, mode: str, uid: str | None) -> None:
        from backend.src.agents.tribbie_adapter import run_tribbie_session
        run_tribbie_session(company, job_id=jid, audio_mode=mode, user_id=uid)

    job_manager.run_in_background(
        job_id, target=_run, args=(job_id, req.company, audio_mode, user_id),
    )
    return {
        "job_id": job_id,
        "status": "pending",
        "audio_source": audio_mode,
        "user_id": user_id,
    }


# --------------------------------------------------------------------------
# Audio WebSocket — browser streams PCM frames here
# --------------------------------------------------------------------------
@router.websocket("/audio/{job_id}")
async def audio_socket(ws: WebSocket, job_id: str):
    """Bi-directional WebSocket for browser-captured interview audio.

    Wire format (upstream, browser → backend): binary frames of
    little-endian Int16 PCM at 16 000 Hz, mono. Each frame is an
    arbitrary number of samples (typically 128–2048 depending on
    AudioWorklet block size); tribbie's consumer code doesn't care
    about frame boundaries, it just concatenates bytes for Deepgram
    or np.frombuffer's for Whisper.

    Downstream (backend → browser): we don't send anything on this
    socket. Transcript deltas + follow-ups go over SSE at
    ``/api/interview/stream/{job_id}``. Keeping audio and events on
    separate channels means a slow consumer of events can't block
    audio ingest, and the audio socket's only job is to be a fast
    bytes-in pipe.

    Errors we recover from:
      * Source not registered yet → accept + close with 1011. Frontend
        retries once before failing loudly.
      * Browser disconnects mid-session → the feed loop just exits;
        tribbie's ``wait_for_connection`` already passed so the session
        continues waiting for stop_event. Operator sees the tab-share
        dialog disappear + a status message; they reconnect or stop.
    """
    from backend.src.agents.tribbie import get_audio_source

    await ws.accept()
    src = get_audio_source(job_id)
    if src is None:
        logger.warning("[Interview] WS connect for unknown job_id=%s", job_id)
        await ws.close(code=1011, reason="no audio source registered for this job")
        return

    src.mark_ready()
    logger.info("[Interview] audio WS attached for job_id=%s", job_id)
    try:
        while True:
            msg = await ws.receive()
            # FastAPI/Starlette gives us a dict — either {"bytes": ...} or
            # {"text": ...}. Only binary frames carry PCM; tolerate text
            # frames for client-side keepalives / debug pings.
            if msg.get("type") == "websocket.disconnect":
                break
            raw = msg.get("bytes")
            if raw is not None:
                src.feed(raw)
            # silent drop for text frames — no protocol on this socket
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("[Interview] audio WS error (job_id=%s): %s", job_id, exc)
    finally:
        logger.info("[Interview] audio WS detached for job_id=%s", job_id)


@router.post("/stop")
async def stop_session(req: StopSessionRequest):
    """Signal the running Tribbie session to stop and save the transcript."""
    from backend.src.agents.tribbie import stop_session as _stop_session
    found = _stop_session(req.job_id)
    if not found:
        raise HTTPException(status_code=404, detail="Session not found or already stopped.")
    return {"status": "stopping", "job_id": req.job_id}


@router.post("/trash-transcript")
async def trash_transcript(req: TrashTranscriptRequest):
    """Move a saved interview transcript to the macOS Trash (~/.Trash/)."""
    import shutil
    from pathlib import Path
    from backend.src.db import vortex

    file_path = Path(req.path).resolve()

    # Safety: only allow trashing files inside the memory/*/transcripts/ tree
    allowed_root = vortex.MEMORY_ROOT.resolve()
    if not str(file_path).startswith(str(allowed_root)):
        raise HTTPException(status_code=403, detail="Path is outside allowed directory.")

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Transcript file not found.")

    trash_dir = Path.home() / ".Trash"
    dest = trash_dir / file_path.name
    # Avoid clobbering an existing file in Trash with the same name
    if dest.exists():
        stem = file_path.stem
        suffix = file_path.suffix
        dest = trash_dir / f"{stem}_{int(file_path.stat().st_mtime)}{suffix}"

    shutil.move(str(file_path), str(dest))
    logger.info("[Interview] Trashed transcript: %s → %s", file_path, dest)
    return {"status": "trashed", "destination": str(dest)}


@router.get("/stream/{job_id}")
async def stream_session(job_id: str, after_id: int = 0):
    """SSE stream for a Tribbie session. Streams until 'done' or 'error'."""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    return StreamingResponse(
        # 2-hour timeout — enough for even the longest interview
        job_manager.sse_stream(job_id, timeout=7_200, heartbeat_interval=15, after_id=after_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
