"""Tribbie adapter — wraps tribbie.py for the API layer."""

import logging

from backend.src.utils.langfuse_tracing import traced

logger = logging.getLogger(__name__)


@traced(name="tribbie.start_session", kind="generation")
def run_tribbie_session(
    company: str,
    job_id: str,
    audio_mode: str = "browser",
    user_id: str | None = None,
) -> None:
    """Start a Tribbie live capture session, bridging events to job_manager.

    ``audio_mode``:
      * ``'browser'`` — caller already called
        ``tribbie.register_audio_source(job_id)``. We look it up and
        hand it to ``start_session``.
      * ``'blackhole'`` — legacy sounddevice+BlackHole local path.
        ``audio_source=None`` triggers that branch inside ``start_session``.

    ``user_id`` (optional): which FOC user this interview is for. Tribbie
    requires a Cyrene brief to bootstrap — at multi-FOC companies the
    brief MUST be user-specific (see ``get_latest_cyrene_brief``
    ``strict_user_only`` mode). Passing user_id ensures Tribbie reads
    this user's brief; omitting it degrades to legacy company-wide
    behavior.
    """
    from backend.src.agents.tribbie import get_audio_source, start_session
    from backend.src.core.events import (
        done_event,
        error_event,
        status_event,
        text_delta_event,
        tool_result_event,
    )
    from backend.src.services.job_manager import emit_event

    def event_callback(event_type: str, data: dict) -> None:
        if event_type == "status":
            emit_event(job_id, status_event(data["message"]))
        elif event_type == "text_delta":
            emit_event(job_id, text_delta_event(data["text"]))
        elif event_type == "tool_result":
            emit_event(job_id, tool_result_event(data["name"], data["result"]))
        elif event_type == "error":
            emit_event(job_id, error_event(data["message"]))
        elif event_type == "done":
            emit_event(job_id, done_event(data.get("output") or data.get("message")))

    audio_source = get_audio_source(job_id) if audio_mode == "browser" else None
    start_session(
        company, job_id, event_callback,
        audio_source=audio_source,
        user_id=user_id,
    )
