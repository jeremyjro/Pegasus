"""8-hour Jacquard → Amphoreus mirror sync loop.

Invokes :func:`jacquard_mirror_sync.run_sync` every
``JACQUARD_MIRROR_SYNC_INTERVAL_HOURS`` (default 8). Runs inside the
FastAPI process via an asyncio task — like ``post_embeddings_cron``,
so the posture + opt-in flag shape match.

Env controls:
  ``ENABLE_JACQUARD_MIRROR_SYNC``         = "true" to turn the loop on
                                             (default: off — opt-in so
                                             local dev stays quiet)
  ``JACQUARD_MIRROR_SYNC_INTERVAL_HOURS`` = hours between syncs
                                             (default: 8)
  ``JACQUARD_MIRROR_SYNC_INITIAL_DELAY_SECONDS`` = first-run delay
                                             (default: 900 = 15 min)

Sync failures don't crash the loop — the next cycle retries.

Manual invocation (no cron, no env flag needed):
    python -m backend.src.services.jacquard_mirror_sync
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

_DEFAULT_INTERVAL_HOURS = 8.0
_DEFAULT_INITIAL_DELAY_SECONDS = 900

_task: Optional[asyncio.Task] = None


def _env_flag_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("true", "1", "yes")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; falling back to %s", name, raw, default)
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; falling back to %s", name, raw, default)
        return default


async def _run_once() -> None:
    """One scheduled sync. Executes in a threadpool so Supabase/GCS
    blocking calls don't freeze the event loop."""
    loop = asyncio.get_running_loop()
    try:
        from backend.src.services.jacquard_mirror_sync import run_sync
        result = await loop.run_in_executor(None, run_sync)
        logger.info(
            "[jacquard_mirror_cron] status=%s rows=%s storage=%d error=%s",
            result.status, result.rows_per_table,
            result.gcs_objects_copied, result.error,
        )
    except Exception:
        logger.exception("[jacquard_mirror_cron] sync raised (non-fatal)")


async def _loop(interval_seconds: float, initial_delay: int) -> None:
    try:
        logger.info(
            "[jacquard_mirror_cron] started (interval=%.1fh, initial_delay=%ds)",
            interval_seconds / 3600, initial_delay,
        )
        if initial_delay > 0:
            await asyncio.sleep(initial_delay)
        while True:
            await _run_once()
            await asyncio.sleep(interval_seconds)
    except asyncio.CancelledError:
        logger.info("[jacquard_mirror_cron] cancelled, exiting")
        raise
    except Exception:
        logger.exception("[jacquard_mirror_cron] loop exited with unexpected error")


def start_jacquard_mirror_cron() -> None:
    """Idempotent. Opt-in via ``ENABLE_JACQUARD_MIRROR_SYNC=true``."""
    global _task
    if not _env_flag_on("ENABLE_JACQUARD_MIRROR_SYNC"):
        logger.info(
            "jacquard_mirror_cron disabled "
            "(set ENABLE_JACQUARD_MIRROR_SYNC=true to enable)."
        )
        return
    if _task is not None and not _task.done():
        logger.debug("jacquard_mirror_cron already running; skipping start.")
        return

    interval_hours = _env_float(
        "JACQUARD_MIRROR_SYNC_INTERVAL_HOURS", _DEFAULT_INTERVAL_HOURS
    )
    initial_delay = _env_int(
        "JACQUARD_MIRROR_SYNC_INITIAL_DELAY_SECONDS", _DEFAULT_INITIAL_DELAY_SECONDS
    )

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        logger.error("jacquard_mirror_cron: no running event loop; cannot start.")
        return

    _task = loop.create_task(
        _loop(interval_hours * 3600, initial_delay),
        name="jacquard_mirror_cron",
    )


def stop_jacquard_mirror_cron() -> None:
    global _task
    if _task is None:
        return
    if not _task.done():
        _task.cancel()
    _task = None
