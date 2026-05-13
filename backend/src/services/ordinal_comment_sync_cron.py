"""Hourly cron for :mod:`ordinal_comment_sync`.

Transitional: Ordinal is being retired in the coming weeks. While
it's alive, this loop polls every recently-pushed draft for new
reviewer comments on a cadence tight enough that content engineers
see Ordinal feedback in Amphoreus within an hour. When Ordinal is
turned off, set ``ENABLE_ORDINAL_COMMENT_SYNC=false`` (or delete the
secret) and the loop becomes a no-op — the already-ingested rows
stay in ``draft_feedback`` as the historical record.

Env controls
------------
``ENABLE_ORDINAL_COMMENT_SYNC``           = "true" to start the loop
``ORDINAL_COMMENT_SYNC_INTERVAL_HOURS``   = interval in hours (default 1)
``ORDINAL_COMMENT_SYNC_WINDOW_DAYS``      = how far back to scan drafts (default 30)
``ORDINAL_COMMENT_SYNC_INITIAL_DELAY_SECONDS`` = delay before first pass (default 120)
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

_task: Optional[asyncio.Task] = None


def _env_flag_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("true", "1", "yes")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


async def _run_once(window_days: int) -> None:
    try:
        from backend.src.services.ordinal_comment_sync import ingest_all_recent
    except Exception:
        logger.exception("ordinal_comment_sync cron: import failed")
        return
    loop = asyncio.get_running_loop()
    try:
        stats = await loop.run_in_executor(None, lambda: ingest_all_recent(window_days=window_days))
    except Exception:
        logger.exception("ordinal_comment_sync cron: pass failed")
        return
    logger.info("ordinal_comment_sync cron: pass done — %s", stats)


async def _loop(interval_seconds: float, initial_delay: int, window_days: int) -> None:
    try:
        logger.info(
            "ordinal_comment_sync cron started (interval=%.1fh, initial_delay=%ds, window=%dd)",
            interval_seconds / 3600, initial_delay, window_days,
        )
        if initial_delay > 0:
            await asyncio.sleep(initial_delay)
        while True:
            await _run_once(window_days)
            await asyncio.sleep(interval_seconds)
    except asyncio.CancelledError:
        logger.info("ordinal_comment_sync cron: cancelled")
        raise
    except Exception:
        logger.exception("ordinal_comment_sync cron: unexpected error, loop exiting")


def start_ordinal_comment_sync_cron() -> None:
    """Idempotent. Opt-in via ENABLE_ORDINAL_COMMENT_SYNC=true."""
    global _task
    if not _env_flag_on("ENABLE_ORDINAL_COMMENT_SYNC"):
        logger.info(
            "ordinal_comment_sync cron disabled "
            "(set ENABLE_ORDINAL_COMMENT_SYNC=true to enable)."
        )
        return
    if _task is not None and not _task.done():
        return

    interval_hours = _env_float("ORDINAL_COMMENT_SYNC_INTERVAL_HOURS", 1.0)
    initial_delay  = _env_int("ORDINAL_COMMENT_SYNC_INITIAL_DELAY_SECONDS", 120)
    window_days    = _env_int("ORDINAL_COMMENT_SYNC_WINDOW_DAYS", 30)

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        logger.error("ordinal_comment_sync cron: no running event loop")
        return

    _task = loop.create_task(
        _loop(
            interval_seconds=interval_hours * 3600,
            initial_delay=initial_delay,
            window_days=window_days,
        ),
        name="ordinal_comment_sync_cron",
    )


def stop_ordinal_comment_sync_cron() -> None:
    global _task
    if _task is None:
        return
    if not _task.done():
        _task.cancel()
    _task = None
