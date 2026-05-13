"""Nightly refresh loop for the post_embeddings corpus.

Invokes ``backend/scripts/embed_linkedin_posts.py --incremental`` once a day
(or at whatever interval :envvar:`POST_EMBEDDINGS_REFRESH_HOURS` specifies).
The script uses keyset-pagination from ``max(post_id)`` in
``post_embeddings``, so each run only embeds Jacquard rows newer than the
last watermark — typically <1000/day and <$0.05 in embedding spend.

Design choices:
  * Subprocess rather than in-process, so the script's synchronous HTTP
    loops never block the FastAPI event loop.
  * One task per process; idempotent start (no-op if already running).
  * Non-fatal: embedding failures log but do not crash the app.

Env controls:
  ``ENABLE_POST_EMBEDDINGS_CRON``  = "true" to turn the loop on
                                      (default: off — same opt-in posture
                                      as ENABLE_SYNC_LOOPS)
  ``POST_EMBEDDINGS_REFRESH_HOURS`` = interval in hours (default: 24)
  ``POST_EMBEDDINGS_INITIAL_DELAY_SECONDS`` = delay before first run
                                      (default: 600 — 10 minutes)

Manual invocation (no cron, no env var needed):
  ``python backend/scripts/embed_linkedin_posts.py --incremental``
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[3]
    / "backend"
    / "scripts"
    / "embed_linkedin_posts.py"
)

_DEFAULT_INTERVAL_HOURS = 24.0
_DEFAULT_INITIAL_DELAY_SECONDS = 600  # 10 minutes after boot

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
    """Execute one incremental refresh via subprocess. Non-fatal on failure."""
    if not _SCRIPT_PATH.exists():
        logger.warning("post_embeddings cron: script not found at %s", _SCRIPT_PATH)
        return

    cmd = [sys.executable, str(_SCRIPT_PATH), "--incremental"]
    logger.info("post_embeddings cron: running %s", " ".join(cmd))
    loop = asyncio.get_running_loop()
    try:
        proc = await loop.run_in_executor(
            None,
            lambda: subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3 * 3600,  # hard cap 3h — incremental should take seconds
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            ),
        )
    except subprocess.TimeoutExpired:
        logger.error("post_embeddings cron: script timed out after 3h")
        return
    except Exception:
        logger.exception("post_embeddings cron: subprocess failed to launch")
        return

    # Log last few lines for observability without flooding
    tail = "\n".join((proc.stdout or "").splitlines()[-10:])
    err_tail = "\n".join((proc.stderr or "").splitlines()[-10:])
    if proc.returncode == 0:
        logger.info(
            "post_embeddings cron: incremental refresh done. stdout tail:\n%s",
            tail,
        )
    else:
        logger.error(
            "post_embeddings cron: script exited %d. stdout tail:\n%s\nstderr tail:\n%s",
            proc.returncode, tail, err_tail,
        )


async def _loop(interval_seconds: float, initial_delay_seconds: int) -> None:
    """Forever loop. Sleeps, refreshes, repeats."""
    try:
        logger.info(
            "post_embeddings cron started (interval=%.1fh, initial_delay=%ds)",
            interval_seconds / 3600, initial_delay_seconds,
        )
        if initial_delay_seconds > 0:
            await asyncio.sleep(initial_delay_seconds)
        while True:
            await _run_once()
            await asyncio.sleep(interval_seconds)
    except asyncio.CancelledError:
        logger.info("post_embeddings cron: cancelled, exiting loop")
        raise
    except Exception:
        logger.exception("post_embeddings cron: unexpected error, loop exiting")


def start_post_embeddings_cron() -> None:
    """Idempotent starter. Safe to call multiple times.

    Opt-in only: requires ``ENABLE_POST_EMBEDDINGS_CRON=true``. This mirrors
    the posture used by ``ENABLE_SYNC_LOOPS`` — no background jobs fire
    automatically without explicit env opt-in, to keep local dev quiet.
    """
    global _task
    if not _env_flag_on("ENABLE_POST_EMBEDDINGS_CRON"):
        logger.info(
            "post_embeddings cron disabled "
            "(set ENABLE_POST_EMBEDDINGS_CRON=true to enable)."
        )
        return
    if _task is not None and not _task.done():
        logger.debug("post_embeddings cron already running; skipping start.")
        return

    interval_hours = _env_float("POST_EMBEDDINGS_REFRESH_HOURS", _DEFAULT_INTERVAL_HOURS)
    initial_delay = _env_int(
        "POST_EMBEDDINGS_INITIAL_DELAY_SECONDS", _DEFAULT_INITIAL_DELAY_SECONDS
    )

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        logger.error("post_embeddings cron: no running event loop; cannot start.")
        return

    _task = loop.create_task(
        _loop(interval_seconds=interval_hours * 3600, initial_delay_seconds=initial_delay),
        name="post_embeddings_cron",
    )


def stop_post_embeddings_cron() -> None:
    """Cancel the loop task. Idempotent."""
    global _task
    if _task is None:
        return
    if not _task.done():
        _task.cancel()
    _task = None
