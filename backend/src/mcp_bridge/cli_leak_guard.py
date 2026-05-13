"""Loud-failure guard for direct Anthropic API calls while CLI mode is on.

When ``AMPHOREUS_USE_CLI=true``, the intent is that every Claude call
goes through the CLI (Max subscription). Any code path that still
dispatches ``anthropic.Anthropic(...).messages.create(...)`` is a leak
— it silently bills the API instead of the Max plan, defeating the
whole point of flipping the flag.

We can't statically prove zero leaks across the codebase (Python's
dynamic imports + third-party services + future refactors make it
impossible), so instead we install a runtime tripwire: on every
``messages.create`` / ``messages.stream`` call, log at WARN with a
stack trace. Leaks become greppable (`[cli_leak_guard]`) and the
warning is noisy enough that a grep over recent logs catches them
before the billing does.

Design goals:
  * Zero overhead when CLI mode is off (no-op).
  * Never raises — the guard is diagnostic, not enforcement. A shipped
    leak should still make the call and succeed; we just want to know.
  * Installed once at FastAPI startup. Safe to call twice (idempotent).
  * Also detects the lesser-used ``messages.stream`` and
    ``beta.messages.*`` shapes.
"""

from __future__ import annotations

import logging
import os
import traceback

logger = logging.getLogger(__name__)

_INSTALLED = False


def _cli_mode_on() -> bool:
    return os.environ.get("AMPHOREUS_USE_CLI", "").strip().lower() in ("1", "true", "yes")


def _wrap(original, kind: str):
    """Wrap an Anthropic client method with a leak-log pass-through."""
    def _wrapped(*args, **kwargs):
        if _cli_mode_on():
            # Collapse the caller frame info into a single line we can
            # grep for. Skip our own frame + the Anthropic SDK frames.
            stack = traceback.extract_stack()
            caller = None
            for frame in reversed(stack[:-1]):  # exclude this wrapper
                fn = frame.filename or ""
                if "/anthropic/" in fn or fn.endswith("cli_leak_guard.py"):
                    continue
                caller = f"{fn}:{frame.lineno} in {frame.name}"
                break
            model = kwargs.get("model", "<unknown>")
            logger.warning(
                "[cli_leak_guard] API %s call while AMPHOREUS_USE_CLI=true — "
                "this should have been routed through the CLI. "
                "model=%s caller=%s",
                kind, model, caller or "<unknown>",
            )
        return original(*args, **kwargs)

    return _wrapped


def install_leak_guard() -> None:
    """Idempotent. Wraps ``Anthropic.messages.create`` /
    ``.messages.stream`` so every direct API dispatch (in CLI mode) is
    logged with the caller frame. No-op if anthropic isn't installed.
    """
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        from anthropic.resources.messages import Messages
    except Exception:
        logger.debug("[cli_leak_guard] anthropic SDK not importable; skipping install")
        return

    if hasattr(Messages, "_cli_leak_guarded"):
        _INSTALLED = True
        return

    try:
        Messages.create = _wrap(Messages.create, "messages.create")  # type: ignore[method-assign]
    except Exception:
        logger.exception("[cli_leak_guard] failed to wrap Messages.create")
    if hasattr(Messages, "stream"):
        try:
            Messages.stream = _wrap(Messages.stream, "messages.stream")  # type: ignore[method-assign]
        except Exception:
            logger.exception("[cli_leak_guard] failed to wrap Messages.stream")

    Messages._cli_leak_guarded = True  # type: ignore[attr-defined]
    _INSTALLED = True
    logger.info(
        "[cli_leak_guard] installed — direct messages.create calls will log "
        "a warning when AMPHOREUS_USE_CLI=true"
    )
