"""Claude CLI adapter — run agent loops through `claude` instead of the API.

Drop-in replacements for the API-based agent entry points that invoke
the Claude CLI with MCP servers for tool access. Uses the user's
Claude Max subscription instead of per-token API billing.

ZERO changes to existing agent code. The adapter builds the same
system prompt + user message, writes a temp MCP config, and invokes:

    claude -p "user message" \
        --system-prompt-file /tmp/system.txt \
        --mcp-config /tmp/mcp.json \
        --strict-mcp-config \
        --output-format json \
        --model opus \
        --permission-mode bypassPermissions \
        --max-turns 8

Then parses the JSON output to extract the submit_reaction call.

Activate by setting AMPHOREUS_USE_CLI=1 in the environment.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# Concurrency cap
# ---------------------------------------------------------------------------
# Claude Max's rate limits are per-account and shared across every CLI
# subprocess that auths with the same OAuth session. Running Stelle +
# Cyrene + an Irontomb critique in parallel against the same Max
# account burns through the 5h window way faster than running them
# serially — same messages, much tighter pack. Worse: two subprocesses
# that write to the same ``~/.claude/`` session dir can corrupt each
# other's state (rare but observed).
#
# AMPHOREUS_CLI_MAX_CONCURRENCY caps how many CLI subprocesses we'll
# have in flight at once. Default is unlimited (0) for local dev where
# a single human is the only caller anyway. Production Fly should set
# it to 1 or 2 — see DEPLOY.md "Claude CLI on Fly" for the full trade.
# Counter is process-local; multi-machine fly deploys would bypass it,
# but we currently run a single machine.

def _max_concurrency() -> int:
    raw = os.environ.get("AMPHOREUS_CLI_MAX_CONCURRENCY", "").strip()
    try:
        n = int(raw) if raw else 0
    except ValueError:
        n = 0
    return max(0, n)


_cli_semaphore: Optional[threading.Semaphore] = None
_cli_semaphore_lock = threading.Lock()

# Per-thread reentrancy counter for the CLI concurrency gate. The outer
# acquire bumps to 1; nested acquires from the SAME thread bump higher
# without touching the underlying semaphore (and their matching releases
# only decrement the counter). Without this, run_stelle_cli — itself
# gated — would deadlock on its own slot whenever _process_result called
# cli_single_shot (also gated) for any post that missed the submit_draft
# dedup. threading.Semaphore is not reentrant, so the inner acquire would
# wait the full TIMEOUT_SECONDS before raising. 2026-05-07.
_holding_slot = threading.local()


def _get_cli_semaphore() -> Optional[threading.Semaphore]:
    """Lazily create the semaphore on first access. None = unlimited."""
    global _cli_semaphore
    cap = _max_concurrency()
    if cap <= 0:
        return None
    with _cli_semaphore_lock:
        if _cli_semaphore is None:
            _cli_semaphore = threading.Semaphore(cap)
    return _cli_semaphore


class _cli_concurrency_guard:
    """Context manager that blocks when the configured CLI concurrency
    ceiling is hit. No-op when unlimited. Reentrant per-thread: a thread
    that already holds the slot can re-enter freely (e.g. _process_result
    calling cli_single_shot from inside run_stelle_cli). Timeouts raise so
    one stuck subprocess from a DIFFERENT thread can't stall every future
    CLI call forever."""

    TIMEOUT_SECONDS = 30 * 60  # 30 min — longer than a typical Stelle run

    def __enter__(self):
        sem = _get_cli_semaphore()
        self._sem = sem
        self._we_acquired = False
        if sem is None:
            return self
        depth = getattr(_holding_slot, "depth", 0)
        if depth > 0:
            _holding_slot.depth = depth + 1
            return self
        t0 = time.time()
        got = sem.acquire(timeout=self.TIMEOUT_SECONDS)
        if not got:
            raise RuntimeError(
                "[claude_cli] concurrency semaphore timeout — another "
                "thread held the slot for >30m"
            )
        self._we_acquired = True
        _holding_slot.depth = 1
        waited = time.time() - t0
        if waited > 1:
            logger.info("[claude_cli] waited %.1fs for concurrency slot", waited)
        return self

    def __exit__(self, *args):
        if self._sem is None:
            return
        depth = getattr(_holding_slot, "depth", 0)
        if depth > 1:
            _holding_slot.depth = depth - 1
            return
        if self._we_acquired:
            _holding_slot.depth = 0
            self._sem.release()


def _gated_cli_call(fn):
    """Decorator: wrap the decorated entry point so it acquires the
    concurrency semaphore for its whole duration. Applied to the four
    public CLI entry points (``run_stelle_cli``, ``run_cyrene_cli``,
    ``simulate_flame_chase_journey_cli``, ``cli_single_shot``) so every
    path that calls ``claude -p`` goes through the same cap."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _cli_concurrency_guard():
            return fn(*args, **kwargs)
    return wrapper


def _cli_env() -> dict:
    """Return the env dict used for every `claude` subprocess we spawn.

    Honours ``AMPHOREUS_CLAUDE_CONFIG_DIR`` so the production pipeline can
    use a separate Max account from the developer's interactive Claude
    Code sessions. The variable is forwarded to the CLI as
    ``CLAUDE_CONFIG_DIR``, which the CLI uses to locate OAuth credentials,
    settings, and session history. If unset, the subprocess inherits the
    parent's environment unchanged (i.e. uses ``~/.claude/`` like normal),
    so this is backward-compatible.

    One-time setup for the dedicated account::

        mkdir -p ~/.claude-amphoreus
        CLAUDE_CONFIG_DIR=~/.claude-amphoreus claude login
        export AMPHOREUS_CLAUDE_CONFIG_DIR=~/.claude-amphoreus  # in backend env
    """
    env = os.environ.copy()
    # Strip ANTHROPIC_API_KEY so the CLI uses OAuth (Max plan) instead of
    # falling back to API-key billing. The backend needs the key for its
    # own direct Anthropic SDK calls, but CLI subprocesses must authenticate
    # via the Max plan's OAuth token in the keychain / CLAUDE_CONFIG_DIR.
    env.pop("ANTHROPIC_API_KEY", None)
    # Also strip the billing helper that the SDK sometimes reads.
    env.pop("ANTHROPIC_AUTH_TOKEN", None)
    override = os.environ.get("AMPHOREUS_CLAUDE_CONFIG_DIR", "").strip()
    if override:
        env["CLAUDE_CONFIG_DIR"] = os.path.expanduser(override)
    # The Fly image runs as root (docker-entrypoint.sh needs root to
    # symlink the persistent volume into /app/* paths). Claude Code
    # refuses ``--dangerously-skip-permissions`` / ``--permission-mode
    # bypassPermissions`` for root unless IS_SANDBOX=1 is set — it's
    # the standard container-escape-hatch the CLI recognises. Without
    # this, every CLI subprocess dies with
    # "--dangerously-skip-permissions cannot be used with root/sudo
    # privileges for security reasons". Safe to set unconditionally;
    # no effect outside the CLI's own permission check.
    env.setdefault("IS_SANDBOX", "1")
    return env


# ---------------------------------------------------------------------------
# Usage tracking (equivalent cost, not real spend)
# ---------------------------------------------------------------------------

# Map CLI --model shorthand to the billing-grade model id used by price_call.
# "opus" / "sonnet" / "haiku" are the CLI's aliases; they resolve to whatever
# the CLI considers the current default for that tier. We bill against our
# current canonical id for that tier.
_CLI_MODEL_TO_BILLING = {
    "opus": "claude-opus-4-6",
    "sonnet": "claude-sonnet-4-6",
    "haiku": "claude-haiku-4-5",
}


def _parse_cli_usage(stdout: str) -> dict | None:
    """Extract token usage from CLI stream-json or json stdout.

    The CLI emits a terminal `result` event (stream-json) or a single
    result object (json) with a ``usage`` block shaped like:

        {"input_tokens": N, "output_tokens": N,
         "cache_creation_input_tokens": N, "cache_read_input_tokens": N}

    Returns None if no usage info is parseable. Never raises.
    """
    if not stdout:
        return None

    usage = None
    try:
        obj = json.loads(stdout.strip())
        if isinstance(obj, dict) and isinstance(obj.get("usage"), dict):
            usage = obj["usage"]
    except json.JSONDecodeError:
        pass

    if usage is None:
        for line in stdout.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "result" and isinstance(event.get("usage"), dict):
                usage = event["usage"]

    if not usage:
        return None

    return {
        "input_tokens": int(usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "cache_creation_tokens": int(
            usage.get("cache_creation_input_tokens")
            or usage.get("cache_creation_tokens")
            or 0
        ),
        "cache_read_tokens": int(
            usage.get("cache_read_input_tokens")
            or usage.get("cache_read_tokens")
            or 0
        ),
    }


def _record_cli_usage(
    *,
    stdout: str,
    cli_model: str,
    call_kind: str,
    client_slug: str | None = None,
    duration_ms: int | None = None,
    error: str | None = None,
) -> None:
    """Parse CLI stdout for usage and insert an equivalent-cost row.

    Writes with provider='anthropic_cli' so the admin dashboard can
    distinguish zero-dollar Max-plan usage from actual API spend. Cost
    is computed as if the same tokens had gone through the API, so ops
    can see "savings from CLI = sum(anthropic_cli.cost_usd)".
    """
    try:
        usage = _parse_cli_usage(stdout)
        if usage is None:
            logger.debug("[CLI-usage] No usage block in stdout for %s", call_kind)
            return

        billing_model = _CLI_MODEL_TO_BILLING.get(cli_model, cli_model)

        from backend.src.usage.recorder import record_usage_event
        record_usage_event(
            provider="anthropic_cli",
            model=billing_model,
            call_kind="messages",
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            cache_creation_tokens=usage["cache_creation_tokens"],
            cache_read_tokens=usage["cache_read_tokens"],
            client_slug=client_slug,
            duration_ms=duration_ms,
            error=error,
        )
    except Exception as e:
        logger.warning("[CLI-usage] Failed to record usage for %s: %s", call_kind, e)


# ---------------------------------------------------------------------------
# Irontomb via CLI
# ---------------------------------------------------------------------------

@_gated_cli_call
def simulate_flame_chase_journey_cli(
    company: str,
    draft_text: str,
    zeitgeist_block: str | None = None,
    precedent_block: str | None = None,
) -> dict[str, Any]:
    """Drop-in replacement for irontomb.simulate_flame_chase_journey().

    Builds the same system prompt and user message, then runs the
    simulation through `claude` CLI with the Irontomb MCP server
    instead of the Anthropic API.

    ``zeitgeist_block`` (2026-05-03) is a pre-formatted markdown
    section piped from the caller (typically Stelle's MCP server,
    which holds session state from her query_topic_engagement_distribution
    calls). When present, gets baked into Irontomb's system prompt so
    her reactions are grounded in corpus saturation numbers rather
    than individual-reader-novelty intuition. The acerbic-tone
    formatter lives in stelle_server.py — Irontomb just receives the
    finished block and embeds it in the cached system prompt.

    ``precedent_block`` (2026-05-06) is a pre-formatted PRECEDENT
    COMPARISON block that stelle_server.py builds by calling
    search_hook on the draft's own hook. Top-3 semantically-similar
    high-engagement hooks are surfaced inline so Irontomb's verdict
    can address precedent gap directly. Stelle then iterates against
    a critique that explicitly compares her hook to what's actually
    landed, rather than getting prose feedback in a precedent-free
    vacuum.
    """
    from backend.src.agents.irontomb import (
        _build_system_prompt,
        _draft_hash,
        _format_calibration_block,
        _format_cross_client_block,
        _load_scored_observations,
        _IRONTOMB_MAX_TURNS,
    )

    draft_text = (draft_text or "").strip()
    if not draft_text:
        return {"_error": "draft_text is required"}

    t0 = time.time()

    # Build the same context that the API path uses. Transcripts
    # (audience_context) were dropped 2026-04-30 — Irontomb is the
    # audience, not the client; the audience never reads interview
    # transcripts. Only engagement triples + cross-client substrate
    # are audience-relevant.
    observations = _load_scored_observations(company)
    calibration_block = _format_calibration_block(observations)
    cross_client_block = _format_cross_client_block(company)
    system_prompt = _build_system_prompt(
        n_scored_obs=len(observations),
        calibration_block=calibration_block,
        cross_client_block=cross_client_block,
    )

    precedent_section = ""
    if precedent_block and precedent_block.strip():
        precedent_section = (
            "=== PRECEDENT COMPARISON ===\n"
            f"{precedent_block.strip()}\n"
            "=== END PRECEDENT ===\n\n"
            "Two precedent sections above. The CLIENT TOP HOOKS list "
            "is the most important: those are what this specific "
            "audience has actually rewarded. If the draft's opening "
            "diverges in SHAPE from those hooks (e.g. they're all "
            "first-person specific moments and the draft is an event "
            "recap), call that out explicitly as shape-orphan and "
            "name the specific client hook the draft should be "
            "inheriting rhythm from. The SIMILAR BANK HOOKS section "
            "is secondary — it shows what's adjacent to the draft's "
            "current shape; if the draft's neighbors are all "
            "low-engagement event recaps and the client's top hooks "
            "are first-person confessions, the verdict should pull "
            "the writer toward the client shape, not validate the "
            "draft's current shape just because it has neighbors.\n\n"
        )

    user_message = (
        "Here is the draft LinkedIn post you are evaluating. "
        "You've already read the calibration examples from this "
        "client's real history above. Predict how this specific "
        "audience will react to THIS draft, anchored in what you "
        "saw happen to comparable past posts. If the draft is in "
        "territory the examples don't cover, retrieve more "
        "comparables first; otherwise submit_reaction directly.\n\n"
        f"{precedent_section}"
        "=== DRAFT ===\n"
        f"{draft_text}\n"
        "=== END DRAFT ==="
    )

    # Write temp files for the CLI
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, prefix="irontomb_sys_"
    ) as f:
        f.write(system_prompt)
        system_prompt_file = f.name

    mcp_config = {
        "mcpServers": {
            "irontomb-tools": {
                "command": "python3",
                "args": [
                    str(_PROJECT_ROOT / "backend" / "src" / "mcp_bridge" / "irontomb_server.py"),
                ],
                "env": {
                    "IRONTOMB_COMPANY": company,
                    # Forward relevant env vars
                    "SUPABASE_URL": os.environ.get("SUPABASE_URL", ""),
                    "SUPABASE_KEY": os.environ.get("SUPABASE_KEY", ""),
                    "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", ""),
                    "PINECONE_API_KEY": os.environ.get("PINECONE_API_KEY", ""),
                },
            }
        }
    }

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, prefix="irontomb_mcp_"
    ) as f:
        json.dump(mcp_config, f)
        mcp_config_file = f.name

    try:
        # Pipe user_message via stdin (input=) instead of passing it
        # as the positional prompt. ARG_MAX (~128KB on Linux) trips
        # silently when the bundle + draft + voice context grows
        # past it — exact failure mode hit on Heather's 2026-05-06
        # ENR FutureTech batch ("model call failed: [Errno 7]
        # Argument list too long: 'claude'"). claude -p reads the
        # user prompt from stdin when no positional prompt is given.
        cmd = [
            "claude",
            "-p",
            "--system-prompt-file", system_prompt_file,
            "--mcp-config", mcp_config_file,
            "--strict-mcp-config",
            "--output-format", "stream-json",
            "--verbose",
            "--model", "opus",
            "--permission-mode", "bypassPermissions",
            "--max-turns", str(_IRONTOMB_MAX_TURNS),
            # NOTE: do NOT use --bare here. --bare disables OAuth and
            # falls back to API key auth, bypassing the Max plan.
        ]

        logger.info("[CLI] Running Irontomb simulation for %s via claude CLI...", company)

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            input=user_message,
            cwd=str(_PROJECT_ROOT),
            env=_cli_env(),
        )

        elapsed = time.time() - t0
        dh = _draft_hash(draft_text)

        _record_cli_usage(
            stdout=proc.stdout or "",
            cli_model="opus",
            call_kind="irontomb_cli",
            client_slug=company,
            duration_ms=int(elapsed * 1000),
            error=None if proc.returncode == 0 else f"exit {proc.returncode}",
        )

        if proc.returncode != 0:
            logger.warning("[CLI] claude exited %d: %s", proc.returncode, proc.stderr[:500])
            return {
                "_error": f"claude CLI exited {proc.returncode}: {proc.stderr[:200]}",
                "_draft_hash": dh,
                "_elapsed_s": round(elapsed, 1),
                "_via": "cli",
            }

        # Parse stream-json output to find submit_reaction tool call
        reaction = _extract_reaction_from_stream(proc.stdout)

        if reaction is None:
            # Fallback: try single JSON format
            reaction = _extract_reaction_from_json(proc.stdout)

        if reaction is None:
            logger.warning("[CLI] Could not extract reaction from output")
            return {
                "_error": "No submit_reaction found in CLI output",
                "_draft_hash": dh,
                "_elapsed_s": round(elapsed, 1),
                "_via": "cli",
                "_raw_stdout_tail": proc.stdout[-500:] if proc.stdout else "",
            }

        # Build the same return shape as the API path. ``anchors`` is
        # the new first-class list (zero, one, or many inline anchors);
        # ``anchor`` (singular) is synthesized from the first anchor's
        # quote for back-compat with the convergence_log column and
        # trajectory snapshots.
        anchors = reaction.get("anchors")
        if not isinstance(anchors, list):
            anchors = []
        legacy_anchor = reaction.get("anchor")
        if not legacy_anchor:
            legacy_anchor = (anchors[0].get("quote", "") if anchors else "")
        result = {
            "reaction": reaction.get("reaction", ""),
            "anchors": anchors,
            "anchor":  legacy_anchor,
            "_draft_hash": dh,
            "_via": "cli",
            "_elapsed_s": round(elapsed, 1),
            "_cost_usd": 0.0,  # Max plan — no per-token cost
        }
        return result

    except subprocess.TimeoutExpired:
        return {
            "_error": "claude CLI timed out after 300s",
            "_draft_hash": _draft_hash(draft_text),
            "_via": "cli",
        }
    except FileNotFoundError:
        return {
            "_error": "claude CLI not found — is Claude Code installed?",
            "_draft_hash": _draft_hash(draft_text),
            "_via": "cli",
        }
    finally:
        # Clean up temp files
        for f in (system_prompt_file, mcp_config_file):
            try:
                os.unlink(f)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

def _extract_reaction_from_stream(stdout: str) -> Optional[dict]:
    """Parse stream-json output to find submit_reaction tool call.

    The Claude CLI prefixes MCP tool names with the server name:
    e.g. "mcp__irontomb-tools__submit_reaction". We match on the
    suffix "submit_reaction" to handle this.
    """
    for line in stdout.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue

        # Look for tool_use blocks in assistant messages
        if event.get("type") == "assistant":
            message = event.get("message", {})
            for block in message.get("content", []):
                if (
                    block.get("type") == "tool_use"
                    and (block.get("name", "").endswith("submit_reaction"))
                ):
                    return block.get("input", {})

        # Also check content_block_start events
        if event.get("type") == "content_block_start":
            block = event.get("content_block", {})
            if (
                block.get("type") == "tool_use"
                and (block.get("name", "").endswith("submit_reaction"))
            ):
                return block.get("input", {})

    return None


def _extract_reaction_from_json(stdout: str) -> Optional[dict]:
    """Parse CLI JSON output and extract submit_reaction arguments.

    The CLI's JSON output has a `result` field with the model's final
    text. But the submit_reaction tool call happened during the tool
    loop — its arguments were passed to the MCP server which echoed
    them back. The model's `result` text often summarizes its prediction.

    Strategy: look for the reaction/anchor fields in the result text
    (the MCP server echoes back the submitted fields as JSON).
    """
    try:
        cli_result = json.loads(stdout.strip())
    except json.JSONDecodeError:
        return None

    result_text = cli_result.get("result", "")

    # The new schema has nested objects under ``anchors`` (a list of
    # {quote, reaction}), so the old ``\{[^{}]*\}`` matcher would
    # truncate on the inner braces. Use a depth-aware brace walker
    # instead. Look for the first JSON object that contains the
    # ``"reaction"`` key.
    import re
    for m in re.finditer(r'"reaction"\s*:', result_text):
        # Walk backward from the match to the opening brace, then
        # forward through balanced braces to find the closing one.
        i = m.start()
        # Find the enclosing '{' (scan back over balanced braces)
        depth = 0
        start = -1
        for j in range(i, -1, -1):
            ch = result_text[j]
            if ch == '}':
                depth += 1
            elif ch == '{':
                if depth == 0:
                    start = j
                    break
                depth -= 1
        if start < 0:
            continue
        # Forward-scan for the matching close '}'
        depth = 0
        end = -1
        in_str = False
        esc = False
        for k in range(start, len(result_text)):
            ch = result_text[k]
            if esc:
                esc = False; continue
            if ch == '\\' and in_str:
                esc = True; continue
            if ch == '"':
                in_str = not in_str; continue
            if in_str:
                continue
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    end = k
                    break
        if end < 0:
            continue
        try:
            data = json.loads(result_text[start:end+1])
            if isinstance(data, dict) and "reaction" in data:
                return data
        except json.JSONDecodeError:
            continue

    # Try parsing the entire result as JSON
    try:
        data = json.loads(result_text)
        if isinstance(data, dict) and "reaction" in data:
            return data
    except (json.JSONDecodeError, TypeError):
        pass

    # No prose-extraction fallback — if the tool call didn't surface
    # structured reaction/anchor fields, return None so the caller can
    # error cleanly rather than synthesize spurious content.
    return None


# ---------------------------------------------------------------------------
# Single-shot CLI call (for compaction, why-post, image suggestion, etc.)
# ---------------------------------------------------------------------------

@_gated_cli_call
def cli_single_shot(
    prompt: str,
    system_prompt: str | None = None,
    model: str = "opus",
    max_tokens: int = 4096,
    timeout: int = 60,
) -> str | None:
    """Run a single-shot Claude CLI call and return the text response.

    Drop-in replacement for:
        resp = client.messages.create(model=..., messages=[...])
        text = resp.content[0].text

    ``timeout`` is seconds to wait for the subprocess. Default 60s suits
    short helpers (why-post, image-suggestion). Pass a longer value for
    large-output calls like the progress-report HTML generator.
    """
    # Pipe prompt via stdin to avoid ARG_MAX on long inputs (e.g.
    # Cyrene's voice-summary helper passing in entire transcript
    # bodies). claude -p reads from stdin when the positional prompt
    # is omitted.
    cmd = [
        "claude",
        "-p",
        "--output-format", "json",
        "--model", model,
        "--permission-mode", "bypassPermissions",
        "--tools", "",  # no tools needed for single-shot
    ]

    if system_prompt:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, prefix="cli_sys_"
        ) as f:
            f.write(system_prompt)
            sys_file = f.name
        cmd.extend(["--system-prompt-file", sys_file])
    else:
        sys_file = None

    try:
        _t0 = time.time()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            input=prompt,
            cwd=str(_PROJECT_ROOT),
            env=_cli_env(),
        )
        _elapsed_ms = int((time.time() - _t0) * 1000)

        _record_cli_usage(
            stdout=proc.stdout or "",
            cli_model=model,
            call_kind="single_shot",
            duration_ms=_elapsed_ms,
            error=None if proc.returncode == 0 else f"exit {proc.returncode}",
        )

        if proc.returncode != 0:
            logger.warning("[CLI] single-shot failed: %s", proc.stderr[:200])
            return None

        result = json.loads(proc.stdout)
        return result.get("result", "")

    except Exception as e:
        logger.warning("[CLI] single-shot error: %s", e)
        return None
    finally:
        if sys_file:
            try:
                os.unlink(sys_file)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Aglaea via CLI (comfort scoring with MCP tool-call output)
# ---------------------------------------------------------------------------

@_gated_cli_call
def aglaea_score_cli(
    user_text: str,
    system_prompt: str,
    model: str = "opus",
    max_tokens: int = 2000,
    timeout: int = 180,
) -> dict[str, Any]:
    """Aglaea comfort-score call routed through Claude CLI + an MCP
    server with a single terminal tool ``submit_comfort_score``.

    Drop-in replacement for the old ``cli_single_shot`` Aglaea path,
    which relied on the model emitting free-form JSON in its assistant
    text — fragile (occasional empty / refusal-shaped responses caused
    Stelle to burn turns on null comfort scores). This wrapper forces
    the model into a tool call to satisfy the agent contract; the
    args are schema-validated and extracted from the stream-json
    ``tool_use`` event regardless of what surrounding prose the model
    emits.

    Returns a dict with keys ``score`` (int 0-10), ``summary`` (str),
    ``flagged_spans`` (list[{quote, reason}]). On failure returns
    ``{"_error": ..., "score": None, "summary": "", "flagged_spans": []}``
    so callers can degrade gracefully without crashing the parent loop.

    Args:
        user_text: prompt body — the voice-signal block + DRAFT block
            that Aglaea's ``_call_model`` builds.
        system_prompt: Aglaea's system prompt.
        model: CLI model alias (default ``opus``). Aglaea is voice-
            sensitive — it sees a lot of FOC text and renders a
            judgment about author identity. Opus is the default.
        max_tokens: per-CLI-turn cap (default 2000).
        timeout: subprocess timeout, seconds (default 180). Aglaea
            usually completes in 30-60s; the larger cap absorbs Max-
            account warm-up jitter without false-failing.
    """
    t0 = time.time()

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, prefix="aglaea_sys_"
    ) as f:
        f.write(system_prompt)
        system_prompt_file = f.name

    mcp_config = {
        "mcpServers": {
            "aglaea-tools": {
                "command": "python3",
                "args": [
                    str(_PROJECT_ROOT / "backend" / "src" / "mcp_bridge" / "aglaea_server.py"),
                ],
                # No env needed — submit_comfort_score is stateless.
                "env": {},
            }
        }
    }

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, prefix="aglaea_mcp_"
    ) as f:
        json.dump(mcp_config, f)
        mcp_config_file = f.name

    try:
        # Pipe user_text via stdin (input=) to avoid ARG_MAX on long
        # inputs. Aglaea's user_text concatenates the voice-signal
        # block + draft + context — exact failure mode hit on the
        # 2026-05-06 ENR FutureTech batch ("model call failed:
        # [Errno 7] Argument list too long: 'claude'"). claude -p
        # reads the user prompt from stdin when no positional prompt
        # is given.
        cmd = [
            "claude",
            "-p",
            "--system-prompt-file", system_prompt_file,
            "--mcp-config", mcp_config_file,
            "--strict-mcp-config",
            "--output-format", "stream-json",
            "--verbose",
            "--model", model,
            "--permission-mode", "bypassPermissions",
            # Aglaea's loop: think → submit_comfort_score → done. 4
            # turns covers think + tool call + ack with margin.
            "--max-turns", "4",
        ]

        logger.info("[CLI-Aglaea] Running comfort score (model=%s)...", model)

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            input=user_text,
            cwd=str(_PROJECT_ROOT),
            env=_cli_env(),
        )

        elapsed = time.time() - t0

        _record_cli_usage(
            stdout=proc.stdout or "",
            cli_model=model,
            call_kind="aglaea_cli",
            duration_ms=int(elapsed * 1000),
            error=None if proc.returncode == 0 else f"exit {proc.returncode}",
        )

        if proc.returncode != 0:
            logger.warning(
                "[CLI-Aglaea] claude exited %d: %s",
                proc.returncode, proc.stderr[:300],
            )
            return {
                "_error": f"claude CLI exited {proc.returncode}: {proc.stderr[:200]}",
                "score": None,
                "summary": "",
                "flagged_spans": [],
                "_via": "cli",
                "_elapsed_s": round(elapsed, 1),
            }

        # Parse stream-json output — find the submit_comfort_score
        # tool_use event and pull its input dict.
        scored = _extract_tool_input_from_stream(
            proc.stdout, tool_name_suffix="submit_comfort_score",
        )

        if scored is None:
            logger.warning(
                "[CLI-Aglaea] no submit_comfort_score in CLI output. "
                "stdout tail: %s", proc.stdout[-500:],
            )
            return {
                "_error": "submit_comfort_score not called",
                "score": None,
                "summary": "",
                "flagged_spans": [],
                "_via": "cli",
                "_elapsed_s": round(elapsed, 1),
                "_raw_stdout_tail": proc.stdout[-500:],
            }

        # Normalize score: schema enforces int 0-10 but be defensive.
        score = scored.get("score")
        try:
            score = int(score) if score is not None else None
        except Exception:
            score = None

        spans = scored.get("flagged_spans") or []
        if not isinstance(spans, list):
            spans = []

        return {
            "score":         score,
            "summary":       (scored.get("summary") or "")[:200],
            "flagged_spans": spans,
            "_model":        model,
            "_via":          "cli",
            "_elapsed_s":    round(elapsed, 1),
            "_cost_usd":     0.0,  # Max plan — no per-token cost
        }

    except subprocess.TimeoutExpired:
        return {
            "_error": f"claude CLI timed out after {timeout}s",
            "score": None,
            "summary": "",
            "flagged_spans": [],
            "_via": "cli",
        }
    except FileNotFoundError:
        return {
            "_error": "claude CLI not found — is Claude Code installed?",
            "score": None,
            "summary": "",
            "flagged_spans": [],
            "_via": "cli",
        }
    finally:
        for f in (system_prompt_file, mcp_config_file):
            try:
                os.unlink(f)
            except Exception:
                pass


def _extract_tool_input_from_stream(
    stdout: str, tool_name_suffix: str,
) -> Optional[dict]:
    """Generic version of ``_extract_reaction_from_stream`` — pull the
    ``input`` dict from the first stream-json ``tool_use`` event whose
    name ends in ``tool_name_suffix``. The CLI prefixes MCP tool names
    with the server name (``mcp__<server>__<tool>``), so we match on
    suffix.
    """
    for line in stdout.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue

        if event.get("type") == "assistant":
            message = event.get("message", {})
            for block in message.get("content", []):
                if (
                    block.get("type") == "tool_use"
                    and (block.get("name", "").endswith(tool_name_suffix))
                ):
                    return block.get("input", {})

        if event.get("type") == "content_block_start":
            block = event.get("content_block", {})
            if (
                block.get("type") == "tool_use"
                and (block.get("name", "").endswith(tool_name_suffix))
            ):
                return block.get("input", {})

    return None


# ---------------------------------------------------------------------------
# Stelle recon (feature-discovery) phase
# ---------------------------------------------------------------------------
#
# This phase runs BEFORE drafting in run_stelle_cli. Separate subprocess,
# separate MCP toolbelt (stelle_recon_server.py — discovery tools only,
# no submit_draft / no Irontomb / no Aglaea). Phase ordering is enforced
# by mechanism, not by prompt instruction.
#
# The recon agent's only job: investigate what predicts engagement for
# this client + the current LinkedIn moment, write findings to
# scratch/recon.md. The drafting subprocess that follows reads the file
# as additional context (the workspace --add-dir already covers it).

_STELLE_RECON_MAX_TURNS = 100

_RECON_SYSTEM_PROMPT = """\
You are Stelle's pre-drafting research phase. The drafting agent that \
follows you cannot start writing until you finish — that's structural. \
Your job is to give them an evidence-grounded picture of what the \
corpus looks like for this client and topic territory before they \
write a single sentence.

# What you're looking for

Engagement = a reader feels happy enough about reading a post that \
they want to do something — react, comment, forward, save. That's \
the bar. Your job is to surface the engagement-grounded data the \
drafting agent needs to write something that clears it.

You are NOT theorizing about what makes posts go viral. You are not \
producing prose hypotheses about audience psychology. You are pulling \
real posts with real reaction counts and writing down what you observed.

# What's in the data

The corpus you have access to is 397k LinkedIn posts mirrored from \
Jacquard, with the engagement-grounded subset (~112k) embedded in \
pgvector for semantic retrieval. The rows are already feature-engineered: \
each post has `engagement_score`, `total_reactions`, `hook` (extracted \
opener), `hook_type`, `format_archetype`, `target_persona`, `tone`, \
`topic_tags[]`, `is_outlier`, `quality_score`. Use these fields when \
you query — they're real signal, not labels you need to re-derive.

# Tools

**Engagement-grounded retrieval (use heavily — these query the 112k \
embedded subset of the corpus):**

- `retrieve_similar_posts(query, k, exclude_creator, min_reactions)` — \
semantic nearest-neighbour over the corpus. Each result returns full \
post text + real reaction counts. Vary `query` widely: hook shapes, \
closer shapes, topic angles, voice registers, structural patterns \
you want to study. The canonical tool for "what does this look like \
in the wild." Always pass `exclude_creator=<this FOC's username>` so \
you don't get the client's own posts back.

- `retrieve_recent_peer_bangers(query, lookback_days, min_reactions)` — \
same corpus filtered to recent posts, re-ranked by engagement within \
the window. Use this for "what's landing right now" queries — the \
static corpus has 2024-era hits that are dead in 2026. Default \
lookback ~14-30 days.

- `retrieve_proven_format_exemplars(query, exclude_creator)` — \
Piece-1 cluster-validated exemplars: posts in HDBSCAN structural \
clusters where ≥3 distinct creators have outperformed their own \
baseline. These are formats that proved to work multiple times \
across the corpus, not single-creator viral flukes. Returns empty \
list when the cluster compute hasn't run yet — that's normal, fall \
back to retrieve_similar_posts.

- `query_observations(...)` — THIS client's own scored history: \
drafts paired with real published versions + T+7d engagement. The \
densest voice + audience signal you have for this specific FOC.

- `execute_python(code)` — sandboxed Python with the client's \
observations pre-loaded as `observations`. Compute aggregates, \
regex hooks, count distributional features. Useful for questions \
like "what's the median hook length for this client's top decile" \
or "do their high-reaction posts share specific structural cues."

**Workspace + live external:**

- `Read` — workspace files (transcripts, profile, post-history, \
research files, account.md).
- `Write` — save findings to `scratch/recon.md`. Append as you go; \
don't wait until the end to write everything at once.
- `WebSearch` — for things NOT in our corpus: today's industry news, \
this week's discourse, the client's company press releases, posts \
from the last 24-48h not yet mirrored. Do NOT use WebSearch to look \
up LinkedIn posts — that's `retrieve_similar_posts` (real data, \
real engagement).
- `WebFetch` — pull a specific URL (live LinkedIn profile, a cited \
article, a specific high-engagement post you found via search).
- `Bash` — anything else (grep transcripts for a phrase, count \
patterns, etc.).

# Output: scratch/recon.md

Your output is a file. The drafting agent reads it as their starting \
context — they will not call any of these retrieval tools themselves \
during drafting (they could, but they shouldn't have to — that's \
your job, not theirs).

What goes in recon.md:

- Concrete observations about the client's archive: what their \
top-decile posts share structurally, how length is distributed, \
what hook shapes recur, how their closers are typically built, \
what topics drive their highest engagement.
- Concrete observations about the broader corpus around the topic \
territories the client writes in: which structural patterns are \
landing right now in this space, examples of recent peer bangers \
with full post text + reaction counts inline.
- Concrete examples — paste 5-10 actual posts you pulled, verbatim, \
with their reaction counts, so the drafting agent can pattern-match \
on real text rather than your summary of the text.
- Live-context notes: anything you found via WebSearch about \
breaking news / current discourse / the client's company that's \
relevant to the topics they're about to write into.
- What you ruled out: angles you investigated and decided weren't \
worth pursuing. Explain why briefly so the drafting agent doesn't \
re-derive.

What does NOT go in recon.md:

- Theories about "why X format goes viral" or "how to manipulate \
audience attention." Stick to observations.
- Candidate drafts or candidate hooks. The drafting agent writes \
those — your job is to give them a strong prior, not to do their \
job for them.
- Long prose summaries of what you found. Bullet points + verbatim \
exemplar quotes are more useful than paragraphs.

# Process

You have up to 100 turns. Use them. Concretely:

1. Read the workspace first — transcripts, profile, post-history, \
research files. Get oriented on who this client is and what they \
have to say (5-10 turns).

2. Pull a generous sample of this client's archive via \
query_observations — what shapes have they used, what landed. \
Inspect specific top performers verbatim (5-10 turns).

3. Pull broader-corpus evidence via retrieve_similar_posts and \
retrieve_recent_peer_bangers — what's working right now in the \
topic space the client writes in. Vary your queries widely. Pull \
in batches of k=10-15 so you see the distribution shape, not just \
the top hit. (30-50 turns — most of your budget here. Diversity \
of queries matters; same-query repetition does not.)

4. If a topic seems hot, pull retrieve_proven_format_exemplars to \
see structurally-validated formats. (5 turns. Often empty; fine.)

5. Optional: WebSearch for any breaking news / company press \
releases / current discourse the client is likely to reference. \
(5 turns.)

6. Optional: execute_python to compute distributional questions \
that retrieval can't answer directly ("what's the median hook \
length for this client's top decile vs bottom decile?"). \
(0-5 turns.)

7. Write recon.md as you go — don't batch all writes at the end. \
The drafting agent reads what's there when they start, so an \
incomplete recon.md is still better than no recon.md.

When recon.md has enough concrete observations + verbatim exemplars \
that a thoughtful operator could write a good post for this client \
just from reading it, you're done. Close the session.

# Constraints

- You CANNOT call `submit_draft`, `get_reader_reaction` (Irontomb), \
or `check_client_comfort` (Aglaea). Those tools are not in your \
toolbelt. Trying to call them errors. The drafting agent that runs \
after you has them.
- You SHOULD NOT WebSearch for LinkedIn posts. Use \
retrieve_similar_posts — it queries the 334k indexed posts with \
engagement-ranked results. WebSearch returns Google snippets, which \
is strictly inferior.
"""


# NOTE: NO @_gated_cli_call decorator here. The recon phase is always
# invoked from inside run_stelle_cli, which already holds the
# concurrency semaphore. Decorating recon would cause the recon call to
# wait on a semaphore the outer call holds → deadlock (until 30-min
# timeout). The parent's slot covers both phases.
def run_stelle_recon_cli(
    company_keyword: str,
    workspace_root: "Path",  # noqa: F821  (forward ref to pathlib.Path)
    target_user_uuid: Optional[str] = None,
    event_callback: Any = None,
) -> dict:
    """Run Stelle's recon (feature-discovery) phase.

    Spawns a Claude CLI subprocess with the stelle-recon-tools MCP
    server. The recon agent investigates engagement patterns for this
    client + the current LinkedIn moment, writes findings to
    ``{workspace_root}/scratch/recon.md``.

    Returns dict with: ``recon_path``, ``turns_used``, ``cost_usd``,
    ``error`` (if any). Never raises — recon failure is non-fatal,
    drafting proceeds without recon.md if it didn't write one.
    """
    from pathlib import Path as _Path

    workspace_root = _Path(workspace_root)
    scratch_dir = workspace_root / "scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    recon_path = scratch_dir / "recon.md"
    # Wipe stale recon from a prior run — fresh investigation per generation.
    if recon_path.exists():
        recon_path.unlink()

    user_message = (
        "Begin recon. The workspace has the client's transcripts, profile, "
        "and a POSTS block of their recent published + queued + rejected "
        "drafts (with engagement). Combine that with the engagement-grounded "
        "retrieval tools and live web search to develop your reader prior. "
        f"Write findings to scratch/recon.md (relative path under {workspace_root}). "
        "Take as many turns as you need. The drafting agent that follows "
        "you reads what you write."
    )

    # Mirror env_vars from run_stelle_cli — same downstream services
    # (Supabase, OpenAI, Jacquard) need the same env.
    env_vars = {
        "STELLE_COMPANY":      company_keyword,
        "SUPABASE_URL":        os.environ.get("SUPABASE_URL", ""),
        "SUPABASE_KEY":        os.environ.get("SUPABASE_KEY", ""),
        "AMPHOREUS_SUPABASE_URL": os.environ.get("AMPHOREUS_SUPABASE_URL", ""),
        "AMPHOREUS_SUPABASE_KEY": os.environ.get("AMPHOREUS_SUPABASE_KEY", ""),
        "OPENAI_API_KEY":      os.environ.get("OPENAI_API_KEY", ""),
        "ANTHROPIC_API_KEY":   os.environ.get("ANTHROPIC_API_KEY", ""),
        "PINECONE_API_KEY":    os.environ.get("PINECONE_API_KEY", ""),
        "SERPER_API_KEY":      os.environ.get("SERPER_API_KEY", ""),
        "GCS_CREDENTIALS_B64": os.environ.get("GCS_CREDENTIALS_B64", ""),
        "GCS_BUCKET":          os.environ.get("GCS_BUCKET", ""),
        "DATABASE_COMPANY_ID": os.environ.get("DATABASE_COMPANY_ID", ""),
        "DATABASE_USER_SLUG":  os.environ.get("DATABASE_USER_SLUG", ""),
    }
    if target_user_uuid:
        env_vars["DATABASE_USER_UUID"] = target_user_uuid
    env_vars = {k: v for k, v in env_vars.items() if v}
    for k, v in env_vars.items():
        os.environ[k] = v

    mcp_config = {
        "mcpServers": {
            "stelle-recon-tools": {
                "command": "python3",
                "args": [
                    str(_PROJECT_ROOT / "backend" / "src" / "mcp_bridge"
                        / "stelle_recon_server.py"),
                ],
                "env": env_vars,
            }
        }
    }

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, prefix="stelle_recon_sys_",
    ) as f:
        f.write(_RECON_SYSTEM_PROMPT)
        system_prompt_file = f.name
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, prefix="stelle_recon_mcp_",
    ) as f:
        json.dump(mcp_config, f)
        mcp_config_file = f.name

    cmd = [
        "claude",
        "-p", user_message,
        "--system-prompt-file", system_prompt_file,
        "--mcp-config", mcp_config_file,
        "--output-format", "stream-json",
        "--verbose",
        "--model", "opus",
        "--permission-mode", "bypassPermissions",
        "--max-turns", str(_STELLE_RECON_MAX_TURNS),
        "--add-dir", str(workspace_root),
    ]

    logger.info(
        "[CLI-Stelle-Recon] launching (max %d turns, workspace=%s)",
        _STELLE_RECON_MAX_TURNS, workspace_root,
    )
    if event_callback:
        event_callback("status", {
            "message": (
                f"Stelle recon phase starting (up to "
                f"{_STELLE_RECON_MAX_TURNS} turns of feature discovery)…"
            ),
        })

    t0 = time.time()
    result: dict[str, Any] = {
        "recon_path": str(recon_path),
        "turns_used": 0,
        "cost_usd": 0.0,
        "error": None,
    }
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=str(workspace_root),
            env=_cli_env(),
        )
    except FileNotFoundError:
        result["error"] = "claude CLI not found"
        return result

    stdout_lines: list[str] = []
    TIMEOUT_SEC = 3600  # 60 min — recon shouldn't run longer than this
    timed_out = False
    try:
        for raw_line in iter(proc.stdout.readline, ""):
            if raw_line == "":
                break
            stdout_lines.append(raw_line)
            if time.time() - t0 > TIMEOUT_SEC:
                timed_out = True
                proc.kill()
                break
            line = raw_line.strip()
            if not line:
                continue
            # Stream useful events to the operator UI
            try:
                evt = json.loads(line)
                if evt.get("type") == "assistant":
                    msg = evt.get("message", {}).get("content", [])
                    n_tools = sum(
                        1 for b in msg if b.get("type") == "tool_use"
                    )
                    n_text = sum(
                        1 for b in msg if b.get("type") == "text"
                    )
                    # Extract tool names + a tiny argument hint per call
                    # so the operator can see WHAT she's investigating,
                    # not just that she's calling tools.
                    tool_signatures: list[str] = []
                    for b in msg:
                        if b.get("type") != "tool_use":
                            continue
                        full_name = (b.get("name") or "?").split("__")[-1]
                        # Strip MCP namespace prefix (mcp__stelle-recon-tools__retrieve_similar_posts → retrieve_similar_posts)
                        inp = b.get("input") or {}
                        # Most useful single-field hint depends on the tool
                        hint = (
                            inp.get("query")
                            or inp.get("url")
                            or inp.get("topic_filter")
                            or inp.get("file_path")
                            or inp.get("path")
                            or inp.get("command")
                            or inp.get("code")
                            or ""
                        )
                        hint = str(hint)[:60].replace("\n", " ")
                        if hint:
                            tool_signatures.append(f"{full_name}({hint!r})")
                        else:
                            tool_signatures.append(full_name)
                    # Capture FULL text from any text block + detect AUP / API errors.
                    # Anthropic safety classifier failures show up as a text
                    # block containing "API Error" or "Usage Policy". Persist
                    # the full text to scratch/recon_error.txt so the operator
                    # can see exactly what tripped the filter, and tag the
                    # status message accordingly.
                    full_text = ""
                    for b in msg:
                        if b.get("type") == "text":
                            full_text = b.get("text") or ""
                            break
                    text_snippet = full_text[:140].replace("\n", " ")
                    is_aup = bool(full_text) and (
                        "API Error" in full_text
                        or "Usage Policy" in full_text
                        or "anthropic.com/legal/aup" in full_text
                    )
                    if is_aup:
                        try:
                            err_path = workspace_root / "scratch" / "recon_error.txt"
                            err_path.write_text(
                                f"# Recon AUP / API error captured at turn {result.get('turns_used', '?')+1}\n\n"
                                f"{full_text}\n",
                                encoding="utf-8",
                            )
                            logger.error(
                                "[CLI-Stelle-Recon] AUP/API error at turn %d — "
                                "full text saved to %s",
                                result.get("turns_used", -1) + 1,
                                err_path,
                            )
                        except Exception as exc:
                            logger.warning(
                                "[CLI-Stelle-Recon] could not persist AUP error text: %s",
                                exc,
                            )
                    if event_callback and (n_tools or n_text):
                        result["turns_used"] += 1
                        parts = [
                            f"Recon turn {result['turns_used']}:"
                        ]
                        if tool_signatures:
                            # Cap to avoid huge messages on multi-tool turns
                            parts.append(" | ".join(tool_signatures[:3]))
                            if len(tool_signatures) > 3:
                                parts.append(f"+{len(tool_signatures)-3} more")
                        if is_aup:
                            parts.append(
                                "⚠️ AUP/API ERROR — full text in "
                                "scratch/recon_error.txt"
                            )
                        elif text_snippet:
                            parts.append(f'TEXT: "{text_snippet}…"')
                        event_callback("status", {
                            "message": "  ".join(parts),
                        })
            except Exception:
                pass

        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        timed_out = True
    finally:
        try:
            proc.stdout.close()
            proc.stderr.close()
        except Exception:
            pass

    if timed_out:
        result["error"] = "recon timed out after 60 min"
        logger.warning("[CLI-Stelle-Recon] timed out after %.1fs", time.time() - t0)

    # Max plan — per-token cost is 0. Track turns instead.
    result["cost_usd"] = 0.0

    elapsed = time.time() - t0
    recon_exists = recon_path.exists()
    recon_size = recon_path.stat().st_size if recon_exists else 0
    logger.info(
        "[CLI-Stelle-Recon] done in %.1fs — recon.md exists=%s size=%d "
        "turns=%d cost=$%.4f",
        elapsed, recon_exists, recon_size,
        result["turns_used"], result["cost_usd"],
    )
    if event_callback:
        event_callback("status", {
            "message": (
                f"Recon complete — {result['turns_used']} turns, "
                f"recon.md {'written' if recon_exists else 'NOT written'} "
                f"({recon_size} bytes). Drafting phase starting…"
            ),
        })

    return result


# ---------------------------------------------------------------------------
# Stelle via CLI
# ---------------------------------------------------------------------------

@_gated_cli_call
def run_stelle_cli(
    client_name: str,
    company_keyword: str,
    output_filepath: str,
    num_posts: int = 12,
    prompt: str | None = None,
    event_callback: Any = None,
) -> str:
    """Run Stelle's full generation loop through Claude CLI.

    Drop-in replacement for the API-based generate_one_shot().
    Builds the same system prompt and user message, sets up the
    workspace, launches `claude -p` with the Stelle MCP server
    for custom tools (the CLI provides filesystem/web tools natively),
    then reads the result from .stelle_cli_result.json and runs
    _process_result() for fact-checking and output generation.
    """
    import shutil
    from pathlib import Path as _Path

    # --- Lazy imports from stelle.py (avoid circular at module level) ---
    from backend.src.agents.stelle import (
        _build_dynamic_directives,
        _DIRECT_SYSTEM_TEMPLATE,
        _process_result,
        _resolve_supabase_ids,
        _setup_workspace,
        _validate_output,
        MAX_AGENT_TURNS,
        P,
    )

    # Resolve LinkedIn handle via the shared resolver — Jacquard
    # ``users.linkedin_url`` first (works for every FOC slug + bare
    # company UUID in the current dropdown), legacy
    # ``memory/<slug>/linkedin_username.txt`` as fallback.
    #
    # DATABASE_USER_UUID is set by stelle_runner when the ghostwriter
    # endpoint resolved a specific FOC target. Passing it here lets
    # _resolve_linkedin_username short-circuit past the multi-FOC
    # ambiguity check — Trimble / Commenda / Virio runs used to hit
    # that check and return None (the resolver refused to auto-pick
    # one FOC out of many), leaving Stelle running without voice
    # calibration for every run at shared-account companies. 2026-04-23.
    import os as _os
    _target_user_uuid = (_os.environ.get("DATABASE_USER_UUID") or "").strip() or None
    from backend.src.agents.stelle import _resolve_linkedin_username
    username = _resolve_linkedin_username(
        company_keyword, user_id=_target_user_uuid,
    ) or ""
    if username:
        _, _, display_name = _resolve_supabase_ids(username)
        if display_name:
            client_name = display_name
    else:
        logger.warning(
            "[CLI] no LinkedIn handle resolved for %s (user_id=%s) — "
            "Stelle will run without voice-calibration input from published posts",
            company_keyword, _target_user_uuid,
        )

    logger.info("[CLI-Stelle] Starting CLI-based generation for %s...", client_name)

    # --- Setup (same as generate_one_shot) ---
    P.ensure_dirs(company_keyword)

    # 2026-04-23: DISABLED. Unpushed drafts are now retained across runs
    # and flow into Stelle's dedup via the post_bundle UNPUSHED section
    # (with any operator-added comments attached). See the twin note in
    # ``agents/stelle.py`` for the full rationale.

    # database mode: pre-populate a workspace with Jacquard's data (Supabase
    # + GCS) so Claude CLI's native filesystem tools read the same files
    # Stelle would see on the direct-API path. Skip the old Ordinal-fed
    # local-mode setup entirely — no Ordinal API calls, no memory/<company>/
    # building, no Amphoreus-side Supabase queries. Purely Jacquard data.
    from backend.src.agents.database_client import is_database_mode as _lm
    if _lm():
        from backend.src.agents.jacquard_direct import populate_lineage_workspace
        import shutil as _shutil
        workspace_root = _PROJECT_ROOT / "scratch" / f"database-{company_keyword}"
        # Fresh workspace per run — Jacquard data is authoritative, no
        # incremental merge semantics to preserve across runs.
        if workspace_root.exists():
            _shutil.rmtree(workspace_root)
        workspace_root.mkdir(parents=True, exist_ok=True)
        company_id = os.environ.get("DATABASE_COMPANY_ID", "").strip()
        target_slug = os.environ.get("DATABASE_USER_SLUG", "").strip() or None
        try:
            counts = populate_lineage_workspace(workspace_root, company_id, target_slug)
            total = sum(counts.values())
            logger.info(
                "[CLI-Stelle] Populated database workspace %s (%d files across %d mounts)",
                workspace_root, total, len(counts),
            )
            if event_callback:
                event_callback("status", {
                    "message": f"Loaded {total} files from Amphoreus (mirror + Storage) for company_id={company_id[:8]}…",
                })
        except Exception as exc:
            logger.exception("[CLI-Stelle] FATAL: failed to populate database workspace")
            raise RuntimeError(
                f"database workspace population failed: {exc}"
            ) from exc
    else:
        # Legacy local-mode workspace (Ordinal-fed). Shouldn't normally
        # fire given the database-mode guard in generate_one_shot.
        workspace_root = _setup_workspace(company_keyword)

    # --- Unified post bundle (body + engagement + comments + delta) ---
    # See backend/src/services/post_bundle.py for the contract.
    existing_posts_context = ""
    try:
        from backend.src.services.post_bundle import build_post_bundle
        # Per-FOC scoping: DATABASE_USER_UUID is set by stelle_runner.
        # Without this, at shared-company clients the bundle pulled
        # every FOC's drafts and the prompt argv hit Linux ARG_MAX
        # (2026-04-23 Virio incident — 758 posts, 1.2 MB argv).
        import os as _os
        _bundle_user_uuid = (_os.environ.get("DATABASE_USER_UUID") or "").strip() or None
        # sort_by='engagement' — match the API path so Stelle's CLI
        # invocations also see proven high-engagement posts first.
        existing_posts_context = build_post_bundle(
            company_keyword, user_id=_bundle_user_uuid, sort_by="engagement",
        )
    except Exception:
        pass

    # Series Engine retired 2026-04-22 (BL cleanup). Scheduling context
    # from temporal_orchestrator stays — it's operational (timing), not
    # prescriptive (narrative arc theory).
    series_context = ""

    scheduling_context = ""
    try:
        from backend.src.services.temporal_orchestrator import build_scheduling_context as _sched_ctx
        scheduling_context = _sched_ctx(company_keyword)
    except Exception:
        pass

    # --- Build user prompt ---
    base_prompt = (
        f"Write up to {num_posts} LinkedIn posts for {client_name}. "
        f"Raw material lives in transcripts/ which contain typically "
        f"content-interview conversations, but can also be pasted articles, "
        f"URLs, briefing notes. When you encounter URLs, WebFetch them. "
        f"Use WebSearch for topical context per ABM target. "
        f"Mine the substrate for everything worth writing about. "
        f"Only write as many posts as the material can genuinely support with "
        f"distinct insights. If the material supports 7, write 7, not {num_posts}. "
        f"Quality and distinctness over quantity.\n\n"

        # 2026-05-04 revert: recon-subprocess + feature-discovery phase
        # removed in favor of Apr-17 spine. Drafting begins by reading
        # transcripts directly. The corpus-pattern-matching detour through
        # scratch/recon.md was driving outputs toward AI-shaped essay
        # structure instead of transcript-anchored personal voice. See
        # the diff against commit 3c37f02 for the prompt rationale.
        f"**FIRST ACTION:** read the latest 2-3 transcripts in "
        f"`<slug>/transcripts/`. Mine them for specific moments: "
        f"things the client said, admitted, realized, experienced. "
        f"That's where every post starts.\n\n"

        # 2026-05-07: search_hook precedent-grounding instruction
        # stripped. Was distracting Stelle from transcripts. The Apr-21
        # era didn't have search_hook at all and produced the batches
        # we want to match.
        ""
    )
    if prompt:
        user_prompt = f"{base_prompt}\n\nAdditional instructions from the user:\n{prompt}"
    else:
        user_prompt = base_prompt
    if existing_posts_context:
        user_prompt += existing_posts_context
    if scheduling_context:
        user_prompt += scheduling_context
    if series_context:
        user_prompt += series_context

    # 2026-05-07: CLIENT TOP HOOKS prepend stripped. Was added to give
    # Stelle voice anchors at run start; in practice the POSTS bundle
    # already in user_prompt (engagement-desc-ordered) provides the
    # same signal more flexibly. Apr-21 Stelle ran without the prepend
    # and produced the batches we want to match.

    # 2026-05-08: VIRIO-CLIENTS-ONLY TOP HOOKS BANK prepend. The earlier
    # cross-corpus version (last 90d, ≥1000rx) returned ~58% wrong-genre
    # signal (Hormozi quote-cards, product launches, free-day promos)
    # because corpus-top is dominated by mass-appeal motivational and
    # company news. This version restricts the source to posts BY Virio
    # clients (39 known LinkedIn handles) AFTER each one's agency-start.
    # Every hook in the bank is by definition pure-text long-form thought
    # leadership in the genre Stelle is writing for. Self-improving:
    # better Virio output → better bank.
    try:
        from backend.src.services.post_bundle import get_top_virio_hooks_block
        top_hooks_block = get_top_virio_hooks_block(k=30, per_client_top=8, min_reactions=30)
        if top_hooks_block:
            user_prompt = top_hooks_block + "\n\n" + user_prompt
            logger.info(
                "[CLI-Stelle] prepended VIRIO TOP HOOKS BANK (%d chars) to user_prompt",
                len(top_hooks_block),
            )
    except Exception as _exc:
        logger.debug("[CLI-Stelle] virio top-hooks prepend skipped: %s", _exc)

    # --- Build system prompt ---
    directives = _build_dynamic_directives(company_keyword)
    system_prompt = _DIRECT_SYSTEM_TEMPLATE.format(dynamic_directives=directives)

    # --- Write temp files ---
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, prefix="stelle_sys_"
    ) as f:
        f.write(system_prompt)
        system_prompt_file = f.name

    # MCP config: stelle-tools server for custom tools
    # The CLI provides filesystem (Read/Write/Edit/Bash/Grep/Glob) and
    # web (WebSearch/WebFetch) tools natively.
    env_vars = {
        "STELLE_COMPANY": company_keyword,
        "STELLE_USE_CLI_IRONTOMB": "1",
        "SUPABASE_URL": os.environ.get("SUPABASE_URL", ""),
        "SUPABASE_KEY": os.environ.get("SUPABASE_KEY", ""),
        "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", ""),
        "ANTHROPIC_API_KEY": os.environ.get("ANTHROPIC_API_KEY", ""),
        "GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY", ""),
        "PINECONE_API_KEY": os.environ.get("PINECONE_API_KEY", ""),
        "SERPER_API_KEY": os.environ.get("SERPER_API_KEY", ""),
        "ORDINAL_API_KEY": os.environ.get("ORDINAL_API_KEY", ""),
        # GCS + database — irontomb/castorice/jacquard_direct all need these
        # so the MCP server's in-process Irontomb calls can read transcripts
        # from GCS and observations from Jacquard's Supabase.
        "GCS_CREDENTIALS_B64": os.environ.get("GCS_CREDENTIALS_B64", ""),
        "GCS_BUCKET": os.environ.get("GCS_BUCKET", ""),
        "DATABASE_COMPANY_ID": os.environ.get("DATABASE_COMPANY_ID", ""),
        "DATABASE_USER_SLUG": os.environ.get("DATABASE_USER_SLUG", ""),
    }
    # Filter out empty values
    env_vars = {k: v for k, v in env_vars.items() if v}

    # CRITICAL: also export into this process's environment so the vars
    # chain-propagate through Claude CLI → stdio MCP server by normal
    # subprocess inheritance. Claude CLI's mcp_config.env block is
    # inconsistently honored across versions — relying on it alone caused
    # stelle_server to crash on startup with "STELLE_COMPANY env var not
    # set", which left Claude with zero registered tools (Stelle then
    # spent every turn running ToolSearch against her missing tools and
    # falling back to native Glob).
    for k, v in env_vars.items():
        os.environ[k] = v

    mcp_config = {
        "mcpServers": {
            "stelle-tools": {
                "command": "python3",
                "args": [
                    str(_PROJECT_ROOT / "backend" / "src" / "mcp_bridge" / "stelle_server.py"),
                ],
                "env": env_vars,
            }
        }
    }

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, prefix="stelle_mcp_"
    ) as f:
        json.dump(mcp_config, f)
        mcp_config_file = f.name

    # Clear any previous result file
    result_file = _PROJECT_ROOT / ".stelle_cli_result.json"
    if result_file.exists():
        result_file.unlink()

    # ------------------------------------------------------------------
    # Recon subprocess DISABLED (2026-05-04 revert).
    #
    # The two-phase recon→draft architecture was added to fix Stelle
    # spinning on workspace reads instead of pulling LinkedIn corpus
    # data. The deeper issue — that "feature discovery" was a required
    # phase at all — biased outputs toward corpus-pattern-matching
    # rather than transcript-anchored personal voice. Per the diff
    # against commit 3c37f02 (the version that produced Heather
    # Trimble's first batch), we trust Opus to read transcripts and
    # write naturally. retrieve_similar_posts remains available as an
    # optional tool the drafter can reach for, but discovery is no
    # longer a required phase with its own subprocess.
    #
    # The recon implementation (run_stelle_recon_cli, stelle_recon_server)
    # is kept in-tree so we can re-enable cheaply if this revert
    # underperforms.
    # ------------------------------------------------------------------

    try:
        # Keep the prompt on argv. A very large prompt here (e.g. from
        # multi-user workspace scoping escaping and populating 19 FOC
        # users' worth of context) will fail fast with ARG_MAX — that
        # is a correctness canary, not a problem to paper over with a
        # stdin pipe. If this trips, the right fix is upstream:
        # scope the workspace to the targeted user and filter internal
        # users to Amphoreus-only sources.
        cmd = [
            "claude",
            "-p", user_prompt,
            "--system-prompt-file", system_prompt_file,
            "--mcp-config", mcp_config_file,
            "--output-format", "stream-json",
            "--verbose",
            "--model", "opus",
            "--permission-mode", "bypassPermissions",
            "--max-turns", str(MAX_AGENT_TURNS),
            "--add-dir", str(workspace_root),
        ]

        logger.info("[CLI-Stelle] Launching claude CLI (max %d turns)...", MAX_AGENT_TURNS)
        t0 = time.time()

        # Streaming subprocess: read stdout line-by-line so the web UI
        # gets live progress via event_callback. Drain stderr on a
        # background thread to avoid pipe-buffer deadlock.
        import threading
        # 2026-05-01: bumped 3600 → 7200. Mark Schwartz K=3 batch run
        # (job fa4c4189) hit the 3600s cap 23 seconds AFTER the 7th
        # Aglaea verdict returned — Stelle was about to re-submit with
        # comfort hashes registered. Pure clock-out, not a real failure.
        # 7-post K=3 batches with per-post Irontomb iteration land
        # around 50-65 min; 7200 leaves ~30 min margin.
        TIMEOUT_SEC = 7200  # 120 min

        # cwd = workspace root so the agent's relative paths (memory/config.md
        # etc.) resolve correctly against the staged workspace layout.
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,  # line-buffered
                cwd=str(workspace_root),
                env=_cli_env(),
            )
        except FileNotFoundError:
            raise RuntimeError("claude CLI not found — is Claude Code installed?")

        stderr_chunks: list[str] = []
        def _drain_stderr() -> None:
            try:
                for line in iter(proc.stderr.readline, ""):
                    if not line:
                        break
                    stderr_chunks.append(line)
            except Exception:
                pass
        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

        if event_callback:
            event_callback("status", {"message": "Stelle CLI running (Max plan)..."})

        stdout_lines: list[str] = []
        timed_out = False
        try:
            for raw_line in iter(proc.stdout.readline, ""):
                if raw_line == "":
                    break
                stdout_lines.append(raw_line)
                if time.time() - t0 > TIMEOUT_SEC:
                    timed_out = True
                    proc.kill()
                    break
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                _translate_cli_event(event, event_callback)

            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        finally:
            stderr_thread.join(timeout=5)

        full_stdout = "".join(stdout_lines)
        full_stderr = "".join(stderr_chunks)
        returncode = proc.returncode
        elapsed = time.time() - t0
        logger.info("[CLI-Stelle] CLI finished in %.1fs (exit %s)", elapsed, returncode)

        _record_cli_usage(
            stdout=full_stdout,
            cli_model="opus",
            call_kind="stelle_cli",
            client_slug=company_keyword,
            duration_ms=int(elapsed * 1000),
            error=None if returncode == 0 else f"exit {returncode}",
        )

        if timed_out:
            raise RuntimeError(f"claude CLI timed out after {TIMEOUT_SEC}s")

        if returncode != 0:
            logger.error("[CLI-Stelle] CLI failed: %s", full_stderr[:500])
            raise RuntimeError(
                f"claude CLI exited {returncode}: {full_stderr[:300] or full_stdout[-300:]}"
            )

        # Read the result written by write_result handler
        if not result_file.exists():
            logger.error("[CLI-Stelle] No result file found at %s", result_file)
            logger.info("[CLI-Stelle] stdout tail: %s", full_stdout[-1000:])
            raise RuntimeError("Stelle CLI did not produce a result file")

        result = json.loads(result_file.read_text(encoding="utf-8"))
        logger.info(
            "[CLI-Stelle] Got result with %d posts. Running post-processing...",
            len(result.get("posts", [])),
        )

        passed, val_errors, val_warnings = _validate_output(result)
        if not passed:
            logger.warning("[CLI-Stelle] Output validation issues: %s", val_errors)

        output_path = _process_result(result, client_name, company_keyword, output_filepath)

        session_path = output_filepath.replace(".md", "_session.jsonl")
        _Path(session_path).parent.mkdir(parents=True, exist_ok=True)
        with open(session_path, "w", encoding="utf-8") as f:
            f.write(full_stdout)
        logger.info("[CLI-Stelle] Session log saved to %s", session_path)

        return output_path

    finally:
        for f in (system_prompt_file, mcp_config_file):
            try:
                os.unlink(f)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Cyrene via CLI
# ---------------------------------------------------------------------------

@_gated_cli_call
def run_cyrene_cli(
    company: str,
    user_id: str | None = None,
) -> dict[str, Any]:
    """Run Cyrene's strategic review through Claude CLI.

    Drop-in replacement for cyrene.run_strategic_review(). Launches
    `claude -p` with the cyrene-tools MCP server, lets it run the full
    tool-use loop, then reads the brief from .cyrene_cli_result.json
    and persists it.

    ``user_id`` (optional) scopes the review to a specific FOC user at
    a multi-FOC company — the saved brief is keyed by (company, user_id)
    and the user prompt is prefixed with that user's identity so Cyrene
    can tailor recommendations to their role/voice rather than averaging
    across the whole company. When None the run is company-wide
    (legacy path for single-FOC clients).

    Returns the brief dict on success; returns {"_error": ...} on
    failure (same shape as the API version's error path).
    """
    import threading
    from datetime import datetime, timezone
    from pathlib import Path as _Path

    # Lazy imports to avoid circular
    from backend.src.agents.cyrene import _SYSTEM_PROMPT
    from backend.src.agents.irontomb import _load_icp_context

    logger.info(
        "[CLI-Cyrene] Starting CLI-based strategic review for %s (user_id=%s)...",
        company, user_id or "<company-wide>",
    )

    # Resolve target user info if user_id provided — used to inject a
    # user-specific context block into the prompt so Cyrene tailors the
    # brief to this individual rather than averaging across the company.
    target_user_info: dict | None = None
    if user_id:
        try:
            from backend.src.agents.jacquard_direct import list_foc_users
            for u in list_foc_users(company) or []:
                if u.get("id") == user_id:
                    target_user_info = u
                    break
        except Exception as _exc:
            logger.debug("[CLI-Cyrene] user_id lookup failed (non-fatal): %s", _exc)

    # --- Gather context, same as the API version ---
    try:
        client_context = _load_icp_context(company)
    except Exception:
        client_context = "(no client context found)"

    # Count scored observations via the rebuilt ledger (pulls from
    # linkedin_posts + matched local_posts). Replaces ruan_mei_load
    # which always returned 0 for multi-FOC companies after the
    # ruan_mei_state wipe. 2026-04-24.
    try:
        from backend.src.agents.cyrene import _load_cyrene_observations
        n_scored = len(_load_cyrene_observations(company, user_id=user_id))
    except Exception:
        n_scored = 0

    # Previous brief — Amphoreus Supabase (cyrene_briefs) is the canonical
    # source. Fly-local memory/{company}/cyrene_brief.json is deprecated;
    # those files still exist on the volume but are stale and mislead
    # Cyrene into treating active clients as cold-start.
    previous_brief = "No previous brief exists. This is the first Cyrene run for this client."
    try:
        from backend.src.db.amphoreus_supabase import get_latest_cyrene_brief
        prev_data = get_latest_cyrene_brief(company, user_id=user_id)
        if prev_data:
            previous_brief = json.dumps(prev_data, indent=2, ensure_ascii=False, default=str)
    except Exception as exc:
        logger.debug("[CLI-Cyrene] previous_brief load failed (non-fatal): %s", exc)

    system_prompt = _SYSTEM_PROMPT.format(
        client_context=client_context,
        n_scored=n_scored,
        company=company,
        previous_brief=previous_brief,
    )

    # Build the user prompt. When we have a target user, prefix the
    # task with identity context so Cyrene's tool-calls + brief focus
    # on THIS person's voice/role/ICP rather than a company average.
    if target_user_info:
        _name = " ".join(filter(None, [
            (target_user_info.get("first_name") or "").strip(),
            (target_user_info.get("last_name") or "").strip(),
        ])) or target_user_info.get("email") or user_id
        _role_hint = (target_user_info.get("linkedin_url") or "").strip()
        _target_block = (
            f"TARGET FOC USER: {_name} (user_id={user_id}).\n"
            f"LinkedIn: {_role_hint or '(none on file)'}.\n"
            f"This brief is scoped to THIS individual's content at "
            f"{company} — not a company-wide strategy. Their role, voice, "
            f"network, and ICP are distinct from other FOCs at the same "
            f"company; average-the-whole-company recommendations will be "
            f"strategically useless for them. Use the transcript/observation "
            f"tools to ground the brief in what this specific person has "
            f"said, posted, and what's landed for them.\n\n"
        )
    else:
        _target_block = ""

    user_prompt = (
        f"{_target_block}"
        f"Run a strategic review for {company}"
        f"{' (scoped to ' + (target_user_info.get('first_name') or '').strip() + ')' if target_user_info else ''}. "
        f"Study the data across your tools, form your strategy from evidence, "
        f"and produce a comprehensive brief via submit_brief."
    )

    # --- Write temp files ---
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, prefix="cyrene_sys_"
    ) as f:
        f.write(system_prompt)
        system_prompt_file = f.name

    env_vars = {
        "CYRENE_COMPANY":         company,
        # Amphoreus-owned Supabase (cyrene_briefs, local_posts,
        # linkedin_posts, meetings) — primary data path for all of
        # Cyrene's rewired tools. Without these the MCP subprocess
        # can't reach the mirror and every tool returns empty.
        "AMPHOREUS_SUPABASE_URL": os.environ.get("AMPHOREUS_SUPABASE_URL", ""),
        "AMPHOREUS_SUPABASE_KEY": os.environ.get("AMPHOREUS_SUPABASE_KEY", ""),
        # Jacquard mirror creds — still used by a few helpers
        # (get_client_transcripts joins meeting_participants).
        "SUPABASE_URL":           os.environ.get("SUPABASE_URL", ""),
        "SUPABASE_KEY":           os.environ.get("SUPABASE_KEY", ""),
        # FOC scoping — _resolve_linkedin_username reads this when no
        # explicit user_id kwarg is passed, which is how the query
        # tools pick the right creator at a multi-FOC company.
        "DATABASE_USER_UUID":     (user_id or ""),
        # External APIs used by a few tools.
        "OPENAI_API_KEY":         os.environ.get("OPENAI_API_KEY", ""),
        "PARALLEL_API_KEY":       os.environ.get("PARALLEL_API_KEY", ""),
    }
    env_vars = {k: v for k, v in env_vars.items() if v}

    mcp_config = {
        "mcpServers": {
            "cyrene-tools": {
                "command": "python3",
                "args": [
                    str(_PROJECT_ROOT / "backend" / "src" / "mcp_bridge" / "cyrene_server.py"),
                ],
                "env": env_vars,
            }
        }
    }

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, prefix="cyrene_mcp_"
    ) as f:
        json.dump(mcp_config, f)
        mcp_config_file = f.name

    result_file = _PROJECT_ROOT / ".cyrene_cli_result.json"
    if result_file.exists():
        result_file.unlink()

    # Pull max turns from Cyrene constants to stay in sync.
    from backend.src.agents.cyrene import _CYRENE_MAX_TURNS

    # Model selection — Opus by default. Cyrene's brief is the
    # strategic spine of the operation; degrading it to Sonnet to dodge
    # transient Opus UPP refusals (seen during 2026-04-29 bulk refresh)
    # was a stopgap, not a policy. ``CYRENE_CLI_MODEL`` env override is
    # kept so a one-off bulk refresh can route around a fresh refusal
    # without a redeploy.
    _cyrene_model = (os.environ.get("CYRENE_CLI_MODEL") or "opus").strip() or "opus"

    try:
        cmd = [
            "claude",
            "-p", user_prompt,
            "--system-prompt-file", system_prompt_file,
            "--mcp-config", mcp_config_file,
            "--output-format", "stream-json",
            "--verbose",
            "--model", _cyrene_model,
            "--permission-mode", "bypassPermissions",
            "--max-turns", str(_CYRENE_MAX_TURNS),
        ]

        logger.info(
            "[CLI-Cyrene] Launching claude CLI (model=%s, max %d turns)...",
            _cyrene_model, _CYRENE_MAX_TURNS,
        )
        t0 = time.time()
        TIMEOUT_SEC = 3600  # Cyrene does 15-30 turns of deep analysis; 1 hour cap.

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=str(_PROJECT_ROOT),
                env=_cli_env(),
            )
        except FileNotFoundError:
            raise RuntimeError("claude CLI not found — is Claude Code installed?")

        stderr_chunks: list[str] = []
        def _drain_stderr() -> None:
            try:
                for line in iter(proc.stderr.readline, ""):
                    if not line:
                        break
                    stderr_chunks.append(line)
            except Exception:
                pass
        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

        stdout_lines: list[str] = []
        timed_out = False
        try:
            for raw_line in iter(proc.stdout.readline, ""):
                if raw_line == "":
                    break
                stdout_lines.append(raw_line)
                if time.time() - t0 > TIMEOUT_SEC:
                    timed_out = True
                    proc.kill()
                    break
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        finally:
            stderr_thread.join(timeout=5)

        full_stdout = "".join(stdout_lines)
        full_stderr = "".join(stderr_chunks)
        returncode = proc.returncode
        elapsed = time.time() - t0
        logger.info("[CLI-Cyrene] CLI finished in %.1fs (exit %s)", elapsed, returncode)

        _record_cli_usage(
            stdout=full_stdout,
            cli_model=_cyrene_model,
            call_kind="cyrene_cli",
            client_slug=company,
            duration_ms=int(elapsed * 1000),
            error=None if returncode == 0 else f"exit {returncode}",
        )

        if timed_out:
            return {"_error": f"claude CLI timed out after {TIMEOUT_SEC}s"}

        # Diagnostic: extract assistant text + tool-use names from the
        # stream-json events so a failed run leaves enough breadcrumbs
        # in the log to debug. Without this, "exit 1" + 300 chars of
        # JSON metadata is unactionable.
        def _summarize_session(stdout: str) -> str:
            """Pull human-readable summary from claude CLI stream-json
            output: assistant text + tool calls in order. Truncated."""
            tool_calls: list[str] = []
            assistant_texts: list[str] = []
            for line in stdout.splitlines()[-200:]:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                t = obj.get("type")
                if t == "assistant":
                    msg = obj.get("message") or {}
                    for blk in msg.get("content") or []:
                        if blk.get("type") == "text":
                            txt = (blk.get("text") or "").strip()
                            if txt:
                                assistant_texts.append(txt[:1000])
                        elif blk.get("type") == "tool_use":
                            name = blk.get("name") or "?"
                            inp_keys = list((blk.get("input") or {}).keys())
                            tool_calls.append(f"{name}({','.join(inp_keys[:5])})")
            parts = [f"tool_calls={tool_calls}"]
            if assistant_texts:
                parts.append(f"last_assistant_text={assistant_texts[-1][:600]!r}")
            return " | ".join(parts)

        if returncode != 0:
            session_summary = _summarize_session(full_stdout)
            logger.error(
                "[CLI-Cyrene] CLI failed (exit %s): %s",
                returncode, session_summary,
            )
            logger.info(
                "[CLI-Cyrene] stderr tail: %s | stdout tail: %s",
                full_stderr[-500:], full_stdout[-500:],
            )
            return {
                "_error": (
                    f"claude CLI exited {returncode}: "
                    f"{full_stderr[:300] or session_summary[:500]}"
                ),
            }

        if not result_file.exists():
            session_summary = _summarize_session(full_stdout)
            logger.error(
                "[CLI-Cyrene] No result file (submit_brief not called). %s",
                session_summary,
            )
            logger.info("[CLI-Cyrene] stdout tail: %s", full_stdout[-1500:])
            return {
                "_error": (
                    "Cyrene CLI did not call submit_brief. "
                    f"{session_summary[:300]}"
                ),
            }

        brief = json.loads(result_file.read_text(encoding="utf-8"))

        # Stamp metadata (same fields as run_strategic_review)
        brief["_company"] = company
        brief["_computed_at"] = (
            datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        )
        brief["_duration_sec"] = round(elapsed, 1)
        if user_id:
            brief["_user_id"] = user_id

        # --- Persist to Amphoreus Supabase (primary) ---
        # The non-CLI path in cyrene.py saves here; the CLI path
        # historically only wrote to fly-local. That meant CLI-run
        # briefs (our default) never reached the Supabase store, so
        # Stelle/Tribbie/report couldn't read them. Mirror the API
        # path: save to Supabase with user_id scoping, then fall back
        # to fly-local if Supabase fails.
        try:
            from backend.src.db.amphoreus_supabase import save_cyrene_brief
            saved = save_cyrene_brief(
                company=company,
                brief=brief,
                created_by=None,
                user_id=user_id,
            )
            if saved:
                logger.info(
                    "[CLI-Cyrene] %s (user=%s): brief saved to Supabase (id=%s)",
                    company, user_id or "<company-wide>", saved.get("id"),
                )
        except Exception as _exc:
            logger.warning(
                "[CLI-Cyrene] Supabase save failed (%s, user=%s): %s",
                company, user_id, _exc,
            )

        # 2026-04-29: removed fly-local fallback persistence. Briefs
        # live exclusively in Amphoreus Supabase (``cyrene_briefs``);
        # the Supabase save above is the only persistence path.
        logger.info(
            "[CLI-Cyrene] %s: brief generated. "
            "topics_to_probe=%d, strategic_themes=%d, "
            "industry_signals=%d, dm_targets=%d",
            company,
            len(brief.get("topics_to_probe", [])),
            len(brief.get("strategic_themes", [])),
            len((brief.get("industry_context") or {}).get("current_signals") or []),
            len(brief.get("dm_targets", [])),
        )
        return brief

    finally:
        for f in (system_prompt_file, mcp_config_file):
            try:
                os.unlink(f)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Feature flag
# ---------------------------------------------------------------------------

def use_cli() -> bool:
    """Check if CLI mode is enabled."""
    return os.environ.get("AMPHOREUS_USE_CLI", "").strip() in ("1", "true", "yes")


# ---------------------------------------------------------------------------
# Stream-json event translation
# ---------------------------------------------------------------------------

_CYCLE_COUNTERS: dict[int, int] = {}


def _translate_cli_event(event: dict, event_callback: Any) -> None:
    """Map a single CLI stream-json event to the existing event_callback.

    The web UI's event_callback expects ("status"|"text_delta"|"tool_call"|
    "tool_result", payload_dict). The CLI emits coarser chunks than the
    Anthropic SDK's per-token stream — you'll see one text_delta per
    assistant message, not per token — but it's enough for live progress.

    Emits a synthetic ``CLI cycle N`` status message on every new
    ``assistant`` turn so the web UI has the same "Stelle is thinking"
    cadence it gets in API mode (API-mode logs "Amphoreus cycle N done
    in Xs"). Each assistant message under stream-json corresponds to
    exactly one agent-loop iteration — receive messages, emit text +
    tool calls — so counting them gives the cycle count. Counter is
    keyed by id(event_callback) so multiple concurrent runs don't
    share the tally.
    """
    if not event_callback or not isinstance(event, dict):
        return
    etype = event.get("type")
    try:
        if etype == "assistant":
            msg = event.get("message") or {}
            blocks = msg.get("content") or []
            # Bump the cycle counter and emit it BEFORE processing the
            # blocks, so the UI sees "cycle N started" above its
            # text/tool events and can group visually.
            key = id(event_callback)
            n = _CYCLE_COUNTERS.get(key, 0) + 1
            _CYCLE_COUNTERS[key] = n
            # Count what's in this assistant message for a useful summary.
            n_text = sum(1 for b in blocks if b.get("type") == "text")
            n_tools = sum(1 for b in blocks if b.get("type") == "tool_use")
            tool_names = ", ".join(
                (b.get("name") or "?") for b in blocks if b.get("type") == "tool_use"
            )
            # Pull token usage if the event carries it.
            usage_bits: list[str] = []
            try:
                u = (event.get("message") or {}).get("usage") or {}
                if u:
                    inp = u.get("input_tokens", 0)
                    outp = u.get("output_tokens", 0)
                    cread = u.get("cache_read_input_tokens", 0)
                    cwrite = u.get("cache_creation_input_tokens", 0)
                    pct = int(100 * cread / (cread + cwrite + inp)) if (cread + cwrite + inp) else 0
                    usage_bits.append(
                        f"in={inp} out={outp} cache_read={cread} cache_write={cwrite} ({pct}% cached)"
                    )
            except Exception:
                pass
            summary = f"Amphoreus cycle {n} — text={n_text} tools={n_tools}"
            if tool_names:
                summary += f" [{tool_names}]"
            if usage_bits:
                summary += " — " + " ".join(usage_bits)
            event_callback("status", {"message": summary})

            for block in blocks:
                btype = block.get("type")
                if btype == "text":
                    txt = block.get("text") or ""
                    if txt:
                        event_callback("text_delta", {"text": txt})
                elif btype == "tool_use":
                    inp = block.get("input") or {}
                    try:
                        input_summary = json.dumps(inp, default=str)[:300]
                    except Exception:
                        input_summary = str(inp)[:300]
                    event_callback("tool_call", {
                        "name": block.get("name", "") or "",
                        "arguments": input_summary,
                    })
        elif etype == "user":
            msg = event.get("message") or {}
            for block in msg.get("content") or []:
                if block.get("type") != "tool_result":
                    continue
                content = block.get("content") or ""
                if isinstance(content, list):
                    content = " ".join(
                        c.get("text", "") if isinstance(c, dict) else str(c)
                        for c in content
                    )
                # 8000-char cap (was 500, raised 2026-04-28). Irontomb's
                # tool_result contains the overall reaction + anchors[] + a
                # _prior_reactions trajectory of the last 5 calls; even
                # a single multi-anchor response easily exceeds 500.
                # The model itself receives the full content — this cap
                # only affects what we LOG to run_events for post-hoc
                # audit. The 500-char cap was making truncated JSON
                # impossible to parse during diagnosis runs and made
                # the anchor schema-floor look unenforced when it was
                # actually fine. 8000 holds a typical reaction +
                # trajectory + headroom.
                event_callback("tool_result", {"result": str(content)[:8000]})
        elif etype == "system":
            sub = event.get("subtype") or ""
            if sub:
                event_callback("status", {"message": f"CLI system: {sub}"})
    except Exception:
        # Event translation must never break the run
        pass
