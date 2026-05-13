"""Herta v2 body scorer — Claude CLI subprocess wrapper.

Spawns a Claude CLI subprocess with the ``herta-body-scorer`` MCP
server (backend/src/mcp_bridge/herta_body_scorer_server.py) and
returns the agent's final 0-∞ body score for a single candidate
post. The subprocess is allowed up to ``max_turns`` cycles to
explore via tools (read_client_posts, read_transcripts,
read_peer_bangers, linkedin_search, execute_python) before calling
the terminal ``submit_body_score``.

Auth: uses ``CLAUDE_CODE_OAUTH_TOKEN_BODY_SCORER`` env var (a
separate Claude account from production Stelle/Irontomb/Aglaea, to
avoid collapsing the rate-limit window across systems). When the
token isn't set, the subprocess inherits the parent's CLAUDE_*
config — useful for local dev under the operator's own login but
NOT for production training runs.

Output is written to a per-call result file, then read back by the
parent. Failure modes (CLI crash, JSON parse error, missing
result file) all return a structured ``{_error}`` dict so callers
degrade gracefully instead of crashing the training loop.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_BODY_SCORER_SERVER = (
    _PROJECT_ROOT / "backend" / "src" / "mcp_bridge" / "herta_body_scorer_server.py"
)


def _cli_env(target_urn: str, target_creator: str, result_path: str) -> dict:
    """Return the env dict for the body scorer subprocess.

    Auth precedence (first one set wins):
      1. CLAUDE_CODE_OAUTH_TOKEN_BODY_SCORER (production / training)
      2. inherited CLAUDE_CODE_OAUTH_TOKEN
      3. inherited CLAUDE_CONFIG_DIR (~/.claude on dev machines)
    """
    env = os.environ.copy()
    # Strip API-key auth so the CLI uses OAuth (separate Max plan).
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("ANTHROPIC_AUTH_TOKEN", None)

    # Body-scorer-specific OAuth token, if provided. Otherwise inherit
    # whatever the parent has.
    body_tok = (env.pop("CLAUDE_CODE_OAUTH_TOKEN_BODY_SCORER", None) or "").strip()
    if body_tok:
        env["CLAUDE_CODE_OAUTH_TOKEN"] = body_tok
    # If the parent has AMPHOREUS_CLAUDE_CONFIG_DIR set (production
    # Stelle's account dir), strip it so the body scorer doesn't share
    # the same on-disk session. The OAuth token above is the
    # authoritative auth.
    if body_tok:
        env.pop("AMPHOREUS_CLAUDE_CONFIG_DIR", None)
        env.pop("CLAUDE_CONFIG_DIR", None)

    # IS_SANDBOX=1 lets bypassPermissions work under root (Fly).
    env.setdefault("IS_SANDBOX", "1")

    # Subprocess-specific config
    env["BODY_SCORER_TARGET_URN"] = target_urn or ""
    env["BODY_SCORER_TARGET_CREATOR"] = target_creator or ""
    env["BODY_SCORER_RESULT_PATH"] = result_path
    return env


def _build_prompt(post_text: str, creator_username: str) -> str:
    """The user-facing instruction the body scorer sees."""
    return (
        f"You are evaluating a single LinkedIn post by @{creator_username} "
        f"and scoring its quality on a 0 to infinity scale, where ~100 "
        f"means \"matches the quality of this client's top "
        f"non-promotional post.\" Higher is better. There is no upper "
        f"bound — a post predicted to outperform their best "
        f"non-promotional should score above 100.\n\n"
        f"You have these tools available, all callable as many times "
        f"as you want:\n"
        f"  - read_client_posts(creator_username?, top_n) — this "
        f"creator's top-engagement published posts\n"
        f"  - read_transcripts(creator_username?) — raw transcripts "
        f"if this creator is Virio-managed (otherwise empty)\n"
        f"  - read_peer_bangers(lookback_days, k, min_reactions) — "
        f"recent high-engagement posts across the creator roster\n"
        f"  - linkedin_search(query, k, min_reactions) — semantic "
        f"search across the wider LinkedIn bank (241k vectors)\n"
        f"  - execute_python(code) — sandboxed Python for ngram "
        f"counts, length stats, regex over post bodies\n"
        f"  - submit_body_score(score, reasoning) — terminal\n\n"
        f"Take as many cycles as you need. Ground yourself deeply in "
        f"the substrate (this client's voice + transcripts when "
        f"available, peer-roster bangers, the wider LinkedIn bank) "
        f"BEFORE you score. Vary your queries. Evaluate the WHOLE "
        f"post — its hook, its rhythm, its evidence quality, its "
        f"voice fit, its likely engagement-shape. Then call "
        f"submit_body_score with your final number and a 2-4 "
        f"sentence reasoning.\n\n"
        f"=== POST TO SCORE ===\n"
        f"{post_text}\n"
        f"=== END POST ==="
    )


def run_body_scorer_cli(
    post_text: str,
    creator_username: str,
    *,
    target_urn: str = "",
    max_turns: int = 256,
    timeout: int = 600,
) -> dict[str, Any]:
    """Run the body scorer CLI subprocess on a single candidate post.

    Returns ``{score, reasoning, _via, _elapsed_s, _model}`` on success
    or ``{_error: ..., score: None, ...}`` on failure.
    """
    t0 = time.time()
    if not post_text or not post_text.strip():
        return {"_error": "post_text is required", "score": None}
    if not creator_username:
        return {"_error": "creator_username is required", "score": None}

    # Per-call result file so concurrent scorer processes don't collide.
    result_dir = Path(tempfile.gettempdir()) / "herta_body_scorer"
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / f"result-{uuid.uuid4().hex[:12]}.json"

    # MCP config — single stdio server, isolated to this subprocess.
    mcp_config = {
        "mcpServers": {
            "herta-body-scorer": {
                "command": "python3",
                "args": [str(_BODY_SCORER_SERVER)],
                "env": {},  # env propagates via _cli_env (subprocess inheritance)
            }
        }
    }
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, prefix="herta_mcp_"
    ) as f:
        json.dump(mcp_config, f)
        mcp_config_file = f.name

    cmd = [
        "claude",
        "-p",  # stdin pipe (avoid ARG_MAX)
        "--system-prompt", (
            "You are Herta, a post-quality grader. Use your tools to "
            "ground in the substrate (read_client_posts, "
            "read_transcripts, read_peer_bangers, linkedin_search, "
            "execute_python), then call submit_body_score with a number "
            "and reasoning.\n\n"
            "submit_body_score is REQUIRED. Do NOT exit the session "
            "without calling it. Your final action MUST be "
            "submit_body_score(score=<float>, reasoning=<str>). Do not "
            "draft, rewrite, or critique — your only output is the "
            "score and a 2-4 sentence reasoning."
        ),
        "--mcp-config", mcp_config_file,
        "--strict-mcp-config",
        "--output-format", "stream-json",
        "--verbose",
        "--model", "opus",
        "--permission-mode", "bypassPermissions",
        "--max-turns", str(max_turns),
    ]

    user_prompt = _build_prompt(post_text, creator_username)

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            input=user_prompt,
            cwd=str(_PROJECT_ROOT),
            env=_cli_env(target_urn, creator_username, str(result_path)),
        )
    except subprocess.TimeoutExpired:
        return {
            "_error": f"timeout after {timeout}s",
            "score": None,
            "_elapsed_s": time.time() - t0,
        }
    finally:
        try:
            os.unlink(mcp_config_file)
        except Exception:
            pass

    elapsed = time.time() - t0

    if proc.returncode != 0:
        stderr = (proc.stderr or "")[:500]
        return {
            "_error": f"claude CLI exited {proc.returncode}: {stderr}",
            "score": None,
            "_elapsed_s": elapsed,
        }

    # Read the result file written by submit_body_score.
    if not result_path.exists():
        return {
            "_error": "submit_body_score never fired (no result file)",
            "score": None,
            "_elapsed_s": elapsed,
            "_stdout_tail": (proc.stdout or "")[-500:],
        }
    try:
        with result_path.open() as f:
            result = json.load(f)
    except Exception as exc:
        return {
            "_error": f"result parse failed: {exc}",
            "score": None,
            "_elapsed_s": elapsed,
        }
    finally:
        try:
            result_path.unlink()
        except Exception:
            pass

    return {
        "score":      result.get("score"),
        "reasoning":  result.get("reasoning", ""),
        "_via":       "cli",
        "_elapsed_s": round(elapsed, 1),
        "_model":     "opus",
    }


if __name__ == "__main__":
    # Quick CLI smoke-test
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--creator", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--max-turns", type=int, default=64)
    p.add_argument("--timeout", type=int, default=300)
    args = p.parse_args()
    out = run_body_scorer_cli(
        post_text=args.text,
        creator_username=args.creator,
        max_turns=args.max_turns,
        timeout=args.timeout,
    )
    print(json.dumps(out, indent=2))
