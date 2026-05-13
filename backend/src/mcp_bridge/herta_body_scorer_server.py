#!/usr/bin/env python3
"""MCP server for Herta v2 body scorer subprocess.

Spawned by ``run_body_scorer_cli`` (see claude_cli.py) as a stdio
subprocess of Claude CLI. The body scorer is a separate Claude CLI
agent — it reads about a single candidate post via tools, takes
many cycles to ground itself in client history + transcripts +
peer-roster bangers + the wider LinkedIn bank, then submits a
single 0-∞ score where ~100 = matches the client's top
non-promotional post quality.

The scorer MUST NOT see the candidate's own engagement count.
Training data leakage check: ``BODY_SCORER_TARGET_URN`` env var
holds the URN of the candidate; the read_client_posts and
linkedin_search handlers exclude it from results.

Reads config from environment variables:
  BODY_SCORER_TARGET_URN          — URN of the post being scored (or empty
                                    for fresh drafts)
  BODY_SCORER_TARGET_CREATOR      — creator_username of the candidate
  SUPABASE_URL / SUPABASE_KEY     — Jacquard bank (read_*)
  AMPHOREUS_SUPABASE_URL / _KEY   — Amphoreus mirror (transcripts)
  PINECONE_API_KEY / OPENAI_API_KEY — linkedin_search
"""

from __future__ import annotations

import io
import json
import math
import os
import sys
import contextlib
from typing import Any

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from backend.src.mcp_bridge.server import MCPServer

server = MCPServer("herta-body-scorer")

# Per-subprocess state.
_TARGET_URN = (os.environ.get("BODY_SCORER_TARGET_URN") or "").strip()
_TARGET_CREATOR = (os.environ.get("BODY_SCORER_TARGET_CREATOR") or "").strip()
_FINAL_SCORE: dict[str, Any] = {}  # populated by submit_body_score


def _jacquard_env() -> tuple[str, dict] | None:
    url = os.environ.get("SUPABASE_URL", "").strip()
    key = os.environ.get("SUPABASE_KEY", "").strip()
    if not url or not key:
        return None
    return url, {"apikey": key, "Authorization": f"Bearer {key}"}


def _amphoreus_env() -> tuple[str, dict] | None:
    url = os.environ.get("AMPHOREUS_SUPABASE_URL", "").strip()
    key = os.environ.get("AMPHOREUS_SUPABASE_KEY", "").strip()
    if not url or not key:
        return None
    return url, {"apikey": key, "Authorization": f"Bearer {key}"}


# --- read_client_posts ---------------------------------------------------

def _handle_read_client_posts(args: dict) -> str:
    import httpx
    creator = (args.get("creator_username") or "").strip() or _TARGET_CREATOR
    if not creator:
        return json.dumps({"_error": "creator_username required (and not in env)"})
    top_n = int(args.get("top_n") or 15)
    top_n = max(1, min(top_n, 50))
    env = _jacquard_env()
    if env is None:
        return json.dumps({"_error": "SUPABASE_URL/KEY missing"})
    url, headers = env
    try:
        resp = httpx.get(
            f"{url}/rest/v1/linkedin_posts",
            params={
                "select":            (
                    "provider_urn,hook,post_text,posted_at,"
                    "total_reactions,total_comments,total_reposts"
                ),
                "creator_username":  f"eq.{creator}",
                "or":                "(is_company_post.is.null,is_company_post.eq.false)",
                "reshared_post_urn": "is.null",
                "post_text":         "not.is.null",
                "order":             "total_reactions.desc",
                "limit":             str(top_n + 1),  # +1 to absorb self-exclusion
            },
            headers=headers,
            timeout=30.0,
        )
        resp.raise_for_status()
        rows = resp.json() or []
    except Exception as exc:
        return json.dumps({"_error": f"query failed: {str(exc)[:200]}"})
    # Exclude target URN (data-leakage guard during training)
    if _TARGET_URN:
        rows = [r for r in rows if r.get("provider_urn") != _TARGET_URN]
    rows = rows[:top_n]
    return json.dumps({"count": len(rows), "creator": creator, "posts": rows}, default=str)


server.register(
    name="read_client_posts",
    description=(
        "Top-engagement published posts by a given creator. Use to "
        "ground in this client's voice, recurring themes, and what "
        "lands for their audience.\n\n"
        "Args:\n"
        "  creator_username (string, optional): defaults to the post's "
        "    own creator. Pass another username to study an adjacent "
        "    voice.\n"
        "  top_n (integer, optional, 1-50, default 15)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "creator_username": {"type": "string"},
            "top_n":            {"type": "integer"},
        },
    },
    handler=_handle_read_client_posts,
)


# --- read_transcripts ----------------------------------------------------
# Transcripts are only available for the 6 Virio prototype clients
# (Mark Hensley, Heather Adkins, Mark Schwartz, Sachil Verma, Andrew
# Ettinger, Grady Joseph). For the wider training sample (random
# Jacquard creators), this tool returns empty, which is the right
# behavior — the scorer falls back to read_client_posts as the
# substitute voice signal.

def _handle_read_transcripts(args: dict) -> str:
    import httpx
    creator = (args.get("creator_username") or "").strip() or _TARGET_CREATOR
    if not creator:
        return json.dumps({"_error": "creator_username required"})
    env = _amphoreus_env()
    if env is None:
        return json.dumps({
            "count": 0, "transcripts": [],
            "_note": "no AMPHOREUS_SUPABASE creds; fallback to read_client_posts",
        })
    url, headers = env
    # Resolve creator_username -> user_id via Amphoreus users table.
    try:
        r = httpx.get(
            f"{url}/rest/v1/users",
            params={
                "select": "id,linkedin_url",
                "linkedin_url": f"ilike.%{creator}",
                "limit": "5",
            },
            headers=headers, timeout=15.0,
        )
        r.raise_for_status()
        rows = r.json() or []
        # Match exact suffix
        user_id = None
        for row in rows:
            link = (row.get("linkedin_url") or "").rstrip("/").split("/")[-1].lower()
            if link == creator.lower():
                user_id = row.get("id")
                break
    except Exception as exc:
        return json.dumps({
            "count": 0, "transcripts": [],
            "_note": f"user lookup failed ({str(exc)[:120]}); fallback to read_client_posts",
        })
    if not user_id:
        return json.dumps({
            "count": 0, "transcripts": [],
            "_note": f"no transcripts available for @{creator} "
                     f"(not a Virio-managed creator)",
        })
    # Fetch transcripts (stored in transcript_chunks or similar table).
    try:
        r = httpx.get(
            f"{url}/rest/v1/transcripts",
            params={
                "select": "id,title,content,created_at",
                "user_id": f"eq.{user_id}",
                "order": "created_at.desc",
                "limit": "5",
            },
            headers=headers, timeout=30.0,
        )
        if r.status_code == 200:
            rows = r.json() or []
        else:
            rows = []
    except Exception:
        rows = []
    # Truncate each transcript to 3000 chars to avoid blowing context
    for row in rows:
        c = (row.get("content") or "")
        if len(c) > 3000:
            row["content"] = c[:3000] + "\n[... truncated ...]"
    return json.dumps({"count": len(rows), "transcripts": rows}, default=str)


server.register(
    name="read_transcripts",
    description=(
        "Read raw transcripts for a creator (only available for "
        "Virio-managed creators; returns empty for outside-roster "
        "voices). Use to ground in the creator's actual voice and "
        "recent topics — what they said in interviews, which is the "
        "raw substrate Stelle draws from.\n\n"
        "Args:\n"
        "  creator_username (string, optional): defaults to the post's "
        "    own creator."
    ),
    input_schema={
        "type": "object",
        "properties": {"creator_username": {"type": "string"}},
    },
    handler=_handle_read_transcripts,
)


# --- read_peer_bangers ---------------------------------------------------

def _handle_read_peer_bangers(args: dict) -> str:
    import httpx
    from datetime import datetime, timezone, timedelta
    lookback_days = int(args.get("lookback_days") or 30)
    lookback_days = max(1, min(lookback_days, 365))
    k = int(args.get("k") or 15)
    k = max(1, min(k, 50))
    min_reactions = int(args.get("min_reactions") or 100)
    env = _jacquard_env()
    if env is None:
        return json.dumps({"_error": "SUPABASE_URL/KEY missing"})
    url, headers = env
    since_iso = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).isoformat()
    try:
        resp = httpx.get(
            f"{url}/rest/v1/linkedin_posts",
            params={
                "select":            (
                    "provider_urn,creator_username,hook,post_text,"
                    "posted_at,total_reactions,total_comments"
                ),
                "total_reactions":   f"gte.{min_reactions}",
                "posted_at":         f"gte.{since_iso}",
                "or":                "(is_company_post.is.null,is_company_post.eq.false)",
                "reshared_post_urn": "is.null",
                "post_text":         "not.is.null",
                "order":             "total_reactions.desc",
                "limit":             str(k * 6),
            },
            headers=headers, timeout=30.0,
        )
        resp.raise_for_status()
        rows = resp.json() or []
    except Exception as exc:
        return json.dumps({"_error": f"query failed: {str(exc)[:200]}"})
    # Per-creator dedup; exclude target URN + target creator
    seen: set[str] = set()
    out = []
    for r in rows:
        cu = (r.get("creator_username") or "").strip()
        if not cu or cu in seen:
            continue
        if _TARGET_CREATOR and cu == _TARGET_CREATOR:
            continue
        if _TARGET_URN and r.get("provider_urn") == _TARGET_URN:
            continue
        seen.add(cu)
        out.append(r)
        if len(out) >= k:
            break
    return json.dumps({"count": len(out), "bangers": out}, default=str)


server.register(
    name="read_peer_bangers",
    description=(
        "Recent high-engagement posts from across the LinkedIn "
        "creator roster, deduped to one post per creator. Use to "
        "ground in what's landing right now on adjacent voices — "
        "structures and framings that audiences are responding to "
        "in this window.\n\n"
        "Args:\n"
        "  lookback_days (integer, optional, 1-365, default 30)\n"
        "  min_reactions (integer, optional, default 100)\n"
        "  k (integer, optional, 1-50, default 15)"
    ),
    input_schema={
        "type": "object",
        "properties": {
            "lookback_days": {"type": "integer"},
            "min_reactions": {"type": "integer"},
            "k":             {"type": "integer"},
        },
    },
    handler=_handle_read_peer_bangers,
)


# --- linkedin_search -----------------------------------------------------
# Pinecone semantic search over the 241k linkedin-posts index. Lets the
# scorer reach LinkedIn-wide grounding (not just intra-client and peer-
# roster signal). Results are joined with hook/post_text from Jacquard
# and exclude the target URN + target creator.

def _handle_linkedin_search(args: dict) -> str:
    import httpx
    query = (args.get("query") or "").strip()
    if not query:
        return json.dumps({"_error": "query is required"})
    k = int(args.get("k") or 10)
    k = max(1, min(k, 30))
    min_reactions_arg = args.get("min_reactions")
    min_reactions = int(min_reactions_arg) if min_reactions_arg is not None else None

    pc_key = os.environ.get("PINECONE_API_KEY", "").strip()
    oai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not pc_key or not oai_key:
        return json.dumps({"_error": "PINECONE / OPENAI keys missing"})
    try:
        from pinecone import Pinecone
        from openai import OpenAI
    except Exception as exc:
        return json.dumps({"_error": f"sdk import failed: {str(exc)[:200]}"})
    try:
        pc = Pinecone(api_key=pc_key)
        idx = pc.Index("linkedin-posts")
        oai = OpenAI(api_key=oai_key)
        emb = oai.embeddings.create(input=query, model="text-embedding-3-small")
        qvec = emb.data[0].embedding
        res = idx.query(
            vector=qvec, top_k=k * 3, namespace="v2", include_metadata=True,
        )
        matches = res.get("matches", []) or []
    except Exception as exc:
        return json.dumps({"_error": f"pinecone failed: {str(exc)[:200]}"})

    kept = []
    for m in matches:
        md = m.get("metadata") or {}
        cu = (md.get("creator_username") or "").strip()
        rx = md.get("total_reactions") or 0
        urn = m.get("id")
        if _TARGET_URN and urn == _TARGET_URN:
            continue
        if _TARGET_CREATOR and cu == _TARGET_CREATOR:
            continue
        if min_reactions is not None and rx < min_reactions:
            continue
        kept.append((m, md))
        if len(kept) >= k:
            break
    if not kept:
        return json.dumps({"count": 0, "posts": []})

    # Join hook + post_text from Jacquard
    env = _jacquard_env()
    text_by_urn: dict[str, dict] = {}
    if env is not None:
        url, headers = env
        try:
            urns = [m["id"] for m, _ in kept]
            urn_filter = ",".join(f'"{u}"' for u in urns)
            r = httpx.get(
                f"{url}/rest/v1/linkedin_posts",
                params={
                    "select":       "provider_urn,hook,post_text",
                    "provider_urn": f"in.({urn_filter})",
                    "limit":        str(len(urns)),
                },
                headers=headers, timeout=15.0,
            )
            r.raise_for_status()
            for row in r.json() or []:
                text_by_urn[row.get("provider_urn")] = row
        except Exception:
            pass

    out = []
    for m, md in kept:
        urn = m["id"]
        text_row = text_by_urn.get(urn) or {}
        out.append({
            "provider_urn":     urn,
            "creator_username": md.get("creator_username"),
            "similarity":       round(float(m.get("score") or 0.0), 3),
            "hook":             text_row.get("hook") or "",
            "post_text":        text_row.get("post_text") or "",
            "total_reactions":  md.get("total_reactions") or 0,
            "format_archetype": md.get("format_archetype"),
            "topic_tags":       md.get("topic_tags"),
            "tone":             md.get("tone"),
        })
    return json.dumps({"count": len(out), "posts": out}, default=str)


server.register(
    name="linkedin_search",
    description=(
        "Semantic search across the wider LinkedIn post bank "
        "(Pinecone v2, 241k vectors). Use when you want grounding "
        "from outside this creator's history and the immediate "
        "peer-roster — anywhere on LinkedIn that has written about "
        "the territory at scale.\n\n"
        "Args:\n"
        "  query (string, required): natural-language description.\n"
        "  k (integer, 1-30, default 10): how many posts.\n"
        "  min_reactions (integer, optional): floor on reactions."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query":         {"type": "string"},
            "k":             {"type": "integer"},
            "min_reactions": {"type": "integer"},
        },
        "required": ["query"],
    },
    handler=_handle_linkedin_search,
)


# --- execute_python ------------------------------------------------------

def _handle_execute_python(args: dict) -> str:
    code = args.get("code") or ""
    if not code:
        return json.dumps({"_error": "code is required"})
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    g = {
        "__name__": "__sandbox__",
        "math": math,
        "json": json,
        "re": __import__("re"),
        "Counter": __import__("collections").Counter,
    }
    try:
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            exec(code, g)
    except Exception as exc:
        return json.dumps({
            "stdout":  buf_out.getvalue()[:8000],
            "stderr":  (buf_err.getvalue() + f"\n{type(exc).__name__}: {exc}")[:4000],
            "_error":  f"{type(exc).__name__}: {exc}",
        })
    return json.dumps({
        "stdout": buf_out.getvalue()[:8000],
        "stderr": buf_err.getvalue()[:4000],
    })


server.register(
    name="execute_python",
    description=(
        "Sandboxed Python (re, math, json, Counter pre-imported). Use "
        "for ngram counts, sentence-length stats, regex over post bodies, "
        "any quantitative inspection. stdout/stderr returned (capped)."
    ),
    input_schema={
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
    },
    handler=_handle_execute_python,
)


# --- submit_body_score (terminal) ---------------------------------------

def _handle_submit_body_score(args: dict) -> str:
    global _FINAL_SCORE
    score = args.get("score")
    if score is None:
        return json.dumps({"_error": "score is required"})
    try:
        score_f = float(score)
    except Exception:
        return json.dumps({"_error": "score must be a number"})
    if score_f < 0:
        return json.dumps({"_error": "score must be >= 0"})
    reasoning = (args.get("reasoning") or "").strip()
    _FINAL_SCORE = {
        "score":     round(score_f, 3),
        "reasoning": reasoning[:4000],
    }
    # Persist to a result file so the parent process can pick it up.
    out_path = os.environ.get("BODY_SCORER_RESULT_PATH", "/tmp/body_scorer_result.json")
    try:
        with open(out_path, "w") as f:
            json.dump(_FINAL_SCORE, f)
    except Exception:
        pass
    return json.dumps({"accepted": True, **_FINAL_SCORE})


server.register(
    name="submit_body_score",
    description=(
        "Submit your final body-quality score for the candidate post. "
        "0 = bottom of the barrel. ~100 = matches the client's top "
        "non-promotional post quality. >100 = predicted to outperform "
        "their best non-promo. No upper bound. Pass a `reasoning` "
        "string explaining the score in 2-4 sentences. Calling this "
        "tool ends the scoring session.\n\n"
        "Args:\n"
        "  score (number, required, >= 0): 0 to ∞, anchored at ~100.\n"
        "  reasoning (string, required): brief justification."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "score":     {"type": "number"},
            "reasoning": {"type": "string"},
        },
        "required": ["score", "reasoning"],
    },
    handler=_handle_submit_body_score,
)


if __name__ == "__main__":
    server.run()
