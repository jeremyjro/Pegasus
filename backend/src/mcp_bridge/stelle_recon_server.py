#!/usr/bin/env python3
"""MCP server for Stelle's recon (feature-discovery) phase.

Architectural note (2026-05-04):
  Stelle's generation pipeline is now two CLI subprocesses:
    1. recon (this server)   — discovery only, NO drafting tools
    2. drafting (stelle-tools) — existing Stelle MCP server

  The recon subprocess exists so feature discovery is enforced by
  *mechanism* — submit_draft / get_reader_reaction / check_client_comfort
  are simply absent from the recon toolbelt, so the recon agent can't
  skip discovery and start drafting. When recon finishes (writes to
  scratch/recon.md), the orchestrator (stelle.py) then launches the
  drafting subprocess with recon.md pre-injected as context.

  This is structural separation, not prompt instruction. The recon
  prompt itself is short — its job is to do real research using real
  tools against real engagement data, then dump findings to a
  scratchpad. No checklist, no required features, no taxonomy. The
  drafting subprocess never sees this server.

Tools exposed (READ-ONLY discovery):
  - retrieve_similar_posts        — semantic search across 390k LinkedIn corpus
  - retrieve_recent_peer_bangers  — recent high-engagement peer posts
  - query_observations            — this FOC's own scored post history
  - execute_python                — sandboxed Python with pre-loaded observations

CLI-native tools (Read/Write/Edit/Bash/WebSearch/WebFetch) come for
free — recon writes findings to scratch/recon.md via the native Write.

Tools deliberately NOT exposed:
  - submit_draft, write_result      → no shipping during recon
  - get_reader_reaction (Irontomb)  → critic loop is for drafting
  - check_client_comfort (Aglaea)   → ditto

Launched as a subprocess by claude_cli.run_stelle_recon_cli via
--mcp-config. Reads STELLE_COMPANY from env (same convention as
stelle_server.py).
"""

from __future__ import annotations

import json
import os
import sys

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from backend.src.mcp_bridge.server import MCPServer

_COMPANY = os.environ.get("STELLE_COMPANY", "")

# ---------------------------------------------------------------------------
# Pre-load observations once at startup (mirrors stelle_server pattern)
# ---------------------------------------------------------------------------
_scored_observations: list[dict] = []


def _init_observations():
    global _scored_observations
    if not _COMPANY:
        return
    try:
        from backend.src.db.local import ruan_mei_load
        state = ruan_mei_load(_COMPANY) or {}
        _scored_observations = [
            o for o in state.get("observations", [])
            if o.get("status") in ("scored", "finalized")
        ]
    except Exception as e:
        print(f"Warning: could not load observations: {e}", file=sys.stderr)


server = MCPServer("stelle-recon-tools")


# ---------------------------------------------------------------------------
# query_observations — this FOC's own scored history
# ---------------------------------------------------------------------------

def _handle_query_observations(args: dict) -> str:
    from backend.src.agents.analyst import _tool_query_observations
    return _tool_query_observations(args, _scored_observations)


server.register(
    name="query_observations",
    description=(
        "Query this client's scored post history (drafts paired with their "
        "real published version + real T+7d engagement: reactions, "
        "comments, impressions, reactor list). Each observation is a "
        "(draft, published, engagement) triple. Use this to study what "
        "shapes have actually performed for THIS audience.\n\n"
        "Args (all optional):\n"
        "  topic_filter     — substring match on post text\n"
        "  min_reactions    — engagement floor\n"
        "  max_reactions    — engagement ceiling\n"
        "  limit            — max results (default 20)\n"
        "  fields           — list of fields to include in output\n\n"
        "Returns the matching observation rows in raw form — no "
        "summary, no synthesis. You do the analysis."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "topic_filter":  {"type": "string"},
            "min_reactions": {"type": "integer"},
            "max_reactions": {"type": "integer"},
            "limit":         {"type": "integer"},
            "fields":        {"type": "array", "items": {"type": "string"}},
        },
    },
    handler=_handle_query_observations,
)


# ---------------------------------------------------------------------------
# retrieve_similar_posts — cross-creator corpus precedence search
# ---------------------------------------------------------------------------

def _handle_retrieve_similar_posts(args: dict) -> str:
    try:
        from backend.src.services.post_retrieval import retrieve_similar_posts
    except Exception as exc:
        return json.dumps(
            {"count": 0, "posts": [], "error": f"import failed: {exc}"}
        )
    query = (args.get("query") or "").strip()
    if not query:
        return json.dumps(
            {"count": 0, "posts": [], "error": "query is required"}
        )
    k = max(1, min(int(args.get("k") or 10), 50))
    min_reactions = int(args.get("min_reactions") or 0)
    exclude_creator = args.get("exclude_creator") or None
    try:
        rows = retrieve_similar_posts(
            query=query, k=k,
            min_reactions=min_reactions,
            exclude_creator=exclude_creator,
        )
    except Exception as exc:
        return json.dumps(
            {"count": 0, "posts": [], "error": str(exc)[:400]}
        )
    return json.dumps({"count": len(rows), "posts": rows}, default=str)


server.register(
    name="retrieve_similar_posts",
    description=(
        "Semantic search over the 390k-post LinkedIn corpus + real "
        "engagement numbers. Returns nearest neighbors with reactions, "
        "comments, engagement_score, similarity (0..1). Outcome-weighted "
        "by definition — you see what shapes scored what.\n\n"
        "Express any content-type filter directly in natural-language "
        "query (e.g. 'first-person narrative about losing a deal, NOT a "
        "product announcement'). No archetype filter.\n\n"
        "Args:\n"
        "  query (required): natural-language description\n"
        "  k (optional, default 10, max 50)\n"
        "  min_reactions (optional): engagement floor\n"
        "  exclude_creator (optional): username to omit"
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query":           {"type": "string"},
            "k":               {"type": "integer"},
            "min_reactions":   {"type": "integer"},
            "exclude_creator": {"type": "string"},
        },
        "required": ["query"],
    },
    handler=_handle_retrieve_similar_posts,
)


# ---------------------------------------------------------------------------
# retrieve_recent_peer_bangers — temporal + engagement-ranked retrieval
# ---------------------------------------------------------------------------

def _handle_retrieve_recent_peer_bangers(args: dict) -> str:
    try:
        from backend.src.services.post_retrieval import (
            retrieve_recent_peer_bangers,
        )
    except Exception as exc:
        return json.dumps(
            {"count": 0, "posts": [], "error": f"import failed: {exc}"}
        )
    query = (args.get("query") or "").strip()
    if not query:
        return json.dumps(
            {"count": 0, "posts": [], "error": "query is required"}
        )
    k = max(1, min(int(args.get("k") or 5), 20))
    lookback_days = max(1, min(int(args.get("lookback_days") or 14), 90))
    min_reactions = int(args.get("min_reactions") or 50)
    exclude_creator = args.get("exclude_creator") or None
    try:
        rows = retrieve_recent_peer_bangers(
            query=query,
            lookback_days=lookback_days,
            min_reactions=min_reactions,
            k=k,
            exclude_creator=exclude_creator,
        )
    except Exception as exc:
        return json.dumps(
            {"count": 0, "posts": [], "error": str(exc)[:400]}
        )
    return json.dumps(
        {
            "count": len(rows),
            "lookback_days": lookback_days,
            "posts": rows,
        },
        default=str,
    )


server.register(
    name="retrieve_recent_peer_bangers",
    description=(
        "Like retrieve_similar_posts but filtered to posts from the "
        "last N days, re-ranked by engagement within that window. "
        "What's landing with the audience RIGHT NOW.\n\n"
        "Args:\n"
        "  query (required)\n"
        "  k (default 5, max 20)\n"
        "  lookback_days (default 14, max 90)\n"
        "  min_reactions (default 50)\n"
        "  exclude_creator (optional)"
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query":           {"type": "string"},
            "k":               {"type": "integer"},
            "lookback_days":   {"type": "integer"},
            "min_reactions":   {"type": "integer"},
            "exclude_creator": {"type": "string"},
        },
        "required": ["query"],
    },
    handler=_handle_retrieve_recent_peer_bangers,
)


# ---------------------------------------------------------------------------
# retrieve_proven_format_exemplars — Piece-1 cluster-validated exemplars
# ---------------------------------------------------------------------------

def _handle_retrieve_proven_format_exemplars(args: dict) -> str:
    try:
        from backend.src.services.post_retrieval import (
            retrieve_proven_format_exemplars,
        )
    except Exception as exc:
        return json.dumps(
            {"count": 0, "exemplars": [], "error": f"import failed: {exc}"}
        )
    query = (args.get("query") or "").strip()
    if not query:
        return json.dumps(
            {"count": 0, "exemplars": [], "error": "query is required"}
        )
    n_clusters = max(1, min(int(args.get("n_clusters") or 3), 10))
    k_per_cluster = max(1, min(int(args.get("k_per_cluster") or 3), 10))
    exclude_creator = args.get("exclude_creator") or None
    lookback_days = int(args.get("lookback_days") or 540)
    try:
        rows = retrieve_proven_format_exemplars(
            query=query,
            n_clusters=n_clusters,
            k_per_cluster=k_per_cluster,
            exclude_creator=exclude_creator,
            lookback_days=lookback_days,
        )
    except Exception as exc:
        return json.dumps(
            {"count": 0, "exemplars": [], "error": str(exc)[:400]}
        )
    return json.dumps({"count": len(rows), "exemplars": rows}, default=str)


server.register(
    name="retrieve_proven_format_exemplars",
    description=(
        "Retrieve 1-for-1 reference posts from HDBSCAN-validated "
        "structural clusters where ≥3 distinct creators have "
        "outperformed their own baseline within. Formats that have "
        "proven to work multiple times across the corpus, not "
        "single-creator viral flukes. Returns empty list when the "
        "cluster compute hasn't run yet — that's expected, fall back "
        "to retrieve_similar_posts.\n\n"
        "Args:\n"
        "  query (string, required): topic / structural pattern\n"
        "  n_clusters (int, default 3): how many nearest clusters\n"
        "  k_per_cluster (int, default 3): exemplars per cluster\n"
        "  exclude_creator (string, optional): always pass this client\n"
        "  lookback_days (int, default 540): post recency floor"
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query":           {"type": "string"},
            "n_clusters":      {"type": "integer"},
            "k_per_cluster":   {"type": "integer"},
            "exclude_creator": {"type": "string"},
            "lookback_days":   {"type": "integer"},
        },
        "required": ["query"],
    },
    handler=_handle_retrieve_proven_format_exemplars,
)


# ---------------------------------------------------------------------------
# execute_python — sandboxed Python with pre-loaded observations
# ---------------------------------------------------------------------------

def _handle_execute_python(args: dict) -> str:
    from backend.src.agents.analyst import _tool_execute_python
    try:
        from backend.src.utils.post_embeddings import get_post_embeddings
        emb = get_post_embeddings(_COMPANY)
    except Exception:
        emb = None
    return _tool_execute_python(args, _scored_observations, embeddings=emb)


server.register(
    name="execute_python",
    description=(
        "Run sandboxed Python with this client's scored observations "
        "pre-loaded as the ``observations`` variable (list of "
        "(draft, published, engagement) dicts). Compute aggregates, "
        "regex over post bodies, run statistics — anything you'd reach "
        "for if you were sitting at a notebook.\n\n"
        "Pre-loaded:\n"
        "  observations  — list of scored (draft, published, engagement) dicts\n"
        "  embeddings    — dict {post_id: vector} when available\n\n"
        "Args:\n"
        "  code (required): Python source. ``print()`` to return output.\n\n"
        "Timeout: 60s. Standard imports allowed (json, re, statistics, "
        "collections, math). No network."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "code": {"type": "string"},
        },
        "required": ["code"],
    },
    handler=_handle_execute_python,
)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if not _COMPANY:
        print("Error: STELLE_COMPANY env var not set", file=sys.stderr)
        sys.exit(1)
    _init_observations()
    server.run()
