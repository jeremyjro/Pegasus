"""Semantic retrieval over the Amphoreus ``post_embeddings`` corpus.

The corpus is a mirror of Jacquard's ``linkedin_posts`` table, embedded with
``text-embedding-3-small`` and stored in a separate Amphoreus-owned Supabase
project (envs: ``AMPHOREUS_SUPABASE_URL`` / ``AMPHOREUS_SUPABASE_KEY``).

Exposes one entry point — :func:`retrieve_similar_posts` — used by Stelle
(as a tool) and Irontomb (both as auto-context before reactions and as an
explicit tool for deeper probes). The same retrieval surface backs both
agents so they share a single view of the LinkedIn corpus.

Query flow:
  1. Embed the query text via OpenAI ``text-embedding-3-small``
  2. Call the Supabase RPC ``match_posts`` (defined in the pgvector schema)
  3. Return the top-k rows with full post_text + engagement metadata +
     similarity score

This module never writes to the corpus. The one-shot backfill lives in
``backend/scripts/embed_linkedin_posts.py``; the nightly refresh cron will
live in ``backend/src/services/post_embeddings_cron.py`` (TBD).
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

EMBED_MODEL = "text-embedding-3-small"
DEFAULT_K = 10
DEFAULT_MIN_REACTIONS = 0
# Guard: refuse retrieval if the query is egregiously long to avoid OpenAI
# token-limit errors. 8191 token hard limit; 4 chars/token is a safe rough cut.
_MAX_QUERY_CHARS = 8_000 * 4


def _env(name: str) -> str:
    v = os.environ.get(name, "").strip()
    if not v:
        raise RuntimeError(f"{name} is not set")
    return v


def _embed_query(query: str, openai_key: str | None = None) -> list[float]:
    """One OpenAI embeddings call. Caller is responsible for retry policy."""
    key = openai_key or _env("OPENAI_API_KEY")
    body = json.dumps({"model": EMBED_MODEL, "input": query[:_MAX_QUERY_CHARS]}).encode("utf-8")
    req = urllib.request.Request(
        "https://api.openai.com/v1/embeddings",
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["data"][0]["embedding"]


def _call_match_posts_rpc(
    query_embedding: list[float],
    k: int,
    min_reactions: int,
    exclude_creator: str | None,
) -> list[dict[str, Any]]:
    url = _env("AMPHOREUS_SUPABASE_URL").rstrip("/")
    key = _env("AMPHOREUS_SUPABASE_KEY")
    body = json.dumps(
        {
            "query_embedding": query_embedding,
            "match_count": k,
            "min_reactions": min_reactions,
            "exclude_creator": exclude_creator,
            # exclude_archetypes dropped 2026-04-22 as part of the BL
            # cleanup — hand-labeled archetype taxonomies don't compose
            # with semantic retrieval. Stelle filters via natural
            # language in the query text instead. The RPC default-binds
            # NULL for the parameter on the Supabase side.
            "exclude_archetypes": None,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/rest/v1/rpc/match_posts",
        data=body,
        method="POST",
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"match_posts RPC HTTP {e.code}: {detail[:500]}") from e


def retrieve_similar_posts(
    query: str,
    k: int = DEFAULT_K,
    min_reactions: int = DEFAULT_MIN_REACTIONS,
    exclude_creator: str | None = None,
    **_kwargs,  # accept + drop legacy kwargs like exclude_archetypes
) -> list[dict[str, Any]]:
    """Semantic nearest-neighbour search over the LinkedIn corpus.

    Parameters
    ----------
    query : str
        Free-text query. Will be embedded with ``text-embedding-3-small``.
    k : int
        Number of results. Default 10.
    min_reactions : int
        Filter out posts with fewer than N reactions. Default 0 (no floor).
    exclude_creator : str | None
        LinkedIn username (e.g. ``"weberwong"``) to exclude — use to avoid
        retrieving the user's own posts when drafting for them.

    Returns
    -------
    list[dict]
        One row per match, sorted by descending similarity. Keys:
        ``post_id``, ``post_text``, ``creator_username``, ``reactions``,
        ``comments``, ``engagement_score``, ``posted_at``,
        ``similarity`` (0..1; 1 = identical).

    Notes
    -----
    BL cleanup (2026-04-22): dropped ``exclude_archetypes`` filter.
    Hand-labeled format_archetype / hook_type taxonomies collided with
    semantic retrieval — "exclude announcements" is better expressed
    in the query text itself (e.g. ``"first-person narrative, NOT a
    product announcement"``). Old callers passing
    ``exclude_archetypes=[...]`` are accepted (via ``**_kwargs``) and
    ignored.

    Synchronous (one embedding call + one RPC). 200-500 ms typical.
    Safe to call many times per agent turn.
    """
    if not query or not query.strip():
        return []
    if k < 1:
        return []

    try:
        emb = _embed_query(query)
    except Exception as exc:
        logger.warning("retrieve_similar_posts: embedding failed: %s", exc)
        raise RuntimeError(f"query embedding failed: {exc}") from exc

    rows = _call_match_posts_rpc(
        query_embedding=emb,
        k=k,
        min_reactions=min_reactions,
        exclude_creator=exclude_creator,
    )
    logger.info(
        "retrieve_similar_posts: k=%d got=%d min_reactions=%d exclude_creator=%r",
        k, len(rows), min_reactions, exclude_creator,
    )
    return rows


def retrieve_recent_peer_bangers(
    query: str,
    *,
    lookback_days: int = 14,
    min_reactions: int = 50,
    k: int = 5,
    exclude_creator: str | None = None,
    **_kwargs,  # accept + drop legacy kwargs like exclude_archetypes
) -> list[dict[str, Any]]:
    """Semantic search, temporally filtered to recent high-performers.

    Motivation
    ----------
    The static ``retrieve_similar_posts`` pulls structurally similar
    content from anywhere in the 390k-post mirror, regardless of age.
    That's the right default for voice/archetype grounding but the
    wrong default for *"what's working right now with an audience like
    this one"*. LinkedIn's feed has no memory at multi-year timescales
    — a hook structure that went viral in 2024 Q3 is often dead by
    2026. This wrapper adds temporal freshness: only posts within
    ``lookback_days`` qualify, ranked by engagement_score within that
    window rather than by similarity alone.

    Mechanic
    --------
    1. Over-pull via ``retrieve_similar_posts`` (10× ``k``) so the
       temporal filter has headroom — similarity-top-k will often be
       years old.
    2. Drop anything older than ``now - lookback_days``.
    3. Re-rank the remainder by engagement_score desc ("banger" signal),
       not by raw similarity. A moderately-similar post that hit 2,000
       reactions last week teaches more than a near-identical post that
       hit 200 reactions two years ago.
    4. Return top ``k``.

    Thin by design: reuses the RPC that ``retrieve_similar_posts``
    already hits. If/when the Supabase ``match_posts`` function gains
    a ``min_posted_at`` parameter, we should push the temporal filter
    down server-side — until then, client-side filtering is fine at
    the scale we care about (one query per Stelle iteration).

    Parameters
    ----------
    query : str
        What the caller is looking for — a natural-language description
        of the *kind* of post that would be useful reference material.
        E.g. "founder confessing a product mistake", "voice AI
        customer win story with specific numbers".
    lookback_days : int
        Temporal window. Default 14 — LinkedIn's effective "recent"
        memory for the feed algorithm.
    min_reactions : int
        Absolute floor for inclusion. Not a per-creator percentile
        (that'd need a different RPC); just a hard threshold. 50 is
        roughly the 75th percentile in our corpus. Lower for
        niche-audience creators.
    k : int
        Number of results to return after temporal + engagement
        filtering.
    exclude_creator : str | None
        LinkedIn username to omit. Always pass the current client so
        Stelle doesn't retrieve the client's own posts as "peer"
        inspiration.

    Returns
    -------
    list[dict]
        Same row shape as ``retrieve_similar_posts``, sorted by
        ``engagement_score`` desc (not by similarity).
    """
    if not query or not query.strip():
        return []
    if k < 1:
        return []

    # Over-pull: the temporal filter often drops 50-80% of the static
    # top-k. 10× k + a hard cap is a reasonable sweet spot.
    candidate_k = min(max(k * 10, 30), 100)

    try:
        candidates = retrieve_similar_posts(
            query=query,
            k=candidate_k,
            min_reactions=min_reactions,
            exclude_creator=exclude_creator,
        )
    except Exception as exc:
        logger.warning("retrieve_recent_peer_bangers: candidate fetch failed: %s", exc)
        return []

    from datetime import datetime, timedelta, timezone
    cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, lookback_days))

    fresh: list[dict[str, Any]] = []
    for row in candidates:
        posted_raw = row.get("posted_at")
        if not posted_raw:
            continue
        try:
            dt = datetime.fromisoformat(str(posted_raw).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            continue
        if dt < cutoff:
            continue
        fresh.append(row)

    # Re-rank by engagement, not similarity. The "banger" signal is
    # engagement-in-window, not distance-in-embedding-space.
    fresh.sort(key=lambda r: r.get("engagement_score") or 0, reverse=True)

    logger.info(
        "retrieve_recent_peer_bangers: lookback=%dd candidates=%d fresh=%d returned=%d",
        lookback_days, len(candidates), len(fresh), min(k, len(fresh)),
    )
    return fresh[:k]


def format_for_agent_context(rows: list[dict[str, Any]], max_text_chars: int = 600) -> str:
    """Render retrieved rows as a compact markdown block for agent prompts.

    Shape matches what Stelle/Irontomb can read inline: one post per bullet
    with engagement numbers + similarity + truncated body. Truncation is
    per-row so a handful of very long posts don't blow out the context
    window.
    """
    if not rows:
        return "_No similar posts found._"
    lines: list[str] = []
    for i, r in enumerate(rows, 1):
        txt = (r.get("post_text") or "").strip()
        if len(txt) > max_text_chars:
            txt = txt[: max_text_chars - 1] + "…"
        lines.append(
            f"**{i}. @{r.get('creator_username') or 'unknown'}** "
            f"— {r.get('reactions') or 0} reactions, "
            f"{r.get('comments') or 0} comments, "
            f"sim={(r.get('similarity') or 0):.2f}, "
            f"archetype={r.get('format_archetype') or '?'}"
        )
        lines.append(f"> {txt}")
        lines.append("")
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# retrieve_proven_format_exemplars — repeat-winning cluster exemplars
# ---------------------------------------------------------------------------
#
# Calls the match_proven_format_exemplars RPC defined in
# backend/scripts/amphoreus_supabase_viral_clusters_schema.sql. Returns
# 1-for-1 reference posts from clusters that have been validated as
# repeat-winning across multiple creators (not single-creator viral
# flukes). Use as a STRUCTURAL reference — borrow cadence, hook
# geometry, paragraph rhythm, where the friction lives. Do NOT borrow
# claims, anecdotes, or specifics. The exemplar_overlap_guard.py
# downstream check enforces this with a 6-gram lexical shingle scan.
#
# Returns empty list (no error) if the viral_clusters table or RPC
# doesn't exist yet — this lets the module import cleanly even when
# Piece 1's schema migration hasn't been applied to the Supabase yet.

def _call_match_proven_format_exemplars_rpc(
    query_embedding: list[float],
    n_clusters: int,
    k_per_cluster: int,
    exclude_creator: str | None,
    min_posted_after: str | None,
) -> list[dict[str, Any]]:
    url = _env("AMPHOREUS_SUPABASE_URL").rstrip("/")
    key = _env("AMPHOREUS_SUPABASE_KEY")
    body = json.dumps({
        "query_embedding":  query_embedding,
        "n_clusters":       n_clusters,
        "k_per_cluster":    k_per_cluster,
        "exclude_creator":  exclude_creator,
        "min_posted_after": min_posted_after,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/rest/v1/rpc/match_proven_format_exemplars",
        data=body, method="POST",
        headers={
            "apikey":        key,
            "Authorization": f"Bearer {key}",
            "Content-Type":  "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        # If the function doesn't exist yet, return empty so callers
        # can degrade gracefully until the schema migration lands.
        if e.code == 404 or "PGRST202" in detail or "does not exist" in detail.lower():
            logger.info(
                "[match_proven_format_exemplars] RPC not yet present (HTTP %s); "
                "returning empty (apply amphoreus_supabase_viral_clusters_schema.sql to enable)",
                e.code,
            )
            return []
        raise RuntimeError(
            f"match_proven_format_exemplars RPC HTTP {e.code}: {detail[:500]}"
        ) from e


def retrieve_proven_format_exemplars(
    query: str,
    n_clusters: int = 3,
    k_per_cluster: int = 3,
    exclude_creator: str | None = None,
    lookback_days: int | None = 540,
) -> list[dict[str, Any]]:
    """Retrieve 1-for-1 reference posts from repeat-winning structural clusters.

    These are posts inside HDBSCAN clusters that ≥3 distinct creators
    have outperformed their own baseline within — the "proven structural
    pattern" set, not "single creator's viral fluke" set. Stelle should
    use them as structural references (cadence, hook geometry, where
    friction lives), NOT content references (don't copy claims,
    anecdotes, specifics).

    Args:
      query — natural-language description of what you're writing (the
              tool embeds it, finds the n nearest repeat-winning clusters,
              and returns exemplars from each).
      n_clusters — how many nearest repeat-winning clusters to draw
                   exemplars from. Default 3.
      k_per_cluster — exemplars per cluster, ranked by
                       similarity × creator_lift. Default 3.
      exclude_creator — usually pass the current FOC's username so
                        Stelle doesn't get her own client back as
                        "structural inspiration."
      lookback_days — only consider posts newer than this. Default 540
                      (~18 months) — long enough to see structure,
                      short enough to avoid stale formats.

    Returns: list of dicts with post_id, post_text, creator_username,
    reactions, comments, engagement_score, posted_at, cluster_id,
    cluster_label, cluster_median_lift, creator_lift, similarity.

    Empty list if the schema migration hasn't been applied yet (see
    backend/scripts/amphoreus_supabase_viral_clusters_schema.sql).
    """
    if not query or not query.strip():
        return []

    try:
        emb = _embed_query(query)
    except Exception as exc:
        logger.warning(
            "retrieve_proven_format_exemplars: embedding failed: %s", exc
        )
        return []

    cutoff = None
    if lookback_days:
        from datetime import datetime, timezone, timedelta
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=lookback_days)
        ).isoformat()

    rows = _call_match_proven_format_exemplars_rpc(
        query_embedding=emb,
        n_clusters=max(1, min(int(n_clusters), 10)),
        k_per_cluster=max(1, min(int(k_per_cluster), 10)),
        exclude_creator=exclude_creator,
        min_posted_after=cutoff,
    )
    logger.info(
        "retrieve_proven_format_exemplars: query=%r n_clusters=%d "
        "k_per_cluster=%d got=%d exclude=%r",
        query[:80], n_clusters, k_per_cluster, len(rows), exclude_creator,
    )
    return rows
