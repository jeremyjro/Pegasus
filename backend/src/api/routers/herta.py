"""Herta — post inspection surface.

v_minus_1.1 (2026-05-08): feature-surface mode. Replaces the v_minus_1
composite score_pct after eval (n=1509 posts, 38 clients) showed the
hand-weighted hook=50%/body=50% formula has median per-client Spearman
ρ≈0.29 — better than coin-flip but too weak to publish as a ranker.

What this returns now: the raw judgments from each underlying critic
(Irontomb gestalt + per-anchor reactions, Aglaea voice score + flagged
spans), the hook neighborhood numbers (H_client, H_bank, H_shape), and
the creator's reference post for context. No composite score. A
``needs_review`` boolean fires only on hard-slop signals (aglaea<5,
aglaea_flagged_count>8, irontomb_zero_anchors_with_negative_gestalt) —
calibrated to fire on ~1-3% of real published posts.

Why no composite: top-decile-by-reactions posts and bottom-decile posts
have nearly identical Aglaea scores (6.47 vs 6.57) and Aglaea correlates
weakly with engagement. Worse, the shape penalty is ANTI-correlated at
the top decile — high-shape posts (em-dashes, parallel constructions)
outperform low-shape ones because that's also confident-CEO voice.
Publishing a number that's wrong ~40% of the time invites operators to
trust signal we don't have.

Endpoints:
  - GET  /api/herta/status                — liveness
  - POST /api/herta/score                 — inspect a 1..N-post batch
                                            (path kept for back-compat)
  - POST /api/herta/optimize              — DISABLED (returns 501)
  - GET  /api/herta/clients/{slug}/queue  — fetch a client's unpublished
                                            posts + LinkedIn handle

Cost note: each inspection still spawns 1 Irontomb + 1 Aglaea subprocess
(~50-90s, ~$0.15 per post). The asyncio.Lock + to_thread offload keeps
the event loop free during long inspections.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from backend.src.services.herta import scorer as herta_scorer

logger = logging.getLogger("amphoreus.herta")

router = APIRouter(prefix="/api/herta", tags=["herta"])


# Hard caps — same as v1.
MAX_POSTS_PER_BATCH = 50
MAX_POST_CHARS = 16000


# Module-level lock — one inspection batch at a time. Each inspection
# fires Irontomb + Aglaea subprocesses, both of which contend for the
# same Claude OAuth rate-limit window. Serializing requests here matches
# the OAuth account's effective concurrency.
_INSPECT_LOCK = asyncio.Lock()


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class HertaPost(BaseModel):
    post_text: str = Field(..., min_length=1, max_length=MAX_POST_CHARS)
    scheduled_at: str | None = Field(
        default=None,
        description="ISO 8601 timestamp. Reserved for future scheduling-aware features.",
    )
    creator_username: str | None = Field(
        default=None,
        description=(
            "LinkedIn username — for per-post creator override. Usually "
            "you'll set the batch-level creator_username instead."
        ),
    )
    has_image: bool = False
    has_video: bool = False


class HertaScoreRequest(BaseModel):
    posts: list[HertaPost] = Field(..., min_length=1, max_length=MAX_POSTS_PER_BATCH)
    creator_username: str | None = Field(
        default=None,
        description=(
            "LinkedIn username applied to every post in the batch unless "
            "overridden per-post. Required — without it, the hook H_client "
            "feature + reference-post lookup degrade to noise."
        ),
    )


class PerPostInspect(BaseModel):
    post_index: int
    centroid_score: float | None = Field(
        ...,
        description=(
            "v2 ranker: cos(post, creator's top-quartile centroid) - "
            "cos(post, bottom-quartile centroid). Higher = looks more "
            "like the creator's high-engagement posts. None when the "
            "creator has too little history (<6 posts in last 90d). "
            "Bake-off (n=100 K=3 groups, May 2026): 60% top-1 vs 33% "
            "random — best single signal we have."
        ),
    )
    centroid_meta: dict[str, Any] = Field(
        ...,
        description="cos_top, cos_bot, n_history_posts, n_top_quartile, n_bot_quartile, fitted_at, _error.",
    )
    needs_review: bool = Field(
        ...,
        description=(
            "True if the post tripped a hard-slop signal (aglaea_score<5, "
            "aglaea_flagged_count>8, or irontomb-zero-anchors-with-negative-"
            "gestalt). Calibrated to fire on ~1-3% of real published posts."
        ),
    )
    slop_signals: list[str] = Field(
        default_factory=list,
        description="Names of slop signals tripped (empty list if needs_review=False).",
    )
    hook_features: dict[str, Any] = Field(
        ...,
        description=(
            "Hook neighborhood features. H_client = kNN-regressed log "
            "engagement of the hook's 20 nearest neighbors in this "
            "creator's own posts (range ~1-3). H_bank = same shape, full "
            "LinkedIn bank. H_shape_penalty = count of regex AI-tells "
            "in the body (em-dashes, parallel structure, multi-comma "
            "sentences). NOTE: shape penalty is anti-correlated with "
            "engagement at the top decile — surface for context, don't "
            "use as a quality signal."
        ),
    )
    body_features: dict[str, Any] = Field(
        ...,
        description=(
            "Raw critic outputs. From Aglaea: aglaea_score (0-10 voice "
            "fit), aglaea_flagged_count (number of flagged spans). From "
            "Irontomb: irontomb_anchor_count, irontomb_negative_anchor_"
            "count, irontomb_positive_anchor_count, irontomb_gestalt_"
            "sentiment (-1/0/+1). The full Aglaea flagged_spans + "
            "Irontomb anchor strings live in the underlying critic "
            "outputs (not currently routed through the API — fetch "
            "directly via the agents if needed)."
        ),
    )
    reference_post: dict[str, Any] = Field(
        ...,
        description=(
            "The creator's top-engagement non-promotional post for "
            "comparison context. {total_reactions, post_text (first "
            "240 chars), posted_at} or empty if the creator isn't in "
            "the Jacquard mirror."
        ),
    )


class HertaInspectResponse(BaseModel):
    version: str = Field(
        ...,
        description='Inspector version, e.g. "v_minus_1.1".',
    )
    n_posts: int
    n_needs_review: int = Field(
        ...,
        description="Count of posts with needs_review=True in the batch.",
    )
    per_post: list[PerPostInspect]
    meta: dict[str, Any] = Field(
        ...,
        description="Inspector metadata — version, shape, rationale.",
    )


# ---------------------------------------------------------------------------
# /status
# ---------------------------------------------------------------------------

@router.get("/status")
async def status_check() -> dict:
    """Liveness check — does the scorer module load.

    v_minus_1.1 doesn't require trained weights; the inspector surfaces
    raw critic outputs and runs as long as Pinecone + OpenAI + Jacquard
    + Claude CLI are reachable.
    """
    artifacts = herta_scorer.artifacts_present()
    return {
        **artifacts,
        "version": "v_minus_1.1 (feature surface, no composite)",
        "max_posts_per_batch": MAX_POSTS_PER_BATCH,
        "model_path": artifacts.get("weights_path"),
        "script_present": True,
        "venv_present": True,
    }


# ---------------------------------------------------------------------------
# /score — kept as path for back-compat; semantics are now "inspect"
# ---------------------------------------------------------------------------

def _inspect_one(post: HertaPost, creator_default: str | None, post_index: int) -> PerPostInspect:
    """Synchronous inspection — wrapped in to_thread for the event loop."""
    creator = (post.creator_username or creator_default or "").strip()
    result = herta_scorer.inspect_post(post.post_text, creator)
    return PerPostInspect(
        post_index=post_index,
        centroid_score=result.centroid_score,
        centroid_meta=result.centroid_meta,
        needs_review=result.needs_review,
        slop_signals=result.slop_signals,
        hook_features=result.hook_features,
        body_features={
            k: v for k, v in result.body_features.items()
            if not k.startswith("_")
        },
        reference_post=result.reference_post,
    )


@router.post("/score", response_model=HertaInspectResponse)
async def score_endpoint(req: HertaScoreRequest) -> HertaInspectResponse:
    """Inspect a batch of posts. Path kept as /score for back-compat;
    semantics are now ``inspect`` (feature surface, no composite score).

    Each post takes ~50-90s (Irontomb + Aglaea subprocesses + Pinecone
    NN). Batches process serially under _INSPECT_LOCK to keep OAuth
    rate-limit pressure manageable.
    """
    if not req.creator_username and not all(p.creator_username for p in req.posts):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "creator_username required (either batch-level or per-post). "
                "The hook H_client + reference-post lookup degrade to noise "
                "without it."
            ),
        )

    logger.info(
        "herta.inspect: posts=%d creator=%s",
        len(req.posts), req.creator_username or "(per-post)",
    )

    async with _INSPECT_LOCK:
        per_post: list[PerPostInspect] = []
        for i, post in enumerate(req.posts):
            try:
                p = await asyncio.to_thread(
                    _inspect_one, post, req.creator_username, i,
                )
                per_post.append(p)
            except RuntimeError as e:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"inspector failed on post {i}: {e}",
                )
            except Exception as e:
                logger.exception("herta.inspect: unexpected failure on post %d", i)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"inspector crashed on post {i}: {type(e).__name__}: {e}",
                )

    n_needs_review = sum(1 for p in per_post if p.needs_review)

    return HertaInspectResponse(
        version="v_minus_1.1",
        n_posts=len(per_post),
        n_needs_review=n_needs_review,
        per_post=per_post,
        meta={
            "version":   "v_minus_1.1",
            "shape":     "feature-surface (no composite score)",
            "rationale": (
                "Empirical eval (n=1509 posts, 38 Virio clients, May 2026) "
                "showed the hand-weighted composite had median per-client "
                "Spearman ρ≈0.29 — better than coin-flip but too weak to "
                "publish as a ranker. Surfacing raw critic judgments "
                "instead. Slop guard fires on aglaea_score<5, "
                "aglaea_flagged_count>8, or irontomb-zero-anchors-with-"
                "negative-gestalt (~1-3% of real posts)."
            ),
        },
    )


# ---------------------------------------------------------------------------
# /rank — fast-path centroid-only ranker (v2)
# ---------------------------------------------------------------------------

class PerPostRank(BaseModel):
    post_index: int
    centroid_score: float | None
    centroid_meta: dict[str, Any]
    reference_post: dict[str, Any]


class HertaRankResponse(BaseModel):
    version: str
    n_posts: int
    per_post: list[PerPostRank]
    ranking: list[int] = Field(
        ...,
        description=(
            "Post indices sorted by centroid_score descending (highest "
            "predicted engagement first). Posts with centroid_score=None "
            "(creator has too little history) sort to the end."
        ),
    )
    meta: dict[str, Any]


@router.post("/rank", response_model=HertaRankResponse)
async def rank_endpoint(req: HertaScoreRequest) -> HertaRankResponse:
    """Fast-path ranker. Skips the ~80s Irontomb + Aglaea subprocesses
    and returns just the per-creator centroid score (the actual ranker)
    + a sorted ranking. Use this for Stelle K-draft selection,
    automated scoring, anywhere latency matters.

    Per-creator centroids are cached for 24h, so the first call for
    a creator pays ~3-5s of cold-start embeds; subsequent calls are
    ~500ms each. A K=3 batch of drafts from the same creator hits
    the cold-start once, then scores in ~1.5s total.
    """
    if not req.creator_username and not all(p.creator_username for p in req.posts):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "creator_username required — centroids are per-creator. "
                "Without it the ranker degrades to noise."
            ),
        )

    logger.info(
        "herta.rank: posts=%d creator=%s",
        len(req.posts), req.creator_username or "(per-post)",
    )

    def _rank_one(post: HertaPost, idx: int) -> PerPostRank:
        creator = (post.creator_username or req.creator_username or "").strip()
        result = herta_scorer.score_post_v2(post.post_text, creator)
        return PerPostRank(
            post_index=idx,
            centroid_score=result.centroid_score,
            centroid_meta=result.centroid_meta,
            reference_post=result.reference_post,
        )

    # Score all posts in parallel — the centroid path is mostly I/O-bound
    # (one OpenAI embed per post + cached centroids), so concurrency wins.
    import asyncio
    per_post = await asyncio.gather(*[
        asyncio.to_thread(_rank_one, post, i) for i, post in enumerate(req.posts)
    ])

    # Sort: higher centroid_score first; None scores sort last.
    def _key(p: PerPostRank):
        s = p.centroid_score
        return (s is not None, s if s is not None else float("-inf"))
    ranking = sorted(range(len(per_post)),
                     key=lambda i: _key(per_post[i]),
                     reverse=True)

    return HertaRankResponse(
        version="v2",
        n_posts=len(per_post),
        per_post=per_post,
        ranking=ranking,
        meta={
            "version":   "v2",
            "shape":     "fast-path centroid-only ranker",
            "rationale": (
                "Per-creator top-quartile vs bottom-quartile centroid "
                "similarity. Bake-off (n=100 K=3 groups, May 2026): "
                "60% top-1 vs 33% random — best single signal we have. "
                "Skips Irontomb/Aglaea — for those, use /score (inspect)."
            ),
            "latency_note": (
                "First call per creator ~3-5s (cold centroid build); "
                "subsequent calls ~500ms (24h cache)."
            ),
        },
    )


# ---------------------------------------------------------------------------
# /optimize — disabled
# ---------------------------------------------------------------------------

@router.post("/optimize")
async def optimize_endpoint() -> dict:
    """Subset+order optimization is disabled.

    The v_minus_1.1 inspector surfaces feature data without a composite
    score, so there's no per-post number to enumerate over. Re-enabled
    if/when a calibrated trained ranker ships and earns its scoring
    confidence back.
    """
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=(
            "optimize is disabled — v_minus_1.1 surfaces critic judgments "
            "rather than a composite score, so subset+order enumeration "
            "doesn't have a number to optimize against. Use /score "
            "(inspection) to get per-post features and decide manually."
        ),
    )


# ---------------------------------------------------------------------------
# /clients/{slug}/queue — load a client's unpublished posts + LinkedIn handle
# ---------------------------------------------------------------------------
# Unchanged from v1 — pure local_posts query, no scorer involvement.

class QueuePost(BaseModel):
    post_id: str
    post_text: str
    scheduled_at: str | None = None
    has_image: bool = False
    has_video: bool = False
    status: str
    title: str | None = None


class HertaQueueResponse(BaseModel):
    slug: str
    linkedin_username: str | None
    posts: list[QueuePost]
    n_total: int
    n_unpublished: int


@router.get("/clients/{slug}/queue", response_model=HertaQueueResponse)
async def queue_endpoint(slug: str) -> HertaQueueResponse:
    """Pull a client's unpublished posts + their resolved LinkedIn handle.

    Filter: ``matched_provider_urn IS NULL`` (post hasn't been paired
    with a published LinkedIn URN yet). Drops ``status='archived'``.
    Returns the same shape v1 did so the existing frontend works
    without a change.
    """
    from backend.src.agents.stelle import _resolve_linkedin_username
    from backend.src.db.amphoreus_supabase import (
        _get_client, _normalize_local_post_row, _LOCAL_POSTS_COLS,
    )
    from backend.src.lib.company_resolver import resolve_to_company_and_user

    if not slug or not slug.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="slug is required",
        )
    slug = slug.strip().lower()

    company_uuid: str | None = None
    user_uuid: str | None = None
    try:
        company_uuid, user_uuid = resolve_to_company_and_user(slug)
    except Exception as exc:
        logger.warning("herta.queue: slug resolve failed for %s: %s", slug, exc)

    try:
        handle = _resolve_linkedin_username(slug, user_id=user_uuid)
    except Exception as exc:
        logger.warning("herta.queue: handle resolution failed for %s: %s", slug, exc)
        handle = None

    rows = []
    if company_uuid:
        sb = _get_client()
        if sb is not None:
            try:
                q = (
                    sb.table("local_posts")
                    .select(_LOCAL_POSTS_COLS)
                    .eq("company", company_uuid)
                    .is_("matched_provider_urn", "null")
                    .order("created_at", desc=True)
                    .limit(200)
                )
                if user_uuid:
                    q = q.eq("user_id", user_uuid)
                rows = q.execute().data or []
            except Exception as exc:
                logger.warning(
                    "herta.queue: local_posts query failed for company=%s user=%s: %s",
                    company_uuid, user_uuid, exc,
                )
    rows = [_normalize_local_post_row(r) for r in rows]

    queue: list[QueuePost] = []
    for r in rows:
        st = (r.get("status") or "").lower().strip()
        if st == "archived":
            continue
        text = (r.get("stelle_content") or r.get("content") or "").strip()
        if not text:
            continue
        sched_date = (r.get("scheduled_date") or "").strip()
        scheduled_at = f"{sched_date}T14:00:00Z" if sched_date else None
        queue.append(QueuePost(
            post_id=str(r.get("id") or ""),
            post_text=text,
            scheduled_at=scheduled_at,
            has_image=False,
            has_video=False,
            status=st,
            title=(r.get("title") or None),
        ))

    return HertaQueueResponse(
        slug=slug,
        linkedin_username=handle,
        posts=queue,
        n_total=len(rows),
        n_unpublished=len(queue),
    )
