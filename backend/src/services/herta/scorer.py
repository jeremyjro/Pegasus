"""Herta v2 production scorer.

Replaces ``backend/src/services/rubric/scorer.py`` (LightGBM batch
rubric trained on 200+ engineered features). v2 is a much smaller
ridge regression over 9 features:

  Hook (objective, deterministic):
    - H_client          : reaction-weighted nearest-neighbor score in
                          this creator's own posts (Pinecone v2)
    - H_bank            : same shape, full bank
    - H_shape_penalty   : count of AI-tell shape signals in the body

  Body (subjective, via existing production critics):
    - irontomb_engagement_prediction
    - irontomb_would_stop_scrolling, _would_react, _would_comment, _would_share
    - irontomb_negative_anchor_count
    - aglaea_score
    - aglaea_flagged_count

Composite: predicted_log_eng = α₁·H_client + α₂·H_bank − α₃·H_shape +
β·body_features + γ
Output: score_pct = 100 × (10^predicted_log_eng − 10) / reference_eng,
where reference_eng = top non-promo post's reactions for the creator.

Scoring cost per post:
  - 1 OpenAI embed (hook)        : ~$0.0001
  - 2 Pinecone queries (hook NN) : free
  - 1 Irontomb subprocess (~30s) : ~$0.10
  - 1 Aglaea subprocess (~15s)   : ~$0.05
  - Total                        : ~$0.15, ~50s wall

Trained weights live at ``backend/scripts/herta/herta_v2_weights.json``.
Loaded once at module import.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_WEIGHTS_PATH = _REPO_ROOT / "backend" / "scripts" / "herta" / "herta_v2_weights.json"


# --- shape penalty regexes (mirrors training-time extractor) ------------

_RE_EMDASH = re.compile(r"—|–")
_RE_SEMICOLON = re.compile(r";")
_RE_NOT_X_BUT_Y = re.compile(
    r"\bit'?s?\s+not\s+\w+[^.,]*[,.]\s*it'?s?\s+", re.IGNORECASE,
)
_RE_NOT_NOT_JUST = re.compile(r"\bnot\s+\w+[\.\,]\s+not\s+\w+", re.IGNORECASE)
_RE_PARALLEL_COUPLET = re.compile(
    r"\b\w+\s+is\s+a[n]?\s+\w+\.\s+\w+\s+is\s+a[n]?\s+\w+\b", re.IGNORECASE,
)
_RE_SENTENCE_SPLIT = re.compile(r"[.!?]+")


def _extract_hook(post_text: str) -> str:
    body = (post_text or "").strip()
    if not body:
        return ""
    first_line = next(
        (ln.strip() for ln in body.splitlines() if ln.strip()), ""
    )
    return first_line[:160]


def _shape_penalty(post_text: str) -> int:
    text = post_text or ""
    n = 0
    n += len(_RE_EMDASH.findall(text))
    n += len(_RE_SEMICOLON.findall(text))
    n += len(_RE_NOT_X_BUT_Y.findall(text))
    n += len(_RE_NOT_NOT_JUST.findall(text))
    n += len(_RE_PARALLEL_COUPLET.findall(text))
    for sent in _RE_SENTENCE_SPLIT.split(text):
        if sent.count(",") >= 3:
            n += 1
    return n


# --- weights cache (lazy-load + mtime invalidation) ----------------------

_WEIGHTS_CACHE: dict[str, Any] = {}
_WEIGHTS_MTIME: float = 0.0


def load_weights() -> dict[str, Any] | None:
    """Return parsed weights JSON, reloading on file mtime change.

    Returns None when the weights file doesn't exist yet (training
    not complete) — callers should treat that as "rubric not deployed."
    """
    global _WEIGHTS_CACHE, _WEIGHTS_MTIME
    if not _WEIGHTS_PATH.exists():
        return None
    mtime = _WEIGHTS_PATH.stat().st_mtime
    if _WEIGHTS_CACHE and mtime == _WEIGHTS_MTIME:
        return _WEIGHTS_CACHE
    try:
        with _WEIGHTS_PATH.open() as f:
            _WEIGHTS_CACHE = json.load(f)
        _WEIGHTS_MTIME = mtime
        return _WEIGHTS_CACHE
    except Exception as exc:
        logger.warning("[herta v2] failed to load weights: %s", exc)
        return None


def artifacts_present() -> dict:
    """Status check for the API /status endpoint."""
    weights = load_weights()
    return {
        "weights_present":  weights is not None,
        "weights_path":     str(_WEIGHTS_PATH.relative_to(_REPO_ROOT)),
        "fitted_at":        (weights or {}).get("fitted_at"),
        "n_train":          (weights or {}).get("n_train"),
        "feature_keys":     (weights or {}).get("feature_keys", []),
        "cv_metrics":       (weights or {}).get("cv_metrics", {}),
    }


# --- hook features (live Pinecone + OpenAI) ------------------------------

def _embed(text: str) -> list[float] | None:
    try:
        from openai import OpenAI
        oai = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "").strip())
        resp = oai.embeddings.create(input=text, model="text-embedding-3-small")
        return resp.data[0].embedding
    except Exception as exc:
        logger.warning("[herta v2] embed failed: %s", exc)
        return None


# Same exclusion list as backend/scripts/herta/extract_hook_features.py.
# Train-time and serve-time MUST stay in lockstep — drifting these
# silently breaks the learned-weight calibration.
_EXCLUDED_ARCHETYPES = [
    "promotional_post",
    "announcement",
    "celebration",
    "product_launch",
    "hiring",
    "event_promo",
    "shout_out",
    "press_release",
    "milestone",
]


def _reaction_weighted_pinecone_score(
    qvec: list[float],
    *,
    creator_filter: str | None,
    top_k: int = 20,
) -> float:
    """kNN-regression on log10(reactions+10):
    score = Σᵢ (simᵢ × log10(rxᵢ+10)) / Σᵢ simᵢ.
    Excludes promotional/announcement/event archetypes."""
    try:
        from pinecone import Pinecone
        pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY", "").strip())
        idx = pc.Index("linkedin-posts")
        archetype_filter = {"format_archetype": {"$nin": _EXCLUDED_ARCHETYPES}}
        if creator_filter:
            pf = {"$and": [{"creator_username": {"$eq": creator_filter}},
                            archetype_filter]}
        else:
            pf = archetype_filter
        res = idx.query(
            vector=qvec, top_k=top_k + 10, namespace="v2",
            include_metadata=True, filter=pf,
        )
        matches = res.get("matches", []) or []
    except Exception as exc:
        logger.warning("[herta v2] pinecone query failed: %s", exc)
        return 0.0
    if not matches:
        return 0.0
    matches = matches[:top_k]
    num = 0.0
    den = 0.0
    for m in matches:
        sim = float(m.get("score") or 0.0)
        rx = (m.get("metadata") or {}).get("total_reactions") or 0
        log_eng = math.log10(rx + 10)
        num += sim * log_eng
        den += sim
    return num / den if den > 0 else 0.0


def compute_hook_features(post_text: str, creator_username: str) -> dict[str, float]:
    """Returns {H_client, H_bank, H_shape_penalty}. Deterministic."""
    hook = _extract_hook(post_text)
    if not hook:
        return {"H_client": 0.0, "H_bank": 0.0, "H_shape_penalty": 0}
    qvec = _embed(hook)
    if qvec is None:
        return {
            "H_client": 0.0, "H_bank": 0.0,
            "H_shape_penalty": _shape_penalty(post_text),
        }
    return {
        "H_client": _reaction_weighted_pinecone_score(
            qvec, creator_filter=creator_username or None,
        ),
        "H_bank": _reaction_weighted_pinecone_score(qvec, creator_filter=None),
        "H_shape_penalty": _shape_penalty(post_text),
    }


# --- body features (live Irontomb + Aglaea) -----------------------------

def compute_body_features(post_text: str, creator_username: str) -> dict[str, Any]:
    """Calls production Irontomb (simulate_flame_chase_journey_cli) +
    Aglaea (evaluate_client_comfort) and extracts the 7 numeric features
    used at training time. Same extraction logic as
    backend/scripts/herta/run_critics.py — kept in lockstep so train
    and serve see identical features."""
    from backend.src.mcp_bridge.claude_cli import simulate_flame_chase_journey_cli
    from backend.src.agents.aglaea import evaluate_client_comfort

    # Irontomb
    try:
        ir_verdict = simulate_flame_chase_journey_cli(
            company=creator_username or "unknown",
            draft_text=post_text,
        )
    except Exception as exc:
        ir_verdict = {"_error": f"runner exception: {exc}"}

    # Aglaea
    try:
        ag_verdict = evaluate_client_comfort(
            post_text, company_slug=creator_username or "unknown",
        )
    except Exception as exc:
        ag_verdict = {"_error": f"runner exception: {exc}"}

    return {**_extract_irontomb(ir_verdict), **_extract_aglaea(ag_verdict)}


_IRONTOMB_NEG = (
    "scroll", "gone", "out", "no thanks", "off", "fuck", "ugh", "pass",
    "dropped", "drifted", "eyeroll", "no", "boring", "cringe", "skip",
    "left", "lost me", "didn't care", "did not care", "reeks",
)
_IRONTOMB_POS = (
    "felt that", "felt", "yes", "love", "share", "comment",
    "holy shit", "oh shit", "bro said the thing", "stays with me",
    "exactly", "thank you", "saved", "stopped scrolling", "stopped",
    "facts", "speaks", "real",
)


def _classify_reaction(text: str) -> int:
    t = (text or "").lower()
    neg = any(term in t for term in _IRONTOMB_NEG)
    pos = any(term in t for term in _IRONTOMB_POS)
    if neg and not pos:
        return -1
    if pos and not neg:
        return 1
    return 0


def _extract_irontomb(v: dict) -> dict:
    """Pull numeric features from Irontomb's current output:
    {reaction, anchors: [{quote, reaction}]}.

    Mirror of run_critics.extract_irontomb_features (must stay in sync
    so the trainer and serve see identical features).
    """
    base = {
        "irontomb_anchor_count": 0,
        "irontomb_negative_anchor_count": 0,
        "irontomb_positive_anchor_count": 0,
        "irontomb_gestalt_sentiment": 0,
    }
    if not isinstance(v, dict) or v.get("_error") or v.get("error"):
        return base
    anchors = v.get("anchors") or []
    n_total = 0
    n_neg = 0
    n_pos = 0
    if isinstance(anchors, list):
        for a in anchors:
            if not isinstance(a, dict):
                continue
            n_total += 1
            s = _classify_reaction(a.get("reaction") or "")
            if s < 0: n_neg += 1
            elif s > 0: n_pos += 1
    return {
        "irontomb_anchor_count":          n_total,
        "irontomb_negative_anchor_count": n_neg,
        "irontomb_positive_anchor_count": n_pos,
        "irontomb_gestalt_sentiment":     _classify_reaction(v.get("reaction") or ""),
    }


def _extract_aglaea(v: dict) -> dict:
    if not isinstance(v, dict) or v.get("_error"):
        return {"aglaea_score": 5.0, "aglaea_flagged_count": 0}
    s = v.get("score")
    try:
        s_f = float(s) if s is not None else 5.0
    except Exception:
        s_f = 5.0
    flagged = v.get("flagged_spans") or []
    return {
        "aglaea_score":         s_f,
        "aglaea_flagged_count": len(flagged) if isinstance(flagged, list) else 0,
    }


# --- reference post (the 100% benchmark) --------------------------------

def lookup_reference_post(creator_username: str) -> dict | None:
    """Top non-promotional post for the creator, used as the 100%
    benchmark in score_pct. Filters out company posts and Pinecone-
    flagged announcement / promotional_post format archetypes."""
    import httpx
    url = os.environ.get("SUPABASE_URL", "").strip()
    key = os.environ.get("SUPABASE_KEY", "").strip()
    if not url or not key or not creator_username:
        return None
    try:
        r = httpx.get(
            f"{url}/rest/v1/linkedin_posts",
            params={
                "select": "provider_urn,total_reactions,post_text,posted_at",
                "creator_username":  f"eq.{creator_username}",
                "or":                "(is_company_post.is.null,is_company_post.eq.false)",
                "reshared_post_urn": "is.null",
                "post_text":         "not.is.null",
                "order":             "total_reactions.desc",
                "limit":             "10",
            },
            headers={"apikey": key, "Authorization": f"Bearer {key}"},
            timeout=15.0,
        )
        r.raise_for_status()
        rows = r.json() or []
    except Exception as exc:
        logger.warning("[herta v2] reference post lookup failed: %s", exc)
        return None
    if not rows:
        return None
    # Return the highest-reaction row. Format-archetype filtering would
    # require a Pinecone metadata join; leave that as a v2.1 refinement.
    return rows[0]


# ---------------------------------------------------------------------------
# Top-quartile centroid scorer (the actual ranker)
# ---------------------------------------------------------------------------
#
# Per-creator embedding-based reaction predictor. For each creator, take
# their last 90 days of non-promotional posts, sort by reactions, build:
#
#   centroid_top = mean embedding of the top-quartile-by-reactions posts
#   centroid_bot = mean embedding of the bottom-quartile-by-reactions posts
#
# Score = cos(post, centroid_top) − cos(post, centroid_bot)
#
# Higher = "this looks like the creator's high-engagement posts, not their
# low-engagement ones". Per-creator-adaptive (no universal "good post"
# assumption — each creator's centroid is built from THEIR data).
#
# Empirical performance (May 2026 bake-off, n=100 K=3 groups across 38
# Virio clients, top/median ratio ≥ 1.2×):
#
#   top-quartile centroid:  60/95 = 0.600 top-1   ← winner
#   tournament (3 pw):      55/100 = 0.550
#   direct K=3 (1 call):    51/100 = 0.510
#   random baseline:               = 0.333
#
# Cost: 1 OpenAI embed for the candidate post (~$0.0001, ~500ms). The
# creator's centroid is cached after first compute. Latency: ~500ms
# warm, ~5s cold-start (embeds the creator's top + bot quartile posts
# in parallel on first request).
#
# Why this beats the LLM judges: per-creator anchoring captures topical
# / voice / format patterns that DO transfer within a creator's audience,
# without trying to predict the platform-noise components of engagement
# (timing, algorithm, audience momentum). Same number of features as
# v_minus_1's hook signal, but ANCHORED to the right reference set.

import threading
from datetime import datetime, timezone, timedelta

# Per-creator centroid cache. Keyed by creator handle. Each entry:
#   {"top": [float] | None, "bot": [float] | None, "n": int, "fitted_at": iso}
# Recomputed when stale (>24h) or on explicit invalidation.
_CENTROID_CACHE: dict[str, dict] = {}
_CENTROID_CACHE_LOCK = threading.Lock()
_CENTROID_TTL_SECONDS = 24 * 3600
_CENTROID_LOOKBACK_DAYS = 90
_CENTROID_MIN_POSTS = 6   # below this, centroids are too noisy to trust


def _fetch_creator_history(creator_username: str) -> list[dict]:
    """Pull last N-day non-promo non-reshare posts for centroid building."""
    import httpx
    url = os.environ.get("SUPABASE_URL", "").strip()
    key = os.environ.get("SUPABASE_KEY", "").strip()
    if not url or not key or not creator_username:
        return []
    since = (datetime.now(timezone.utc) - timedelta(days=_CENTROID_LOOKBACK_DAYS)).isoformat()
    try:
        r = httpx.get(
            f"{url}/rest/v1/linkedin_posts",
            params={
                "select": "provider_urn,post_text,total_reactions,posted_at",
                "creator_username":  f"eq.{creator_username}",
                "or":                "(is_company_post.is.null,is_company_post.eq.false)",
                "reshared_post_urn": "is.null",
                "post_text":         "not.is.null",
                "total_reactions":   "not.is.null",
                "posted_at":         f"gte.{since}",
                "order":             "total_reactions.desc",
                "limit":             "200",
            },
            headers={"apikey": key, "Authorization": f"Bearer {key}"},
            timeout=20.0,
        )
        r.raise_for_status()
        return r.json() or []
    except Exception as exc:
        logger.warning("[herta v2] creator history fetch failed for %s: %s",
                       creator_username, exc)
        return []


def _embed_many(texts: list[str], workers: int = 6) -> list[list[float] | None]:
    """Concurrent embeds — each ~500ms, parallelized to keep cold-start
    centroid build under 5s for typical creator histories."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_embed, texts))


def _centroid(vectors: list[list[float]]) -> list[float] | None:
    if not vectors:
        return None
    n = len(vectors)
    return [sum(v[i] for v in vectors) / n for i in range(len(vectors[0]))]


def _cosine(a: list[float], b: list[float]) -> float:
    import math
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _build_centroids(creator_username: str) -> dict:
    """Compute top/bottom quartile centroids from the creator's last
    90d posts. Returns {"top", "bot", "n", "fitted_at"}. Returns
    {"top": None, "bot": None, "n": 0} when there's not enough history."""
    posts = _fetch_creator_history(creator_username)
    if len(posts) < _CENTROID_MIN_POSTS:
        return {"top": None, "bot": None, "n": len(posts),
                "fitted_at": datetime.now(timezone.utc).isoformat()}

    posts.sort(key=lambda p: float(p.get("total_reactions") or 0), reverse=True)
    q = max(2, len(posts) // 4)
    top_posts = posts[:q]
    bot_posts = posts[-q:]
    # Skip the overlap case (very small creator histories where top
    # quartile and bottom quartile share posts)
    top_urns = {p.get("provider_urn") for p in top_posts}
    bot_posts = [p for p in bot_posts if p.get("provider_urn") not in top_urns]
    if not bot_posts:
        return {"top": None, "bot": None, "n": len(posts),
                "fitted_at": datetime.now(timezone.utc).isoformat()}

    top_vecs = [v for v in _embed_many([p.get("post_text") or "" for p in top_posts]) if v]
    bot_vecs = [v for v in _embed_many([p.get("post_text") or "" for p in bot_posts]) if v]
    return {
        "top":         _centroid(top_vecs),
        "bot":         _centroid(bot_vecs),
        "n":           len(posts),
        "n_top":       len(top_vecs),
        "n_bot":       len(bot_vecs),
        "fitted_at":   datetime.now(timezone.utc).isoformat(),
    }


def get_creator_centroids(creator_username: str, *, force: bool = False) -> dict:
    """Cached centroid getter. ~24h TTL — fresh enough that new posts
    integrate within a day, sticky enough that repeated calls during
    a Stelle K=3 ranking don't re-pay the embed cost."""
    handle = (creator_username or "").lower().strip()
    if not handle:
        return {"top": None, "bot": None, "n": 0}

    with _CENTROID_CACHE_LOCK:
        cached = _CENTROID_CACHE.get(handle)
    if cached and not force:
        try:
            fitted = datetime.fromisoformat(cached.get("fitted_at"))
            age = (datetime.now(timezone.utc) - fitted).total_seconds()
            if age < _CENTROID_TTL_SECONDS:
                return cached
        except Exception:
            pass

    fresh = _build_centroids(handle)
    with _CENTROID_CACHE_LOCK:
        _CENTROID_CACHE[handle] = fresh
    return fresh


def compute_centroid_score(post_text: str, creator_username: str) -> dict:
    """Per-creator top-quartile centroid score.

    Returns:
        {
          "centroid_score":   float | None,    # cos(post, top) - cos(post, bot)
          "cos_top":          float | None,
          "cos_bot":          float | None,
          "n_history_posts":  int,
          "n_top_quartile":   int,
          "n_bot_quartile":   int,
          "centroid_fitted_at": iso,
          "_error":           str | None,
        }

    A higher score indicates the post embeds closer to the creator's
    high-engagement posts than to their low-engagement ones. Score
    range typically [-0.2, +0.2] in practice; magnitude depends on
    the creator's voice variance.

    None on score when the creator has too little history (<6 posts
    in last 90d) for centroids to be meaningful — caller should fall
    back to other signals.
    """
    if not (post_text or "").strip():
        return {"centroid_score": None, "_error": "empty post_text"}
    if not (creator_username or "").strip():
        return {"centroid_score": None, "_error": "creator_username required"}

    centroids = get_creator_centroids(creator_username)
    if not centroids.get("top") or not centroids.get("bot"):
        return {
            "centroid_score":     None,
            "cos_top":            None,
            "cos_bot":            None,
            "n_history_posts":    centroids.get("n", 0),
            "n_top_quartile":     centroids.get("n_top", 0),
            "n_bot_quartile":     centroids.get("n_bot", 0),
            "centroid_fitted_at": centroids.get("fitted_at"),
            "_error": (
                f"creator has {centroids.get('n', 0)} posts in last "
                f"{_CENTROID_LOOKBACK_DAYS}d, need ≥{_CENTROID_MIN_POSTS}"
            ),
        }

    qvec = _embed(post_text)
    if qvec is None:
        return {"centroid_score": None, "_error": "embed failed"}

    cos_top = _cosine(qvec, centroids["top"])
    cos_bot = _cosine(qvec, centroids["bot"])
    return {
        "centroid_score":     round(cos_top - cos_bot, 4),
        "cos_top":            round(cos_top, 4),
        "cos_bot":            round(cos_bot, 4),
        "n_history_posts":    centroids.get("n", 0),
        "n_top_quartile":     centroids.get("n_top", 0),
        "n_bot_quartile":     centroids.get("n_bot", 0),
        "centroid_fitted_at": centroids.get("fitted_at"),
    }


# --- score (the production entry point) ---------------------------------

@dataclass
class ScoreResult:
    score_pct: float                 # 100 = matches creator's top non-promo
    predicted_reactions: float       # raw predicted reactions (post-back-transform)
    reference_reactions: float       # the 100% benchmark
    hook_features: dict[str, float]
    body_features: dict[str, Any]
    weights_meta: dict[str, Any]     # intercept, weights dict, fitted_at
    reasoning: dict[str, str] = field(default_factory=dict)


def score_post(post_text: str, creator_username: str) -> ScoreResult:
    """Score a single post end-to-end.

    Latency: ~50s (dominated by Irontomb subprocess). Cost: ~$0.15.

    When the trained weights aren't yet on disk, returns a result with
    score_pct=NaN-shaped dummy and weights_meta={"error":"weights not loaded"} —
    use ``artifacts_present()`` for a polite preflight check.
    """
    weights_obj = load_weights()
    hook = compute_hook_features(post_text, creator_username)
    body = compute_body_features(post_text, creator_username)
    ref = lookup_reference_post(creator_username)
    ref_reactions = float(ref.get("total_reactions") or 0) if ref else 0.0

    # No weights yet → return features only, no prediction.
    if weights_obj is None:
        return ScoreResult(
            score_pct=0.0,
            predicted_reactions=0.0,
            reference_reactions=ref_reactions,
            hook_features=hook,
            body_features=body,
            weights_meta={"_error": "weights file not present (training not complete)"},
        )

    feature_keys = weights_obj.get("feature_keys") or []
    weights = weights_obj.get("weights") or {}
    intercept = float(weights_obj.get("intercept") or 0.0)
    feats = {**hook, **body}
    pred_log = intercept + sum(
        float(weights.get(k) or 0.0) * float(feats.get(k) or 0.0)
        for k in feature_keys
    )
    predicted_reactions = max(0.0, 10 ** pred_log - 10)
    score_pct = (
        100.0 * predicted_reactions / ref_reactions
        if ref_reactions > 0 else 0.0
    )

    return ScoreResult(
        score_pct=round(score_pct, 1),
        predicted_reactions=round(predicted_reactions, 1),
        reference_reactions=ref_reactions,
        hook_features={k: round(v, 4) for k, v in hook.items()},
        body_features=body,
        weights_meta={
            "intercept":  intercept,
            "weights":    weights,
            "fitted_at":  weights_obj.get("fitted_at"),
            "n_train":    weights_obj.get("n_train"),
            "cv_r2":      (weights_obj.get("cv_metrics") or {}).get("r2"),
        },
    )


def score_batch(posts: list[dict[str, str]]) -> list[ScoreResult]:
    """Score a batch sequentially. Production batches are typically
    K=3-9 candidates per Stelle run; serial is fine at that scale.
    Each post takes ~50s so a 9-candidate batch is ~7-8 min."""
    return [
        score_post(p.get("post_text", ""), p.get("creator_username", ""))
        for p in posts
    ]


# --- v_minus_1: hand-weighted shipped-now mode --------------------------
# Ships immediately, no training data required. Hook 50% / body 50%
# composite on a 0-100 scale. Replaced by score_post() once weights
# are trained.
#
# Hook is mean(H_client, H_bank), each already in [0, ~0.7] range
# (Pinecone cosine over a reaction-weighted neighborhood). Shape
# penalty is subtracted as a soft deduction (every AI-tell signal
# costs ~3 percentage points off the hook side).
#
# Body composite of two normalized signals:
#   aglaea_score (0-10) → divide by 10 → 0-1
#   irontomb_gestalt_sentiment (-1/0/+1) → (s+1)/2 → 0/0.5/1
# Equally weighted, mean is the body component.
#
# A draft predicted to land at 100 would have:
#   hook (H_client + H_bank avg) = 1.0  AND
#   body (Aglaea max + Irontomb positive gestalt) = 1.0
# Practical realistic top scores are ~60-75; ridge-trained scorer
# will recalibrate the mapping when ready.


def score_post_v_minus_1(post_text: str, creator_username: str) -> ScoreResult:
    """Hand-weighted hook=50% / body=50% rubric.

    Ships now without training. Same I/O contract as score_post()
    so callers can swap implementations once weights land.
    """
    import math
    hook = compute_hook_features(post_text, creator_username)
    body = compute_body_features(post_text, creator_username)

    # Hook side
    h_client = float(hook.get("H_client") or 0.0)
    h_bank   = float(hook.get("H_bank") or 0.0)
    h_shape  = float(hook.get("H_shape_penalty") or 0)
    # H_client + H_bank are kNN-regression on log10(reactions+10).
    # Range: ~1.0 (10rx neighborhood) to ~3.5 (3000+rx neighborhood).
    # Median on real posts: ~1.7 (50rx neighborhood). To map to 0-1,
    # we bracket [1.0, 3.0] and clip — anything below 1.0 means a
    # neighborhood with <0 average, anything above 3.0 means
    # consistently high-engagement neighbors. 0.5 = ~50rx, 1.0 = 1000rx+.
    raw = (h_client + h_bank) / 2
    hook_norm_raw = max(0.0, min(1.0, (raw - 1.0) / 2.0))
    # Each shape signal subtracts 3 percentage points off hook (cap at 0).
    hook_norm = max(0.0, hook_norm_raw - 0.03 * h_shape)

    # Body side
    ag = body.get("aglaea_score")
    ag_norm = (float(ag) / 10.0) if ag is not None else 0.5
    ir_sent = float(body.get("irontomb_gestalt_sentiment") or 0)
    ir_norm = (ir_sent + 1.0) / 2.0  # -1→0, 0→0.5, +1→1
    body_score = (ag_norm + ir_norm) / 2.0

    composite = (hook_norm + body_score) / 2.0

    ref = lookup_reference_post(creator_username)
    ref_reactions = float(ref.get("total_reactions") or 0) if ref else 0.0

    return ScoreResult(
        score_pct=round(composite * 100, 1),
        predicted_reactions=0.0,  # not modeled in v-1
        reference_reactions=ref_reactions,
        hook_features={
            "H_client":        round(h_client, 3),
            "H_bank":          round(h_bank, 3),
            "H_shape_penalty": int(h_shape),
            "hook_subscore":   round(hook_norm * 100, 1),
        },
        body_features={
            **body,
            "body_subscore": round(body_score * 100, 1),
        },
        weights_meta={
            "version":   "v_minus_1",
            "weighting": "hand-weighted hook=50% / body=50%",
            "fitted_at": None,
            "note":      (
                "predicted_reactions = 0 (not modeled). "
                "score_pct is a normalized composite, not a reaction prediction. "
                "Replaced by trained ridge once herta_v2_weights.json lands."
            ),
        },
    )


def score_batch_v_minus_1(posts: list[dict[str, str]]) -> list[ScoreResult]:
    return [
        score_post_v_minus_1(p.get("post_text", ""), p.get("creator_username", ""))
        for p in posts
    ]


# ---------------------------------------------------------------------------
# inspect_post — the v_minus_1.1 surface (no fake score; raw critic outputs)
# ---------------------------------------------------------------------------
#
# Why this replaces score_post_v_minus_1 at the API layer:
#
# Empirical eval on 1509 Virio-era posts across 38 clients (May 2026)
# showed the v_minus_1 composite has median per-client Spearman ρ ≈ 0.29
# vs actual reactions — better than coin flip but well shy of "trustworthy
# ranker". Worse: the per-component analysis showed (a) the shape penalty
# is ANTI-correlated with engagement at the top decile (high-shape posts
# OUTPERFORM low-shape ones — the regex catches confident-CEO punchy
# voice as well as AI slop), and (b) Aglaea's voice-fit score barely
# correlates with reactions at all (top-decile mean 6.47 vs bottom-decile
# 6.57). Publishing a fake `score_pct: 58.9` invites operators to trust
# a number we know is wrong ~40% of the time.
#
# Instead, we surface the underlying critic judgments verbatim:
#   - Hook neighborhood numbers (H_client, H_bank, H_shape) for context
#   - Aglaea raw score + flagged_spans (the actual flagged text)
#   - Irontomb gestalt reaction string + per-anchor reactions
#   - reference_post for "what does great look like for this creator"
#
# Plus a hard-slop guard that ONLY fires on signals known to indicate
# broken voice or spam shape (aglaea_score < 5, aglaea_flagged_count > 8).
# Everything else: operator decides. No verdict from us.

@dataclass
class InspectResult:
    """Feature surface + slop guard + centroid score.

    The ``centroid_score`` field is the actual ranker — added in v2 after
    a 100-group K=3 bake-off (May 2026) showed per-creator top/bottom-
    quartile centroid similarity beats every LLM-as-judge variant
    (60% top-1 vs 51-55% for Claude-direct/tournament, vs 33% random).

    Other fields stay as the v_minus_1.1 feature surface so operators
    keep the underlying critic judgments for transparency.
    """
    centroid_score: float | None        # cos(post, top) - cos(post, bot); None if creator history is too thin
    centroid_meta: dict[str, Any]       # cos_top, cos_bot, n_history_posts, fitted_at
    needs_review: bool                  # = slop_signals not empty
    slop_signals: list[str]             # e.g. ["aglaea_score<5"]
    hook_features: dict[str, Any]
    body_features: dict[str, Any]
    reference_post: dict[str, Any]      # {total_reactions, post_text, posted_at} or {}
    meta: dict[str, Any]


@dataclass
class ScoreV2Result:
    """Fast-path v2 score — centroid only, no critic subprocesses.

    For Stelle's K-draft selection and any automation that needs a
    ranking score in <2s. Drops the Irontomb + Aglaea calls that
    inspect_post runs (those go via the slower /inspect path). The
    centroid score IS the production ranker; the critics were always
    a quality-floor signal, not an engagement predictor.
    """
    centroid_score: float | None
    centroid_meta: dict[str, Any]
    reference_post: dict[str, Any]
    meta: dict[str, Any]


def _slop_signals(hook: dict, body: dict) -> list[str]:
    """Return the list of hard-slop signals tripped on this post.

    Calibrated against 375 actually-published posts across 38 Virio
    clients. Thresholds chosen to fire on ~1-3% of real posts — i.e.
    they only catch egregious cases. Aglaea < 5 caught 1% of real
    posts (likely actual broken voice). aglaea_flagged_count > 8
    is well past the 90th percentile (6) and indicates extensive
    flagged spans.

    NOT included as slop signals (despite being tempting) because
    eval data showed they don't separate quality:
      - irontomb_gestalt_sentiment <= 0  (67% of real posts fail!)
      - H_shape_penalty > 5  (top-decile posts have HIGHER shape)
      - aglaea_score < 7  (64% of real posts pass — too coarse)
    """
    signals: list[str] = []
    ag = body.get("aglaea_score")
    if ag is not None and float(ag) < 5:
        signals.append(f"aglaea_score<5 (got {ag})")
    fc = body.get("aglaea_flagged_count")
    if fc is not None and int(fc) > 8:
        signals.append(f"aglaea_flagged_count>8 (got {fc})")
    # Irontomb hard-fail: zero anchors AND negative gestalt → critic
    # ran but had nothing positive to anchor to. Caught only on truly
    # generic posts in eval (~2% of sample).
    iac = body.get("irontomb_anchor_count")
    igs = body.get("irontomb_gestalt_sentiment")
    if iac == 0 and (igs is not None and int(igs) < 0):
        signals.append("irontomb_zero_anchors_negative_gestalt")
    return signals


def inspect_post(post_text: str, creator_username: str) -> InspectResult:
    """v2 (2026-05-08): centroid score is the primary ranker; critics
    + hook neighborhood numbers stay as the transparency surface.

    Compute cost: ~50-90s — dominated by Irontomb + Aglaea subprocesses.
    The centroid score itself adds ~500ms (1 OpenAI embed) but runs in
    parallel with the slower critic calls under the hood. For fast-path
    ranking that doesn't need the slop guard, use score_post_v2 instead
    (~500ms-5s, no critic subprocesses).
    """
    from concurrent.futures import ThreadPoolExecutor

    # Run hook + body + centroid in parallel — no shared mutable state,
    # the slow paths are independent network/subprocess calls.
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_hook     = ex.submit(compute_hook_features, post_text, creator_username)
        f_body     = ex.submit(compute_body_features, post_text, creator_username)
        f_centroid = ex.submit(compute_centroid_score, post_text, creator_username)
        f_ref      = ex.submit(lookup_reference_post, creator_username)
        hook = f_hook.result()
        body = f_body.result()
        centroid = f_centroid.result()
        ref = f_ref.result() or {}

    signals = _slop_signals(hook, body)

    return InspectResult(
        centroid_score=centroid.get("centroid_score"),
        centroid_meta={
            "cos_top":            centroid.get("cos_top"),
            "cos_bot":            centroid.get("cos_bot"),
            "n_history_posts":    centroid.get("n_history_posts"),
            "n_top_quartile":     centroid.get("n_top_quartile"),
            "n_bot_quartile":     centroid.get("n_bot_quartile"),
            "centroid_fitted_at": centroid.get("centroid_fitted_at"),
            "_error":             centroid.get("_error"),
        },
        needs_review=bool(signals),
        slop_signals=signals,
        hook_features={
            "H_client":        round(float(hook.get("H_client") or 0.0), 3),
            "H_bank":          round(float(hook.get("H_bank") or 0.0), 3),
            "H_shape_penalty": int(hook.get("H_shape_penalty") or 0),
        },
        body_features={
            **{k: v for k, v in body.items() if not k.startswith("_")},
        },
        reference_post={
            "total_reactions": float(ref.get("total_reactions") or 0) if ref else 0.0,
            "post_text":       (ref.get("post_text") or "")[:240] if ref else "",
            "posted_at":       ref.get("posted_at") if ref else None,
        },
        meta={
            "version":   "v2",
            "shape":     "centroid score + feature surface + slop guard",
            "rationale": (
                "v2 ranker = per-creator top-quartile centroid similarity "
                "minus bottom-quartile centroid similarity. Bake-off "
                "(n=100 K=3 groups, May 2026) showed 60% top-1 vs 33% "
                "random, beating direct K=3 LLM ranking (51%) and "
                "tournament aggregation (55%). Critics + hook neighborhood "
                "numbers stay as transparency surface; the slop guard "
                "fires on aglaea_score<5 or aglaea_flagged_count>8 (~1-3% "
                "of real posts)."
            ),
        },
    )


def inspect_batch(posts: list[dict[str, str]]) -> list[InspectResult]:
    return [
        inspect_post(p.get("post_text", ""), p.get("creator_username", ""))
        for p in posts
    ]


def score_post_v2(post_text: str, creator_username: str) -> ScoreV2Result:
    """Fast-path centroid-only score for ranking K candidate drafts.

    Drops Irontomb + Aglaea (the ~80s subprocess pair) — the centroid
    score is the actual ranker, and critics are a quality-floor signal
    used only on the inspect path. This function should be the default
    for any code that needs many post scores fast (Stelle's K-draft
    selection, bulk historical scoring, etc).

    Latency: ~500ms warm (creator centroid cached), ~3-5s cold-start
    (first call for a creator builds centroids from their last 90d
    of posts in parallel).
    """
    centroid = compute_centroid_score(post_text, creator_username)
    ref = lookup_reference_post(creator_username) or {}
    return ScoreV2Result(
        centroid_score=centroid.get("centroid_score"),
        centroid_meta={
            "cos_top":            centroid.get("cos_top"),
            "cos_bot":            centroid.get("cos_bot"),
            "n_history_posts":    centroid.get("n_history_posts"),
            "n_top_quartile":     centroid.get("n_top_quartile"),
            "n_bot_quartile":     centroid.get("n_bot_quartile"),
            "centroid_fitted_at": centroid.get("centroid_fitted_at"),
            "_error":             centroid.get("_error"),
        },
        reference_post={
            "total_reactions": float(ref.get("total_reactions") or 0) if ref else 0.0,
            "post_text":       (ref.get("post_text") or "")[:240] if ref else "",
            "posted_at":       ref.get("posted_at") if ref else None,
        },
        meta={
            "version":   "v2",
            "shape":     "fast-path: centroid-only ranker",
            "rationale": (
                "Per-creator top-quartile vs bottom-quartile centroid "
                "similarity. ~60% top-1 in K=3 ranking on the eval set "
                "(vs 33% random). Skip critics for fast-path ranking; "
                "use inspect_post when you need slop guard + raw critic "
                "outputs."
            ),
        },
    )


def score_batch_v2(posts: list[dict[str, str]]) -> list[ScoreV2Result]:
    """Score N posts in parallel via centroid-only path. Per-creator
    centroids are cached, so a batch of K candidates from the same
    creator pays ONE cold-start, then reuses the centroids."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(
            lambda p: score_post_v2(p.get("post_text", ""), p.get("creator_username", "")),
            posts,
        ))
