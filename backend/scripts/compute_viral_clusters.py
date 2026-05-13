#!/usr/bin/env python3
"""
One-shot offline pipeline: cluster the Amphoreus ``post_embeddings`` corpus
into structural-format clusters, score each cluster's repeat-winning-ness,
and write everything back into Amphoreus Supabase so Stelle's
``match_proven_format_exemplars`` RPC can retrieve from it.

Pipeline
--------
1. Pull every row of ``post_embeddings`` (post_id, embedding, engagement_score,
   creator_username, posted_at, post_text). 112k × 1536-d float32 ≈ 690 MB
   in memory; streamed in 5k-row pages.
2. Compute per-creator 12-month rolling median engagement_score baselines.
   Creators with <10 posts in window → lift NULL (sample too small).
3. Compute per-post creator_lift = engagement_score / creator_baseline.
4. UMAP-reduce 1536-d → 50-d (n_neighbors=30, min_dist=0.0). Preserves
   density structure for HDBSCAN while keeping clustering tractable.
5. HDBSCAN over the 50-d projection (min_cluster_size=50, min_samples=10).
   Most rows become noise (cluster_id = NULL); dense regions become
   numbered clusters.
6. Per-cluster aggregates:
     n_posts, n_distinct_creators, n_outliers_12mo (lift>=3 OR is_outlier),
     creator_diversity, median_lift, p90_lift, centroid (mean in 1536-d).
7. Apply the repeat-winning predicate (configurable; defaults below).
8. Write back via ``rpc/bulk_set_post_cluster`` (per-post: cluster_id,
   creator_lift) and direct upsert into ``viral_clusters``.

Usage
-----
    python backend/scripts/compute_viral_clusters.py
    python backend/scripts/compute_viral_clusters.py --dry-run
    python backend/scripts/compute_viral_clusters.py --sample 10000  # smoke

Dependencies
------------
    pip install numpy pandas umap-learn hdbscan tqdm

These are NOT in the prod backend image — clustering is offline-only.
Add to a separate venv or to the optional ``cluster`` extras group in
``backend/pyproject.toml``.

Schema
------
``backend/scripts/amphoreus_supabase_viral_clusters_schema.sql`` must be
applied first. Defines the columns this script writes to plus the
``bulk_set_post_cluster`` RPC.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# .env hydration so the script runs standalone
try:
    from dotenv import load_dotenv
    _ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"
    if _ROOT_ENV.exists():
        load_dotenv(_ROOT_ENV)
except ImportError:
    pass

# Heavy deps — fail fast with a useful message if missing.
try:
    import numpy as np
    import pandas as pd
except ImportError as e:
    sys.exit(f"missing core dep ({e}); pip install numpy pandas")

AMPHOREUS_URL = os.environ.get("AMPHOREUS_SUPABASE_URL", "").rstrip("/")
AMPHOREUS_KEY = os.environ.get("AMPHOREUS_SUPABASE_KEY", "")

PAGE_SIZE = 5000          # rows per Supabase select page
WRITE_BATCH = 1500        # rows per bulk_set_post_cluster RPC call

# --- repeat-winning predicate (tunable; passed from CLI) -------------------
DEFAULT_MIN_OUTLIERS = 5
DEFAULT_MIN_DISTINCT_CREATORS = 3
DEFAULT_MIN_CREATOR_DIVERSITY = 0.4
DEFAULT_MIN_MEDIAN_LIFT = 1.3

# --- creator baseline window -----------------------------------------------
BASELINE_WINDOW_DAYS = 365
BASELINE_MIN_POSTS = 10        # below this, creator_lift = NULL
OUTLIER_LIFT_THRESHOLD = 3.0

# --- clustering hyperparams ------------------------------------------------
UMAP_DIMS = 50
UMAP_NEIGHBORS = 30
UMAP_MIN_DIST = 0.0
HDBSCAN_MIN_CLUSTER_SIZE = 50
HDBSCAN_MIN_SAMPLES = 10

logger = logging.getLogger("compute_viral_clusters")


# ---------------------------------------------------------------------------
# Amphoreus REST helpers
# ---------------------------------------------------------------------------

def _headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    h = {
        "apikey": AMPHOREUS_KEY,
        "Authorization": f"Bearer {AMPHOREUS_KEY}",
        "Content-Type": "application/json",
    }
    if extra:
        h.update(extra)
    return h


def _check_env() -> None:
    missing = [n for n, v in [
        ("AMPHOREUS_SUPABASE_URL", AMPHOREUS_URL),
        ("AMPHOREUS_SUPABASE_KEY", AMPHOREUS_KEY),
    ] if not v]
    if missing:
        sys.exit(f"missing env vars: {', '.join(missing)}")


def fetch_embeddings_page(after_id: int | None) -> list[dict[str, Any]]:
    """Keyset-paginated read. Embedding column comes back as a list of floats."""
    params = {
        "select": ("post_id,embedding,creator_username,engagement_score,"
                   "posted_at,post_text"),
        "order": "post_id.asc",
        "limit": str(PAGE_SIZE),
    }
    if after_id is not None:
        params["post_id"] = f"gt.{after_id}"
    qs = urllib.parse.urlencode(params, safe=".:")
    url = f"{AMPHOREUS_URL}/rest/v1/post_embeddings?{qs}"
    last_exc: Exception | None = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=_headers())
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError,
                TimeoutError, OSError) as e:
            last_exc = e
            if attempt == 4:
                raise
            backoff = 2 ** attempt
            logger.warning("fetch_embeddings_page(after=%s) failed: %s (sleep %ds)",
                           after_id, e, backoff)
            time.sleep(backoff)
    raise last_exc or RuntimeError("unreachable")


def call_bulk_set_post_cluster(rows: list[dict[str, Any]]) -> int:
    body = json.dumps({"rows": rows}).encode("utf-8")
    req = urllib.request.Request(
        f"{AMPHOREUS_URL}/rest/v1/rpc/bulk_set_post_cluster",
        data=body, method="POST", headers=_headers(),
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        body_resp = r.read().decode("utf-8")
        try:
            return int(json.loads(body_resp))
        except (TypeError, ValueError):
            return 0


def upsert_viral_clusters(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    body = json.dumps(rows).encode("utf-8")
    req = urllib.request.Request(
        f"{AMPHOREUS_URL}/rest/v1/viral_clusters",
        data=body, method="POST",
        headers=_headers({
            "Prefer": "resolution=merge-duplicates,return=minimal",
        }),
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            r.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"viral_clusters upsert HTTP {e.code}: {detail[:500]}") from e


def truncate_viral_clusters() -> None:
    """Wipe the table before re-write. Done client-side via DELETE /rest/v1/viral_clusters
    because we don't have a direct SQL channel from this script."""
    req = urllib.request.Request(
        f"{AMPHOREUS_URL}/rest/v1/viral_clusters?cluster_id=gte.-2147483648",
        method="DELETE",
        headers=_headers({"Prefer": "return=minimal"}),
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            r.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"viral_clusters delete HTTP {e.code}: {detail[:500]}") from e


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def pull_corpus(sample: int | None) -> pd.DataFrame:
    """Pull the full embedding corpus into a DataFrame.

    DataFrame columns:
        post_id (int64), creator_username (str), engagement_score (float),
        posted_at (datetime64[ns, UTC]), post_text (str), embedding (object;
        each cell a list[float] of length 1536).
    """
    after_id: int | None = None
    pages: list[list[dict[str, Any]]] = []
    pulled = 0
    t0 = time.time()
    while True:
        page = fetch_embeddings_page(after_id)
        if not page:
            break
        pages.append(page)
        after_id = page[-1]["post_id"]
        pulled += len(page)
        logger.info("pulled %d rows (elapsed %.1fs)", pulled, time.time() - t0)
        if sample and pulled >= sample:
            break
    rows = [r for pg in pages for r in pg]
    if sample:
        rows = rows[:sample]
    df = pd.DataFrame(rows)
    if "posted_at" in df.columns:
        df["posted_at"] = pd.to_datetime(df["posted_at"], utc=True, errors="coerce")
    if "engagement_score" in df.columns:
        df["engagement_score"] = pd.to_numeric(df["engagement_score"], errors="coerce")
    # PostgREST returns pgvector columns as the literal string "[0.1,0.2,...]"
    # not as a JSON array. Parse once here so downstream code can treat
    # ``embedding`` as a list[float] uniformly.
    df["embedding"] = df["embedding"].apply(_parse_pgvector)
    n_valid = df["embedding"].apply(lambda e: isinstance(e, list) and len(e) > 0).sum()
    logger.info("corpus pulled: %d rows, %d with embeddings (%.1f MB)",
                len(df), int(n_valid),
                sum(len(e) * 4 for e in df["embedding"].dropna()
                    if isinstance(e, list)) / 1e6)
    return df


def _parse_pgvector(raw: Any) -> list[float] | None:
    """pgvector columns come back as the string ``'[0.1,0.2,...]'`` over
    PostgREST. Older Supabase configs return JSON arrays directly. Handle
    both shapes."""
    if raw is None:
        return None
    if isinstance(raw, list):
        return [float(x) for x in raw]
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s in ("null", "[]"):
            return None
        # Strip surrounding brackets and split on comma.
        if s.startswith("[") and s.endswith("]"):
            s = s[1:-1]
        if not s:
            return None
        try:
            return [float(x) for x in s.split(",")]
        except ValueError:
            return None
    return None


def compute_creator_lift(df: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Add ``creator_lift`` column. NULL for small-sample creators."""
    cutoff = now - timedelta(days=BASELINE_WINDOW_DAYS)
    in_window = df[(df["posted_at"] >= cutoff) & df["engagement_score"].notna()]
    by_creator = in_window.groupby("creator_username")["engagement_score"].agg(
        ["count", "median"]
    )
    eligible = by_creator[by_creator["count"] >= BASELINE_MIN_POSTS]
    baselines = eligible["median"].to_dict()
    logger.info("creator baselines: %d eligible / %d total in window",
                len(eligible), len(by_creator))

    def _lift(row: pd.Series) -> float | None:
        b = baselines.get(row["creator_username"])
        if b is None or b <= 0:
            return None
        eng = row["engagement_score"]
        if eng is None or pd.isna(eng):
            return None
        return float(eng) / float(b)

    df = df.copy()
    df["creator_lift"] = df.apply(_lift, axis=1)
    n_with_lift = df["creator_lift"].notna().sum()
    logger.info("creator_lift assigned: %d / %d posts (%.1f%%)",
                n_with_lift, len(df), 100.0 * n_with_lift / max(1, len(df)))
    return df


def cluster_embeddings(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """UMAP→HDBSCAN. Returns (df with cluster_id col, raw 1536-d matrix)."""
    try:
        import umap
        import hdbscan
    except ImportError as e:
        sys.exit(f"missing clustering dep ({e}); pip install umap-learn hdbscan")

    valid = df["embedding"].apply(lambda e: isinstance(e, list) and len(e) > 0)
    if not valid.all():
        n_drop = (~valid).sum()
        logger.warning("dropping %d rows with missing embeddings", n_drop)
    df = df.loc[valid].reset_index(drop=True)

    X = np.asarray(df["embedding"].tolist(), dtype=np.float32)
    logger.info("embedding matrix: shape=%s, dtype=%s", X.shape, X.dtype)

    logger.info("UMAP %d → %d (n_neighbors=%d, min_dist=%.2f)…",
                X.shape[1], UMAP_DIMS, UMAP_NEIGHBORS, UMAP_MIN_DIST)
    t0 = time.time()
    reducer = umap.UMAP(
        n_components=UMAP_DIMS,
        n_neighbors=UMAP_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric="cosine",
        random_state=42,
        verbose=False,
    )
    Xu = reducer.fit_transform(X)
    logger.info("UMAP done in %.1fs", time.time() - t0)

    logger.info("HDBSCAN (min_cluster_size=%d, min_samples=%d)…",
                HDBSCAN_MIN_CLUSTER_SIZE, HDBSCAN_MIN_SAMPLES)
    t0 = time.time()
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
        min_samples=HDBSCAN_MIN_SAMPLES,
        cluster_selection_method="eom",
        core_dist_n_jobs=-1,
    )
    labels = clusterer.fit_predict(Xu)
    logger.info("HDBSCAN done in %.1fs", time.time() - t0)

    n_clusters = int((labels >= 0).any() and labels.max() + 1 or 0)
    n_noise = int((labels < 0).sum())
    logger.info("clusters: %d, noise: %d / %d (%.1f%%)",
                n_clusters, n_noise, len(labels), 100.0 * n_noise / max(1, len(labels)))

    df = df.copy()
    df["cluster_id"] = labels
    return df, X


def aggregate_clusters(
    df: pd.DataFrame,
    X: np.ndarray,
    now: datetime,
    *,
    min_outliers: int,
    min_distinct_creators: int,
    min_creator_diversity: float,
    min_median_lift: float,
) -> pd.DataFrame:
    """Per-cluster summary + repeat-winning gate. Returns DataFrame keyed by cluster_id."""
    cutoff = now - timedelta(days=BASELINE_WINDOW_DAYS)
    assigned = df[df["cluster_id"] >= 0].copy()

    is_outlier = (assigned["creator_lift"].fillna(0) >= OUTLIER_LIFT_THRESHOLD)
    in_window = (assigned["posted_at"] >= cutoff)
    assigned["is_outlier_12mo"] = (is_outlier & in_window).astype(int)

    grouped = assigned.groupby("cluster_id")
    summary = pd.DataFrame({
        "n_posts": grouped.size(),
        "n_distinct_creators": grouped["creator_username"].nunique(),
        "n_outliers_12mo": grouped["is_outlier_12mo"].sum(),
        "median_lift": grouped["creator_lift"].median(),
        "p90_lift": grouped["creator_lift"].quantile(0.9),
    }).reset_index()
    summary["creator_diversity"] = (
        summary["n_distinct_creators"] / summary["n_posts"]
    ).astype(float)

    # Centroids in original 1536-d space (mean of embeddings within cluster).
    # X is aligned with df by row order — assigned filters df by mask, use index.
    cluster_centroids: dict[int, np.ndarray] = {}
    for cid, idx in grouped.indices.items():
        # idx is positional within `assigned` because reset_index wasn't called;
        # map back to df's positional indices via assigned's original index.
        original_positions = assigned.index[idx].to_numpy()
        cluster_centroids[int(cid)] = X[original_positions].mean(axis=0)

    summary["centroid"] = summary["cluster_id"].map(
        lambda cid: cluster_centroids.get(int(cid))
    )

    summary["is_repeat_winning"] = (
        (summary["n_outliers_12mo"] >= min_outliers)
        & (summary["n_distinct_creators"] >= min_distinct_creators)
        & (summary["creator_diversity"] >= min_creator_diversity)
        & (summary["median_lift"].fillna(0) >= min_median_lift)
    )

    n_winning = int(summary["is_repeat_winning"].sum())
    logger.info("clusters: %d total, %d repeat-winning", len(summary), n_winning)
    return summary


# ---------------------------------------------------------------------------
# Write-back
# ---------------------------------------------------------------------------

def write_post_assignments(df: pd.DataFrame, dry_run: bool) -> None:
    """Push (cluster_id, creator_lift) for every row via bulk_set_post_cluster."""
    rows = []
    for _, r in df.iterrows():
        cid = int(r["cluster_id"]) if r["cluster_id"] >= 0 else None
        lift = float(r["creator_lift"]) if pd.notna(r["creator_lift"]) else None
        rows.append({
            "post_id": int(r["post_id"]),
            "cluster_id": cid,
            "creator_lift": lift,
        })
    if dry_run:
        logger.info("dry-run: would write %d post assignments", len(rows))
        return

    written = 0
    t0 = time.time()
    for i in range(0, len(rows), WRITE_BATCH):
        batch = rows[i:i + WRITE_BATCH]
        # JSONB nullable handling: we encode None → JSON null, and the
        # PL/pgSQL function uses nullif(..., '')::int which is fine because
        # ->> on a JSON null returns the SQL NULL, not the string 'null'.
        try:
            n = call_bulk_set_post_cluster(batch)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"bulk_set_post_cluster batch {i//WRITE_BATCH} failed: "
                f"HTTP {e.code} {detail[:300]}"
            ) from e
        written += n
        logger.info("post assignments: %d/%d (rate %.0f rows/s)",
                    written, len(rows), written / max(0.1, time.time() - t0))


def write_cluster_summaries(summary: pd.DataFrame, dry_run: bool) -> None:
    rows = []
    for _, r in summary.iterrows():
        centroid = r["centroid"]
        rows.append({
            "cluster_id": int(r["cluster_id"]),
            "n_posts": int(r["n_posts"]),
            "n_distinct_creators": int(r["n_distinct_creators"]),
            "n_outliers_12mo": int(r["n_outliers_12mo"]),
            "creator_diversity": float(r["creator_diversity"]),
            "median_lift": (float(r["median_lift"])
                            if pd.notna(r["median_lift"]) else None),
            "p90_lift": (float(r["p90_lift"])
                         if pd.notna(r["p90_lift"]) else None),
            # pgvector accepts the text form '[1,2,3,...]' for vector columns
            # over PostgREST — Supabase auto-casts on insert.
            "centroid": (
                "[" + ",".join(f"{x:.6f}" for x in centroid) + "]"
                if centroid is not None else None
            ),
            "is_repeat_winning": bool(r["is_repeat_winning"]),
        })
    if dry_run:
        logger.info("dry-run: would write %d cluster summaries (%d repeat-winning)",
                    len(rows), sum(1 for r in rows if r["is_repeat_winning"]))
        return

    truncate_viral_clusters()
    # batches of 50 to stay well under PostgREST request size limits with vectors
    BATCH = 50
    for i in range(0, len(rows), BATCH):
        upsert_viral_clusters(rows[i:i + BATCH])
    logger.info("wrote %d cluster summaries", len(rows))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    _check_env()

    now = datetime.now(timezone.utc)
    logger.info("=== compute_viral_clusters @ %s ===", now.isoformat())

    df = pull_corpus(sample=args.sample)
    if df.empty:
        sys.exit("no rows pulled — abort")

    df = compute_creator_lift(df, now=now)
    df, X = cluster_embeddings(df)
    summary = aggregate_clusters(
        df, X, now=now,
        min_outliers=args.min_outliers,
        min_distinct_creators=args.min_distinct_creators,
        min_creator_diversity=args.min_creator_diversity,
        min_median_lift=args.min_median_lift,
    )

    # Inspect the top winning clusters before writing — easy sanity check.
    winning = summary[summary["is_repeat_winning"]].sort_values(
        "median_lift", ascending=False
    ).head(10)
    if not winning.empty:
        logger.info("top repeat-winning clusters by median_lift:")
        for _, r in winning.iterrows():
            logger.info(
                "  cid=%-5d posts=%-5d creators=%-4d outliers=%-4d "
                "div=%.2f median_lift=%.2f p90_lift=%.2f",
                int(r["cluster_id"]), int(r["n_posts"]),
                int(r["n_distinct_creators"]), int(r["n_outliers_12mo"]),
                r["creator_diversity"], r["median_lift"], r["p90_lift"],
            )

    write_post_assignments(df, dry_run=args.dry_run)
    write_cluster_summaries(summary, dry_run=args.dry_run)
    logger.info("DONE")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int,
                        help="cap corpus pull at N rows (smoke test)")
    parser.add_argument("--dry-run", action="store_true",
                        help="run pipeline but skip Supabase writes")
    parser.add_argument("--min-outliers", type=int,
                        default=DEFAULT_MIN_OUTLIERS)
    parser.add_argument("--min-distinct-creators", type=int,
                        default=DEFAULT_MIN_DISTINCT_CREATORS)
    parser.add_argument("--min-creator-diversity", type=float,
                        default=DEFAULT_MIN_CREATOR_DIVERSITY)
    parser.add_argument("--min-median-lift", type=float,
                        default=DEFAULT_MIN_MEDIAN_LIFT)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
