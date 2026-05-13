"""Pass B: full v_minus_1 (hook + body) per-client accuracy.

Reads ``eval_v_minus_1_cap10_scored.jsonl`` (Irontomb+Aglaea features
present alongside H_client/H_bank/H_shape_penalty) and applies the
v_minus_1 composite formula from
``backend/src/services/herta/scorer.py``:

  hook_norm = clip01((H_client+H_bank)/2 - 1.0)/2.0)
  hook_norm = max(0, hook_norm - 0.03 * H_shape_penalty)
  ag_norm   = aglaea_score / 10  (default 0.5 if missing)
  ir_norm   = (irontomb_gestalt_sentiment + 1) / 2
  body      = (ag_norm + ir_norm) / 2
  composite = (hook_norm + body) / 2

Computes per-client:
  * Spearman ρ between v_minus_1 composite and log10(reactions+10)
  * Pairwise concordance
  * Top-3 precision

Plus a comparison breakdown showing whether body features improve
on hook-only — runs analytics for hook-only, body-only, and full
composite, then reports the delta.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

# Re-use stat helpers from the hook analyzer
from eval_analyze_hook import spearman, _pearson, concordance, topk_precision


def hook_norm(h_client: float, h_bank: float, h_shape: int) -> float:
    raw = (h_client + h_bank) / 2.0
    norm = max(0.0, min(1.0, (raw - 1.0) / 2.0))
    return max(0.0, norm - 0.03 * h_shape)


def body_norm(aglaea_score: float | None, ir_sent: int) -> float:
    ag_norm = (float(aglaea_score) / 10.0) if aglaea_score is not None else 0.5
    ir_n = (float(ir_sent) + 1.0) / 2.0
    return (ag_norm + ir_n) / 2.0


def composite_score(row: dict) -> tuple[float, float, float]:
    """Return (composite, hook_subscore, body_subscore) on 0-1 scale."""
    h = hook_norm(
        float(row.get("H_client") or 0.0),
        float(row.get("H_bank") or 0.0),
        int(row.get("H_shape_penalty") or 0),
    )
    b = body_norm(
        row.get("aglaea_score"),
        int(row.get("irontomb_gestalt_sentiment") or 0),
    )
    return (h + b) / 2.0, h, b


def per_client_metrics(scores: list[float], rxs: list[float]) -> dict:
    log_rxs = [math.log10(r + 10) for r in rxs]
    sp = spearman(scores, log_rxs)
    pr = _pearson(scores, log_rxs)
    cf, c_count, c_total = concordance(scores, rxs)
    t3 = topk_precision(scores, rxs, 3) if len(scores) >= 3 else float("nan")
    return {
        "spearman": sp, "pearson": pr,
        "concordance": cf, "concordant_pairs": c_count, "total_pairs": c_total,
        "top3": t3,
    }


def aggregate(metrics_per_client: list[dict]) -> dict:
    sps = [m['spearman'] for m in metrics_per_client if not math.isnan(m['spearman'])]
    cfs = [m['concordance'] for m in metrics_per_client if not math.isnan(m['concordance'])]
    t3s = [m['top3'] for m in metrics_per_client if not math.isnan(m['top3'])]
    total_c = sum(m['concordant_pairs'] for m in metrics_per_client)
    total_p = sum(m['total_pairs'] for m in metrics_per_client)
    sps_sorted = sorted(sps)
    return {
        "n_clients": len(metrics_per_client),
        "median_spearman":   sps_sorted[len(sps_sorted)//2] if sps else float("nan"),
        "mean_spearman":     sum(sps)/len(sps) if sps else float("nan"),
        "positive_clients":  sum(1 for s in sps if s > 0),
        "mean_concordance":  sum(cfs)/len(cfs) if cfs else float("nan"),
        "weighted_concord":  total_c/total_p if total_p else float("nan"),
        "total_pairs":       total_p,
        "mean_top3":         sum(t3s)/len(t3s) if t3s else float("nan"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        default=Path(__file__).parent / "eval_v_minus_1_cap10_scored.jsonl",
    )
    p.add_argument("--min-posts", type=int, default=5)
    args = p.parse_args()

    rows = [json.loads(l) for l in args.in_path.open()]
    print(f"[v_minus_1-eval] loaded {len(rows):,} rows from {args.in_path}")

    # Bucket by client + filter to scored rows
    by_client: dict[str, list[dict]] = defaultdict(list)
    skipped = 0
    for r in rows:
        cu = (r.get("creator_username") or "").strip().lower()
        if not cu:
            continue
        # Only keep rows with body features actually populated
        if r.get("aglaea_score") is None and "irontomb_gestalt_sentiment" not in r:
            skipped += 1
            continue
        by_client[cu].append(r)

    if skipped:
        print(f"[v_minus_1-eval] skipped {skipped} rows missing body features (incomplete critic run)")

    # Per-client breakdown for each scoring variant
    rows_per_client = {h: posts for h, posts in by_client.items() if len(posts) >= args.min_posts}
    print(f"[v_minus_1-eval] {len(rows_per_client)} clients with ≥{args.min_posts} body-scored posts")

    print(f"\n{'n':>4}  {'handle':35s}  "
          f"{'hook_ρ':>7} {'body_ρ':>7} {'full_ρ':>7}   "
          f"{'hook_C':>7} {'body_C':>7} {'full_C':>7}")
    print("-" * 105)

    hook_metrics, body_metrics, full_metrics = [], [], []
    for handle, posts in sorted(rows_per_client.items(), key=lambda kv: -len(kv[1])):
        rxs = [float(r.get("total_reactions") or 0) for r in posts]
        hook_scores = [hook_norm(
            float(r.get("H_client") or 0.0),
            float(r.get("H_bank") or 0.0),
            int(r.get("H_shape_penalty") or 0),
        ) for r in posts]
        body_scores = [body_norm(r.get("aglaea_score"), int(r.get("irontomb_gestalt_sentiment") or 0)) for r in posts]
        full_scores = [(h + b) / 2 for h, b in zip(hook_scores, body_scores)]

        hm = per_client_metrics(hook_scores, rxs)
        bm = per_client_metrics(body_scores, rxs)
        fm = per_client_metrics(full_scores, rxs)
        hook_metrics.append(hm); body_metrics.append(bm); full_metrics.append(fm)

        def fmt(x, n=2):
            return f"{x:+.{n}f}" if not math.isnan(x) else "  nan"
        print(f"{len(posts):>4}  @{handle:34s}  "
              f"{fmt(hm['spearman']):>7} {fmt(bm['spearman']):>7} {fmt(fm['spearman']):>7}   "
              f"{fmt(hm['concordance']):>7} {fmt(bm['concordance']):>7} {fmt(fm['concordance']):>7}")

    # Aggregate
    print("-" * 105)
    print(f"\n{'metric':25s}  {'hook-only':>11}  {'body-only':>11}  {'full v_-1':>11}")
    h_agg = aggregate(hook_metrics)
    b_agg = aggregate(body_metrics)
    f_agg = aggregate(full_metrics)
    for k, label in [
        ("median_spearman",  "median Spearman"),
        ("mean_spearman",    "mean Spearman"),
        ("positive_clients", "positive clients"),
        ("mean_concordance", "mean concordance"),
        ("weighted_concord", "weighted concordance"),
        ("mean_top3",        "mean top-3 precision"),
    ]:
        h_v = h_agg[k]; b_v = b_agg[k]; f_v = f_agg[k]
        if isinstance(h_v, int):
            print(f"{label:25s}  {h_v:>11}  {b_v:>11}  {f_v:>11}")
        else:
            print(f"{label:25s}  {h_v:>+11.3f}  {b_v:>+11.3f}  {f_v:>+11.3f}")

    print(f"\nTotal non-tie pairs: {f_agg['total_pairs']:,}")
    print("(reference: random = 0.5 concordance / 0.0 spearman; perfect = 1.0)")


if __name__ == "__main__":
    main()
