"""Pass A: per-client hook-rubric accuracy analysis.

Reads ``eval_virio_posts_scored.jsonl`` (output of
``extract_hook_features.py``) and computes for each client:

  * Spearman ρ between v_minus_1 hook score and log10(reactions+10)
  * Pearson r between v_minus_1 hook score and log10(reactions+10)
  * Pairwise concordance: across all post pairs (i,j) for this
    creator, fraction where ``hook_score`` and ``reactions`` agree on
    the ranking. Random = 0.5, perfect = 1.0.
  * Top-K precision: of the K highest-hook-scored posts, what
    fraction are in the top-K by reactions?

Then aggregates across clients (median Spearman, mean concordance,
weighted concordance) and prints a per-client breakdown sorted by
post count.

Hook score formula matches v_minus_1 in
``backend/src/services/herta/scorer.py``:

    raw = (h_client + h_bank) / 2
    hook_norm_raw = clip01((raw - 1.0) / 2.0)
    hook_norm = max(0, hook_norm_raw - 0.03 * h_shape_penalty)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from collections import defaultdict


def hook_score(h_client: float, h_bank: float, h_shape: int) -> float:
    raw = (h_client + h_bank) / 2.0
    norm = max(0.0, min(1.0, (raw - 1.0) / 2.0))
    return max(0.0, norm - 0.03 * h_shape)


def spearman(xs: list[float], ys: list[float]) -> float:
    """Spearman rank correlation. Returns NaN for n < 2 or constant."""
    n = len(xs)
    if n < 2:
        return float("nan")
    rx = _rank(xs)
    ry = _rank(ys)
    return _pearson(rx, ry)


def _rank(xs: list[float]) -> list[float]:
    """Average ranks (handles ties)."""
    indexed = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and xs[indexed[j + 1]] == xs[indexed[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[indexed[k]] = avg
        i = j + 1
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return float("nan")
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return float("nan")
    return num / (dx * dy)


def concordance(scores: list[float], rxs: list[float]) -> tuple[float, int, int]:
    """Pairwise concordance across all (i,j) pairs. Returns (concordant
    fraction excluding ties, concordant count, total non-tie pairs)."""
    n = len(scores)
    c = 0
    d = 0
    for i in range(n):
        for j in range(i + 1, n):
            ds = scores[i] - scores[j]
            dr = rxs[i] - rxs[j]
            if ds == 0 or dr == 0:
                continue
            if (ds > 0) == (dr > 0):
                c += 1
            else:
                d += 1
    total = c + d
    return (c / total if total else float("nan")), c, total


def topk_precision(scores: list[float], rxs: list[float], k: int) -> float:
    """Of the top-K posts by score, what fraction are also top-K by rx?"""
    n = len(scores)
    if n < k or k == 0:
        return float("nan")
    by_score = sorted(range(n), key=lambda i: -scores[i])[:k]
    by_rx = set(sorted(range(n), key=lambda i: -rxs[i])[:k])
    return sum(1 for i in by_score if i in by_rx) / k


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        default=Path(__file__).parent / "eval_virio_posts_scored.jsonl",
    )
    p.add_argument("--min-posts", type=int, default=5,
                   help="skip clients with fewer than this many posts")
    args = p.parse_args()

    rows = [json.loads(l) for l in args.in_path.open()]
    print(f"[eval-analyze] loaded {len(rows):,} rows from {args.in_path}")

    by_client: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        cu = (r.get("creator_username") or "").strip().lower()
        if cu:
            by_client[cu].append(r)

    print(f"[eval-analyze] {len(by_client)} unique clients")

    # Per-client metrics
    per_client = []
    all_concordant = 0
    all_total = 0
    for handle, posts in by_client.items():
        if len(posts) < args.min_posts:
            continue
        scores = [
            hook_score(
                float(p.get("H_client") or 0.0),
                float(p.get("H_bank") or 0.0),
                int(p.get("H_shape_penalty") or 0),
            )
            for p in posts
        ]
        rxs = [float(p.get("total_reactions") or 0) for p in posts]
        log_rxs = [math.log10(r + 10) for r in rxs]
        sp = spearman(scores, log_rxs)
        pr = _pearson(scores, log_rxs)
        cf, c_count, c_total = concordance(scores, rxs)
        top3 = topk_precision(scores, rxs, 3) if len(posts) >= 3 else float("nan")
        per_client.append({
            "handle": handle, "n": len(posts),
            "spearman": sp, "pearson": pr,
            "concordance": cf, "concordant_pairs": c_count, "total_pairs": c_total,
            "top3_precision": top3,
        })
        all_concordant += c_count
        all_total += c_total

    per_client.sort(key=lambda x: -x["n"])
    print(f"\n[eval-analyze] {len(per_client)} clients with >= {args.min_posts} posts")
    print(f"{'n':>4}  {'handle':35s} {'spear':>7} {'pearson':>8} {'concord':>8} {'pairs':>7} {'top3':>6}")
    print("-" * 86)
    for c in per_client:
        sp = f"{c['spearman']:+.3f}" if not math.isnan(c['spearman']) else "  nan"
        pr = f"{c['pearson']:+.3f}" if not math.isnan(c['pearson']) else "  nan"
        cf = f"{c['concordance']:.3f}" if not math.isnan(c['concordance']) else "  nan"
        t3 = f"{c['top3_precision']:.2f}" if not math.isnan(c['top3_precision']) else " nan"
        print(f"{c['n']:>4}  @{c['handle']:34s} {sp:>7} {pr:>8} {cf:>8} {c['total_pairs']:>7} {t3:>6}")

    # Aggregates
    print("-" * 86)
    sps = sorted(c['spearman'] for c in per_client if not math.isnan(c['spearman']))
    cfs = [c['concordance'] for c in per_client if not math.isnan(c['concordance'])]
    t3s = [c['top3_precision'] for c in per_client if not math.isnan(c['top3_precision'])]
    weighted_concord = all_concordant / all_total if all_total else float("nan")

    if sps:
        median_sp = sps[len(sps) // 2]
        mean_sp = sum(sps) / len(sps)
        positive = sum(1 for s in sps if s > 0)
        print(f"\nSpearman across {len(sps)} clients:")
        print(f"  median={median_sp:+.3f}  mean={mean_sp:+.3f}")
        print(f"  positive={positive}/{len(sps)} ({100*positive/len(sps):.0f}%)")
        print(f"  p25={sps[len(sps)//4]:+.3f} p75={sps[3*len(sps)//4]:+.3f}")
    if cfs:
        mean_cf = sum(cfs) / len(cfs)
        print(f"\nConcordance:")
        print(f"  per-client mean={mean_cf:.3f}  weighted (all pairs)={weighted_concord:.3f}")
        print(f"  total non-tie pairs={all_total:,}")
    if t3s:
        print(f"\nTop-3 precision (mean): {sum(t3s)/len(t3s):.2f}")

    print("\n(reference: random = 0.5 concordance / 0.0 spearman; perfect = 1.0)")


if __name__ == "__main__":
    main()
