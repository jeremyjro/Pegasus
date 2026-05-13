"""Consolidated spike: K=3 ranking with article-aligned upgrades.

Three changes from the pairwise spike:

  1. Format: rank K=3 drafts at once, measure top-1 precision (matches
     production use case — Stelle generates K candidates, we ship the
     top-ranked one). Pass^k semantics: "did the agent get the best
     answer", not "did the agent win one of N pairwise comparisons."

  2. Output schema: allow Claude to output "TIE" / "ALL_CLOSE" instead
     of forcing a #1 pick. Hallucination-inducing when posts are close
     in actual reactions. Measure confident-call rate separately.

  3. Sampling: ratio_min=1.2× (no easy-pair gaming). Real production
     decisions live in the 1.0-1.5× ratio regime; the article warns
     against class-imbalanced evals creating one-sided optimization.

Truth signal: actual total_reactions on each post. Top-1 = post with
the most reactions in the group. Random baseline = 1/3 = 33%.

Decision criteria:
  - Top-1 ≥ 65%       → ship Claude-as-judge as production ranker
  - Top-1 50-65%      → modestly useful; ship as decision-support tool
  - Top-1 < 50%       → architecture not ready, defer
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip(); v = v.strip().strip('"').strip("'")
        if not os.environ.get(k):
            os.environ[k] = v

import httpx

URL = os.environ.get("SUPABASE_URL", "").strip()
KEY = os.environ.get("SUPABASE_KEY", "").strip()
if not (URL and KEY):
    sys.exit("error: SUPABASE_URL / SUPABASE_KEY missing")

H = {"apikey": KEY, "Authorization": f"Bearer {KEY}"}

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from backend.src.mcp_bridge.claude_cli import cli_single_shot

MODEL = "sonnet"
EVAL_FILE = Path(__file__).parent / "eval_virio_posts_scored.jsonl"


# ---------------------------------------------------------------------------
# K=3 group sampling
# ---------------------------------------------------------------------------

def sample_k3_groups(rows: list[dict], n: int, ratio_min: float = 1.2,
                     window_days: int = 60, max_per_creator: int = 3,
                     seed: int = 23) -> list[list[dict]]:
    """Sample N groups of 3 same-creator posts. Within each group, the
    top post must have ≥ratio_min × the median post's reactions
    (ensures a clear winner — random ties aren't testable). Posts in
    a group are within a window_days span (similar topical context).
    """
    rng = random.Random(seed)
    by_creator: dict[str, list[dict]] = {}
    for r in rows:
        cu = (r.get("creator_username") or "").lower().strip()
        if not cu: continue
        if not r.get("posted_at"): continue
        by_creator.setdefault(cu, []).append(r)

    groups: list[list[dict]] = []
    creator_counts: dict[str, int] = {}
    creators = [c for c in by_creator if len(by_creator[c]) >= 5]
    rng.shuffle(creators)

    def parse_date(s: str) -> datetime | None:
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00"))
        except Exception:
            return None

    for cu in creators:
        if len(groups) >= n: break
        posts = by_creator[cu][:]
        rng.shuffle(posts)
        attempts = 0
        while creator_counts.get(cu, 0) < max_per_creator and attempts < 30 and len(groups) < n:
            attempts += 1
            sample = rng.sample(posts, 3)
            # Window check
            dates = [parse_date(p.get("posted_at") or "") for p in sample]
            if not all(dates): continue
            span = (max(dates) - min(dates)).days
            if span > window_days: continue
            # Ratio check: top / median
            rxs = sorted([float(p.get("total_reactions") or 0) for p in sample], reverse=True)
            if rxs[0] == 0: continue
            mid = max(rxs[1], 1)
            if rxs[0] / mid < ratio_min: continue
            groups.append(sample)
            creator_counts[cu] = creator_counts.get(cu, 0) + 1
    return groups[:n]


# ---------------------------------------------------------------------------
# Creator context (cached) — same shape as pairwise spike
# ---------------------------------------------------------------------------

_CTX_CACHE: dict[str, dict] = {}


def fetch_creator_context(handle: str, exclude_urns: set[str]) -> dict:
    if handle in _CTX_CACHE:
        ctx = _CTX_CACHE[handle]
    else:
        since = (datetime.now(timezone.utc) - timedelta(days=14)).isoformat()
        try:
            r = httpx.get(
                f"{URL}/rest/v1/linkedin_posts",
                params={
                    "select": "provider_urn,post_text,total_reactions,posted_at",
                    "creator_username":  f"eq.{handle}",
                    "or":                "(is_company_post.is.null,is_company_post.eq.false)",
                    "reshared_post_urn": "is.null",
                    "post_text":         "not.is.null",
                    "total_reactions":   "not.is.null",
                    "posted_at":         f"gte.{since}",
                    "order":             "posted_at.desc",
                    "limit":             "30",
                },
                headers=H, timeout=30.0,
            )
            recent = r.json() or []
        except Exception:
            recent = []
        try:
            r = httpx.get(
                f"{URL}/rest/v1/linkedin_posts",
                params={
                    "select": "provider_urn,post_text,total_reactions,posted_at",
                    "creator_username":  f"eq.{handle}",
                    "or":                "(is_company_post.is.null,is_company_post.eq.false)",
                    "reshared_post_urn": "is.null",
                    "post_text":         "not.is.null",
                    "total_reactions":   "not.is.null",
                    "order":             "total_reactions.desc",
                    "limit":             "5",
                },
                headers=H, timeout=30.0,
            )
            top = r.json() or []
        except Exception:
            top = []
        ctx = {"recent": recent, "top": top}
        _CTX_CACHE[handle] = ctx
    return {
        "recent": [p for p in ctx["recent"] if p.get("provider_urn") not in exclude_urns][:10],
        "top":    [p for p in ctx["top"]    if p.get("provider_urn") not in exclude_urns][:3],
    }


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

JUDGE_SYSTEM = """You are predicting which of three LinkedIn posts will get the most reactions, given context about the creator's recent posting performance.

Output format — strict JSON, nothing else:

{"ranking": ["B", "A", "C"], "confidence": "high|medium|low", "reason": "<one sentence>"}

  - "ranking" is the three labels A, B, C from highest predicted reactions to lowest.
  - If two or more posts look essentially equivalent (you can't reliably distinguish), set "confidence": "low" and put them in any order.
  - "confidence": "high" means you're confident in the top pick.
  - Reason: one sentence, focus on what drove the top pick.

Output ONLY the JSON object. No preamble, no markdown fences, no explanation outside the JSON."""


def build_user_prompt(group: list[dict], ctx: dict, handle: str) -> str:
    parts = [f"CREATOR: @{handle}\n"]
    if ctx.get("top"):
        parts.append("\nCREATOR'S TOP-ENGAGEMENT POSTS (all time):")
        for p in ctx["top"]:
            parts.append(f"\n[{p.get('total_reactions')} reactions, {(p.get('posted_at') or '')[:10]}]")
            parts.append((p.get("post_text") or "")[:600])
    if ctx.get("recent"):
        parts.append("\n\nCREATOR'S RECENT POSTS (last 14d, with reactions):")
        for p in ctx["recent"]:
            parts.append(f"\n[{p.get('total_reactions')} reactions, {(p.get('posted_at') or '')[:10]}]")
            parts.append((p.get("post_text") or "")[:600])
    parts.append("\n\n" + "=" * 60)
    parts.append("\nRANK THESE THREE POSTS:\n")
    for label, post in zip(["A", "B", "C"], group):
        parts.append(f"\n--- POST {label} (posted {(post.get('posted_at') or '')[:10]}) ---")
        parts.append(post.get("post_text") or "")
    parts.append("\n")
    parts.append("\nWhich post will get the most reactions, and rank all three. Output the JSON.")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Judge call
# ---------------------------------------------------------------------------

def _parse_response(text: str) -> dict | None:
    """Extract the JSON object from Claude's response. Tolerant of
    leading/trailing whitespace and the occasional code-fence."""
    text = (text or "").strip()
    if not text:
        return None
    # Strip ``` fences if present
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    # Find first { and last }
    s = text.find("{"); e = text.rfind("}")
    if s < 0 or e < 0 or e < s:
        return None
    try:
        return json.loads(text[s:e + 1])
    except Exception:
        return None


def judge_group(group: list[dict]) -> dict:
    handle = (group[0].get("creator_username") or "").lower().strip()
    exclude = {p.get("provider_urn") for p in group}
    ctx = fetch_creator_context(handle, exclude)
    prompt = build_user_prompt(group, ctx, handle)

    rxs = [(label, float(p.get("total_reactions") or 0))
           for label, p in zip(["A", "B", "C"], group)]
    truth_top = max(rxs, key=lambda x: x[1])[0]
    truth_ranked = [label for label, _ in sorted(rxs, key=lambda x: -x[1])]
    rxs_sorted = sorted([r for _, r in rxs], reverse=True)
    margin_top_to_mid = rxs_sorted[0] / max(rxs_sorted[1], 1)

    try:
        text = cli_single_shot(
            prompt=prompt,
            system_prompt=JUDGE_SYSTEM,
            model=MODEL,
            max_tokens=300,
            timeout=120,
        ) or ""
    except Exception as exc:
        return {
            "handle": handle, "truth_top": truth_top, "rxs": rxs,
            "guess_ranking": None, "confidence": None,
            "top1_correct": None, "raw": "",
            "error": str(exc)[:200],
        }

    parsed = _parse_response(text)
    if not parsed or "ranking" not in parsed:
        return {
            "handle": handle, "truth_top": truth_top, "rxs": rxs,
            "guess_ranking": None, "confidence": None,
            "top1_correct": None, "raw": text[:300],
            "error": "could not parse response",
        }

    ranking = parsed.get("ranking") or []
    confidence = (parsed.get("confidence") or "").lower()
    guess_top = (ranking[0] if ranking else "").upper()
    top1_correct = (guess_top == truth_top) if guess_top in ("A", "B", "C") else None

    return {
        "handle":         handle,
        "truth_top":      truth_top,
        "truth_ranked":   truth_ranked,
        "rxs":            rxs,
        "rxs_sorted":     rxs_sorted,
        "margin_top_to_mid": margin_top_to_mid,
        "guess_ranking":  ranking,
        "guess_top":      guess_top,
        "confidence":     confidence,
        "top1_correct":   top1_correct,
        "reason":         parsed.get("reason", ""),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--in", dest="in_path", type=Path, default=EVAL_FILE,
    )
    p.add_argument(
        "--out", type=Path,
        default=Path(__file__).parent / "spike_claude_judge_k3_results.jsonl",
    )
    p.add_argument("--n", type=int, default=30, help="Number of K=3 groups")
    p.add_argument("--ratio-min", type=float, default=1.2,
                   help="Min top/median reaction ratio per group")
    p.add_argument("--window-days", type=int, default=60)
    p.add_argument("--max-per-creator", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=23)
    args = p.parse_args()

    rows = [json.loads(l) for l in args.in_path.open()]
    print(f"[k3-spike] loaded {len(rows):,} rows")

    groups = sample_k3_groups(
        rows, n=args.n, ratio_min=args.ratio_min,
        window_days=args.window_days,
        max_per_creator=args.max_per_creator, seed=args.seed,
    )
    print(f"[k3-spike] sampled {len(groups)} K=3 groups "
          f"(top/median ≥{args.ratio_min}× within {args.window_days}d window) "
          f"from {len(set(g[0]['creator_username'].lower() for g in groups))} creators")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_f = args.out.open("w")

    t0 = time.time()
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(judge_group, g): g for g in groups}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            out_f.write(json.dumps(res, default=str) + "\n")
            out_f.flush()
            elapsed = time.time() - t0
            rate = i / elapsed
            eta = (len(groups) - i) / max(rate, 0.001)
            scored = [r for r in results if r.get("top1_correct") is not None]
            ok = sum(1 for r in scored if r["top1_correct"])
            acc = ok / len(scored) if scored else 0.0
            print(f"  [{i:>3}/{len(groups)}]  "
                  f"top1={res.get('guess_top','?')} truth={res.get('truth_top','?')} "
                  f"conf={(res.get('confidence') or '?'):>6} "
                  f"margin={res.get('margin_top_to_mid', 0):.2f}× "
                  f"acc={acc:.3f} "
                  f"({elapsed/60:.1f}min, ETA {eta/60:.1f}min)")
    out_f.close()

    # Summary
    scored = [r for r in results if r.get("top1_correct") is not None]
    n_scored = len(scored)
    top1_ok = sum(1 for r in scored if r["top1_correct"])
    top1_acc = top1_ok / n_scored if n_scored else 0.0

    high_conf = [r for r in scored if r.get("confidence") == "high"]
    high_ok = sum(1 for r in high_conf if r["top1_correct"])
    high_acc = high_ok / len(high_conf) if high_conf else float("nan")

    low_conf = [r for r in scored if r.get("confidence") == "low"]
    low_ok = sum(1 for r in low_conf if r["top1_correct"])
    low_acc = low_ok / len(low_conf) if low_conf else float("nan")

    err = sum(1 for r in results if r.get("top1_correct") is None)

    print(f"\n[k3-spike] DONE in {(time.time()-t0)/60:.1f} min")
    print(f"  scored:                {n_scored}/{len(groups)}  (errors: {err})")
    print(f"  top-1 correct:         {top1_ok}/{n_scored}")
    print(f"  top-1 accuracy:        {top1_acc:.3f}")
    print(f"  random baseline:       0.333")
    print(f"  decision threshold:    0.65 (ship), 0.50 (defer)")
    print()
    print(f"  by confidence:")
    print(f"    high confidence:     {high_ok}/{len(high_conf)} = {high_acc:.3f}  ({len(high_conf)} of {n_scored} = {100*len(high_conf)/max(n_scored,1):.0f}% of calls)")
    print(f"    medium confidence:   {sum(1 for r in scored if r['confidence']=='medium' and r['top1_correct'])}/{sum(1 for r in scored if r['confidence']=='medium')}")
    print(f"    low confidence:      {low_ok}/{len(low_conf)} = {low_acc:.3f}")
    print()
    print(f"  by margin (truth top/median ratio):")
    for lo, hi in [(1.2, 1.5), (1.5, 2.0), (2.0, 5.0), (5.0, 1000)]:
        bucket = [r for r in scored if lo <= r.get("margin_top_to_mid", 0) < hi]
        if not bucket: continue
        ok = sum(1 for r in bucket if r["top1_correct"])
        print(f"    [{lo:.1f}×, {hi:.1f}×): {ok}/{len(bucket)} = {ok/len(bucket):.3f}")


if __name__ == "__main__":
    main()
