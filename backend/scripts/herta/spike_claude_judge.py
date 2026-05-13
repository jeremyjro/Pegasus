"""Spike: can Claude-as-judge predict pairwise reaction order?

Protocol:

  1. Sample N pairs of posts from the same creator. Filter to pairs
     with reactions differing by ≥1.5× (avoids ties / noise).
  2. For each pair, give Claude:
       - Both posts (post_text, posted_at — NOT reactions)
       - Creator's last 14d of OTHER published posts WITH reactions
         (excludes the two posts being judged)
       - Creator's top-3 all-time bangers WITH reactions
  3. Ask Claude to output strictly "A" or "B" — which got more reactions.
  4. Score: pairwise accuracy. Implied per-client Spearman:
       acc=70% → ρ≈0.40
       acc=75% → ρ≈0.50
       acc=80% → ρ≈0.60

Cost: ~$0.20/pair on claude-sonnet-4-5 with the contextual prompt
(~3-4k input tokens + 200 output). N=100 → ~$20.

If acc ≥ 70%: ship Claude-as-judge as the production ranker.
If acc ≤ 60%: drop back to embedding-centroid (Option 2).
60-70%: marginal; investigate further.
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
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        # Override empty exports — the shell sometimes has empty
        # ANTHROPIC_API_KEY exported (claude CLI auth shim), which
        # blocks setdefault from picking up the .env value.
        if not os.environ.get(k):
            os.environ[k] = v

import httpx

URL = os.environ.get("SUPABASE_URL", "").strip()
KEY = os.environ.get("SUPABASE_KEY", "").strip()
if not (URL and KEY):
    sys.exit("error: SUPABASE_URL / SUPABASE_KEY missing")

H = {"apikey": KEY, "Authorization": f"Bearer {KEY}"}

# We invoke Claude via the CLI bridge — same OAuth path Irontomb /
# Aglaea use. Avoids ANTHROPIC_API_KEY entirely. The bridge handles
# concurrency gating + rate-limit retries.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from backend.src.mcp_bridge.claude_cli import cli_single_shot

MODEL = "sonnet"  # CLI accepts "opus" / "sonnet" / "haiku"

EVAL_FILE = Path(__file__).parent / "eval_virio_posts_scored.jsonl"


# ---------------------------------------------------------------------------
# Pair sampling
# ---------------------------------------------------------------------------

def sample_pairs(rows: list[dict], n: int, ratio_min: float = 1.5,
                 max_per_creator: int = 4, seed: int = 17) -> list[tuple[dict, dict]]:
    """Sample N within-creator pairs with ≥ratio_min reaction difference.

    No more than max_per_creator pairs from the same creator (avoids
    skew). Reaction gap filter excludes tie-zone pairs where the
    "ground truth" is noise.
    """
    rng = random.Random(seed)
    by_creator: dict[str, list[dict]] = {}
    for r in rows:
        cu = (r.get("creator_username") or "").lower().strip()
        if not cu: continue
        rx = float(r.get("total_reactions") or 0)
        if rx < 1: continue
        by_creator.setdefault(cu, []).append(r)

    pairs: list[tuple[dict, dict]] = []
    creator_counts: dict[str, int] = {}
    creators = list(by_creator.keys())
    rng.shuffle(creators)

    # Round-robin so we don't exhaust one creator first
    for cu in creators:
        if len(pairs) >= n: break
        posts = by_creator[cu]
        if len(posts) < 2: continue
        # Try to pick max_per_creator pairs from this creator
        attempts = 0
        cap = max_per_creator
        while creator_counts.get(cu, 0) < cap and attempts < 50 and len(pairs) < n:
            attempts += 1
            a, b = rng.sample(posts, 2)
            ra = float(a.get("total_reactions") or 0)
            rb = float(b.get("total_reactions") or 0)
            hi = max(ra, rb); lo = min(ra, rb)
            if hi == 0 or lo == 0: continue
            if hi / max(lo, 1) < ratio_min: continue
            # Random A/B order so positional bias doesn't help Claude
            if rng.random() < 0.5:
                pairs.append((a, b))
            else:
                pairs.append((b, a))
            creator_counts[cu] = creator_counts.get(cu, 0) + 1
    return pairs[:n]


# ---------------------------------------------------------------------------
# Creator-context fetch
# ---------------------------------------------------------------------------

_CTX_CACHE: dict[str, dict] = {}


def fetch_creator_context(handle: str, exclude_urns: set[str]) -> dict:
    """Pull last 14d of other posts WITH reactions + top-3 all-time
    bangers (non-promo, non-reshare). Cached per handle to avoid
    repeated Supabase queries for the same creator across pairs."""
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

    # Filter the cached lists by per-call exclude_urns
    return {
        "recent": [p for p in ctx["recent"] if p.get("provider_urn") not in exclude_urns][:10],
        "top":    [p for p in ctx["top"] if p.get("provider_urn") not in exclude_urns][:3],
    }


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

JUDGE_SYSTEM = """You are predicting which of two LinkedIn posts got more reactions, given context about the creator's recent posting performance and their top-engagement posts.

Output STRICTLY "A" or "B" on the first line, then a brief one-sentence reason.
Do not output anything else. No explanation, no caveat, no preamble.

Format:
A
<reason>

or

B
<reason>"""


def build_user_prompt(post_a: dict, post_b: dict, ctx: dict, handle: str) -> str:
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

    parts.append("\n\n" + "="*60)
    parts.append("\nJUDGE THESE TWO POSTS:\n")
    parts.append(f"\n--- POST A (posted {(post_a.get('posted_at') or '')[:10]}) ---")
    parts.append(post_a.get("post_text") or "")
    parts.append(f"\n--- POST B (posted {(post_b.get('posted_at') or '')[:10]}) ---")
    parts.append(post_b.get("post_text") or "")
    parts.append("\n")
    parts.append("\nWhich post got more reactions? Output A or B (first line), then one sentence why.")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Judge call
# ---------------------------------------------------------------------------

def judge_pair(post_a: dict, post_b: dict) -> dict:
    handle = (post_a.get("creator_username") or "").lower().strip()
    exclude = {post_a.get("provider_urn"), post_b.get("provider_urn")}
    ctx = fetch_creator_context(handle, exclude)
    prompt = build_user_prompt(post_a, post_b, ctx, handle)

    rx_a = float(post_a.get("total_reactions") or 0)
    rx_b = float(post_b.get("total_reactions") or 0)
    truth = "A" if rx_a > rx_b else "B"

    try:
        text = cli_single_shot(
            prompt=prompt,
            system_prompt=JUDGE_SYSTEM,
            model=MODEL,
            max_tokens=200,
            timeout=120,
        ) or ""
        text = text.strip()
        if not text:
            return {
                "handle": handle, "truth": truth, "rx_a": rx_a, "rx_b": rx_b,
                "guess": None, "correct": None, "raw": "",
                "error": "empty CLI response",
            }
    except Exception as exc:
        return {
            "handle": handle, "truth": truth, "rx_a": rx_a, "rx_b": rx_b,
            "guess": None, "correct": None, "raw": "",
            "error": str(exc)[:200],
        }

    # Parse: first line should be "A" or "B"
    first_line = (text.splitlines() or [""])[0].strip().upper()
    guess = first_line if first_line in ("A", "B") else None
    correct = (guess == truth) if guess else None

    return {
        "handle": handle, "truth": truth, "rx_a": rx_a, "rx_b": rx_b,
        "guess": guess, "correct": correct, "raw": text[:300],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--in", dest="in_path", type=Path, default=EVAL_FILE,
        help="Source JSONL with creator_username, total_reactions, post_text, posted_at",
    )
    p.add_argument(
        "--out", type=Path,
        default=Path(__file__).parent / "spike_claude_judge_results.jsonl",
    )
    p.add_argument("--n", type=int, default=100, help="Number of pairs")
    p.add_argument("--ratio-min", type=float, default=1.5,
                   help="Min reaction ratio between A and B (avoids tie noise)")
    p.add_argument("--max-per-creator", type=int, default=4)
    p.add_argument("--workers", type=int, default=6,
                   help="Concurrent API calls (Anthropic rate-limit headroom)")
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()

    rows = [json.loads(l) for l in args.in_path.open()]
    print(f"[spike] loaded {len(rows):,} rows from {args.in_path}")

    pairs = sample_pairs(
        rows, n=args.n, ratio_min=args.ratio_min,
        max_per_creator=args.max_per_creator, seed=args.seed,
    )
    print(f"[spike] sampled {len(pairs)} pairs (≥{args.ratio_min}× reaction gap, "
          f"≤{args.max_per_creator}/creator) from {len(set(p[0]['creator_username'].lower() for p in pairs))} unique creators")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_f = args.out.open("w")

    t0 = time.time()
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(judge_pair, a, b): (a, b) for a, b in pairs}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            out_f.write(json.dumps(res, default=str) + "\n")
            out_f.flush()
            elapsed = time.time() - t0
            rate = i / elapsed
            eta = (len(pairs) - i) / max(rate, 0.001)
            ok = sum(1 for r in results if r.get("correct") is True)
            tot = sum(1 for r in results if r.get("correct") is not None)
            acc = ok / tot if tot else 0.0
            print(f"  [{i:>3}/{len(pairs)}]  guess={res.get('guess')} truth={res.get('truth')} "
                  f"rx={int(res.get('rx_a') or 0):>4}/{int(res.get('rx_b') or 0):>4}  "
                  f"acc={acc:.3f}  ({elapsed/60:.1f}min, ETA {eta/60:.1f}min)")
    out_f.close()

    # Final summary
    ok = sum(1 for r in results if r.get("correct") is True)
    bad = sum(1 for r in results if r.get("correct") is False)
    err = sum(1 for r in results if r.get("correct") is None)
    n_scored = ok + bad
    acc = ok / n_scored if n_scored else 0.0

    print(f"\n[spike] DONE in {(time.time()-t0)/60:.1f} min")
    print(f"  scored:        {n_scored}/{len(pairs)}  (errors/parse-fail: {err})")
    print(f"  correct:       {ok}/{n_scored}")
    print(f"  pairwise_acc:  {acc:.3f}")
    print(f"  random:        0.500")
    print(f"  implied ρ:     "
          f"{'~' + f'{(2*acc - 1):.2f}'} (sin(π·acc - π/2) approx for Spearman of strict orderings)")

    # Per-creator breakdown
    by_creator: dict[str, list[bool]] = {}
    for r in results:
        if r.get("correct") is None: continue
        by_creator.setdefault(r["handle"], []).append(r["correct"])
    print(f"\n[spike] per-creator (n≥3 pairs):")
    for h, ws in sorted(by_creator.items(), key=lambda kv: -len(kv[1])):
        if len(ws) < 3: continue
        a = sum(ws) / len(ws)
        print(f"  @{h:30s}  {sum(ws)}/{len(ws)}  acc={a:.2f}")


if __name__ == "__main__":
    main()
