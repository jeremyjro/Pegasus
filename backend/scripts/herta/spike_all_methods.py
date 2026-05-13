"""All-methods bake-off on the same K=3 groups.

Runs three orthogonal scoring approaches on the same 100 K=3 groups,
then computes top-1 precision for each method individually and for
every two- and three-way composite (simple mean of normalized scores).

Methods:

  1. DIRECT K=3            — single Claude call ranks all 3 posts.
                            Baseline (= what the previous spike measured).

  2. TOURNAMENT            — 3 pairwise Claude calls per group.
                            Aggregate wins → continuous score per post.
                            Math: if pairwise is independent and 75%
                            accurate, top-1 should land near 85%.

  3. TOP-QUARTILE-CENTROID — Pure embedding math, no Claude call.
                            For each creator, embed top-quartile and
                            bottom-quartile posts (last 90d). Score =
                            cos(post, top_centroid) − cos(post, bot_centroid).

We also ask Claude for a 1-10 confidence on every pairwise call, so we
can compute a "confidence-gated tournament" composite for free.

Output: spike_all_methods_results.jsonl with per-group:
  {
    truth_top, truth_ranked, rxs, margin,
    direct_k3:  {ranking, top1_correct},
    tournament: {scores: {A, B, C}, top1_correct, mean_confidence},
    top_quartile: {scores: {A, B, C}, top1_correct},
    composites: {tournament+top_quartile, all3, ...}
  }

Cost: ~400 Claude CLI calls + 300 OpenAI embeds + Pinecone-free.
~60-80 min @ workers=4. ~$0 (CLI/OAuth) + ~$0.10 (embeds).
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
OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
if not (URL and KEY and OPENAI_KEY):
    sys.exit("error: SUPABASE_URL / SUPABASE_KEY / OPENAI_API_KEY missing")

H = {"apikey": KEY, "Authorization": f"Bearer {KEY}"}

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from backend.src.mcp_bridge.claude_cli import cli_single_shot

from openai import OpenAI
oai = OpenAI(api_key=OPENAI_KEY)

MODEL = "sonnet"
EVAL_FILE = Path(__file__).parent / "eval_virio_posts_scored.jsonl"


# ---------------------------------------------------------------------------
# Sampling — same shape as the K=3 spike so results are comparable
# ---------------------------------------------------------------------------

def sample_k3_groups(rows: list[dict], n: int, ratio_min: float = 1.2,
                     window_days: int = 60, max_per_creator: int = 5,
                     seed: int = 23) -> list[list[dict]]:
    rng = random.Random(seed)
    by_creator: dict[str, list[dict]] = {}
    for r in rows:
        cu = (r.get("creator_username") or "").lower().strip()
        if not cu or not r.get("posted_at"): continue
        by_creator.setdefault(cu, []).append(r)

    def parse_date(s: str):
        try: return datetime.fromisoformat(s.replace("Z", "+00:00"))
        except: return None

    creators = [c for c in by_creator if len(by_creator[c]) >= 5]
    rng.shuffle(creators)

    groups: list[list[dict]] = []
    creator_counts: dict[str, int] = {}
    for cu in creators:
        if len(groups) >= n: break
        posts = by_creator[cu][:]
        rng.shuffle(posts)
        attempts = 0
        while creator_counts.get(cu, 0) < max_per_creator and attempts < 50 and len(groups) < n:
            attempts += 1
            sample = rng.sample(posts, 3)
            dates = [parse_date(p.get("posted_at") or "") for p in sample]
            if not all(dates): continue
            if (max(dates) - min(dates)).days > window_days: continue
            rxs = sorted([float(p.get("total_reactions") or 0) for p in sample], reverse=True)
            if rxs[0] == 0: continue
            if rxs[0] / max(rxs[1], 1) < ratio_min: continue
            groups.append(sample)
            creator_counts[cu] = creator_counts.get(cu, 0) + 1
    return groups[:n]


# ---------------------------------------------------------------------------
# Creator-context fetch (cached)
# ---------------------------------------------------------------------------

_CTX_CACHE: dict[str, dict] = {}

def fetch_creator_context(handle: str) -> dict:
    if handle in _CTX_CACHE:
        return _CTX_CACHE[handle]
    since14 = (datetime.now(timezone.utc) - timedelta(days=14)).isoformat()
    since90 = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()

    def _get(params):
        try:
            r = httpx.get(f"{URL}/rest/v1/linkedin_posts",
                params=params, headers=H, timeout=30.0)
            return r.json() or []
        except Exception:
            return []

    base = {
        "select": "provider_urn,post_text,total_reactions,posted_at",
        "creator_username":  f"eq.{handle}",
        "or":                "(is_company_post.is.null,is_company_post.eq.false)",
        "reshared_post_urn": "is.null",
        "post_text":         "not.is.null",
        "total_reactions":   "not.is.null",
    }

    recent = _get({**base, "posted_at": f"gte.{since14}", "order": "posted_at.desc", "limit": "30"})
    top    = _get({**base, "order": "total_reactions.desc", "limit": "5"})
    ninety = _get({**base, "posted_at": f"gte.{since90}", "order": "posted_at.desc", "limit": "200"})

    ctx = {"recent": recent, "top": top, "ninety": ninety}
    _CTX_CACHE[handle] = ctx
    return ctx


# ---------------------------------------------------------------------------
# Method 1: Direct K=3 ranking (single Claude call)
# ---------------------------------------------------------------------------

DIRECT_SYSTEM = """You are predicting which of three LinkedIn posts will get the most reactions.

Output STRICTLY JSON: {"ranking": ["B","A","C"], "confidence": 1-10, "reason": "<one sentence>"}

ranking is highest-reactions to lowest. confidence 1-10 on the top pick. Reason: one sentence.
No preamble, no markdown fences. JSON only."""


def _build_context_block(ctx: dict, exclude: set[str]) -> str:
    parts = []
    top = [p for p in ctx.get("top", []) if p.get("provider_urn") not in exclude][:3]
    rec = [p for p in ctx.get("recent", []) if p.get("provider_urn") not in exclude][:8]
    if top:
        parts.append("CREATOR'S TOP POSTS (all-time):")
        for p in top:
            parts.append(f"  [{p.get('total_reactions')} rx, {(p.get('posted_at') or '')[:10]}] {(p.get('post_text') or '')[:500]}")
    if rec:
        parts.append("\nCREATOR'S RECENT POSTS (last 14d, with reactions):")
        for p in rec:
            parts.append(f"  [{p.get('total_reactions')} rx, {(p.get('posted_at') or '')[:10]}] {(p.get('post_text') or '')[:500]}")
    return "\n".join(parts)


def _parse_json_response(text: str) -> dict | None:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"): text = text[4:]
    s = text.find("{"); e = text.rfind("}")
    if s < 0 or e < 0 or e < s: return None
    try: return json.loads(text[s:e+1])
    except: return None


def direct_k3(group: list[dict], handle: str, ctx: dict) -> dict:
    exclude = {p.get("provider_urn") for p in group}
    ctx_block = _build_context_block(ctx, exclude)
    prompt = (
        f"CREATOR: @{handle}\n\n{ctx_block}\n\n"
        + "=" * 60 + "\nRANK THESE THREE POSTS:\n"
    )
    for label, post in zip("ABC", group):
        prompt += f"\n--- POST {label} ---\n{(post.get('post_text') or '')}\n"
    prompt += "\nWhich gets the most reactions? Output JSON."

    text = cli_single_shot(prompt=prompt, system_prompt=DIRECT_SYSTEM,
                          model=MODEL, max_tokens=300, timeout=120) or ""
    parsed = _parse_json_response(text)
    if not parsed:
        return {"top1_label": None, "ranking": None, "confidence": None, "raw": text[:200]}
    ranking = parsed.get("ranking") or []
    return {
        "top1_label": (ranking[0] if ranking else None),
        "ranking": ranking,
        "confidence": parsed.get("confidence"),
        "reason": parsed.get("reason", "")[:200],
    }


# ---------------------------------------------------------------------------
# Method 2: Tournament pairwise → aggregate wins
# ---------------------------------------------------------------------------

PAIRWISE_SYSTEM = """You are predicting which of two LinkedIn posts got more reactions, given creator context.

Output STRICTLY JSON: {"winner": "A"|"B", "confidence": 1-10, "reason": "<one sentence>"}

confidence 1-10 on your pick. No preamble, no markdown fences. JSON only."""


def pairwise(post_a: dict, post_b: dict, handle: str, ctx: dict) -> dict:
    exclude = {post_a.get("provider_urn"), post_b.get("provider_urn")}
    ctx_block = _build_context_block(ctx, exclude)
    prompt = (
        f"CREATOR: @{handle}\n\n{ctx_block}\n\n"
        + "=" * 60 + "\nJUDGE THESE TWO POSTS:\n"
        + f"\n--- POST A ---\n{post_a.get('post_text') or ''}\n"
        + f"\n--- POST B ---\n{post_b.get('post_text') or ''}\n"
        + "\nWhich got more reactions? Output JSON."
    )
    text = cli_single_shot(prompt=prompt, system_prompt=PAIRWISE_SYSTEM,
                          model=MODEL, max_tokens=200, timeout=120) or ""
    parsed = _parse_json_response(text)
    if not parsed:
        return {"winner": None, "confidence": None}
    w = (parsed.get("winner") or "").upper()
    if w not in ("A", "B"):
        return {"winner": None, "confidence": None}
    return {"winner": w, "confidence": parsed.get("confidence")}


def tournament(group: list[dict], handle: str, ctx: dict) -> dict:
    """Run all 3 pairwise comparisons in parallel. Aggregate wins."""
    pairs = [(0, 1), (0, 2), (1, 2)]
    label = "ABC"
    wins = {l: 0 for l in label}
    confs: list[int] = []

    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(pairwise, group[i], group[j], handle, ctx): (i, j) for i, j in pairs}
        for fut in as_completed(futs):
            i, j = futs[fut]
            res = fut.result()
            w = res.get("winner")
            if w == "A":
                wins[label[i]] += 1
            elif w == "B":
                wins[label[j]] += 1
            c = res.get("confidence")
            if isinstance(c, (int, float)):
                confs.append(int(c))
    # tie-break: random — but with K=3 and 3 comparisons, ties are rare
    top = max(wins, key=lambda l: wins[l])
    return {
        "top1_label": top,
        "wins": wins,
        "scores": {l: wins[l] / 2.0 for l in label},  # normalize 0..1
        "mean_confidence": sum(confs) / len(confs) if confs else None,
        "n_pairwise": len(confs),
    }


# ---------------------------------------------------------------------------
# Method 3: Top-quartile centroid (no Claude call)
# ---------------------------------------------------------------------------

_EMBED_CACHE: dict[str, list[float]] = {}


def embed(text: str) -> list[float] | None:
    if not text: return None
    key = text[:8000]
    if key in _EMBED_CACHE:
        return _EMBED_CACHE[key]
    try:
        resp = oai.embeddings.create(input=key, model="text-embedding-3-small")
        v = resp.data[0].embedding
        _EMBED_CACHE[key] = v
        return v
    except Exception:
        return None


def cosine(a: list[float], b: list[float]) -> float:
    import math
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0: return 0.0
    return dot / (na * nb)


def _centroid(vectors: list[list[float]]) -> list[float] | None:
    if not vectors: return None
    n = len(vectors)
    return [sum(v[i] for v in vectors) / n for i in range(len(vectors[0]))]


_CENTROID_CACHE: dict[str, dict] = {}


def get_creator_centroids(handle: str, ctx: dict, exclude: set[str]) -> dict:
    """Per-creator top/bottom-quartile centroids over last 90d, excluding
    the posts we're scoring."""
    cache_key = (handle, frozenset(exclude))
    # Cache without exclude — exclude affects which posts contribute, but
    # for n=3 excludes the change is small. Recompute each time, cheap.
    posts = [p for p in ctx.get("ninety", []) if p.get("provider_urn") not in exclude]
    if len(posts) < 6: return {"top": None, "bot": None}
    posts.sort(key=lambda p: float(p.get("total_reactions") or 0), reverse=True)
    q = max(2, len(posts) // 4)
    top_posts = posts[:q]
    bot_posts = posts[-q:]
    top_vecs = [v for v in (embed(p.get("post_text") or "") for p in top_posts) if v]
    bot_vecs = [v for v in (embed(p.get("post_text") or "") for p in bot_posts) if v]
    return {"top": _centroid(top_vecs), "bot": _centroid(bot_vecs)}


def top_quartile_centroid(group: list[dict], handle: str, ctx: dict) -> dict:
    exclude = {p.get("provider_urn") for p in group}
    centroids = get_creator_centroids(handle, ctx, exclude)
    top_c = centroids["top"]; bot_c = centroids["bot"]
    if not top_c or not bot_c:
        return {"top1_label": None, "scores": None, "_error": "insufficient creator history"}
    scores = {}
    for label, post in zip("ABC", group):
        v = embed(post.get("post_text") or "")
        if not v:
            scores[label] = None
            continue
        scores[label] = cosine(v, top_c) - cosine(v, bot_c)
    if any(s is None for s in scores.values()):
        return {"top1_label": None, "scores": scores, "_error": "embed failure"}
    top1 = max(scores, key=lambda l: scores[l])
    return {"top1_label": top1, "scores": scores}


# ---------------------------------------------------------------------------
# Per-group runner
# ---------------------------------------------------------------------------

def run_one_group(group: list[dict]) -> dict:
    handle = (group[0].get("creator_username") or "").lower().strip()
    ctx = fetch_creator_context(handle)

    rxs = [(label, float(p.get("total_reactions") or 0))
           for label, p in zip("ABC", group)]
    truth_top = max(rxs, key=lambda x: x[1])[0]
    rxs_sorted = sorted([r for _, r in rxs], reverse=True)
    margin = rxs_sorted[0] / max(rxs_sorted[1], 1)

    methods = {}

    # Run direct K=3 + tournament + top-quartile in parallel
    with ThreadPoolExecutor(max_workers=3) as ex:
        f_direct = ex.submit(direct_k3, group, handle, ctx)
        f_tour   = ex.submit(tournament, group, handle, ctx)
        f_tqc    = ex.submit(top_quartile_centroid, group, handle, ctx)
        methods["direct_k3"]    = f_direct.result()
        methods["tournament"]   = f_tour.result()
        methods["top_quartile"] = f_tqc.result()

    # Composites — equal-weight average of normalized scores
    composites: dict[str, dict] = {}

    def normalize_scores(scores: dict | None) -> dict | None:
        if not scores: return None
        vals = [v for v in scores.values() if v is not None]
        if not vals: return None
        lo, hi = min(vals), max(vals)
        if hi == lo:
            return {k: 0.5 for k in scores}
        return {k: (v - lo) / (hi - lo) if v is not None else None for k, v in scores.items()}

    tour_n = normalize_scores(methods["tournament"].get("scores"))
    tqc_n  = normalize_scores(methods["top_quartile"].get("scores"))

    def composite_top1(*norms) -> str | None:
        norms = [n for n in norms if n]
        if not norms: return None
        avg = {l: sum(n.get(l, 0) for n in norms) / len(norms) for l in "ABC"}
        return max(avg, key=lambda l: avg[l])

    composites["tournament+top_quartile"] = {"top1_label": composite_top1(tour_n, tqc_n)}
    direct_label = methods["direct_k3"].get("top1_label")
    if direct_label:
        # one-hot direct as a third score for blending
        direct_n = {"A": 0, "B": 0, "C": 0}
        direct_n[direct_label] = 1
        composites["direct+tournament"]            = {"top1_label": composite_top1(direct_n, tour_n)}
        composites["direct+top_quartile"]          = {"top1_label": composite_top1(direct_n, tqc_n)}
        composites["direct+tournament+top_quartile"] = {"top1_label": composite_top1(direct_n, tour_n, tqc_n)}

    # Score correctness
    def correct(label: str | None) -> bool | None:
        if label not in ("A", "B", "C"): return None
        return label == truth_top

    for m in methods.values():
        m["top1_correct"] = correct(m.get("top1_label"))
    for c in composites.values():
        c["top1_correct"] = correct(c.get("top1_label"))

    return {
        "handle":       handle,
        "truth_top":    truth_top,
        "rxs":          rxs,
        "margin":       margin,
        "methods":      methods,
        "composites":   composites,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_path", type=Path, default=EVAL_FILE)
    p.add_argument("--out", type=Path,
                   default=Path(__file__).parent / "spike_all_methods_results.jsonl")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--ratio-min", type=float, default=1.2)
    p.add_argument("--window-days", type=int, default=60)
    p.add_argument("--max-per-creator", type=int, default=5)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=23)
    args = p.parse_args()

    rows = [json.loads(l) for l in args.in_path.open()]
    print(f"[bake-off] loaded {len(rows):,} rows")
    groups = sample_k3_groups(rows, n=args.n, ratio_min=args.ratio_min,
                              window_days=args.window_days,
                              max_per_creator=args.max_per_creator, seed=args.seed)
    print(f"[bake-off] sampled {len(groups)} K=3 groups (top/median ≥{args.ratio_min}× "
          f"within {args.window_days}d) from {len(set(g[0]['creator_username'].lower() for g in groups))} creators")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_f = args.out.open("w")

    t0 = time.time()
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one_group, g): i for i, g in enumerate(groups)}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                res = fut.result()
            except Exception as exc:
                res = {"_error": str(exc)[:200]}
            results.append(res)
            out_f.write(json.dumps(res, default=str) + "\n")
            out_f.flush()
            elapsed = time.time() - t0
            rate = i / elapsed
            eta = (len(groups) - i) / max(rate, 0.001)

            # Live aggregate
            def _acc(getter):
                ok = sum(1 for r in results if getter(r) is True)
                tot = sum(1 for r in results if getter(r) is not None)
                return f"{ok}/{tot}={ok/tot:.2f}" if tot else "n/a"

            d_acc = _acc(lambda r: r.get("methods", {}).get("direct_k3", {}).get("top1_correct"))
            t_acc = _acc(lambda r: r.get("methods", {}).get("tournament", {}).get("top1_correct"))
            q_acc = _acc(lambda r: r.get("methods", {}).get("top_quartile", {}).get("top1_correct"))
            c_acc = _acc(lambda r: r.get("composites", {}).get("direct+tournament+top_quartile", {}).get("top1_correct"))

            print(f"  [{i:>3}/{len(groups)}]  direct={d_acc}  tour={t_acc}  tqc={q_acc}  "
                  f"comp={c_acc}  ({elapsed/60:.1f}min, ETA {eta/60:.1f}min)")
    out_f.close()

    # Final summary
    print(f"\n[bake-off] DONE in {(time.time()-t0)/60:.1f} min\n")

    def _stats(getter, label):
        ok = sum(1 for r in results if getter(r) is True)
        tot = sum(1 for r in results if getter(r) is not None)
        if tot == 0:
            print(f"  {label:38s}  no scored")
            return
        acc = ok / tot
        print(f"  {label:38s}  {ok}/{tot} = {acc:.3f}")

    print("METHODS:")
    _stats(lambda r: r.get("methods", {}).get("direct_k3", {}).get("top1_correct"),
           "direct_k3 (single Claude call)")
    _stats(lambda r: r.get("methods", {}).get("tournament", {}).get("top1_correct"),
           "tournament (3 pairwise calls)")
    _stats(lambda r: r.get("methods", {}).get("top_quartile", {}).get("top1_correct"),
           "top_quartile_centroid (embed only)")

    print("\nCOMPOSITES:")
    for k in [
        "tournament+top_quartile",
        "direct+tournament",
        "direct+top_quartile",
        "direct+tournament+top_quartile",
    ]:
        _stats(lambda r, _k=k: r.get("composites", {}).get(_k, {}).get("top1_correct"), k)

    # Confidence-gated tournament: keep only groups with mean_confidence ≥ X
    print("\nCONFIDENCE-GATED TOURNAMENT (subset by avg pairwise confidence):")
    for thr in (5, 6, 7, 8, 9):
        sub = [r for r in results
               if (r.get("methods", {}).get("tournament", {}).get("mean_confidence") or 0) >= thr]
        ok = sum(1 for r in sub
                 if r.get("methods", {}).get("tournament", {}).get("top1_correct") is True)
        tot = sum(1 for r in sub
                  if r.get("methods", {}).get("tournament", {}).get("top1_correct") is not None)
        if tot:
            print(f"  conf ≥ {thr}:                     "
                  f"{ok}/{tot} = {ok/tot:.3f}  ({100*tot/len(results):.0f}% of calls)")

    # Margin-stratified for the best method
    print("\nMARGIN STRATIFICATION (tournament):")
    for lo, hi in [(1.2, 1.5), (1.5, 2.0), (2.0, 5.0), (5.0, 1000)]:
        bucket = [r for r in results if lo <= (r.get("margin") or 0) < hi]
        ok = sum(1 for r in bucket
                 if r.get("methods", {}).get("tournament", {}).get("top1_correct") is True)
        tot = sum(1 for r in bucket
                  if r.get("methods", {}).get("tournament", {}).get("top1_correct") is not None)
        if tot:
            print(f"  [{lo:.1f}×, {hi:.1f}×):              "
                  f"{ok}/{tot} = {ok/tot:.3f}")


if __name__ == "__main__":
    main()
