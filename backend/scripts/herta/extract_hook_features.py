"""Herta v2 hook-feature extractor.

For each post in training_sample.jsonl, computes 3 hook features:

  H_client          : reaction-weighted neighbor score in this creator's
                      own posts. Embed the candidate's hook (first
                      non-empty line, capped 160 chars) → Pinecone v2
                      kNN filtered to creator_username = X → score =
                      Σ similarity_i × log10(reactions_i + 10) /
                      Σ log10(reactions_i + 10)_max.

  H_bank            : same shape, no creator filter — captures whether
                      the hook is structurally close to high-engagement
                      hooks anywhere on LinkedIn (within Pinecone v2
                      coverage, ~241k posts).

  H_shape_penalty   : count of AI-tell shape signals: em-dashes,
                      semicolons, parallel-clause-closer regex
                      ("X is a luxury. Y is a strategy."),
                      "It's not X, it's Y" / "Not X. Not Y." patterns,
                      multi-comma sentences (>= 3 commas in one
                      sentence). Penalty is the raw count; ridge
                      regression decides the weight.

Output: rewrites the input JSONL with the 3 features appended to each
row. Idempotent — running twice overwrites with the same values.

Cost: 1 OpenAI embed call + 2 Pinecone queries per post. ~$0.50 + 30k
queries for the full 10k sample. Should run in ~10-20 minutes
serially. Parallelizes well if needed.
"""

from __future__ import annotations

import os
import sys
import json
import re
import math
import time
import argparse
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY", "").strip()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
if not PINECONE_API_KEY or not OPENAI_API_KEY:
    sys.exit("error: PINECONE_API_KEY / OPENAI_API_KEY missing")

from openai import OpenAI
from pinecone import Pinecone

oai = OpenAI(api_key=OPENAI_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)
PINECONE_INDEX = pc.Index("linkedin-posts")
PINECONE_NS = "v2"


# Hook extraction: first non-empty line of post_text, capped 160 chars
# (matches the LinkedIn pre-fold cutoff). Falls back to the dedicated
# `hook` column when populated.

def extract_hook(row: dict) -> str:
    h = (row.get("hook") or "").strip()
    if h:
        return h[:160]
    body = (row.get("post_text") or "").strip()
    if not body:
        return ""
    first_line = next(
        (ln.strip() for ln in body.splitlines() if ln.strip()), ""
    )
    return first_line[:160]


# Shape penalties: AI-tell regex signals, counted independently.
# Ridge regression picks up the weight; we just emit the raw counts.

_RE_EMDASH = re.compile(r"—|–")  # em-dash + en-dash both count
_RE_SEMICOLON = re.compile(r";")
# "It's not X, it's Y" or "Not X. Not Y. Just Z."
_RE_NOT_X_BUT_Y = re.compile(
    r"\bit'?s?\s+not\s+\w+[^.,]*[,.]\s*it'?s?\s+", re.IGNORECASE,
)
_RE_NOT_NOT_JUST = re.compile(
    r"\bnot\s+\w+[\.\,]\s+not\s+\w+", re.IGNORECASE,
)
# Parallel-clause closers: "X is a luxury. Y is a strategy."
_RE_PARALLEL_COUPLET = re.compile(
    r"\b\w+\s+is\s+a[n]?\s+\w+\.\s+\w+\s+is\s+a[n]?\s+\w+\b",
    re.IGNORECASE,
)
# Multi-comma sentences: split sentences and count commas per
_RE_SENTENCE_SPLIT = re.compile(r"[.!?]+")


def shape_penalty(post_text: str) -> int:
    text = post_text or ""
    n = 0
    n += len(_RE_EMDASH.findall(text))
    n += len(_RE_SEMICOLON.findall(text))
    n += len(_RE_NOT_X_BUT_Y.findall(text))
    n += len(_RE_NOT_NOT_JUST.findall(text))
    n += len(_RE_PARALLEL_COUPLET.findall(text))
    # Multi-comma sentences (≥3 commas in one sentence)
    for sent in _RE_SENTENCE_SPLIT.split(text):
        if sent.count(",") >= 3:
            n += 1
    return n


def embed_hook(hook: str) -> list[float]:
    resp = oai.embeddings.create(input=hook, model="text-embedding-3-small")
    return resp.data[0].embedding


# Exclude promotional / announcement / event / job-posting archetypes
# from the neighbor set. These are corporate-noise post categories that
# don't represent the kind of writing the rubric should pattern-match
# against — e.g. "Excited to announce we raised $50M" lives in a dense
# neighborhood that would otherwise pull every hook similarity score
# toward "your hook is generic LinkedIn content." Confirmed from
# Pinecone metadata that these are existing format_archetype labels.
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


def reaction_weighted_score(
    qvec: list[float],
    *,
    creator_filter: str | None,
    self_urn: str,
    top_k: int = 20,
) -> float:
    """Pinecone kNN with similarity-weighted average engagement —
    i.e. kNN-regression on log10(reactions+10).

    score = Σᵢ (similarityᵢ × log10(reactionsᵢ + 10)) / Σᵢ similarityᵢ

    Reads as: "the similarity-weighted average engagement of your
    nearest neighbors (excluding promotional/announcement/event
    archetypes and the candidate's own URN)." Higher = your hook
    lives in a high-engagement neighborhood. Lower = your hook lives
    in a low-engagement (or generic-filler) neighborhood. Output
    range matches log10(reactions+10): typically 1.0 (10rx-ish) to
    3.5 (3000+ rx), with the median ~1.7 (50rx).

    The previous formula normalized by Σ(log_engagement) instead of
    Σ(similarity), which collapsed to a similarity-weighted average
    of similarities — bounded by max(similarity), independent of
    actual engagement levels. That formula rewarded "generic
    neighborhood" over "high-engagement neighborhood" and ranked
    motivational filler above unique high-performing hooks.
    """
    kwargs = dict(
        vector=qvec,
        top_k=top_k + 10,  # over-pull so archetype + self exclusion have headroom
        namespace=PINECONE_NS,
        include_metadata=True,
        filter={"format_archetype": {"$nin": _EXCLUDED_ARCHETYPES}},
    )
    if creator_filter:
        # Pinecone supports compound filters via $and
        kwargs["filter"] = {
            "$and": [
                {"creator_username":  {"$eq":  creator_filter}},
                {"format_archetype":  {"$nin": _EXCLUDED_ARCHETYPES}},
            ]
        }
    res = PINECONE_INDEX.query(**kwargs)
    matches = res.get("matches", []) or []
    # Exclude self
    matches = [m for m in matches if m.get("id") != self_urn]
    matches = matches[:top_k]
    if not matches:
        return 0.0
    num = 0.0
    den = 0.0
    for m in matches:
        sim = float(m.get("score") or 0.0)
        rx = (m.get("metadata") or {}).get("total_reactions") or 0
        log_eng = math.log10(rx + 10)
        num += sim * log_eng
        den += sim
    return num / den if den > 0 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        default=Path(__file__).parent / "training_sample.jsonl",
    )
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--limit", type=int, default=0, help="dev: only process N")
    p.add_argument("--start", type=int, default=0, help="resume offset")
    args = p.parse_args()

    out_path = args.out or args.in_path

    rows = [json.loads(line) for line in args.in_path.open()]
    print(f"[hook-features] loaded {len(rows):,} rows from {args.in_path}")
    if args.limit:
        rows = rows[args.start:args.start + args.limit]
        print(f"[hook-features] dev slice: rows {args.start}..{args.start + len(rows)}")

    t0 = time.time()
    enriched: list[dict] = []
    for i, row in enumerate(rows):
        urn = row.get("provider_urn", "")
        creator = (row.get("creator_username") or "").strip()
        hook = extract_hook(row)
        body = row.get("post_text") or ""

        if not hook:
            row["H_client"] = 0.0
            row["H_bank"] = 0.0
            row["H_shape_penalty"] = 0
            enriched.append(row)
            continue

        try:
            qvec = embed_hook(hook)
            h_client = reaction_weighted_score(
                qvec,
                creator_filter=creator if creator else None,
                self_urn=urn,
                top_k=args.top_k,
            )
            h_bank = reaction_weighted_score(
                qvec,
                creator_filter=None,
                self_urn=urn,
                top_k=args.top_k,
            )
        except Exception as e:
            print(f"  [{i}] {urn}: feature extraction failed: {e}")
            h_client = 0.0
            h_bank = 0.0

        row["H_client"] = round(h_client, 6)
        row["H_bank"] = round(h_bank, 6)
        row["H_shape_penalty"] = shape_penalty(body)
        enriched.append(row)

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(rows) - i - 1) / rate
            print(
                f"  [{i+1:>5}/{len(rows)}]  "
                f"{rate:.1f} posts/s · ETA {eta/60:.1f} min"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for row in enriched:
            f.write(json.dumps(row, default=str) + "\n")
    print(
        f"[hook-features] wrote {len(enriched):,} rows to {out_path} "
        f"({(time.time() - t0):.1f}s total)"
    )

    # Distribution snapshot
    h_clients = sorted(r.get("H_client", 0) for r in enriched)
    h_banks = sorted(r.get("H_bank", 0) for r in enriched)
    h_shapes = sorted(r.get("H_shape_penalty", 0) for r in enriched)
    n = len(enriched)
    if n:
        def pct(arr, p):
            return arr[int(n * p)] if n else 0
        print(f"[hook-features] H_client p50={pct(h_clients,0.5):.3f} p90={pct(h_clients,0.9):.3f}")
        print(f"[hook-features] H_bank   p50={pct(h_banks,0.5):.3f} p90={pct(h_banks,0.9):.3f}")
        print(f"[hook-features] H_shape  p50={pct(h_shapes,0.5)} p90={pct(h_shapes,0.9)} max={h_shapes[-1]}")


if __name__ == "__main__":
    main()
