"""Herta v2 — run Irontomb + Aglaea on each training post.

Replaces the custom body-scorer pipeline with composite scoring from
the existing production critics. The critics already ingest the
substrate the user asked for:

  Irontomb : client transcripts + client post history + cross-client
             calibration (last 6mo paired draft+published+engagement
             triples). Returns engagement_prediction, would_*
             booleans, anchor reactions.

  Aglaea   : client transcripts + last-6-months post history (voice
             reference). Returns 0-10 comfort score + flagged_spans.

The training pipeline calls both on every sampled post, extracts
numeric features, and writes them into the row. The trainer then
fits a ridge regression on:
  H_client, H_bank,
  irontomb_engagement_prediction, would_stop_scrolling, would_react,
  would_comment, would_share, aglaea_score, aglaea_flagged_count
→ log10(reactions + 10).

Cost: each post ≈ 1 Irontomb (~8 Opus turns) + 1 Aglaea (~4 Opus
turns) ≈ $0.15-0.25. 1.5k posts ≈ $225-375.

Resumable: rows already with `irontomb_engagement_prediction`
populated are skipped.

Critics fall back gracefully when the creator isn't a Virio-roster
client (no transcripts, no calibration block) — they reason from
base priors, which is the noisier-but-still-signal regime that
ridge regression handles fine.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from backend.src.mcp_bridge.claude_cli import (
    simulate_flame_chase_journey_cli,
    aglaea_score_cli,
)


# --- numeric feature extraction from critic outputs ---------------------

# Sentiment lexicons for parsing Irontomb's free-text gestalt + anchor
# reactions. Irontomb's current schema (post-2026-04-23 calibration
# refactor) returns only `reaction` (gestalt string) + `anchors` (list
# of {quote, reaction}). We derive numeric features from these via
# keyword matching. Lexicons mirror Irontomb's own visceral-reaction
# vocabulary (see backend/src/agents/irontomb.py "register" section).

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
    """Net sentiment of a reaction string. -1=negative, 0=neutral, +1=positive."""
    t = (text or "").lower()
    neg = any(term in t for term in _IRONTOMB_NEG)
    pos = any(term in t for term in _IRONTOMB_POS)
    if neg and not pos:
        return -1
    if pos and not neg:
        return 1
    return 0


def extract_irontomb_features(verdict: dict) -> dict:
    """Pull numeric features from Irontomb's actual current output:
    {reaction: gestalt str, anchors: [{quote, reaction}]}.

    The numeric prediction fields documented in irontomb.py header
    (engagement_prediction, would_*) were retired in the 2026-04-23
    calibration cleanup — Irontomb now emits only reader-voice text.
    We derive numeric features via keyword sentiment classification.
    """
    base = {
        "irontomb_anchor_count": 0,
        "irontomb_negative_anchor_count": 0,
        "irontomb_positive_anchor_count": 0,
        "irontomb_gestalt_sentiment": 0,  # -1, 0, +1
    }
    if not isinstance(verdict, dict):
        return {**base, "_irontomb_error": "verdict not a dict"}
    err = verdict.get("_error") or verdict.get("error")
    if err:
        return {**base, "_irontomb_error": str(err)[:200]}

    anchors = verdict.get("anchors") or []
    n_total = 0
    n_neg = 0
    n_pos = 0
    if isinstance(anchors, list):
        for a in anchors:
            if not isinstance(a, dict):
                continue
            n_total += 1
            sentiment = _classify_reaction(a.get("reaction") or "")
            if sentiment < 0:
                n_neg += 1
            elif sentiment > 0:
                n_pos += 1

    gestalt_sentiment = _classify_reaction(verdict.get("reaction") or "")

    return {
        "irontomb_anchor_count":          n_total,
        "irontomb_negative_anchor_count": n_neg,
        "irontomb_positive_anchor_count": n_pos,
        "irontomb_gestalt_sentiment":     gestalt_sentiment,
    }


def extract_aglaea_features(verdict: dict) -> dict:
    if not isinstance(verdict, dict):
        return {"aglaea_score": 5.0, "aglaea_flagged_count": 0,
                "_aglaea_error": "verdict not a dict"}
    err = verdict.get("_error")
    if err:
        return {"aglaea_score": 5.0, "aglaea_flagged_count": 0,
                "_aglaea_error": str(err)[:200]}
    score = verdict.get("score")
    try:
        score_f = float(score) if score is not None else 5.0
    except Exception:
        score_f = 5.0
    flagged = verdict.get("flagged_spans") or []
    return {
        "aglaea_score":         score_f,
        "aglaea_flagged_count": len(flagged) if isinstance(flagged, list) else 0,
    }


# --- main loop ------------------------------------------------------------

def already_scored(row: dict) -> bool:
    # Post-2026-04-23 schema: Irontomb no longer emits
    # `irontomb_engagement_prediction`. The presence of
    # `irontomb_gestalt_sentiment` (always written by
    # extract_irontomb_features) signals a row was processed.
    return (
        "irontomb_gestalt_sentiment" in row
        and row.get("aglaea_score") is not None
        and not row.get("_irontomb_error")
        and not row.get("_aglaea_error")
    )


def score_one(row: dict) -> dict:
    """Critic both critics on one row; returns row enriched with features."""
    creator = (row.get("creator_username") or "").strip()
    body = row.get("post_text") or ""

    # Irontomb. Pass creator_username as the `company` arg — for
    # non-roster creators this falls through to "no transcripts"
    # base-prior mode, which is the right graceful degrade.
    try:
        ir_verdict = simulate_flame_chase_journey_cli(
            company=creator or "unknown",
            draft_text=body,
        )
    except Exception as exc:
        ir_verdict = {"_error": f"runner exception: {exc}"}

    row.update(extract_irontomb_features(ir_verdict))

    # Aglaea — pass company_slug=creator_username; the function
    # internally resolves user_id (None for non-roster creators) and
    # operates company-wide, weaker but still produces a verdict.
    try:
        ag_verdict = aglaea_score_cli(
            user_text=body,
            system_prompt="",  # use default (built into aglaea agent)
        ) if False else None  # See below — call evaluate_client_comfort instead
    except Exception:
        ag_verdict = None

    # aglaea_score_cli is the LOW-LEVEL CLI shim for the MCP tool
    # path; the higher-level entry that handles user resolution +
    # caching + voice-signal building is evaluate_client_comfort.
    from backend.src.agents.aglaea import evaluate_client_comfort
    try:
        ag_verdict = evaluate_client_comfort(
            body,
            company_slug=creator or "unknown",
        )
    except Exception as exc:
        ag_verdict = {"_error": f"runner exception: {exc}"}

    row.update(extract_aglaea_features(ag_verdict))
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        default=Path(__file__).parent / "training_sample_1500.jsonl",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "training_sample_1500_scored.jsonl",
    )
    p.add_argument("--limit", type=int, default=0,
                   help="dev: stop after this many new scores")
    args = p.parse_args()

    if not args.in_path.exists():
        sys.exit(f"input file not found: {args.in_path}")

    rows = [json.loads(line) for line in args.in_path.open()]
    print(f"[critics] loaded {len(rows):,} rows from {args.in_path}")

    # Resumable
    scored_by_urn: dict[str, dict] = {}
    if args.out.exists():
        with args.out.open() as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if already_scored(r):
                        scored_by_urn[r.get("provider_urn", "")] = r
                except Exception:
                    pass
        print(f"[critics] resuming — {len(scored_by_urn):,} already scored")

    pending = [r for r in rows if r.get("provider_urn") not in scored_by_urn]
    if args.limit:
        pending = pending[:args.limit]
    print(f"[critics] {len(pending):,} pending")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_f = args.out.open("a")

    t0 = time.time()
    done = 0
    for row in pending:
        try:
            scored = score_one(row)
        except Exception as exc:
            scored = {**row, "_runner_error": str(exc)[:200]}
        out_f.write(json.dumps(scored, default=str) + "\n")
        out_f.flush()
        done += 1
        ir = scored.get("irontomb_engagement_prediction")
        ag = scored.get("aglaea_score")
        elapsed = time.time() - t0
        rate = done / elapsed
        eta = (len(pending) - done) / max(rate, 0.001)
        print(
            f"  [{done:>4}/{len(pending)}]  "
            f"ir_eng={ir if ir is not None else '?':>6}  "
            f"ag={ag if ag is not None else '?':>4}  "
            f"({elapsed/60:.1f}min, {rate*60:.1f}/min, ETA {eta/60:.0f}min)"
        )

    out_f.close()
    print(f"[critics] done — {done} new scores in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
