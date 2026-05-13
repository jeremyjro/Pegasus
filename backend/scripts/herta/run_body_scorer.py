"""Herta v2 training body-scorer runner.

Loops over training_sample.jsonl and invokes the body scorer CLI
subprocess on each post. Resumable: rows already scored
(``body_score`` field present and non-null) are skipped.

Cost: each call is an Opus subprocess that may run up to 256 cycles.
Expect ~$1-3 per post, ~30-90s latency. 10k posts ≈ $10-30k and
~5-25 hours of wall time serially. Set --workers > 1 to parallelize
(careful — rate limit is per OAuth account).

Usage:
  python3 backend/scripts/herta/run_body_scorer.py \
      --in backend/scripts/herta/training_sample.jsonl \
      --out backend/scripts/herta/training_sample_scored.jsonl \
      --workers 1 --max-turns 256

Auth: requires CLAUDE_CODE_OAUTH_TOKEN_BODY_SCORER env var (the
ianalin123@gmail.com account, isolated from production Stelle).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

# Make the project importable when running this script directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from backend.src.services.herta.body_scorer_cli import run_body_scorer_cli


def score_one(row: dict, max_turns: int, timeout: int) -> dict:
    """Score a single row. Pure-function shape so it can run in a
    process pool. Returns the row with body_score + body_reasoning
    fields added (or _body_error on failure)."""
    out = run_body_scorer_cli(
        post_text=row.get("post_text", ""),
        creator_username=row.get("creator_username", ""),
        target_urn=row.get("provider_urn", ""),
        max_turns=max_turns,
        timeout=timeout,
    )
    if out.get("_error"):
        row["_body_error"] = out["_error"]
        row["body_score"] = None
        row["body_reasoning"] = ""
    else:
        row["body_score"] = out.get("score")
        row["body_reasoning"] = out.get("reasoning") or ""
    row["body_elapsed_s"] = out.get("_elapsed_s")
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        default=Path(__file__).parent / "training_sample.jsonl",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "training_sample_scored.jsonl",
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-turns", type=int, default=256)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--limit", type=int, default=0,
                   help="dev: stop after this many new scores")
    args = p.parse_args()

    if not args.in_path.exists():
        sys.exit(f"input file not found: {args.in_path}")

    rows = [json.loads(line) for line in args.in_path.open()]
    print(f"[runner] loaded {len(rows):,} rows from {args.in_path}")

    # Resumable: load already-scored rows from out file.
    scored_by_urn: dict[str, dict] = {}
    if args.out.exists():
        with args.out.open() as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("body_score") is not None:
                        scored_by_urn[r.get("provider_urn", "")] = r
                except Exception:
                    pass
        print(f"[runner] resuming — {len(scored_by_urn):,} already scored")

    pending = [r for r in rows if r.get("provider_urn") not in scored_by_urn]
    if args.limit:
        pending = pending[:args.limit]
    print(f"[runner] {len(pending):,} pending body scores "
          f"(workers={args.workers}, max_turns={args.max_turns})")

    # Open out file in append mode so partial progress is durable
    # across crashes.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_f = args.out.open("a")

    t0 = time.time()
    done = 0
    if args.workers <= 1:
        for row in pending:
            try:
                scored = score_one(row, args.max_turns, args.timeout)
            except Exception as exc:
                row["_body_error"] = f"runner exception: {exc}"
                row["body_score"] = None
                scored = row
            out_f.write(json.dumps(scored, default=str) + "\n")
            out_f.flush()
            done += 1
            if scored.get("body_score") is not None:
                tag = f"score={scored['body_score']:.1f}"
            else:
                tag = f"FAIL: {scored.get('_body_error', '?')[:60]}"
            elapsed = time.time() - t0
            rate = done / elapsed
            eta = (len(pending) - done) / max(rate, 0.001)
            print(
                f"  [{done:>4}/{len(pending)}]  {tag}  "
                f"({elapsed/60:.1f}min, {rate*60:.1f}/min, ETA {eta/60:.0f}min)"
            )
    else:
        # Process-pool: each worker spawns its own claude subprocess so
        # we don't share state. Watch out for OAuth rate limits — they
        # are per-account, so >5-10 workers will likely throttle.
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(score_one, row, args.max_turns, args.timeout): row
                for row in pending
            }
            for fut in as_completed(futures):
                row = futures[fut]
                try:
                    scored = fut.result()
                except Exception as exc:
                    row["_body_error"] = f"worker exception: {exc}"
                    row["body_score"] = None
                    scored = row
                out_f.write(json.dumps(scored, default=str) + "\n")
                out_f.flush()
                done += 1
                if scored.get("body_score") is not None:
                    tag = f"score={scored['body_score']:.1f}"
                else:
                    tag = f"FAIL: {scored.get('_body_error', '?')[:60]}"
                elapsed = time.time() - t0
                rate = done / elapsed
                eta = (len(pending) - done) / max(rate, 0.001)
                print(
                    f"  [{done:>4}/{len(pending)}]  {tag}  "
                    f"({elapsed/60:.1f}min, {rate*60:.1f}/min, ETA {eta/60:.0f}min)"
                )

    out_f.close()
    print(f"[runner] done — {done} new scores in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
