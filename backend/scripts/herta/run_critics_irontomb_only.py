"""Re-run Irontomb on an already-scored eval file, preserving the
existing Aglaea + hook features.

Used after an Irontomb prompt/code change to re-eval the rubric
without re-paying the Aglaea half (which is unaffected). Reads
the input file, strips ``irontomb_*`` fields from each row, calls
``simulate_flame_chase_journey_cli`` fresh, writes the merged row
to the output file. Resumable via the ``irontomb_gestalt_sentiment``
presence check.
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

from backend.src.mcp_bridge.claude_cli import simulate_flame_chase_journey_cli
from backend.scripts.herta.run_critics import extract_irontomb_features


_IRONTOMB_FIELDS = (
    "irontomb_anchor_count",
    "irontomb_negative_anchor_count",
    "irontomb_positive_anchor_count",
    "irontomb_gestalt_sentiment",
    "_irontomb_error",
)


def strip_irontomb(row: dict) -> dict:
    out = {k: v for k, v in row.items() if k not in _IRONTOMB_FIELDS}
    return out


def score_one(row: dict) -> dict:
    """Re-run Irontomb only; keep existing aglaea + hook features."""
    creator = (row.get("creator_username") or "").strip() or "unknown"
    body = row.get("post_text") or ""
    try:
        verdict = simulate_flame_chase_journey_cli(company=creator, draft_text=body)
    except Exception as exc:
        verdict = {"_error": f"runner exception: {exc}"}
    return {**strip_irontomb(row), **extract_irontomb_features(verdict)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        default=Path(__file__).parent / "eval_v_minus_1_cap10_scored.jsonl",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "eval_v_minus_1_cap10_rescored.jsonl",
    )
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    rows = [json.loads(line) for line in args.in_path.open()]
    print(f"[irontomb-rerun] loaded {len(rows):,} rows from {args.in_path}")

    # Resumable
    done_urns: set[str] = set()
    if args.out.exists():
        with args.out.open() as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if "irontomb_gestalt_sentiment" in r and not r.get("_irontomb_error"):
                        done_urns.add(r.get("provider_urn", ""))
                except Exception:
                    pass
        print(f"[irontomb-rerun] resuming — {len(done_urns):,} already re-scored")

    pending = [r for r in rows if r.get("provider_urn") not in done_urns]
    if args.limit:
        pending = pending[:args.limit]
    print(f"[irontomb-rerun] {len(pending):,} pending")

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
        gs = scored.get("irontomb_gestalt_sentiment")
        ac = scored.get("irontomb_anchor_count")
        elapsed = time.time() - t0
        rate = done / elapsed
        eta = (len(pending) - done) / max(rate, 0.001)
        print(
            f"  [{done:>4}/{len(pending)}]  "
            f"gs={gs if gs is not None else '?':>3}  "
            f"anchors={ac if ac is not None else '?':>2}  "
            f"({elapsed/60:.1f}min, {rate*60:.1f}/min, ETA {eta/60:.0f}min)"
        )

    out_f.close()
    print(f"[irontomb-rerun] done — {done} new in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
