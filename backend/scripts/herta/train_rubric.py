"""Herta v2 ridge regression trainer.

Fits learned weights for the composite rubric on the
``training_sample_scored.jsonl`` produced by ``run_body_scorer.py``.

Features (per post):
  - H_client          (hook reaction-weighted neighbor score in client)
  - H_bank            (same shape, full LinkedIn bank)
  - H_shape_penalty   (count of AI-tell shape signals in the body)
  - body_score        (Opus subprocess scored 0..∞, anchored ~100)

Target: log10(total_reactions + 10)

Why ridge (not OLS): the 4 features are correlated (high body score
also tends to mean strong hook → both H_* features higher) and we
want the regression to spread weight rather than collapsing onto
one feature. Small held-out sample size also wants regularization.

Validation: 5-fold CV partitioned BY CREATOR (not by post). A
random by-post split would let the model memorize each creator's
baseline; by-creator hold-out tests whether features generalize to
unseen voices.

Output:
  - backend/scripts/herta/herta_v2_weights.json
    {
      "intercept": float,
      "weights": {"H_client":..,"H_bank":..,"H_shape_penalty":..,"body_score":..},
      "cv_metrics": {"r2": ..., "spearman": ..., "rmse": ...},
      "n_train": int, "n_creators": int,
      "fitted_at": iso8601
    }
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from datetime import datetime, timezone

import numpy as np


FEATURE_KEYS = [
    # Hook objective features (hook semantic-NN, reaction-weighted)
    "H_client",
    "H_bank",
    "H_shape_penalty",
    # Body subjective features extracted from Irontomb + Aglaea
    # outputs on the training post. Irontomb features are derived
    # from its actual current schema (gestalt reaction + anchor list)
    # via keyword sentiment classification — see
    # backend/scripts/herta/run_critics.py::_classify_reaction.
    "irontomb_anchor_count",
    "irontomb_negative_anchor_count",
    "irontomb_positive_anchor_count",
    "irontomb_gestalt_sentiment",
    "aglaea_score",
    "aglaea_flagged_count",
]


def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rows = []
    skipped = 0
    for line in path.open():
        try:
            r = json.loads(line)
        except Exception:
            skipped += 1
            continue
        if r.get("body_score") is None:
            skipped += 1
            continue
        if any(r.get(k) is None for k in FEATURE_KEYS):
            skipped += 1
            continue
        if r.get("total_reactions") is None:
            skipped += 1
            continue
        rows.append(r)
    print(f"[trainer] loaded {len(rows):,} rows ({skipped} skipped)")
    if not rows:
        sys.exit("no usable rows")
    X = np.array(
        [[float(r[k]) for k in FEATURE_KEYS] for r in rows],
        dtype=float,
    )
    y = np.array(
        [math.log10(float(r["total_reactions"]) + 10) for r in rows],
        dtype=float,
    )
    creators = [r.get("creator_username") or "" for r in rows]
    return X, y, creators


def standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma == 0] = 1.0  # avoid div-by-zero on dead features
    Xs = (X - mu) / sigma
    return Xs, mu, sigma


def ridge_fit(Xs: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Closed-form ridge with intercept (centered y)."""
    y_mean = y.mean()
    yc = y - y_mean
    n_features = Xs.shape[1]
    A = Xs.T @ Xs + alpha * np.eye(n_features)
    b = Xs.T @ yc
    w = np.linalg.solve(A, b)
    return w, y_mean


def ridge_predict(Xs: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return Xs @ w + b


def by_creator_kfold(creators: list[str], k: int, seed: int = 42) -> list[np.ndarray]:
    """Return k array-of-row-indices for hold-out folds, partitioned
    by creator (so all rows of a given creator are in the same fold)."""
    rng = np.random.default_rng(seed)
    unique = sorted(set(creators))
    rng.shuffle(unique)
    creator_fold = {c: i % k for i, c in enumerate(unique)}
    folds: list[list[int]] = [[] for _ in range(k)]
    for i, c in enumerate(creators):
        folds[creator_fold[c]].append(i)
    return [np.array(f, dtype=int) for f in folds]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation, computed without scipy."""
    if len(x) < 2:
        return 0.0
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    den = math.sqrt((rx_c**2).sum() * (ry_c**2).sum())
    return float((rx_c * ry_c).sum() / den) if den > 0 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        default=Path(__file__).parent / "training_sample_scored.jsonl",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "herta_v2_weights.json",
    )
    p.add_argument("--alpha", type=float, default=1.0,
                   help="ridge L2 regularization strength")
    p.add_argument("--k", type=int, default=5, help="CV folds")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    X, y, creators = load_dataset(args.in_path)
    print(f"[trainer] features: {FEATURE_KEYS}, target: log10(reactions+10)")

    Xs, mu, sigma = standardize(X)

    # By-creator k-fold CV
    folds = by_creator_kfold(creators, args.k, seed=args.seed)
    print(f"[trainer] creator-aware {args.k}-fold CV "
          f"({len(set(creators))} unique creators)")

    fold_metrics = []
    for i, val_idx in enumerate(folds):
        train_idx = np.concatenate([f for j, f in enumerate(folds) if j != i])
        w, b = ridge_fit(Xs[train_idx], y[train_idx], args.alpha)
        y_pred = ridge_predict(Xs[val_idx], w, b)
        y_true = y[val_idx]
        ss_res = ((y_true - y_pred) ** 2).sum()
        ss_tot = ((y_true - y_true.mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        rmse = math.sqrt(((y_true - y_pred) ** 2).mean())
        sp = spearman(y_pred, y_true)
        fold_metrics.append({"fold": i, "r2": r2, "rmse": rmse, "spearman": sp,
                              "n_val": len(val_idx)})
        print(f"  fold {i+1}: r2={r2:+.3f}  rmse={rmse:.3f}  "
              f"spearman={sp:+.3f}  n_val={len(val_idx)}")

    cv_r2 = float(np.mean([m["r2"] for m in fold_metrics]))
    cv_rmse = float(np.mean([m["rmse"] for m in fold_metrics]))
    cv_sp = float(np.mean([m["spearman"] for m in fold_metrics]))
    print(f"[trainer] CV mean: r2={cv_r2:+.3f}  rmse={cv_rmse:.3f}  spearman={cv_sp:+.3f}")

    # Final fit on full data
    w, b = ridge_fit(Xs, y, args.alpha)
    # Convert standardized weights back to original-scale coefficients
    # so the deployed scorer doesn't need to re-standardize at inference
    # time:
    #   pred = b + sum_j w_j * (x_j - mu_j) / sigma_j
    #        = (b - sum_j w_j * mu_j / sigma_j) + sum_j (w_j / sigma_j) * x_j
    raw_w = w / sigma
    raw_b = b - float((w * mu / sigma).sum())

    weights = {k: float(v) for k, v in zip(FEATURE_KEYS, raw_w)}
    out_obj = {
        "intercept": raw_b,
        "weights":   weights,
        "feature_keys": FEATURE_KEYS,
        "alpha": args.alpha,
        "n_train": int(X.shape[0]),
        "n_creators": int(len(set(creators))),
        "cv_metrics": {
            "r2": cv_r2, "rmse": cv_rmse, "spearman": cv_sp,
            "fold_r2": [m["r2"] for m in fold_metrics],
        },
        "feature_means": {k: float(v) for k, v in zip(FEATURE_KEYS, mu)},
        "feature_stds":  {k: float(v) for k, v in zip(FEATURE_KEYS, sigma)},
        "fitted_at": datetime.now(timezone.utc).isoformat(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[trainer] wrote weights to {args.out}")
    print(f"[trainer] coefficients (original scale):")
    print(f"  intercept       = {raw_b:+.4f}")
    for k, v in weights.items():
        print(f"  {k:<18} = {v:+.4f}")


if __name__ == "__main__":
    main()
