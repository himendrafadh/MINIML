"""Hyperparameter search for the "tuned" training mode.

Random search with stratified k-fold cross-validation on the TRAINING set only; the test
set is never seen here. Candidates are scored by PR-AUC (average precision), which does not
depend on a decision threshold, so tuning and threshold choice stay separate steps.

* Candidate 0 is always the default setting, so a tuned model never scores worse than the
  default one on cross-validation (it can still score worse on the test set, by chance).
* Boosting models early-stop on a validation split carved out of each fold's training part;
  the chosen model's tree count is the mean of those early-stopping points.
* The search space depends on the training-set size (see models.size_tier).
* A time limit per model is checked between folds. Once one candidate has finished, the
  search stops at the limit and keeps the best candidate so far.
* The chosen candidate's out-of-fold predictions are returned too, so train.py can pick
  the decision threshold from them instead of running a second cross-validation.
"""

from __future__ import annotations

import json
import logging
import random
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from models import ModelSpec, size_tier

logger = logging.getLogger("train")

VALIDATION_FRACTION = 0.15  # share of each fold's training part used for early stopping
MAX_SEARCH_ROWS = 50_000    # larger training sets are searched on a stratified sample


def _draw_candidates(spec: ModelSpec, base_hp: dict, tier: str, budget: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    candidates, seen = [dict(base_hp)], {json.dumps(base_hp, sort_keys=True)}
    for _ in range(budget * 20):  # small spaces may run out of new combinations
        if len(candidates) >= budget:
            break
        cand = {**base_hp, **spec.sample(tier, rng)}
        fingerprint = json.dumps(cand, sort_keys=True)
        if fingerprint not in seen:
            seen.add(fingerprint)
            candidates.append(cand)
    return candidates


def tune(
    spec: ModelSpec, base_hp: dict, spw: float, X: pd.DataFrame, y: pd.Series,
    *, budget: int, time_limit: float, folds: int, seed: int,
) -> tuple[dict, dict, tuple[pd.Series, np.ndarray] | None]:
    """Return (chosen hyperparameters, search report, (y, out-of-fold probabilities) or None)."""
    tier = size_tier(len(X))
    report = {"tier": tier, "budget": budget, "time_limit_s": time_limit, "scoring": "pr_auc",
              "evaluated": 0, "time_limit_hit": False, "candidates": []}

    folds = min(folds, int(y.value_counts().min()))
    if spec.sample is None or budget < 1 or folds < 2:
        report["skipped"] = "not enough rows in the smaller class for cross-validation"
        logger.warning("Tuning skipped: %s; using the default setting", report["skipped"])
        return dict(base_hp), report, None

    X_s, y_s = X, y
    if len(X) > MAX_SEARCH_ROWS:
        X_s, _, y_s, _ = train_test_split(X, y, train_size=MAX_SEARCH_ROWS, stratify=y, random_state=seed)
    report.update(folds=folds, search_rows=len(X_s))
    splits = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X_s, y_s))

    candidates = _draw_candidates(spec, base_hp, tier, budget, seed)
    logger.info("Tuning %s: %d candidate(s), %d-fold CV on %d training rows (size tier '%s', limit %.0f s)",
                spec.label, len(candidates), folds, len(X_s), tier, time_limit)
    started = time.time()
    results = []
    for i, hp in enumerate(candidates):
        scores, trees, cut = [], [], False
        oof = np.full(len(X_s), np.nan)
        for tr, va in splits:
            if results and time.time() - started > time_limit:
                cut = True
                break
            X_tr, y_tr = X_s.iloc[tr], y_s.iloc[tr]
            model = spec.build(hp, spw, seed)
            if spec.early_stop is not None:
                X_fit, X_val, y_fit, y_val = train_test_split(
                    X_tr, y_tr, test_size=VALIDATION_FRACTION, stratify=y_tr, random_state=seed)
                trees.append(spec.early_stop(model, X_fit, y_fit, X_val, y_val))
            else:
                model.fit(X_tr, y_tr)
            oof[va] = model.predict_proba(X_s.iloc[va])[:, 1]
            scores.append(average_precision_score(y_s.iloc[va], oof[va]))
        if cut:
            report["time_limit_hit"] = True
            break

        chosen = dict(hp)
        if trees:
            chosen["n_estimators"] = max(int(round(float(np.mean(trees)))), 1)
        results.append({"params": chosen, "cv_pr_auc": float(np.mean(scores)), "cv_pr_auc_std": float(np.std(scores)),
                        "_oof": oof})
        logger.info("  candidate %2d: CV PR-AUC %.4f +/- %.4f  %s", i, np.mean(scores), np.std(scores), chosen)
        if time.time() - started > time_limit and i < len(candidates) - 1:
            report["time_limit_hit"] = True
            break

    best = max(results, key=lambda r: r["cv_pr_auc"])  # max() keeps the first on ties: the default
    best_oof = best["_oof"]
    for r in results:
        del r["_oof"]
    report.update(evaluated=len(results), seconds=round(time.time() - started, 1),
                  best_cv_pr_auc=best["cv_pr_auc"], default_cv_pr_auc=results[0]["cv_pr_auc"],
                  candidates=results)
    if report["time_limit_hit"]:
        logger.warning("Tuning hit the %.0f s limit after %d of %d candidate(s)", time_limit, len(results), len(candidates))
    logger.info("Chosen: %s (CV PR-AUC %.4f; default setting %.4f)", best["params"], best["cv_pr_auc"], results[0]["cv_pr_auc"])
    return best["params"], report, (y_s, best_oof)
