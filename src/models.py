"""Model registry for the training stage.

Every model is described by one ModelSpec: how to build it, how to save it, how to explain
it with SHAP and, for the "tuned" mode, which hyperparameters to search and how to early-stop
it. train.py only talks to this registry, so adding a model means adding one entry here (and
its label to the UI).

In the "default" mode all models receive the same shared hyperparameters (max_depth,
learning_rate, n_estimators) wherever the model has an equivalent, so runs are comparable.
Every other hyperparameter falls back to the library default, so a default run trains exactly
the model it trained before the tuned mode existed. Class imbalance is handled per model:
XGBoost, LightGBM and CatBoost take `scale_pos_weight`; the scikit-learn models use
`class_weight="balanced"`, which has the same effect.

Heavy libraries (xgboost, lightgbm, catboost) are imported lazily, only when that model
is actually built or saved.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

APP_ROOT = Path(__file__).resolve().parent.parent
TRUSTED_MODEL_ROOTS: tuple[Path, ...] = (
    (APP_ROOT / "models").resolve(),
    (APP_ROOT / "outputs").resolve(),
)
LEGACY_UNSUPPORTED_MESSAGE = "tidak mendukung prediksi, latih ulang"
SHARED_PARAMS = ("max_depth", "learning_rate", "n_estimators", "scale_pos_weight")

# Early stopping (tuned mode): grow up to ES_MAX_TREES and stop after ES_ROUNDS rounds
# without improvement on a validation split carved out of the training data.
ES_MAX_TREES = 2000
ES_ROUNDS = 50


@dataclass(frozen=True)
class ModelSpec:
    key: str                              # CLI / API identifier
    label: str                            # shown in the UI and the experiment log
    filename: str                         # model file saved inside outputs/run_<timestamp>/
    shap_kind: str                        # "tree" | "linear" | "permutation"
    uses: tuple[str, ...]                 # which SHARED_PARAMS this model really uses
    build: Callable[[dict, float, int], Any]   # (hyperparams, scale_pos_weight, seed) -> estimator
    save: Callable[[Any, Path], None]
    load: Callable[[Path], Any]
    shap_max_rows: int | None = None      # cap on SHAP rows for slow explainers
    # Tree models with very deep trees (Random Forest): exact TreeSHAP took 8 min for 300 rows
    # on a deep forest, so these use SHAP's fast approximation (Saabas attributions).
    shap_approximate: bool = False
    # Tuned mode: sample one candidate from the search space for a size tier.
    sample: Callable[[str, random.Random], dict] | None = None
    # Tuned mode, boosting only: fit with early stopping, return the number of trees kept.
    early_stop: Callable[[Any, Any, Any, Any, Any], int] | None = None


# --------------------------------------------------------------------------- #
# Builders. hp.get(..., <library default>) keeps the default mode unchanged.
# --------------------------------------------------------------------------- #
def _build_xgboost(hp: dict, spw: float, seed: int):
    from xgboost import XGBClassifier

    return XGBClassifier(
        max_depth=hp["max_depth"], learning_rate=hp["learning_rate"], n_estimators=hp["n_estimators"],
        min_child_weight=hp.get("min_child_weight", 1), subsample=hp.get("subsample", 1.0),
        colsample_bytree=hp.get("colsample_bytree", 1.0), reg_lambda=hp.get("reg_lambda", 1.0),
        tree_method="hist", scale_pos_weight=float(spw), eval_metric="aucpr",
        random_state=seed, n_jobs=-1,
    )


def _build_random_forest(hp: dict, spw: float, seed: int):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=hp["n_estimators"], max_depth=hp["max_depth"],
        min_samples_leaf=hp.get("min_samples_leaf", 1), max_features=hp.get("max_features", "sqrt"),
        class_weight="balanced", random_state=seed, n_jobs=-1,
    )


def _build_logistic_regression(hp: dict, spw: float, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    # Scaling lives inside the model so tree models never see scaled features.
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=hp.get("C", 1.0), class_weight="balanced", max_iter=2000, random_state=seed)),
    ])


def _build_hist_gradient_boosting(hp: dict, spw: float, seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=hp["n_estimators"], learning_rate=hp["learning_rate"], max_depth=hp["max_depth"],
        min_samples_leaf=hp.get("min_samples_leaf", 20), l2_regularization=hp.get("l2_regularization", 0.0),
        max_leaf_nodes=hp.get("max_leaf_nodes", 31),
        class_weight="balanced", early_stopping=False, random_state=seed,
    )


def _build_lightgbm(hp: dict, spw: float, seed: int):
    from lightgbm import LGBMClassifier

    subsample = hp.get("subsample", 1.0)
    return LGBMClassifier(
        n_estimators=hp["n_estimators"], learning_rate=hp["learning_rate"], max_depth=hp["max_depth"],
        num_leaves=hp.get("num_leaves", 31), min_child_samples=hp.get("min_child_samples", 20),
        subsample=subsample, subsample_freq=1 if subsample < 1 else 0,
        colsample_bytree=hp.get("colsample_bytree", 1.0), reg_lambda=hp.get("reg_lambda", 0.0),
        scale_pos_weight=float(spw), random_state=seed, n_jobs=-1, verbosity=-1,
    )


def _build_catboost(hp: dict, spw: float, seed: int):
    from catboost import CatBoostClassifier

    extra = {}
    if hp.get("subsample", 1.0) < 1:
        extra = {"bootstrap_type": "Bernoulli", "subsample": hp["subsample"]}
    return CatBoostClassifier(
        iterations=hp["n_estimators"], learning_rate=hp["learning_rate"], depth=hp["max_depth"],
        l2_leaf_reg=hp.get("l2_leaf_reg", 3.0), rsm=hp.get("rsm"), **extra,
        # plain float: CatBoost converts numpy scalars, which breaks sklearn.base.clone()
        scale_pos_weight=float(spw), random_seed=seed, thread_count=-1,
        verbose=0, allow_writing_files=False,  # no catboost_info/ folder next to the code
    )


# --------------------------------------------------------------------------- #
# Search spaces for the tuned mode, per size tier of the training set.
# "small" (< 10k rows) stays shallow and strongly regularised so it cannot memorise the
# data; "large" (>= 50k rows) may grow deep trees. Boosting models get n_estimators from
# early stopping, so it is not sampled for them.
# --------------------------------------------------------------------------- #
def size_tier(n_rows: int) -> str:
    return "small" if n_rows < 10_000 else "medium" if n_rows < 50_000 else "large"


DEPTHS = {"small": [2, 3, 4, 5], "medium": [3, 4, 5, 6, 8], "large": [4, 6, 8, 10, 12]}
LEARNING_RATES = {"small": [0.02, 0.05, 0.1], "medium": [0.03, 0.05, 0.1], "large": [0.05, 0.1, 0.2]}
SUBSAMPLE = [0.6, 0.7, 0.8, 0.9, 1.0]
COLSAMPLE = [0.4, 0.6, 0.8, 1.0]


def _sample_xgboost(tier: str, rng: random.Random) -> dict:
    return {
        "max_depth": rng.choice(DEPTHS[tier]), "learning_rate": rng.choice(LEARNING_RATES[tier]),
        "min_child_weight": rng.choice({"small": [3, 5, 10, 20], "medium": [1, 3, 5, 10], "large": [1, 2, 5, 10]}[tier]),
        "subsample": rng.choice(SUBSAMPLE), "colsample_bytree": rng.choice(COLSAMPLE),
        "reg_lambda": rng.choice({"small": [1, 3, 10, 30]}.get(tier, [0.5, 1, 3, 10])),
    }


def _sample_lightgbm(tier: str, rng: random.Random) -> dict:
    depth = rng.choice(DEPTHS[tier])
    return {
        "max_depth": depth, "learning_rate": rng.choice(LEARNING_RATES[tier]),
        # more leaves than a depth allows is meaningless; keep num_leaves <= 2^depth
        "num_leaves": min(rng.choice([7, 15, 31, 63, 127, 255]), 2 ** depth),
        "min_child_samples": rng.choice({"small": [20, 40, 80], "medium": [10, 20, 50], "large": [10, 20, 50, 100]}[tier]),
        "subsample": rng.choice(SUBSAMPLE), "colsample_bytree": rng.choice(COLSAMPLE),
        "reg_lambda": rng.choice({"small": [1, 3, 10, 30]}.get(tier, [0, 0.5, 1, 5])),
    }


def _sample_catboost(tier: str, rng: random.Random) -> dict:
    # CatBoost grows symmetric trees whose cost doubles per level; depth 10+ is very slow.
    return {
        "max_depth": min(rng.choice(DEPTHS[tier]), 8), "learning_rate": rng.choice(LEARNING_RATES[tier]),
        "l2_leaf_reg": rng.choice({"small": [3, 5, 10, 20]}.get(tier, [1, 3, 5, 10])),
        "subsample": rng.choice(SUBSAMPLE), "rsm": rng.choice(COLSAMPLE),
    }


def _sample_hist_gradient_boosting(tier: str, rng: random.Random) -> dict:
    return {
        "max_depth": rng.choice(DEPTHS[tier]), "learning_rate": rng.choice(LEARNING_RATES[tier]),
        "max_leaf_nodes": rng.choice([15, 31, 63, 127]),
        "min_samples_leaf": rng.choice({"small": [20, 40, 80], "medium": [10, 20, 50], "large": [10, 20, 50, 100]}[tier]),
        "l2_regularization": rng.choice({"small": [0.1, 1, 10]}.get(tier, [0, 0.1, 1])),
    }


def _sample_random_forest(tier: str, rng: random.Random) -> dict:
    return {
        "n_estimators": rng.choice([150, 300]),
        # On large data an unbounded depth with half the features per split took 7 min to fit
        # (95k rows); depth <= 24 and fewer features per split cost ~0.005 CV PR-AUC there.
        "max_depth": rng.choice({"small": [4, 6, 8, 12], "medium": [8, 12, 16, None], "large": [12, 16, 24]}[tier]),
        # min_samples_leaf >= 2 on large data also keeps the saved forest a sane size
        "min_samples_leaf": rng.choice({"small": [3, 5, 10], "medium": [1, 2, 5], "large": [2, 3, 5]}[tier]),
        "max_features": rng.choice({"large": ["sqrt", 0.3]}.get(tier, ["sqrt", 0.3, 0.5])),
    }


def _sample_logistic_regression(tier: str, rng: random.Random) -> dict:
    # Smaller C = stronger L2 regularisation
    return {"C": rng.choice({"small": [0.01, 0.03, 0.1, 0.3, 1.0]}.get(tier, [0.01, 0.1, 0.3, 1.0, 3.0, 10.0]))}


# --------------------------------------------------------------------------- #
# Early stopping (boosting models). Each fits `model` on (X_fit, y_fit), watches
# (X_val, y_val) and returns how many trees were worth keeping.
# --------------------------------------------------------------------------- #
def _es_xgboost(model, X_fit, y_fit, X_val, y_val) -> int:
    model.set_params(n_estimators=ES_MAX_TREES, early_stopping_rounds=ES_ROUNDS)
    model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    return int(model.best_iteration) + 1


def _es_lightgbm(model, X_fit, y_fit, X_val, y_val) -> int:
    import lightgbm

    model.set_params(n_estimators=ES_MAX_TREES)
    model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)],
              callbacks=[lightgbm.early_stopping(ES_ROUNDS, verbose=False)])
    return max(int(model.best_iteration_ or ES_MAX_TREES), 1)


def _es_catboost(model, X_fit, y_fit, X_val, y_val) -> int:
    model.set_params(iterations=ES_MAX_TREES)
    model.fit(X_fit, y_fit, eval_set=(X_val, y_val), early_stopping_rounds=ES_ROUNDS, use_best_model=True)
    return int(model.get_best_iteration()) + 1


def _es_hist_gradient_boosting(model, X_fit, y_fit, X_val, y_val) -> int:
    # sklearn has no external eval set, so let it carve the same share off the joined data.
    import pandas as pd

    X = pd.concat([X_fit, X_val])
    y = pd.concat([y_fit, y_val])
    model.set_params(max_iter=ES_MAX_TREES, early_stopping=True, n_iter_no_change=ES_ROUNDS,
                     validation_fraction=len(X_val) / len(X), scoring="loss")
    model.fit(X, y)
    return max(int(model.n_iter_) - ES_ROUNDS, 1)  # n_iter_ includes the rounds without progress


# --------------------------------------------------------------------------- #
# Savers. XGBoost, LightGBM and CatBoost use their own plain-data formats; only the
# scikit-learn models need joblib (pickle-based: load such files only if you trust them).
# --------------------------------------------------------------------------- #
def _save_xgboost(model, path: Path) -> None:
    model.save_model(path)


def _save_joblib(model, path: Path) -> None:
    import joblib

    joblib.dump(model, path, compress=3)  # deep forests are large; compression costs little


def _save_lightgbm(model, path: Path) -> None:
    model.booster_.save_model(str(path))


def _save_catboost(model, path: Path) -> None:
    model.save_model(str(path), format="cbm")


# --------------------------------------------------------------------------- #
# Loaders and uniform inference helpers.
# SECURITY NOTE: joblib files are pickle-based and can execute arbitrary code
# on load. _load_joblib restricts loading to files inside trusted app dirs
# (models/ and outputs/) and must never load user-uploaded .joblib files.
# --------------------------------------------------------------------------- #
def _is_under_trusted_root(path: Path, allowed_roots: tuple[Path, ...]) -> bool:
    resolved = path.resolve()
    return any(resolved == root or resolved.is_relative_to(root.resolve()) for root in allowed_roots)


def _load_xgboost(path: Path) -> Any:
    from xgboost import XGBClassifier

    model = XGBClassifier()
    model.load_model(str(path))
    return model


def _load_joblib(path: Path, allowed_roots: tuple[Path, ...] = TRUSTED_MODEL_ROOTS) -> Any:
    import joblib

    resolved = Path(path).resolve()
    if not _is_under_trusted_root(resolved, allowed_roots):
        raise PermissionError(
            f"Refusing to load joblib model outside trusted directories: {resolved}"
        )
    return joblib.load(resolved)


def _load_lightgbm(path: Path) -> Any:
    import lightgbm as lgb

    return lgb.Booster(model_file=str(path))


def _load_catboost(path: Path) -> Any:
    from catboost import CatBoostClassifier

    model = CatBoostClassifier()
    model.load_model(str(path), format="cbm")
    return model


MODELS: dict[str, ModelSpec] = {
    spec.key: spec
    for spec in [
        ModelSpec("xgboost", "XGBoost", "xgboost_model.json", "tree",
                  ("max_depth", "learning_rate", "n_estimators", "scale_pos_weight"),
                  _build_xgboost, _save_xgboost, _load_xgboost,
                  sample=_sample_xgboost, early_stop=_es_xgboost),
        ModelSpec("random_forest", "Random Forest", "random_forest_model.joblib", "tree",
                  ("max_depth", "n_estimators"),
                  _build_random_forest, _save_joblib, _load_joblib,
                  sample=_sample_random_forest, shap_approximate=True),
        ModelSpec("logistic_regression", "Logistic Regression", "logistic_regression_model.joblib", "linear",
                  (),
                  _build_logistic_regression, _save_joblib, _load_joblib,
                  sample=_sample_logistic_regression),
        ModelSpec("hist_gradient_boosting", "HistGradientBoosting", "hist_gradient_boosting_model.joblib",
                  "permutation", ("max_depth", "learning_rate", "n_estimators"),
                  _build_hist_gradient_boosting, _save_joblib, _load_joblib, shap_max_rows=300,
                  sample=_sample_hist_gradient_boosting, early_stop=_es_hist_gradient_boosting),
        ModelSpec("lightgbm", "LightGBM", "lightgbm_model.txt", "tree",
                  ("max_depth", "learning_rate", "n_estimators", "scale_pos_weight"),
                  _build_lightgbm, _save_lightgbm, _load_lightgbm,
                  sample=_sample_lightgbm, early_stop=_es_lightgbm),
        ModelSpec("catboost", "CatBoost", "catboost_model.cbm", "tree",
                  ("max_depth", "learning_rate", "n_estimators", "scale_pos_weight"),
                  _build_catboost, _save_catboost, _load_catboost,
                  sample=_sample_catboost, early_stop=_es_catboost),
    ]
}

DEFAULT_MODEL = "xgboost"
MODEL_FILENAMES = {spec.filename for spec in MODELS.values()}


def get_model(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise ValueError(f"unknown model '{key}'; choose one of: {', '.join(MODELS)}") from None


def check_prediction_support(model_dir: Path) -> tuple[bool, str]:
    """Return (supported, reason). Legacy bundles without preprocessing.json cannot predict."""
    spec_path = Path(model_dir) / "preprocessing.json"
    if not spec_path.is_file():
        return False, LEGACY_UNSUPPORTED_MESSAGE
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, LEGACY_UNSUPPORTED_MESSAGE
    if spec.get("preprocessing_version") != 1 or not isinstance(spec.get("feature_columns"), list):
        return False, LEGACY_UNSUPPORTED_MESSAGE
    return True, ""


def load_model(spec: ModelSpec, model_path: Path, allowed_roots: tuple[Path, ...] = TRUSTED_MODEL_ROOTS) -> Any:
    """Load a persisted model artifact using its ModelSpec loader."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    if spec.load is _load_joblib:
        return _load_joblib(path, allowed_roots=allowed_roots)
    return spec.load(path)


def predict_proba(model: Any, X: Any) -> np.ndarray:
    """Uniform positive-class probability vector (1D float64 array) across all 6 model types."""
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(X), dtype=np.float64)
        return probs[:, 1] if probs.ndim == 2 else probs.ravel()
    # LightGBM Booster loaded from lightgbm_model.txt exposes .predict() returning class-1 probabilities.
    return np.asarray(model.predict(X), dtype=np.float64).ravel()


def expected_n_features(model: Any) -> int | None:
    """Return the feature count expected by a loaded model when inspectable."""
    n_in = getattr(model, "n_features_in_", None)
    if n_in is not None and int(n_in) > 0:
        return int(n_in)
    if hasattr(model, "num_feature"):
        return int(model.num_feature())
    if hasattr(model, "feature_names_") and model.feature_names_:
        return len(model.feature_names_)
    return None
