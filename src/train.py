"""Stage 2: model training with a custom (file-based) experiment logger.

Models are chosen with --models (comma-separated keys from models.py or 'all'; legacy --model
is also accepted) and the mode with --mode:
    * default: fixed hyperparameters (--max-depth, --learning-rate, --n-estimators), a fair baseline
    * tuned:   random search with cross-validation on the training set (see tuning.py)
The decision threshold is chosen with 5-fold cross-validation on the training set, so the
test set is only used for the final scores.
No external tracking server is used. Every trained model:
    * creates   outputs/run_YYYYMMDD_HHMMSS/
    * saves     the model file, evaluation plots, shap_summary.png, run_metrics.json inside it
    * appends a row to the global  outputs/experiments_log.csv
When 2 or more models are trained together, a dynamic ranking summary and comparison chart are
saved under outputs/comparisons/.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend (Docker / web server subprocess)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from models import DEFAULT_MODEL, MODELS, ModelSpec, get_model
from tuning import tune

logger = logging.getLogger("train")

# Leakage warning: one source column carries at least this share of the total mean |SHAP|.
SHAP_DOMINANT_SHARE = 0.5

LOG_HEADER = [
    "Timestamp", "Target_Column", "Model", "Max_Depth", "Learning_Rate", "N_Estimators",
    "Scale_Pos_Weight", "Best_Threshold", "F1_Score", "Precision", "Recall", "PR_AUC",
    "Mode", "Accuracy", "ROC_AUC", "Train_Seconds", "Hyperparameters",
]
# Values for columns added after a log was first written. Rows from before the Model column
# were XGBoost runs; rows from before the Mode column used fixed (default) hyperparameters.
LEGACY_DEFAULTS = {"Model": "XGBoost", "Mode": "default"}
# The oldest header this code still understands; logs with other headers are left alone.
LEGACY_REQUIRED = ["Timestamp", "Target_Column", "Max_Depth", "Learning_Rate", "N_Estimators",
                   "Scale_Pos_Weight", "Best_Threshold", "F1_Score", "Precision", "Recall", "PR_AUC"]


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_split(path: Path, target: str) -> tuple[pd.DataFrame, pd.Series]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run src/preprocess.py first")
    df = pd.read_parquet(path)
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found in {path}; was preprocess run with the same target?")
    X, y = df.drop(columns=[target]), df[target].astype(int)
    logger.info("Loaded %s: X=%s, positives=%d", path, X.shape, int(y.sum()))
    return X, y


def compute_scale_pos_weight(y: pd.Series) -> float:
    """Dynamic class-imbalance ratio: #negatives / #positives."""
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Training set must contain both classes")
    ratio = n_neg / n_pos
    logger.info("Class balance: neg=%d, pos=%d -> scale_pos_weight=%.4f", n_neg, n_pos, ratio)
    return ratio


# --------------------------------------------------------------------------- #
# Threshold optimisation (maximise F1)
# --------------------------------------------------------------------------- #
def optimize_threshold(
    y_true: pd.Series, proba: np.ndarray, t_min: float, t_max: float, t_step: float
) -> tuple[float, pd.DataFrame]:
    """Sweep thresholds on predict_proba() output and return the F1-maximising one."""
    thresholds = np.round(np.arange(t_min, t_max + t_step / 2, t_step), 4)
    rows = []
    for t in thresholds:
        preds = (proba >= t).astype(int)
        rows.append({"threshold": float(t), "f1": f1_score(y_true, preds, zero_division=0)})
    table = pd.DataFrame(rows)
    best = table.loc[table["f1"].idxmax()]  # first max wins on ties
    logger.info("Best threshold=%.2f -> F1=%.4f", best.threshold, best.f1)
    return float(best.threshold), table


def cv_threshold(
    spec: ModelSpec, hyperparams: dict, spw: float, X_train: pd.DataFrame, y_train: pd.Series, args: argparse.Namespace
) -> tuple[float, pd.DataFrame, str] | None:
    """Choose the F1-optimal threshold on out-of-fold predictions of the TRAINING set.

    The test set is never used to pick the threshold, so test scores stay unbiased.
    Returns None when cross-validation is disabled or a class is too small to split.
    """
    folds = min(args.cv_folds, int(y_train.value_counts().min()))
    if folds < 2:
        return None
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=args.random_state)
    started = time.time()
    oof = cross_val_predict(spec.build(hyperparams, spw, args.random_state), X_train, y_train,
                            cv=cv, method="predict_proba")[:, 1]
    best_t, curve = optimize_threshold(y_train, oof, args.threshold_min, args.threshold_max, args.threshold_step)
    logger.info("Threshold chosen by %d-fold cross-validation on the training set (%.1f s)", folds, time.time() - started)
    return best_t, curve, f"{folds}-fold cross-validation on the training set"


def evaluate(y_true: pd.Series, proba: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (proba >= threshold).astype(int)
    metrics = {
        "f1": f1_score(y_true, preds, zero_division=0),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "pr_auc": average_precision_score(y_true, proba),  # threshold-independent
        # threshold-independent; undefined when the test split holds a single class
        "roc_auc": roc_auc_score(y_true, proba) if y_true.nunique() == 2 else None,
        "accuracy": accuracy_score(y_true, preds),
        # accuracy of always predicting the larger class: the floor any model must beat
        "baseline_accuracy": float(max(y_true.mean(), 1 - y_true.mean())),
    }
    for k, v in metrics.items():
        logger.info("  %-10s = %s", k, "n/a" if v is None else f"{v:.4f}")
    return metrics


# --------------------------------------------------------------------------- #
# Evaluation plots
# --------------------------------------------------------------------------- #
def load_class_labels(train_path: Path) -> dict[str, str]:
    """Read the original class names written by preprocess.py (falls back to 0/1)."""
    meta_path = train_path.parent / "metadata.json"
    labels = {"negative_class": "0", "positive_class": "1"}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            labels = {k: str(meta.get(k, v)) for k, v in labels.items()}
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not read %s: %s", meta_path, exc)
    return labels


def load_metadata(train_path: Path) -> dict:
    """metadata.json written by preprocess.py next to the split ({} if missing or unreadable)."""
    try:
        return json.loads((train_path.parent / "metadata.json").read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def shap_dominance_warning(importance: pd.Series, sources: dict[str, str]) -> dict | None:
    """Warn when one source column carries most of the model's SHAP importance.

    One-hot and frequency features are summed back into the column they came from.
    """
    by_source = importance.groupby(lambda f: sources.get(f, f)).sum()
    total = float(by_source.sum())
    if total <= 0:
        return None
    column, share = by_source.idxmax(), float(by_source.max()) / total
    if share < SHAP_DOMINANT_SHARE:
        return None
    return {"column": column, "check": "shap", "value": round(share, 4),
            "detail": f"it carries {share:.0%} of the model's SHAP importance"}


def save_confusion_matrix(y_true, proba, threshold: float, labels: dict, out_path: Path) -> None:
    preds = (proba >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, preds, labels=[0, 1],
        display_labels=[f"{labels['negative_class']} (0)", f"{labels['positive_class']} (1)"],
        cmap="Blues", values_format="d", colorbar=False, ax=ax,
    )
    ax.set_title(f"Confusion Matrix (threshold = {threshold:.2f})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_pr_curve(y_true, proba, threshold: float, metrics: dict, model_label: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_true, proba, name=model_label, plot_chance_level=True, ax=ax)
    # Mark where the chosen (F1-optimal) threshold sits on the curve.
    ax.scatter(metrics["recall"], metrics["precision"], s=80, color="crimson", zorder=5,
               label=f"Operating point (t = {threshold:.2f})")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_roc_curve(y_true, proba, threshold: float, model_label: str, out_path: Path) -> None:
    preds = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    tpr = tp / (tp + fn) if (tp + fn) else 0.0

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, proba, name=model_label, plot_chance_level=True, ax=ax)
    ax.scatter(fpr, tpr, s=80, color="crimson", zorder=5, label=f"Operating point (t = {threshold:.2f})")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def safe_plot(name: str, fn, *args) -> bool:
    """Run one plotting function; a failed plot is logged but never fails the run."""
    try:
        fn(*args)
        logger.info("Saved %s", name)
        return True
    except Exception as exc:  # noqa: BLE001 - plots are non-critical artefacts
        logger.warning("Could not create %s: %s", name, exc)
        return False
    finally:
        plt.close("all")  # never leak figures, even after an error


# --------------------------------------------------------------------------- #
# Explainability
# --------------------------------------------------------------------------- #
def _positive_class_values(values) -> np.ndarray:
    """Different SHAP/model versions return a list per class, a 3D array or a 2D array."""
    if isinstance(values, list):
        return np.asarray(values[1] if len(values) > 1 else values[0])
    arr = np.asarray(values)
    return arr[:, :, 1] if arr.ndim == 3 else arr


def compute_shap_values(spec: ModelSpec, model, X_train: pd.DataFrame, sample: pd.DataFrame, seed: int) -> np.ndarray:
    """SHAP values for the positive class, using the explainer that fits the model type."""
    background = X_train.sample(n=min(100, len(X_train)), random_state=seed)

    if spec.shap_kind == "tree":
        return _positive_class_values(shap.TreeExplainer(model).shap_values(sample, approximate=spec.shap_approximate))

    if spec.shap_kind == "linear":
        # The linear model sees standardised features, so explain it in that space.
        scaler, clf = model.named_steps["scale"], model.named_steps["clf"]
        scaled_bg = pd.DataFrame(scaler.transform(background), columns=sample.columns)
        scaled_sample = pd.DataFrame(scaler.transform(sample), columns=sample.columns)
        return _positive_class_values(shap.LinearExplainer(clf, scaled_bg).shap_values(scaled_sample))

    # Model-agnostic fallback (HistGradientBoosting has no tree explainer): a permutation
    # explainer on the positive-class probability. Slower, so the caller caps the row count.
    columns = list(sample.columns)

    def predict_positive(data):
        return model.predict_proba(pd.DataFrame(data, columns=columns))[:, 1]

    masker = shap.maskers.Independent(background.iloc[:50], max_samples=50)
    explainer = shap.Explainer(predict_positive, masker, algorithm="permutation")
    return np.asarray(explainer(sample, max_evals=2 * len(columns) + 1).values)


def save_shap_summary(
    spec: ModelSpec, model, X_train: pd.DataFrame, X_test: pd.DataFrame,
    max_rows: int, seed: int, importance_out: dict, out_path: Path,
) -> None:
    rows = min(max_rows, spec.shap_max_rows) if spec.shap_max_rows else max_rows
    sample = X_test.sample(n=rows, random_state=seed) if len(X_test) > rows else X_test
    logger.info("Computing SHAP values (%s explainer) on %d test rows", spec.shap_kind, len(sample))
    started = time.time()
    shap_values = compute_shap_values(spec, model, X_train, sample, seed)
    logger.info("SHAP values computed in %.1f s", time.time() - started)
    importance_out["mean_abs"] = pd.Series(np.abs(shap_values).mean(axis=0), index=sample.columns)
    plt.figure()
    shap.summary_plot(shap_values, sample, show=False)  # colours use the original feature values
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    logger.info("Saved SHAP summary plot -> %s", out_path)


# --------------------------------------------------------------------------- #
# Custom DIY experiment logger
# --------------------------------------------------------------------------- #
def create_run_dir(output_root: Path) -> tuple[str, Path]:
    """Create outputs/run_YYYYMMDD_HHMMSS/ (waits for the next second on collision)."""
    while True:
        run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        run_dir = output_root / run_id
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_id, run_dir
        except FileExistsError:
            time.sleep(1)


def migrate_log_header(log_path: Path) -> list[str]:
    """Make sure the log has every current column; returns the header the file now uses.

    A log written by an older version is rewritten once with the missing columns added:
    Model and Mode get the values old rows really had (LEGACY_DEFAULTS), the rest stay
    blank. Columns the file has that this version does not know are kept at the end.
    A file whose header is something else entirely is left untouched and appended to
    using its own header.
    """
    with log_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    missing = [c for c in LOG_HEADER if c not in fieldnames]
    if not missing or not set(LEGACY_REQUIRED) <= set(fieldnames):
        return fieldnames

    for row in rows:
        for col in missing:
            row[col] = LEGACY_DEFAULTS.get(col, "")
    header = LOG_HEADER + [c for c in fieldnames if c not in LOG_HEADER]
    tmp_path = log_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, log_path)
    logger.info("Migrated %s: added column(s) %s to %d old row(s)", log_path, ", ".join(missing), len(rows))
    return header


def append_to_experiment_log(log_path: Path, row: dict) -> None:
    """Append one row to the global CSV, writing the header on first use."""
    is_new = not log_path.exists() or log_path.stat().st_size == 0
    fieldnames = LOG_HEADER if is_new else migrate_log_header(log_path)
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    logger.info("Appended run to %s", log_path)


def parse_selected_models(models_arg: str | None, model_arg: str | None = None) -> list[str]:
    """Parse --models (comma-separated keys or 'all') or legacy --model into unique ordered keys."""
    if models_arg is not None and model_arg is not None:
        raise ValueError("Pass either --models or --model, not both")

    if model_arg is not None:
        key = model_arg.strip().lower()
        if not key or key not in MODELS:
            raise ValueError(f"Unknown model '{model_arg}'. Valid options: {', '.join(MODELS)} (or 'all' via --models)")
        return [key]

    if models_arg is None:
        return [DEFAULT_MODEL]

    raw = models_arg.strip()
    if not raw:
        raise ValueError(f"--models cannot be empty. Choose 1-{len(MODELS)} model(s) from: {', '.join(MODELS)} (or 'all')")
    if raw.lower() == "all":
        return list(MODELS.keys())

    parts = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not parts:
        raise ValueError(f"--models cannot be empty. Choose 1-{len(MODELS)} model(s) from: {', '.join(MODELS)} (or 'all')")

    unknown = [m for m in parts if m not in MODELS]
    if unknown:
        raise ValueError(
            f"Unknown model(s): {', '.join(dict.fromkeys(unknown))}. "
            f"Valid options: {', '.join(MODELS)} (or 'all')"
        )
    return list(dict.fromkeys(parts))


def build_ranking(results: list[dict]) -> list[dict]:
    """Rank trained model results by holdout F1 descending (tie-break by PR-AUC descending)."""
    ordered = sorted(
        results,
        key=lambda r: (float(r["metrics"]["f1"]), float(r["metrics"]["pr_auc"])),
        reverse=True,
    )
    return [{**entry, "rank": idx} for idx, entry in enumerate(ordered, start=1)]


def save_comparison_chart(ranked: list[dict], target: str, out_path: Path) -> None:
    """Save a dynamic horizontal F1-score comparison bar chart for len(ranked) models."""
    if len(ranked) < 2:
        return
    labels = [r["model_label"] for r in ranked]
    scores = [float(r["metrics"]["f1"]) for r in ranked]
    colors = ["#0b8ac9"] + ["#cbd5e1"] * (len(ranked) - 1)

    fig_h = max(3.0, 0.58 * len(ranked) + 1.3)
    fig, ax = plt.subplots(figsize=(7.5, fig_h))
    y = np.arange(len(ranked))
    bars = ax.barh(y, scores, height=0.6, color=colors, edgecolor="#202124", linewidth=0.9, zorder=3)
    ax.invert_yaxis()
    max_score = max(scores) if scores else 1.0
    min_score = min(scores) if scores else 0.0
    x_low = max(0.0, round(min_score - 0.05, 2)) if (max_score - min_score) < 0.25 else 0.0
    x_high = min(1.08, max(max_score + 0.08, x_low + 0.12))
    ax.set_xlim(x_low, x_high)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("F1-Score (Holdout Test)")
    ax.set_title(f"Model Comparison ({len(ranked)} models) — Target: {target}")
    ax.grid(axis="x", alpha=0.25, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    offset = (x_high - x_low) * 0.015
    for idx, (bar, val) in enumerate(zip(bars, scores)):
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontweight="bold" if idx == 0 else "normal",
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Universal binary-classification training with a DIY experiment logger")
    p.add_argument("--target", required=True, help="Name of the target column (same as in preprocess)")
    p.add_argument("--model", default=None, help="Single model to train (legacy alias for --models)")
    p.add_argument("--models", default=None,
                   help=f"Comma-separated model keys ({', '.join(MODELS)}) or 'all' (default: {DEFAULT_MODEL})")
    p.add_argument("--train-path", type=Path, default=Path("data/processed/train.parquet"))
    p.add_argument("--test-path", type=Path, default=Path("data/processed/test.parquet"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p.add_argument("--mode", choices=["default", "tuned"], default="default",
                   help="default: the fixed hyperparameters below; tuned: random search with CV on the training set")
    p.add_argument("--max-depth", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--n-estimators", type=int, default=150)
    p.add_argument("--tune-budget", type=int, default=20,
                   help="Tuned mode: candidates to try per model (the default setting is one of them)")
    p.add_argument("--tune-time", type=float, default=180,
                   help="Tuned mode: time limit per model in seconds, checked between CV folds")
    p.add_argument("--tune-folds", type=int, default=3, help="Tuned mode: CV folds for the search")
    p.add_argument("--threshold-min", type=float, default=0.05)
    p.add_argument("--threshold-max", type=float, default=0.95)
    p.add_argument("--threshold-step", type=float, default=0.01)
    p.add_argument("--cv-folds", type=int, default=5,
                   help="Folds used to choose the threshold on the training set (0 = choose on the test set)")
    p.add_argument("--shap-samples", type=int, default=2000, help="Max test rows used for SHAP")
    p.add_argument("--export-dir", type=Path, default=None,
                   help="Optional dataset model bundle folder (e.g. models/<dataset>) to also save model(s) + metrics + preprocessing.json")
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def train_one_model(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    spw: float,
    args: argparse.Namespace,
    labels: dict[str, str],
    meta: dict,
) -> dict:
    """Train, tune threshold, evaluate, plot, and log one model from the registry."""
    logger.info("--- Training model=%s (%s, mode=%s, target='%s') ---", spec.key, spec.label, args.mode, args.target)
    started_model = time.time()
    hyperparams = {"max_depth": args.max_depth, "learning_rate": args.learning_rate, "n_estimators": args.n_estimators}
    tuning_report, search_oof = None, None
    if args.mode == "tuned":
        # Start from the shared settings this model really uses, then search around them.
        base = {k: v for k, v in hyperparams.items() if k in spec.uses}
        chosen_hp, tuning_report, search_oof = tune(spec, base, spw, X_train, y_train, budget=args.tune_budget,
                                                    time_limit=args.tune_time, folds=args.tune_folds,
                                                    seed=args.random_state)
        hyperparams = {**hyperparams, **chosen_hp}
        used = {**chosen_hp, **({"scale_pos_weight": spw} if "scale_pos_weight" in spec.uses else {})}
    else:
        used = {name: value for name, value in {**hyperparams, "scale_pos_weight": spw}.items() if name in spec.uses}
    logger.info("Training %s with %s", spec.label, {k: round(v, 4) if isinstance(v, float) else v for k, v in used.items()} or "default settings")

    # 1) Decision threshold from cross-validation on the training set only. A tuned run reuses
    #    the out-of-fold predictions of the chosen candidate from the search.
    if args.mode == "tuned" and search_oof is not None and args.cv_folds > 0:
        y_oof, p_oof = search_oof
        best_t, curve = optimize_threshold(y_oof, p_oof, args.threshold_min, args.threshold_max, args.threshold_step)
        chosen = (best_t, curve, f"{tuning_report['folds']}-fold cross-validation on the training set "
                                 "(out-of-fold predictions of the hyperparameter search)")
    else:
        chosen = cv_threshold(spec, hyperparams, spw, X_train, y_train, args)

    # 2) Final model on the whole training set, evaluated once on the test set.
    model = spec.build(hyperparams, spw, args.random_state)
    started = time.time()
    model.fit(X_train, y_train)
    fit_seconds = time.time() - started
    logger.info("Training took %.1f s", fit_seconds)
    proba = model.predict_proba(X_test)[:, 1]

    if chosen is None:  # CV disabled (--cv-folds 0) or a class with fewer than 2 training rows
        best_t, curve = optimize_threshold(y_test, proba, args.threshold_min, args.threshold_max, args.threshold_step)
        threshold_source = "test set (cross-validation disabled or not possible; scores are optimistic)"
        logger.warning("Threshold chosen on the test set: %s", threshold_source)
    else:
        best_t, curve, threshold_source = chosen
    logger.info("Final metrics on the test set at threshold %.2f:", best_t)
    metrics = evaluate(y_test, proba, best_t)
    train_seconds = round(time.time() - started_model, 1)  # tuning + threshold CV + final fit

    # ---- DIY logging: per-run folder + global CSV ----
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_id, run_dir = create_run_dir(args.output_dir)
    logger.info("Run folder: %s", run_dir)

    spec.save(model, run_dir / spec.filename)
    logger.info("Saved model -> %s", run_dir / spec.filename)

    prep_src = args.train_path.parent / "preprocessing.json"
    if prep_src.exists():
        shutil.copy2(prep_src, run_dir / "preprocessing.json")
        logger.info("Copied preprocessing spec -> %s", run_dir / "preprocessing.json")

    # Evaluation + explainability plots (each one is optional / non-fatal).
    shap_importance: dict = {}
    plots = {
        "confusion_matrix.png": (save_confusion_matrix, y_test, proba, best_t, labels),
        "pr_curve.png": (save_pr_curve, y_test, proba, best_t, metrics, spec.label),
        "roc_curve.png": (save_roc_curve, y_test, proba, best_t, spec.label),
        "shap_summary.png": (save_shap_summary, spec, model, X_train, X_test, args.shap_samples,
                             args.random_state, shap_importance),
    }
    saved_plots = []
    for name, (fn, *fn_args) in plots.items():
        if safe_plot(name, fn, *fn_args, run_dir / name):
            saved_plots.append(name)

    warnings = list(meta.get("leakage_warnings", []))
    if "mean_abs" in shap_importance:
        dominant = shap_dominance_warning(shap_importance["mean_abs"], meta.get("feature_sources", {}))
        if dominant:
            warnings.append(dominant)
            logger.warning("Possible leakage in '%s': %s", dominant["column"], dominant["detail"])

    run_metrics_text = json.dumps({
        "run_id": run_id, "target": args.target, "model": spec.key, "model_label": spec.label,
        "model_file": spec.filename, "mode": args.mode, "hyperparameters": used, "tuning": tuning_report,
        "train_seconds": train_seconds, "fit_seconds": round(fit_seconds, 1), **labels,
        "excluded_columns": meta.get("excluded_columns", []), "best_threshold": best_t,
        "leakage_warnings": warnings,
        # how the data was prepared for this run, so a later preprocess cannot rewrite history
        "preprocessing": {k: meta.get(k) for k in ("settings", "dropped_columns", "columns", "fitted_on", "preprocessing_version")},
        "threshold_source": threshold_source,
        "metrics": metrics, "plots": saved_plots, "n_train": len(X_train), "n_test": len(X_test),
        "n_features": X_train.shape[1], "threshold_curve": curve.to_dict(orient="records"),
    }, indent=2)
    (run_dir / "run_metrics.json").write_text(run_metrics_text)

    append_to_experiment_log(args.output_dir / "experiments_log.csv", {
        "Timestamp": run_id,
        "Target_Column": args.target,
        "Model": spec.label,
        "Max_Depth": used.get("max_depth"),            # blank when the model has no such setting
        "Learning_Rate": used.get("learning_rate"),
        "N_Estimators": used.get("n_estimators"),
        "Scale_Pos_Weight": round(spw, 6) if "scale_pos_weight" in used else None,
        "Best_Threshold": best_t,
        "F1_Score": round(metrics["f1"], 6),
        "Precision": round(metrics["precision"], 6),
        "Recall": round(metrics["recall"], 6),
        "PR_AUC": round(metrics["pr_auc"], 6),
        "Mode": args.mode,
        "Accuracy": round(metrics["accuracy"], 6),
        "ROC_AUC": None if metrics["roc_auc"] is None else round(metrics["roc_auc"], 6),
        "Train_Seconds": train_seconds,
        "Hyperparameters": json.dumps({k: round(v, 6) if isinstance(v, float) else v for k, v in used.items()}),
    })
    logger.info("Finished model=%s run_id=%s f1=%.4f pr_auc=%.4f", spec.key, run_id, metrics["f1"], metrics["pr_auc"])
    return {
        "run_id": run_id,
        "run_dir": run_dir,
        "model": spec.key,
        "model_label": spec.label,
        "model_file": spec.filename,
        "mode": args.mode,
        "best_threshold": best_t,
        "metrics": metrics,
        "run_metrics_text": run_metrics_text,
        "train_seconds": train_seconds,
    }


def export_bundle(export_dir: Path, results: list[dict], best: dict) -> None:
    """Export trained model(s), preprocessing.json, and metrics into export_dir (best -> run_metrics.json)."""
    has_legacy = (
        export_dir.exists()
        and not (export_dir / "preprocessing.json").exists()
        and any(p.is_file() and (p.name == "metadata.json" or p.suffix in {".json", ".joblib", ".txt", ".cbm"}) for p in export_dir.iterdir())
    )
    if has_legacy:
        logger.warning("Skipped export to %s because legacy model files exist without preprocessing.json", export_dir)
        return

    export_dir.mkdir(parents=True, exist_ok=True)
    for res in results:
        shutil.copy2(res["run_dir"] / res["model_file"], export_dir / res["model_file"])
        (export_dir / f"{res['model']}_metrics.json").write_text(res["run_metrics_text"])
    prep_src = best["run_dir"] / "preprocessing.json"
    if prep_src.exists():
        shutil.copy2(prep_src, export_dir / "preprocessing.json")
    (export_dir / "run_metrics.json").write_text(best["run_metrics_text"])
    logger.info("Exported inference bundle -> %s (%d model(s); best=%s %s)", export_dir, len(results), best["model"], best["model_file"])


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    selected_models = parse_selected_models(args.models, args.model)
    logger.info(
        "=== Stage 2: Training started (%d model(s): %s, mode=%s, target='%s') ===",
        len(selected_models), ", ".join(selected_models), args.mode, args.target,
    )

    X_train, y_train = load_split(args.train_path, args.target)
    X_test, y_test = load_split(args.test_path, args.target)
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train/test feature columns do not match")

    spw = compute_scale_pos_weight(y_train)
    labels = load_class_labels(args.train_path)
    meta = load_metadata(args.train_path)

    results = []
    for key in selected_models:
        spec = get_model(key)
        results.append(train_one_model(spec, X_train, y_train, X_test, y_test, spw, args, labels, meta))

    ranked = build_ranking(results)
    best = ranked[0]

    if len(ranked) > 1:
        logger.info("=== Model Ranking (%d model(s), best=%s F1=%.4f) ===", len(ranked), best["model_label"], best["metrics"]["f1"])
        for row in ranked:
            logger.info(
                "  #%d %-22s run_id=%s F1=%.4f PR-AUC=%.4f t=%.2f",
                row["rank"], row["model_label"], row["run_id"],
                row["metrics"]["f1"], row["metrics"]["pr_auc"], row["best_threshold"],
            )
        cmp_dir = args.output_dir / "comparisons"
        cmp_dir.mkdir(parents=True, exist_ok=True)
        batch_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        chart_path = cmp_dir / f"compare_{batch_tag}.png"
        safe_plot("model_comparison.png", save_comparison_chart, ranked, args.target, chart_path)
        summary_path = cmp_dir / f"compare_{batch_tag}.json"
        summary_path.write_text(json.dumps({
            "target": args.target,
            "mode": args.mode,
            "n_models": len(ranked),
            "best_model": best["model"],
            "best_run_id": best["run_id"],
            "ranking": [
                {
                    "rank": r["rank"],
                    "model": r["model"],
                    "model_label": r["model_label"],
                    "run_id": r["run_id"],
                    "f1": r["metrics"]["f1"],
                    "pr_auc": r["metrics"]["pr_auc"],
                    "roc_auc": r["metrics"]["roc_auc"],
                    "accuracy": r["metrics"]["accuracy"],
                    "best_threshold": r["best_threshold"],
                }
                for r in ranked
            ],
            "chart": chart_path.name if chart_path.exists() else None,
        }, indent=2))
        logger.info("Saved comparison summary -> %s", summary_path)

    if args.export_dir is not None:
        export_bundle(args.export_dir, results, best)

    logger.info(
        "=== Stage 2: Training finished (%d model(s): %s | best=%s %s) ===",
        len(ranked), ",".join(r["model"] for r in ranked), best["model"], best["run_id"],
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.error("Training failed: %s", exc)
        logger.debug("Traceback", exc_info=True)
        sys.exit(1)
