"""Stage 3: inference with persisted preprocessing rules and loaded models.

Loads preprocessing.json + model artifact + decision threshold from a trained
bundle directory (either outputs/run_<timestamp>/ or models/<dataset>/),
validates new raw rows, applies the exact same feature transformations used in
training, and returns positive-class probabilities and predicted labels.

Usage:
    python src/predict.py --model outputs/run_20261115_091032 --input baru.csv --output prediksi.csv
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from models import (
        MODELS,
        TRUSTED_MODEL_ROOTS,
        check_prediction_support,
        expected_n_features,
        get_model,
        load_model,
        predict_proba as model_predict_proba,
    )
    from preprocess import (
        ENCODINGS,
        InputValidationError,
        detect_separator,
        read_dataset,
        transform_features,
    )
except ImportError:
    from src.models import (
        MODELS,
        TRUSTED_MODEL_ROOTS,
        check_prediction_support,
        expected_n_features,
        get_model,
        load_model,
        predict_proba as model_predict_proba,
    )
    from src.preprocess import (
        ENCODINGS,
        InputValidationError,
        detect_separator,
        read_dataset,
        transform_features,
    )

logger = logging.getLogger("predict")


@dataclass
class PredictionBundle:
    model_dir: Path
    model_key: str
    model_label: str
    spec: dict[str, Any]
    model: Any
    threshold: float
    positive_class: str
    negative_class: str
    target_column: str


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _resolve_model_and_threshold(
    model_dir: Path, model_key: str | None
) -> tuple[str, Path, float]:
    """Resolve (model_key, model_path, threshold) inside a trained bundle folder."""
    run_metrics = _read_json(model_dir / "run_metrics.json")
    metadata = _read_json(model_dir / "metadata.json")

    if model_key is None:
        if run_metrics and isinstance(run_metrics.get("model"), str):
            model_key = run_metrics["model"]
        else:
            candidates = [
                k for k, m in MODELS.items() if (model_dir / m.filename).is_file()
            ]
            if len(candidates) == 1:
                model_key = candidates[0]
            elif len(candidates) > 1:
                raise ValueError(
                    f"Multiple model files found in {model_dir}; specify --model-name "
                    f"({', '.join(candidates)})"
                )
            else:
                raise FileNotFoundError(f"No recognized model file found in {model_dir}")

    spec = get_model(model_key)
    model_path = model_dir / spec.filename
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Prefer model-specific metrics file (<key>_metrics.json), then run_metrics.json, then metadata.json.
    per_model_metrics = _read_json(model_dir / f"{model_key}_metrics.json")
    threshold: float | None = None
    if per_model_metrics and per_model_metrics.get("best_threshold") is not None:
        threshold = float(per_model_metrics["best_threshold"])
    elif run_metrics and run_metrics.get("model") == model_key and run_metrics.get("best_threshold") is not None:
        threshold = float(run_metrics["best_threshold"])
    elif metadata and isinstance(metadata.get("models"), dict):
        entry = metadata["models"].get(model_key)
        if isinstance(entry, dict) and entry.get("threshold") is not None:
            threshold = float(entry["threshold"])

    if threshold is None:
        raise ValueError(
            f"Could not find best_threshold in run_metrics.json or metadata.json inside {model_dir}"
        )
    return model_key, model_path, threshold


def load_bundle(
    model_dir: Path,
    model_key: str | None = None,
    allowed_roots: tuple[Path, ...] = TRUSTED_MODEL_ROOTS,
) -> PredictionBundle:
    """Load preprocessing.json, threshold, and model weights for inference."""
    bundle_dir = Path(model_dir)
    supported, reason = check_prediction_support(bundle_dir)
    if not supported:
        raise ValueError(f"{bundle_dir}: {reason}")

    prep_spec = json.loads((bundle_dir / "preprocessing.json").read_text(encoding="utf-8"))
    resolved_key, model_path, threshold = _resolve_model_and_threshold(bundle_dir, model_key)
    model_spec = get_model(resolved_key)
    model = load_model(model_spec, model_path, allowed_roots=allowed_roots)

    n_expected = expected_n_features(model)
    n_spec = len(prep_spec["feature_columns"])
    if n_expected is not None and n_expected != n_spec:
        raise ValueError(
            f"Model '{resolved_key}' expects {n_expected} features, "
            f"but preprocessing.json defines {n_spec}"
        )

    target_info = prep_spec.get("target", {})
    return PredictionBundle(
        model_dir=bundle_dir,
        model_key=resolved_key,
        model_label=model_spec.label,
        spec=prep_spec,
        model=model,
        threshold=threshold,
        positive_class=str(target_info.get("positive_class", "1")),
        negative_class=str(target_info.get("negative_class", "0")),
        target_column=str(target_info.get("column", "target")),
    )


def read_csv_bytes(raw: bytes, max_rows: int | None = None) -> pd.DataFrame:
    """Parse uploaded CSV bytes with the exact same separator/NA rules as training."""
    for encoding in ENCODINGS:
        try:
            text = raw.decode(encoding)
            sample = "\n".join(text.splitlines()[:50])
            sep = detect_separator(sample)
            df = pd.read_csv(
                io.StringIO(text),
                sep=sep,
                nrows=max_rows + 1 if max_rows is not None else None,
                keep_default_na=False,
                na_values=[""],
                low_memory=False,
            )
            df.columns = [str(c).strip() for c in df.columns]
            if max_rows is not None and len(df) > max_rows:
                raise InputValidationError(
                    f"CSV exceeds maximum allowed rows ({max_rows:,}); split the file and retry"
                )
            return df
        except UnicodeDecodeError:
            continue
    raise InputValidationError("Could not decode CSV file as UTF-8 or Latin-1")


def predict_dataframe(
    bundle: PredictionBundle, df: pd.DataFrame, *, include_inputs: bool = True
) -> tuple[pd.DataFrame, list[str]]:
    """Validate and transform raw rows, returning predictions and warnings."""
    if df.empty:
        raise InputValidationError("Input CSV has 0 data rows")

    X_feat, warnings = transform_features(df, bundle.spec, strict=True)
    probs = model_predict_proba(bundle.model, X_feat)
    preds = np.where(probs >= bundle.threshold, bundle.positive_class, bundle.negative_class)

    out = pd.DataFrame({
        "probability": probs,
        "predicted_label": preds,
    }, index=df.index)
    if include_inputs:
        for col in df.columns:
            if col not in out.columns:
                out[col] = df[col]
    return out, warnings


def predict_one(bundle: PredictionBundle, row: dict[str, Any]) -> dict[str, Any]:
    """Validate and score a single feature dict using the same inference path."""
    df = pd.DataFrame([row])
    # Convert JSON booleans/numbers/empty strings cleanly while preserving missing/None cells.
    for col in df.columns:
        df[col] = df[col].map(lambda v: np.nan if v is None or v == "" else v)
    out, warnings = predict_dataframe(bundle, df, include_inputs=False)
    return {
        "probability": float(out["probability"].iloc[0]),
        "predicted_label": str(out["predicted_label"].iloc[0]),
        "threshold": float(bundle.threshold),
        "positive_class": bundle.positive_class,
        "negative_class": bundle.negative_class,
        "warnings": warnings,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run inference using a trained model + preprocessing.json")
    p.add_argument("--model", type=Path, required=True,
                   help="Directory containing preprocessing.json, model file, and run_metrics.json")
    p.add_argument("--model-name", default=None,
                   help="Model key to load when --model folder holds multiple models (e.g. xgboost)")
    p.add_argument("--input", type=Path, required=True, help="Path to new raw CSV rows")
    p.add_argument("--output", type=Path, required=True, help="Output CSV path for predictions")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )

    bundle = load_bundle(args.model, model_key=args.model_name)
    df = read_dataset(args.input)
    result, warnings = predict_dataframe(bundle, df, include_inputs=True)
    for w in warnings:
        logger.warning("%s", w)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    logger.info(
        "Predicted %d row(s) with %s (threshold=%.2f) -> %s",
        len(result), bundle.model_label, bundle.threshold, args.output,
    )


if __name__ == "__main__":
    try:
        main()
    except (InputValidationError, ValueError, FileNotFoundError, PermissionError) as exc:
        logger.error("Prediction failed: %s", exc)
        sys.exit(1)
