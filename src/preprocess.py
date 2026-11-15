"""Stage 1: Universal validation & preprocessing for any binary-classification CSV.

Pipeline (all steps are dataset-agnostic):
    1. Load the CSV and normalise text cells (strip whitespace, blank -> NaN).
       This neutralises the classic " " trap in every string column.
    2. Drop rows with a missing target, then encode the target to 1/0.
    3. Stratified 80/20 split. Every later decision (which columns to drop, column types,
       fill values, categories, frequencies) is learned on the TRAINING rows only and then
       applied unchanged to the test rows, so the test set never shapes the features.
    4. Drop useless features: ID-like columns (every or nearly every value unique),
       constant columns, all-NaN columns and features that are (near-)perfect copies of
       the target (leakage).
    5. Decide each column's type. Numbers stored as text (e.g. "29.85", or "NULL"/"NA"
       next to numbers) become numeric; integer codes stored as text with many distinct
       values (e.g. agent or company IDs) become categories, not quantities.
    6. Impute: median for numerics. Categories get the mode, or an explicit "missing"
       category when at least 5% of the values are missing.
    7. Encode categories in tiers: one-hot up to --max-categories distinct values,
       frequency encoding (share of training rows with that value) above that.
    8. Flag (never drop) columns that look like leakage: outcome-style names, and
       columns that predict the target almost perfectly on their own. train.py adds a
       third check (one column dominating the SHAP values).
    9. Parquet + metadata.json saying how every column was handled and why.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger("preprocess")

PREPROCESSING_VERSION = 1

# Tokens recognised as the "positive" / "negative" class of a binary target.
POSITIVE_TOKENS = {"yes", "y", "true", "t", "1", "positive", "pos"}
NEGATIVE_TOKENS = {"no", "n", "false", "f", "0", "negative", "neg"}
STRING_DTYPES = ["object", "category", "string"]
# Placeholders that mean "no value" when they sit in an otherwise numeric column.
NULL_TOKENS = {"null", "na", "n/a", "nan", "none", "?", "#n/a", "<na>"}
CODE_MIN_UNIQUE = 20         # integer text columns with more distinct values are codes, not counts
ID_UNIQUE_SHARE = 0.9        # text columns with this share of distinct values are identifiers
MISSING_CATEGORY_SHARE = 0.05
MISSING_LABEL = "missing"
# Leakage warnings (flagged for the user, never dropped automatically)
OUTCOME_NAME_WORDS = {"status", "score", "date", "reason", "outcome", "result"}
GENERIC_NAME_WORDS = {"is", "has", "the", "of", "a", "label", "value", "target", "flag", "class", "y"}
SINGLE_FEATURE_AUC = 0.95
SINGLE_FEATURE_MAX_ROWS = 20_000
MODEL_FILE_SUFFIXES = (".json", ".txt", ".cbm", ".joblib")


class DataValidationError(ValueError):
    """Raised when the uploaded dataset cannot be used for binary classification."""


class InputValidationError(ValueError):
    """Raised when new inference data violates the fitted preprocessing schema."""


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )


# --------------------------------------------------------------------------- #
# Loading & text cleaning
# --------------------------------------------------------------------------- #
CANDIDATE_SEPARATORS = [",", ";", "\t", "|"]
ENCODINGS = ["utf-8-sig", "latin-1"]  # utf-8 (with/without BOM) first; latin-1 never fails


def detect_separator(sample: str) -> str:
    """Pick the delimiter that splits the first lines into the same (>1) number of fields.

    Uses the csv module per candidate so delimiters inside quoted cells
    (e.g. "Bandung, Jawa") are not miscounted. Falls back to a comma.
    """
    best_sep, best_fields = ",", 1
    for sep in CANDIDATE_SEPARATORS:
        try:
            counts = [len(r) for r in csv.reader(io.StringIO(sample), delimiter=sep) if r]
        except csv.Error:
            continue
        if len(counts) < 2:
            continue
        mode = max(set(counts), key=counts.count)
        consistent = counts.count(mode) / len(counts) >= 0.9
        if consistent and mode > best_fields:
            best_sep, best_fields = sep, mode
    return best_sep


def read_dataset(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """Read a delimited text file, auto-detecting the separator and encoding."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    for encoding in ENCODINGS:
        try:
            with open(path, encoding=encoding, newline="") as f:
                sample = "".join(f.readline() for _ in range(50))
            sep = detect_separator(sample)
            # keep_default_na=False keeps literal " " cells intact so we can detect them
            # explicitly; only truly empty cells become NaN at read time.
            df = pd.read_csv(path, sep=sep, encoding=encoding, nrows=nrows,
                             keep_default_na=False, na_values=[""], low_memory=False)
            break
        except UnicodeDecodeError:
            continue
    df.columns = [str(c).strip() for c in df.columns]
    df.attrs["separator"], df.attrs["encoding"] = sep, encoding
    return df


def load_csv(path: Path) -> pd.DataFrame:
    df = read_dataset(path)
    if df.empty:
        raise DataValidationError("The uploaded CSV has no rows")
    if df.shape[1] < 2:
        raise DataValidationError(
            f"Only 1 column was detected (separator {df.attrs['separator']!r}); "
            "check that the file is a valid delimited text file"
        )
    logger.info("Loaded %s: %d rows x %d cols (separator=%r, encoding=%s)",
                path, *df.shape, df.attrs["separator"], df.attrs["encoding"])
    return df


def clean_string_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace in every string column; blank / whitespace-only -> NaN."""
    for col in df.select_dtypes(include=STRING_DTYPES).columns:
        stripped = df[col].astype("string").str.strip()
        n_blank = int((stripped == "").sum())
        if n_blank:
            logger.warning("Space trap: %d blank/whitespace cell(s) in '%s' -> NaN", n_blank, col)
        df[col] = stripped.replace("", pd.NA).astype(object).where(stripped.notna() & (stripped != ""), np.nan)
    return df


# --------------------------------------------------------------------------- #
# Target handling
# --------------------------------------------------------------------------- #
def _normalise_label(value) -> str:
    """'Yes ' -> 'yes', 1.0 -> '1', True -> 'true'."""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value)).lower()
    try:
        f = float(value)
        if f.is_integer():
            return str(int(f))
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower()


def encode_target(y: pd.Series) -> tuple[pd.Series, dict]:
    """Map a 2-class column to 1/0. Returns the encoded series and the mapping used."""
    counts = y.value_counts()
    if len(counts) != 2:
        raise DataValidationError(
            f"Target '{y.name}' must have exactly 2 classes for binary classification; "
            f"found {len(counts)}: {counts.index.tolist()[:10]}"
        )
    classes = list(counts.index)
    norm = {c: _normalise_label(c) for c in classes}
    pos = [c for c in classes if norm[c] in POSITIVE_TOKENS]
    neg = [c for c in classes if norm[c] in NEGATIVE_TOKENS]

    if len(pos) == 1 and len(neg) == 1:
        positive = pos[0]
        reason = "recognised yes/true/1-style label"
    else:
        positive = counts.idxmin()  # minority class is normally the one of interest
        reason = "minority class (no yes/no-style labels recognised)"
    negative = next(c for c in classes if c != positive)

    logger.info("Target classes: positive(1)=%r, negative(0)=%r [%s]", positive, negative, reason)
    encoded = (y == positive).astype(int)
    mapping = {"positive_class": str(positive), "negative_class": str(negative), "reason": reason}
    return encoded, mapping


# --------------------------------------------------------------------------- #
# Column typing helpers
# --------------------------------------------------------------------------- #
def _is_null_token(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype(str).str.strip().str.lower().isin(NULL_TOKENS)


def _map_bool_tokens(series: pd.Series) -> pd.Series:
    """Map case-insensitive 'true'/'false' text tokens to 1.0/0.0 before numeric parsing."""
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return series

    def _conv(val):
        if pd.isna(val):
            return val
        if isinstance(val, (bool, np.bool_)):
            return 1.0 if val else 0.0
        if isinstance(val, str):
            low = val.strip().lower()
            if low == "true":
                return 1.0
            if low == "false":
                return 0.0
        return val

    return series.map(_conv)


def _as_number(series: pd.Series) -> pd.Series:
    """Text/bool/numeric -> float, with NULL/NA tokens and +/-inf mapped to NaN."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float).replace([np.inf, -np.inf], np.nan)
    mapped = _map_bool_tokens(series.mask(_is_null_token(series)))
    out = pd.to_numeric(mapped, errors="coerce").astype(float)
    return out.replace([np.inf, -np.inf], np.nan)


def _numeric_text(series: pd.Series) -> pd.Series | None:
    """Parsed values of a text column whose non-null, non-token values are all numbers."""
    values = series[series.notna() & ~_is_null_token(series)]
    parsed = pd.to_numeric(values, errors="coerce")
    return parsed if len(values) and parsed.notna().all() else None


def _as_category(series: pd.Series, tokens_are_missing: bool) -> pd.Series:
    """Values as strings (1.0 -> '1'), NaN kept; optionally NULL/NA tokens -> NaN."""
    out = series.map(lambda v: v if pd.isna(v) else _normalise_label(v) if isinstance(v, (int, float, np.number)) else str(v).strip())
    return out.mask(_is_null_token(out)) if tokens_are_missing else out


# --------------------------------------------------------------------------- #
# Feature cleaning (learned on the training rows)
# --------------------------------------------------------------------------- #
def _categorical_error_reduction(series: pd.Series, y: pd.Series) -> float:
    """Share of the majority-class baseline's errors removed by predicting the target
    from the column's categories alone (1.0 = the column perfectly determines y)."""
    mask = series.notna()
    y_m = y[mask]
    baseline_errors = min(int(y_m.sum()), int((1 - y_m).sum()))
    if baseline_errors == 0:
        return 0.0
    ct = pd.crosstab(series[mask], y_m)
    category_errors = int((ct.sum(axis=1) - ct.max(axis=1)).sum())
    return 1.0 - category_errors / baseline_errors


def _is_integer_like(series: pd.Series) -> bool:
    """True for non-boolean integer columns, or float columns holding only whole numbers (e.g. ints with NaNs)."""
    if pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_integer_dtype(series):
        return True
    if pd.api.types.is_float_dtype(series):
        vals = series.dropna().to_numpy(dtype=float)
        return len(vals) > 0 and bool(np.all(np.isfinite(vals)) and np.all(np.mod(vals, 1) == 0))
    return False


def drop_useless_features(
    X: pd.DataFrame, y: pd.Series, max_categories: int | None = None, leakage_threshold: float = 0.98
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Drop ID-like, constant, empty and target-leaking columns.

    max_categories is only for older callers (notebook.ipynb): when given, text columns with
    more categories are dropped as before. The pipeline passes None and frequency-encodes them.
    """
    n_rows = len(X)
    dropped: dict[str, str] = {}

    for col in X.columns:
        series = X[col]
        n_unique = series.nunique(dropna=True)
        n_present = int(series.notna().sum())
        is_float = pd.api.types.is_float_dtype(series)
        is_bool = pd.api.types.is_bool_dtype(series)
        text = not pd.api.types.is_numeric_dtype(series) and not is_bool

        if series.isna().all():
            dropped[col] = "all values missing"
        elif n_unique <= 1:
            dropped[col] = "constant column"
        elif n_rows > 1 and series.notna().all() and n_unique == n_rows and not is_float:
            dropped[col] = "ID-like (every value is unique)"
        elif _is_integer_like(series) and n_present >= 20 and n_unique / n_present >= 0.95:
            dropped[col] = f"ID-like ({n_unique} distinct integer values in {n_present} rows)"
        elif text and n_present >= 20 and n_unique / n_present >= ID_UNIQUE_SHARE and _numeric_text(series) is None:
            # Free text or identifiers: almost one category per row, nothing to learn from.
            # Numbers stored as text (prices, totals) are kept; they become numeric later.
            dropped[col] = f"ID-like ({n_unique} distinct values in {n_present} rows)"
        elif max_categories is not None and text and n_unique > max_categories and _numeric_text(series) is None:
            dropped[col] = f"high-cardinality text ({n_unique} categories > {max_categories})"

    # Leakage guard: features that (almost) reproduce the target.
    for col in X.columns:
        if col in dropped:
            continue
        series = X[col]
        # (a) numeric features: near-perfect linear correlation with the 1/0 target.
        numeric = _as_number(series)
        if numeric.notna().sum() >= 2 and numeric.nunique() >= 2:
            corr = numeric.fillna(numeric.median()).corr(y)
            if pd.notna(corr) and abs(corr) >= leakage_threshold:
                dropped[col] = f"target leakage (|corr with target| = {abs(corr):.3f})"
                continue
        # (b) text/categorical features: categories that (almost) determine the target,
        #     e.g. a "Yes/No" copy of the target stored under another name.
        if not pd.api.types.is_numeric_dtype(series):
            removed = _categorical_error_reduction(series, y)
            if removed >= leakage_threshold and n_rows / max(series.nunique(), 1) >= 20:
                dropped[col] = f"target leakage (categories explain {removed:.1%} of the target)"

    for col, why in dropped.items():
        logger.warning("Dropping column '%s': %s", col, why)
    logger.info("Dropped %d column(s); %d feature(s) remain", len(dropped), X.shape[1] - len(dropped))
    return X.drop(columns=list(dropped)), dropped


def plan_columns(X: pd.DataFrame, max_categories: int) -> dict[str, dict]:
    """Decide type, fill value and encoding of every column from the training rows."""
    plan: dict[str, dict] = {}
    for col in X.columns:
        series = X[col]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            entry = {"encoding": "numeric", "is_code": False, "why": "numeric column"}
        else:
            parsed = _numeric_text(series)
            is_code = (parsed is not None and bool(np.all(np.mod(parsed, 1) == 0))
                       and parsed.nunique() > CODE_MIN_UNIQUE)
            if parsed is not None and not is_code:
                entry = {"encoding": "numeric", "is_code": False, "why": "numbers stored as text"}
            else:
                entry = {"encoding": "category", "tokens_are_missing": is_code, "is_code": is_code,
                         "why": f"integer codes stored as text ({parsed.nunique()} distinct)" if is_code
                         else "text categories"}
        if entry["encoding"] == "numeric":
            values = _as_number(series)
            entry["fill"] = float(values.median()) if values.notna().any() else 0.0
            if values.isna().any():
                logger.info("'%s': %d missing -> median %.4g", col, int(values.isna().sum()), entry["fill"])
        else:
            values = _as_category(series, entry["tokens_are_missing"])
            missing_share = float(values.isna().mean())
            if missing_share >= MISSING_CATEGORY_SHARE or values.isna().all():
                entry["fill"] = MISSING_LABEL
            else:
                entry["fill"] = str(values.mode(dropna=True).iloc[0]) if values.notna().any() else MISSING_LABEL
            values = values.fillna(entry["fill"])
            n_cat = int(values.nunique())
            entry["n_categories"] = n_cat
            if n_cat <= max_categories:
                entry["encoding"] = "one_hot"
                entry["categories"] = sorted(str(v) for v in values.unique().tolist())
            else:
                entry["encoding"] = "frequency"
                entry["frequencies"] = {str(k): float(v) for k, v in values.value_counts(normalize=True).to_dict().items()}
                entry["why"] += f"; {n_cat} categories > {max_categories}"
        plan[col] = entry
    return plan


def build_features(X: pd.DataFrame, plan: dict[str, dict]) -> tuple[pd.DataFrame, list[str]]:
    """Apply a plan to any rows. Returns the features and each feature's source column.

    Categories the training rows never had get all-zero one-hot columns and frequency 0.
    """
    parts, sources = {}, []
    for col, entry in plan.items():
        if entry["encoding"] == "numeric":
            parts[col] = _as_number(X[col]).fillna(entry["fill"])
            sources.append(col)
            continue
        values = _as_category(X[col], entry["tokens_are_missing"]).fillna(entry["fill"])
        if entry["encoding"] == "one_hot":
            for cat in entry["categories"][1:]:  # first category dropped, like drop_first=True
                parts[f"{col}_{cat}"] = (values == cat).astype(np.uint8)
                sources.append(col)
        else:
            parts[f"{col}_freq"] = values.map(entry["frequencies"]).astype(float).fillna(0.0)
            sources.append(col)
    return pd.DataFrame(parts, index=X.index), sources


def _validate_numeric_column(series: pd.Series, col: str) -> list[str]:
    """Return human-readable row errors for non-numeric or non-finite values in a numeric column."""
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        if pd.api.types.is_float_dtype(series):
            bad_inf = series.notna() & ~np.isfinite(series)
            if bad_inf.any():
                rows = [int(i) + 1 for i in series.index[bad_inf][:5]]
                return [f"Column '{col}' has non-finite (inf/-inf) value(s) at row(s) {rows}"]
        return []
    stripped = series.astype("string").str.strip()
    present = series.notna() & (stripped != "") & ~_is_null_token(series)
    if not present.any():
        return []
    mapped = _map_bool_tokens(stripped[present])
    parsed = pd.to_numeric(mapped, errors="coerce")
    bad = parsed.isna() | ~np.isfinite(parsed)
    if not bad.any():
        return []
    errors = []
    for idx in parsed.index[bad][:5]:
        raw_val = series.loc[idx]
        hint = "a finite number" if pd.notna(parsed.loc[idx]) else "a number"
        errors.append(f"Row {int(idx) + 1}, column '{col}': expected {hint}, got {raw_val!r}")
    extra = int(bad.sum()) - min(int(bad.sum()), 5)
    if extra > 0:
        errors.append(f"...and {extra} more non-numeric value(s) in column '{col}'")
    return errors


def fit_preprocessing(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    *,
    target: str,
    target_mapping: dict,
    excluded: list[str],
    max_categories: int,
    leakage_threshold: float,
    test_size: float,
    random_state: int,
) -> tuple[dict, pd.DataFrame, dict[str, str], list[str]]:
    """Learn every preprocessing rule from the training split only.

    Returns (preprocessing_spec, transformed_X_tr, dropped_columns, feature_sources).
    """
    X_clean, dropped = drop_useless_features(X_tr, y_tr, leakage_threshold=leakage_threshold)
    if X_clean.shape[1] == 0:
        raise DataValidationError("No usable feature columns remain after cleaning")

    plan = plan_columns(X_clean, max_categories)
    for col, entry in plan.items():
        if entry["encoding"] == "frequency" or entry.get("tokens_are_missing"):
            logger.info("'%s': %s -> %s encoding", col, entry["why"], entry["encoding"])

    # Run build_features once to determine the exact sanitized feature names and order.
    raw_feats, sources = build_features(X_clean, plan)
    final_names = safe_feature_names(list(raw_feats.columns), reserved={target})

    # Attach exact final feature_names to each column entry in order.
    cursor = 0
    for col, entry in plan.items():
        if entry["encoding"] == "one_hot":
            encoded_cats = entry["categories"][1:]
            count = len(encoded_cats)
            entry["encoded_categories"] = encoded_cats
            entry["feature_names"] = final_names[cursor:cursor + count]
        else:
            count = 1
            entry["feature_names"] = final_names[cursor:cursor + 1]
        cursor += count

    expected_columns = []
    columns_spec = {}
    for col, entry in plan.items():
        raw_kind = "numeric" if entry["encoding"] == "numeric" else "categorical"
        expected_columns.append({
            "name": col,
            "type": raw_kind,
            "is_code": bool(entry.get("is_code", False)),
            "encoding": entry["encoding"],
            "default": entry["fill"],
        })
        col_spec = {
            "raw_type": raw_kind,
            "encoding": entry["encoding"],
            "is_code": bool(entry.get("is_code", False)),
            "tokens_are_missing": bool(entry.get("tokens_are_missing", False)),
            "fill": entry["fill"],
            "feature_names": entry["feature_names"],
            "why": entry["why"],
        }
        if entry["encoding"] == "one_hot":
            col_spec["categories"] = entry["categories"]
            col_spec["encoded_categories"] = entry["encoded_categories"]
            col_spec["n_categories"] = entry["n_categories"]
        elif entry["encoding"] == "frequency":
            col_spec["frequencies"] = entry["frequencies"]
            col_spec["n_categories"] = entry["n_categories"]
        columns_spec[col] = col_spec

    spec = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fitted_on": "training split only",
        "target": {
            "column": target,
            "positive_class": str(target_mapping["positive_class"]),
            "negative_class": str(target_mapping["negative_class"]),
            "reason": target_mapping["reason"],
        },
        "expected_columns": expected_columns,
        "dropped_columns": dropped,
        "excluded_columns": list(excluded),
        "code_columns": [col for col, e in plan.items() if e.get("is_code")],
        "whitespace_handling": {
            "strip_whitespace": True,
            "blank_to_nan": True,
            "null_tokens": sorted(NULL_TOKENS),
        },
        "columns": columns_spec,
        "feature_columns": final_names,
        "feature_sources": dict(zip(final_names, sources)),
        "settings": {
            "max_categories": max_categories,
            "leakage_threshold": leakage_threshold,
            "test_size": test_size,
            "random_state": random_state,
        },
    }
    F_tr, _ = transform_features(X_clean, spec, strict=False)
    return spec, F_tr, dropped, sources


def transform_features(
    df_raw: pd.DataFrame, spec: dict, *, strict: bool = True
) -> tuple[pd.DataFrame, list[str]]:
    """Apply fitted preprocessing rules to raw rows (training, test, or inference).

    When strict=True (inference):
      - Missing required columns raise InputValidationError.
      - Unknown extra columns (neither required nor training-dropped/target) are ignored with a warning.
      - Non-numeric text in numeric columns raises InputValidationError with row numbers.
      - Unseen categories are encoded as all-zero one-hot / 0.0 frequency and reported as warnings.
    """
    if spec.get("preprocessing_version") != PREPROCESSING_VERSION:
        raise InputValidationError(
            f"Unsupported preprocessing schema version: {spec.get('preprocessing_version')!r}"
        )

    expected = [c["name"] for c in spec["expected_columns"]]
    expected_set = set(expected)
    ignored = (
        set(spec.get("dropped_columns", {}).keys())
        | set(spec.get("excluded_columns", []))
        | {spec["target"]["column"]}
    )

    warnings: list[str] = []
    if strict:
        missing_cols = [c for c in expected if c not in df_raw.columns]
        if missing_cols:
            raise InputValidationError(f"Missing required column(s): {', '.join(missing_cols)}")
        unknown_cols = [str(c) for c in df_raw.columns if c not in expected_set and c not in ignored]
        if unknown_cols:
            warnings.append(f"Ignored unknown column(s): {', '.join(unknown_cols)}")

    # Work on a clean copy of the expected columns with a 0-based index for clear row numbers.
    work = df_raw[expected].copy().reset_index(drop=True)
    work = clean_string_cells(work)

    if strict:
        type_errors: list[str] = []
        for col in expected:
            if spec["columns"][col]["encoding"] == "numeric":
                type_errors.extend(_validate_numeric_column(work[col], col))
        if type_errors:
            raise InputValidationError("; ".join(type_errors))

    parts: dict[str, pd.Series] = {}
    for col in expected:
        entry = spec["columns"][col]
        if entry["encoding"] == "numeric":
            parts[entry["feature_names"][0]] = _as_number(work[col]).fillna(float(entry["fill"]))
            continue

        values = _as_category(work[col], entry.get("tokens_are_missing", False)).fillna(entry["fill"])
        if entry["encoding"] == "one_hot":
            known = set(entry["categories"])
            if strict:
                unseen = sorted({str(v) for v in values[~values.isin(known)].unique()})
                if unseen:
                    sample = ", ".join(unseen[:5]) + ("..." if len(unseen) > 5 else "")
                    warnings.append(
                        f"Column '{col}': unseen category value(s) ({sample}) encoded as all-zero one-hot"
                    )
            for cat, feat_name in zip(entry["encoded_categories"], entry["feature_names"]):
                parts[feat_name] = (values == cat).astype(np.uint8)
        else:
            freq_map = entry["frequencies"]
            if strict:
                unseen = sorted({str(v) for v in values[~values.isin(freq_map)].unique()})
                if unseen:
                    sample = ", ".join(unseen[:5]) + ("..." if len(unseen) > 5 else "")
                    warnings.append(
                        f"Column '{col}': unseen category value(s) ({sample}) encoded with frequency 0"
                    )
            parts[entry["feature_names"][0]] = values.map(freq_map).astype(float).fillna(0.0)

    out = pd.DataFrame(parts)
    out.index = df_raw.index
    return out[spec["feature_columns"]], warnings


def _name_words(name: str) -> list[str]:
    """'reservation_status_date' / 'ChurnScore' / 'Churn Score' -> lowercase words."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return [w for w in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if w]


def leakage_warnings(
    X: pd.DataFrame, F: pd.DataFrame, sources: list[str], y: pd.Series, target: str, seed: int
) -> list[dict]:
    """Columns worth a second look before trusting the scores. Training rows only.

    * name: the column name ends in an outcome word (status, score, date, ...) or shares a
      word with the target's name; such columns are often filled in after the outcome.
    * single_feature: a small decision tree on that column alone reaches a cross-validated
      ROC-AUC >= SINGLE_FEATURE_AUC.
    """
    warnings: list[dict] = []
    target_words = set(_name_words(target)) - GENERIC_NAME_WORDS
    for col in X.columns:
        words = _name_words(col)
        shared = sorted((set(words) - GENERIC_NAME_WORDS) & target_words)
        if words and words[-1] in OUTCOME_NAME_WORDS:
            warnings.append({"column": col, "check": "name", "value": None,
                             "detail": f"the name ends in '{words[-1]}', which is often recorded after the outcome"})
        elif shared:
            warnings.append({"column": col, "check": "name", "value": None,
                             "detail": f"the name shares '{shared[0]}' with the target '{target}'"})

    if len(F) > SINGLE_FEATURE_MAX_ROWS:
        idx = train_test_split(F.index, train_size=SINGLE_FEATURE_MAX_ROWS, stratify=y, random_state=seed)[0]
        F, y = F.loc[idx], y.loc[idx]
    folds = min(3, int(y.value_counts().min()))
    if folds < 2:
        return warnings
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=max(5, len(F) // 200), random_state=seed)
    by_source: dict[str, list[str]] = {}
    for feature, source in zip(F.columns, sources):
        by_source.setdefault(source, []).append(feature)
    for source, features in by_source.items():
        proba = cross_val_predict(tree, F[features], y, cv=cv, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y, proba))
        if auc >= SINGLE_FEATURE_AUC:
            warnings.append({"column": source, "check": "single_feature", "value": round(auc, 4),
                             "detail": f"on its own it predicts the target with ROC-AUC {auc:.3f}"})
    for w in warnings:
        logger.warning("Possible leakage in '%s': %s", w["column"], w["detail"])
    return warnings


# Older helpers, kept for notebook.ipynb. They work on the whole table at once; the
# pipeline itself uses plan_columns/build_features, which learn from the training rows only.
def cast_numeric_strings(X: pd.DataFrame) -> pd.DataFrame:
    """Cast string columns whose non-null values are all numeric to float; fix bools."""
    for col in X.select_dtypes(include=STRING_DTYPES).columns:
        non_null = X[col].dropna()
        converted = pd.to_numeric(non_null, errors="coerce")
        if len(non_null) and converted.notna().all():
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
            logger.info("Cast text column '%s' to float", col)
    for col in X.select_dtypes(include="bool").columns:
        X[col] = X[col].astype(int)
    return X


def impute_missing(X: pd.DataFrame) -> pd.DataFrame:
    """Median for numeric columns, mode for categorical columns."""
    for col in X.columns:
        if X[col].isna().any():
            numeric = pd.api.types.is_numeric_dtype(X[col])
            X[col] = X[col].fillna(float(X[col].median()) if numeric else X[col].mode(dropna=True).iloc[0])
    return X


def one_hot_encode(X: pd.DataFrame, reserved: set[str]) -> pd.DataFrame:
    cat_cols = X.select_dtypes(include=STRING_DTYPES).columns.tolist()
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=np.uint8)
    X.columns = safe_feature_names(list(X.columns), reserved)
    return X


def safe_feature_names(columns: list[str], reserved: set[str]) -> list[str]:
    """Feature names every supported model accepts.

    XGBoost forbids '[', ']' and '<'; LightGBM forbids JSON characters (quotes, commas,
    colons, braces). Keep letters (any language), digits, '_', '.' and '-'; replace the
    rest, and guarantee uniqueness.
    """
    seen, new_cols = set(reserved), []
    for col in columns:
        name = re.sub(r"[^\w.\-]", "_", str(col))
        name = re.sub(r"_+", "_", name).strip("_") or "feature"
        base, i = name, 1
        while name in seen:
            i += 1
            name = f"{base}_{i}"
        seen.add(name)
        new_cols.append(name)
    return new_cols


def _json_safe_plan(plan: dict[str, dict]) -> dict[str, dict]:
    """What metadata.json reports per column (category lists are summarised)."""
    out = {}
    for col, entry in plan.items():
        item = {"encoding": entry["encoding"], "why": entry["why"]}
        if "n_categories" in entry:
            item["n_categories"] = entry["n_categories"]
        if entry.get("fill") == MISSING_LABEL and entry["encoding"] != "numeric":
            item["missing_as_category"] = True
        out[col] = item
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _dataset_slug(input_path: Path, explicit: str | None) -> str:
    raw = (explicit or input_path.stem or "dataset").strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    return slug or "dataset"


def _has_legacy_models_without_spec(target_dir: Path) -> bool:
    """True when target_dir holds older model files without preprocessing.json."""
    if not target_dir.exists() or (target_dir / "preprocessing.json").exists():
        return False
    return any(
        p.is_file() and (p.suffix in MODEL_FILE_SUFFIXES or p.name == "metadata.json")
        for p in target_dir.iterdir()
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Universal preprocessing for binary classification CSVs")
    p.add_argument("--target", required=True, help="Name of the target column to predict")
    p.add_argument("--input", type=Path, default=Path("data/raw/dataset.csv"))
    p.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--models-dir", type=Path, default=Path("models"),
                   help="Directory under which models/<dataset>/preprocessing.json is also saved")
    p.add_argument("--dataset", default=None,
                   help="Dataset folder name under --models-dir (defaults to sanitized input filename)")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--max-categories", type=int, default=50,
                   help="One-hot encode categorical columns with up to this many distinct values; "
                        "frequency-encode columns with more")
    p.add_argument("--leakage-threshold", type=float, default=0.98,
                   help="Drop features whose |correlation| with the target is >= this")
    p.add_argument("--exclude", action="append", default=[], metavar="COLUMN",
                   help="Column to leave out of training, e.g. one only known after the outcome. "
                        "Repeat for several columns; use --exclude=NAME for names starting with '-'")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def exclude_columns(df: pd.DataFrame, target: str, columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Drop user-excluded columns (validated: must exist and must not be the target)."""
    excluded = [c.strip() for c in dict.fromkeys(columns) if c.strip()]  # de-duplicate, keep order
    if target in excluded:
        raise DataValidationError(f"The target column '{target}' cannot also be excluded")
    unknown = [c for c in excluded if c not in df.columns]
    if unknown:
        raise DataValidationError(f"Columns to exclude not found: {unknown}")
    if excluded:
        logger.info("Excluding %d column(s) chosen by the user: %s", len(excluded), excluded)
    return df.drop(columns=excluded), excluded


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    logger.info("=== Stage 1: Preprocessing started (target='%s') ===", args.target)

    df = load_csv(args.input)
    if args.target not in df.columns:
        raise DataValidationError(f"Target column '{args.target}' not found. Columns: {list(df.columns)}")
    df, excluded = exclude_columns(df, args.target, args.exclude)

    df = clean_string_cells(df)

    n_before = len(df)
    df = df.dropna(subset=[args.target]).reset_index(drop=True)
    if len(df) < n_before:
        logger.warning("Dropped %d row(s) with a missing target", n_before - len(df))

    y, mapping = encode_target(df[args.target])
    X = df.drop(columns=[args.target])

    # Split first: everything below is learned on the training rows only.
    if y.value_counts().min() < 2:
        raise DataValidationError("Each class needs at least 2 samples for a stratified split")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=args.test_size, stratify=y,
                                              random_state=args.random_state)

    spec, F_tr, dropped, sources = fit_preprocessing(
        X_tr, y_tr,
        target=args.target,
        target_mapping=mapping,
        excluded=excluded,
        max_categories=args.max_categories,
        leakage_threshold=args.leakage_threshold,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    F_te, _ = transform_features(X_te, spec, strict=False)
    names = spec["feature_columns"]
    warnings = leakage_warnings(X_tr, F_tr, sources, y_tr, args.target, args.random_state)
    counts = pd.Series([e["encoding"] for e in spec["columns"].values()]).value_counts().to_dict()
    logger.info("Encoded %d column(s) %s -> %d feature(s)", len(spec["columns"]), counts, len(names))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    F_tr.assign(**{args.target: y_tr}).to_parquet(args.output_dir / "train.parquet", index=False)
    F_te.assign(**{args.target: y_te}).to_parquet(args.output_dir / "test.parquet", index=False)
    logger.info("Train: %s (positive rate %.3f) -> %s", F_tr.shape, y_tr.mean(), args.output_dir / "train.parquet")
    logger.info("Test:  %s (positive rate %.3f) -> %s", F_te.shape, y_te.mean(), args.output_dir / "test.parquet")

    spec_text = json.dumps(spec, indent=2)
    (args.output_dir / "preprocessing.json").write_text(spec_text, encoding="utf-8")
    logger.info("Saved preprocessing spec -> %s", args.output_dir / "preprocessing.json")

    if args.models_dir:
        dataset_dir = args.models_dir / _dataset_slug(args.input, args.dataset)
        if _has_legacy_models_without_spec(dataset_dir):
            logger.warning(
                "Skipped writing %s because legacy model files already exist without preprocessing.json",
                dataset_dir / "preprocessing.json",
            )
        else:
            dataset_dir.mkdir(parents=True, exist_ok=True)
            (dataset_dir / "preprocessing.json").write_text(spec_text, encoding="utf-8")
            logger.info("Saved preprocessing spec -> %s", dataset_dir / "preprocessing.json")

    compact_cols = {
        k: {
            "encoding": v["encoding"],
            "why": v["why"],
            "fill": v["fill"],
            **({"is_code": True} if v.get("is_code") else {}),
            **({"n_categories": v["n_categories"]} if "n_categories" in v else {}),
            **({"tokens_are_missing": True} if v.get("tokens_are_missing") else {}),
        }
        for k, v in spec["columns"].items()
    }
    meta = {
        "target": args.target, **mapping, "n_rows": int(len(df)), "n_train": int(len(F_tr)),
        "n_test": int(len(F_te)), "n_features": int(len(names)),
        "preprocessing_version": PREPROCESSING_VERSION,
        "excluded_columns": excluded, "dropped_columns": dropped,
        "columns": _json_safe_plan(compact_cols),
        "feature_sources": dict(zip(names, sources)),
        "leakage_warnings": warnings,
        "settings": {"max_categories": args.max_categories, "leakage_threshold": args.leakage_threshold,
                     "test_size": args.test_size, "random_state": args.random_state},
        "fitted_on": "training split only",
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    logger.info("=== Stage 1: Preprocessing finished ===")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.error("Preprocessing failed: %s", exc)
        logger.debug("Traceback", exc_info=True)
        sys.exit(1)
