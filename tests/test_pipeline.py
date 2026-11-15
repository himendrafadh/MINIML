"""Unit and round-trip tests for preprocessing, strict inference, and UI profiling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import preprocess as pr
import server as srv


def test_space_trap_and_na_token_numeric_parsing():
    raw = pd.DataFrame({
        "Total Charges": [" 100.5 ", "   ", "NA", "NULL", "200.5", " ? "],
        "cat": [" a ", "  ", "b", "a", "b", "a"],
    })
    cleaned = pr.clean_string_cells(raw.copy())
    assert pd.isna(cleaned.loc[1, "Total Charges"])
    assert pd.isna(cleaned.loc[1, "cat"])
    assert cleaned.loc[0, "Total Charges"] == "100.5"

    parsed = pr._numeric_text(cleaned["Total Charges"])
    assert parsed is not None
    nums = pr._as_number(cleaned["Total Charges"])
    assert nums.iloc[0] == pytest.approx(100.5)
    assert pd.isna(nums.iloc[1]) and pd.isna(nums.iloc[2]) and pd.isna(nums.iloc[3]) and pd.isna(nums.iloc[5])
    assert nums.iloc[4] == pytest.approx(200.5)

    # Server Column Explorer profiler must agree that numeric strings + "NA" are numeric.
    prof = srv.profile_column(raw["Total Charges"], len(raw))
    assert prof["kind"] == "numeric"


def test_boolean_tokens_and_inf_handling():
    df_train = pd.DataFrame({
        "is_vip": [True, True, False, False, True, False, False, True],
        "score": [1.0, 2.0, np.inf, 4.0, -np.inf, 6.0, 3.0, 5.0],
    })
    y_train = pd.Series([1, 0, 1, 0, 1, 0, 1, 0], name="y")

    spec, F_tr, _, _ = pr.fit_preprocessing(
        df_train,
        y_train,
        target="y",
        target_mapping={"positive_class": "1", "negative_class": "0", "reason": "test"},
        excluded=[],
        max_categories=50,
        leakage_threshold=0.98,
        test_size=0.2,
        random_state=42,
    )
    # +/-inf in training must be mapped to NaN and imputed with the finite median (3.5), never crashing.
    assert np.isfinite(F_tr.to_numpy()).all()
    assert F_tr["score"].iloc[2] == pytest.approx(3.5)
    assert F_tr["score"].iloc[4] == pytest.approx(3.5)

    # Strict inference: boolean columns arriving as strings with blanks must succeed.
    df_infer = pd.DataFrame({
        "is_vip": ["True", "false", "", " true "],
        "score": ["1.5", "2.5", "3.5", ""],
    })
    F_inf, warnings = pr.transform_features(df_infer, spec, strict=True)
    assert warnings == []
    assert list(F_inf["is_vip"]) == [1.0, 0.0, float(spec["columns"]["is_vip"]["fill"]), 1.0]
    assert F_inf["score"].iloc[3] == pytest.approx(3.5)

    # Strict inference must reject inf/-inf (both float and string forms).
    with pytest.raises(pr.InputValidationError, match="non-finite"):
        pr.transform_features(pd.DataFrame({"is_vip": ["True"], "score": [np.inf]}), spec, strict=True)
    with pytest.raises(pr.InputValidationError, match="expected a finite number"):
        pr.transform_features(pd.DataFrame({"is_vip": ["True"], "score": ["-inf"]}), spec, strict=True)


def test_leakage_guard_and_integer_id_detection():
    n = 30
    rng = np.random.default_rng(42)
    y = pd.Series(([0, 1] * (n // 2)), name="target")
    # customer_id is integer-valued with one missing cell (becomes float64 with 29/29 = 1.0 unique ratio)
    customer_id = np.arange(1000, 1000 + n, dtype=float)
    customer_id[0] = np.nan
    # int_id has 1 duplicate out of 30 rows (29/30 = 0.967 >= 0.95)
    int_id = np.arange(1, n + 1, dtype=int)
    int_id[-1] = int_id[0]

    X = pd.DataFrame({
        "customer_id": customer_id,
        "int_id": int_id,
        "text_id": [f"usr_{i}" for i in range(n)],
        "leaky_num": y.astype(float) * 10.0,
        "signal": rng.normal(0, 1, size=n),
    })

    cleaned, dropped = pr.drop_useless_features(X, y, leakage_threshold=0.98)
    assert "customer_id" in dropped
    assert "int_id" in dropped
    assert "text_id" in dropped
    assert "leaky_num" in dropped
    assert list(cleaned.columns) == ["signal"]


def test_end_to_end_preprocess_and_strict_transform_roundtrip(tmp_path: Path, monkeypatch):
    n = 60
    rng = np.random.default_rng(7)
    raw = pd.DataFrame({
        "tenure": rng.integers(1, 50, size=n),
        "total_charges": [f" {10.5 * i:.2f} " if i % 10 else " " for i in range(n)],
        "plan": [["Basic", "Pro", "Team", "Plus"][i % 4] for i in range(n)],
        "agent_code": ["NULL" if i % 12 == 0 else str(1000 + (i % 25)) for i in range(n)],
        "churn": ["Yes" if (i % 3 == 0) else "No" for i in range(n)],
    })
    csv_path = tmp_path / "sample.csv"
    proc_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    raw.to_csv(csv_path, index=False)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "preprocess.py",
            "--input",
            str(csv_path),
            "--target",
            "churn",
            "--output-dir",
            str(proc_dir),
            "--models-dir",
            str(models_dir),
            "--dataset",
            "sample_ds",
            "--max-categories",
            "10",
        ],
    )
    pr.main()

    spec_path = models_dir / "sample_ds" / "preprocessing.json"
    assert spec_path.is_file()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assert spec["preprocessing_version"] == 1
    assert spec["columns"]["agent_code"]["is_code"] is True
    assert spec["columns"]["agent_code"]["encoding"] == "frequency"

    # Inference on raw rows with target kept, extra unknown column, unseen category, and blank numeric.
    infer_raw = raw.head(4).copy()
    infer_raw["extra_col"] = "ignore_me"
    infer_raw.loc[0, "plan"] = "Enterprise"
    infer_raw.loc[1, "total_charges"] = " "

    X_inf, warnings = pr.transform_features(infer_raw, spec, strict=True)
    assert list(X_inf.columns) == spec["feature_columns"]
    assert len(X_inf) == 4
    assert any("extra_col" in w for w in warnings)
    assert any("Enterprise" in w for w in warnings)
    assert np.isfinite(X_inf.to_numpy()).all()
