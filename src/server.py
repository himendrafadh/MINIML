"""FastAPI backend for the MiniML web UI.

Serves the static front-end (src/static) and a small JSON API:

    GET  /api/health                       liveness probe
    GET  /api/dataset                      profile of the current dataset (404 if none)
    POST /api/dataset                      upload a CSV, profile its columns
    POST /api/dataset/sample               load the bundled sample CSV for instant demo
    GET  /api/models                       the models train.py can train
    POST /api/jobs        {"target": ..., "models": [...], "exclude": [...]}
                                           start preprocess.py (minus excluded columns), then
                                           train.py --models <csv> in the background
                                           (1 to 6 models; 2+ models produce a comparison)
    GET  /api/jobs/current                 the job that is running right now (or null)
    GET  /api/jobs/{job_id}                status, per-step logs and resulting run ids
    GET  /api/runs                         every row of outputs/experiments_log.csv
    GET  /api/runs/{run_id}                one run: metrics, threshold curve, files
    GET  /api/runs/{run_id}/files/{name}   a plot, the model or run_metrics.json
    GET  /api/experiments_log.csv          the raw DIY experiment log

The ML code is never imported here (except the shared CSV reader and the model registry's
names, which import no ML library): pipeline stages run as subprocesses, exactly like they
would from the command line.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from models import DEFAULT_MODEL, LEGACY_UNSUPPORTED_MESSAGE, MODELS, check_prediction_support
from predict import load_bundle, predict_dataframe, predict_one, read_csv_bytes
from preprocess import InputValidationError, NULL_TOKENS, read_dataset

# --------------------------------------------------------------------------- #
# Paths & constants
# --------------------------------------------------------------------------- #
SRC_DIR = Path(__file__).resolve().parent
# AUTOML_ROOT lets tests point data/ and outputs/ somewhere else.
ROOT = Path(os.getenv("AUTOML_ROOT", SRC_DIR.parent)).resolve()
RAW_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
SAMPLES_DIR = ROOT / "samples"
SAMPLE_DATASET_PATH = SAMPLES_DIR / "sample_customer_churn.csv"
DATASET_PATH = RAW_DIR / "dataset.csv"
DATASET_INFO_PATH = RAW_DIR / "dataset_info.json"
OUTPUT_DIR = ROOT / "outputs"
LOG_PATH = OUTPUT_DIR / "experiments_log.csv"
STATIC_DIR = SRC_DIR / "static"

STEP_TIMEOUT_S = 1800
MAX_DATASET_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB upload cap for training datasets
MAX_PREDICT_FILE_BYTES = 10 * 1024 * 1024    # 10 MB upload cap for CSV prediction
MAX_PREDICT_ROWS = 50_000                  # row cap for synchronous /api/predict calls
MAX_STORED_PREDICTIONS = 10
ALLOWED_EXTENSIONS = {".csv", ".tsv", ".txt"}
RUN_ID_RE = re.compile(r"^run_\d{8}_\d{6}$")
MODEL_MEDIA_TYPES = {".json": "application/json", ".txt": "text/plain"}
RUN_FILES = {
    "confusion_matrix.png": "image/png",
    "roc_curve.png": "image/png",
    "pr_curve.png": "image/png",
    "shap_summary.png": "image/png",
    "run_metrics.json": "application/json",
    # one model file per model type, e.g. xgboost_model.json, catboost_model.cbm
    **{spec.filename: MODEL_MEDIA_TYPES.get(Path(spec.filename).suffix, "application/octet-stream")
       for spec in MODELS.values()},
}
LEGACY_MODEL_LABEL = "XGBoost"  # log rows from before the Model column were XGBoost runs
NUMERIC_LOG_FIELDS = {
    "Max_Depth": int, "N_Estimators": int, "Learning_Rate": float, "Scale_Pos_Weight": float,
    "Best_Threshold": float, "F1_Score": float, "Precision": float, "Recall": float, "PR_AUC": float,
    "Accuracy": float, "ROC_AUC": float, "Train_Seconds": float,
}
# Training settings a job may choose (validated in start_job, passed to the CLI stages).
MODES = ("default", "tuned")
DEFAULT_MAX_CATEGORIES = 50
DEFAULT_TUNE_BUDGET = 20

app = FastAPI(title="MiniML", docs_url="/api/docs", redoc_url=None)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Dataset profiling (powers the column cards in the UI)
# --------------------------------------------------------------------------- #
def profile_column(series: pd.Series, n_rows: int) -> dict:
    text = series.astype("string").str.strip()
    missing = series.isna() | (text == "")
    values = series[~missing]
    is_null_tok = series.notna() & text.str.lower().isin(NULL_TOKENS)
    numeric_candidates = series[~(missing | is_null_tok)]
    as_number = pd.to_numeric(numeric_candidates, errors="coerce")
    is_numeric = (
        len(numeric_candidates) > 0
        and not pd.api.types.is_bool_dtype(series)
        and as_number.notna().all()
    )
    n_unique = int(values.astype(str).str.strip().nunique())

    info = {
        "name": str(series.name),
        "kind": "numeric" if is_numeric else "text",
        "n_missing": int((missing | is_null_tok).sum()) if is_numeric else int(missing.sum()),
        "n_unique": n_unique,
        "binary": n_unique == 2,
        "id_like": n_unique == n_rows and n_rows > 1 and not missing.any()
                   and not (is_numeric and pd.api.types.is_float_dtype(as_number)
                            and not np.all(np.mod(as_number[np.isfinite(as_number)], 1) == 0)),
    }

    finite = as_number[np.isfinite(as_number)] if is_numeric else None
    if is_numeric and n_unique > 10 and finite is not None and len(finite):
        counts, edges = np.histogram(finite.astype(float), bins=12)
        info["histogram"] = {
            "counts": counts.astype(int).tolist(),
            "min": float(edges[0]), "max": float(edges[-1]), "mean": float(finite.mean()),
        }
    else:
        counts = values.astype(str).str.strip().value_counts()
        info["top_values"] = [{"value": str(k), "count": int(v)} for k, v in counts.head(3).items()]
        info["other_count"] = int(counts.iloc[3:].sum())
    return info


def profile_dataset(path: Path, filename: str) -> dict:
    df = read_dataset(path)
    if df.empty:
        raise ValueError("the file has a header but no data rows")
    if df.shape[1] < 2:
        raise ValueError("only one column was detected; is this a delimited text file?")
    return {
        "filename": filename,
        "uploaded_at": now_iso(),
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "separator": df.attrs.get("separator", ","),
        "encoding": df.attrs.get("encoding", "utf-8"),
        "columns": [profile_column(df[c], len(df)) for c in df.columns],
    }


def load_dataset_info() -> dict | None:
    if not (DATASET_PATH.exists() and DATASET_INFO_PATH.exists()):
        return None
    try:
        return json.loads(DATASET_INFO_PATH.read_text())
    except (json.JSONDecodeError, OSError):
        return None


# --------------------------------------------------------------------------- #
# Background pipeline jobs (one at a time; state lives in memory)
# --------------------------------------------------------------------------- #
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
CURRENT_JOB_ID: str | None = None


def snapshot(job: dict) -> dict:
    with JOBS_LOCK:
        return json.loads(json.dumps(job))


def last_error_line(output: str) -> str:
    lines = [ln for ln in output.strip().splitlines() if ln.strip()]
    errors = [ln for ln in lines if "ERROR" in ln or "Error" in ln]
    line = (errors or lines or ["unknown error"])[-1]
    return line.split("| ")[-1].strip()


def normalize_requested_models(models: list[str] | str | None, model: str | None = None) -> list[str]:
    """Validate and deduplicate requested models (1..len(MODELS)), keeping order and legacy fallback."""
    if models is None and model is None:
        return [DEFAULT_MODEL]
    if models is None:
        raw = [model] if isinstance(model, str) else []
    elif isinstance(models, str):
        raw = [item.strip() for item in models.split(",") if item.strip()]
    else:
        raw = [item.strip() for item in models if isinstance(item, str) and item.strip()]
        if len(raw) != len(models):
            raise HTTPException(400, f"model names must be non-empty strings from: {', '.join(MODELS)}")

    if not raw:
        raise HTTPException(400, f"choose at least 1 model (max {len(MODELS)}) from: {', '.join(MODELS)}")
    if len(raw) == 1 and raw[0].strip().lower() == "all":
        return list(MODELS.keys())

    lowered = [item.strip().lower() for item in raw]
    unknown = [m for m in lowered if m not in MODELS]
    if unknown:
        raise HTTPException(
            400,
            f"unknown model(s): {', '.join(dict.fromkeys(unknown))}. "
            f"choose 1-{len(MODELS)} from: {', '.join(MODELS)}",
        )
    if len(lowered) > len(MODELS):
        raise HTTPException(400, f"choose at most {len(MODELS)} models")
    selected = list(dict.fromkeys(lowered))  # drop duplicates, keep order
    if not 1 <= len(selected) <= len(MODELS):
        raise HTTPException(400, f"choose between 1 and {len(MODELS)} models from: {', '.join(MODELS)}")
    return selected


def build_steps(models: list[str]) -> list[dict]:
    """One preprocessing step, then one training step running train.py --models <csv>."""
    labels = ", ".join(MODELS[key].label for key in models)
    train_label = (
        f"Train {labels}, tune the threshold, explain the model"
        if len(models) == 1
        else f"Train and compare {len(models)} models: {labels}"
    )
    steps = [
        {"key": "preprocess", "model": None, "models": [], "label": "Validate and preprocess the data"},
        {"key": "train_models", "model": models[0] if len(models) == 1 else None, "models": list(models), "label": train_label},
    ]
    for step in steps:
        step.update({"status": "waiting", "log": "", "run_id": None, "run_ids": [], "started_at": None, "finished_at": None})
    return steps


def step_command(step: dict, target: str, job: dict) -> list[str]:
    """CLI call for one step. Every setting is passed explicitly, so a job never falls back
    to a different default than the one it shows; the run records them in run_metrics.json."""
    if step["key"] == "preprocess":
        # "--exclude=NAME" (one token) so column names starting with '-' are not read as options
        return [sys.executable, str(SRC_DIR / "preprocess.py"), "--target", target,
                "--max-categories", str(job["max_categories"]),
                *[f"--exclude={name}" for name in job["exclude"]]]
    selected = step.get("models") or ([step["model"]] if step.get("model") else job["models"])
    return [sys.executable, str(SRC_DIR / "train.py"), "--target", target, "--models", ",".join(selected),
            "--mode", job["mode"], "--tune-budget", str(job["tune_budget"])]


def run_job(job_id: str, target: str) -> None:
    """Run the steps in order and stop at the first failure.

    Runs that finished before a failure stay in the experiment log and in job["run_ids"].
    """
    global CURRENT_JOB_ID
    job = JOBS[job_id]
    try:
        for step in job["steps"]:
            with JOBS_LOCK:
                step["status"], step["started_at"] = "running", now_iso()
            timeout_s = (
                max(STEP_TIMEOUT_S, 300 * max(1, len(job["models"])))
                if step["key"] != "preprocess" and job["mode"] == "tuned"
                else STEP_TIMEOUT_S
            )
            try:
                result = subprocess.run(
                    step_command(step, target, job),
                    cwd=ROOT, capture_output=True, text=True, timeout=timeout_s,
                )
                output = (result.stdout + result.stderr).strip()
                failed = result.returncode != 0
                error = last_error_line(output) if failed else None
            except subprocess.TimeoutExpired:
                output, failed = "", True
                error = f"step timed out after {timeout_s // 60} minutes"

            found = list(dict.fromkeys(re.findall(r"run_\d{8}_\d{6}", output))) if step["key"] != "preprocess" else []
            trained_models: list[str] = []
            best_run_id: str | None = None
            best_key = (-1.0, -1.0)
            for rid in found:
                rm = read_run_metrics(rid)
                mkey = rm.get("model")
                if mkey:
                    trained_models.append(mkey)
                mscores = rm.get("metrics") or {}
                score = (float(mscores.get("f1") or -1.0), float(mscores.get("pr_auc") or -1.0))
                if score > best_key:
                    best_key = score
                    best_run_id = rid

            with JOBS_LOCK:
                step["log"], step["finished_at"] = output, now_iso()
                step["status"] = "failed" if failed else "done"
                if found:
                    step["run_ids"] = found
                    step["run_id"] = best_run_id or found[-1]
                    job["run_ids"].extend(rid for rid in found if rid not in job["run_ids"])
                    job["best_run_id"] = best_run_id or found[-1]
                    job["run_id"] = job["best_run_id"]
                    job["trained_models"] = trained_models
                if failed:
                    job["status"], job["error"] = "failed", error
            if failed:
                return

        with JOBS_LOCK:
            job["status"] = "succeeded"
    except Exception as exc:  # noqa: BLE001 - surface anything unexpected to the UI
        with JOBS_LOCK:
            job["status"], job["error"] = "failed", f"internal error: {exc}"
    finally:
        with JOBS_LOCK:
            job["finished_at"] = now_iso()
            CURRENT_JOB_ID = None


# --------------------------------------------------------------------------- #
# Run history (reads the DIY logger's files)
# --------------------------------------------------------------------------- #
def png_size(path: Path) -> tuple[int, int] | None:
    with path.open("rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return struct.unpack(">II", head[16:24])


def read_run_metrics(run_id: str) -> dict:
    path = OUTPUT_DIR / run_id / "run_metrics.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def read_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    try:
        with LOG_PATH.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except (OSError, csv.Error) as exc:
        raise HTTPException(500, f"could not read experiments_log.csv: {exc}") from exc

    runs = []
    for row in rows:
        run = {"run_id": row.get("Timestamp", ""), "target": row.get("Target_Column", ""),
               "model_label": row.get("Model") or LEGACY_MODEL_LABEL, "mode": row.get("Mode") or "default"}
        for field, cast in NUMERIC_LOG_FIELDS.items():
            try:
                run[field.lower()] = cast(float(row[field]))
            except (KeyError, TypeError, ValueError):
                run[field.lower()] = None
        metrics = read_run_metrics(run["run_id"])
        if run["accuracy"] is None:  # rows logged before the Accuracy column
            run["accuracy"] = metrics.get("metrics", {}).get("accuracy")
        run["positive_class"] = metrics.get("positive_class")
        runs.append(run)
    return runs


def run_or_404(run_id: str) -> dict:
    if not RUN_ID_RE.match(run_id):
        raise HTTPException(404, "run not found")
    for run in read_log():
        if run["run_id"] == run_id:
            return run
    raise HTTPException(404, "run not found")


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
class JobRequest(BaseModel):
    target: str
    models: list[str] | str | None = None
    model: str | None = None  # legacy single-model payload fallback
    exclude: list[str] = []   # columns to leave out, e.g. ones only known after the outcome
    mode: str = "default"     # "default" (fixed hyperparameters) or "tuned" (CV search on the training set)
    max_categories: int = DEFAULT_MAX_CATEGORIES  # one-hot up to this many values, frequency encoding above
    tune_budget: int = DEFAULT_TUNE_BUDGET        # tuned mode: candidates per model


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/models")
def list_models() -> list[dict]:
    return [{"key": spec.key, "label": spec.label, "default": spec.key == DEFAULT_MODEL}
            for spec in MODELS.values()]


@app.get("/api/dataset")
def get_dataset() -> dict:
    info = load_dataset_info()
    if info is None:
        raise HTTPException(404, "no dataset uploaded yet")
    return info


def _commit_profiled_dataset(source_path: Path, filename: str) -> dict:
    """Profile a staged CSV file and atomically install it as the active dataset."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    staged_path = RAW_DIR / f"upload_{token}.tmp"
    info_tmp = RAW_DIR / f"info_{token}.tmp"
    try:
        shutil.copyfile(source_path, staged_path)
        try:
            info = profile_dataset(staged_path, filename)
        except Exception as exc:  # noqa: BLE001 - any parse problem is a bad dataset
            raise HTTPException(400, f"could not read {filename}: {exc}") from exc

        info_text = json.dumps(info)
        with JOBS_LOCK:
            if CURRENT_JOB_ID is not None:
                raise HTTPException(409, "a training job is running; wait for it to finish first")
            info_tmp.write_text(info_text, encoding="utf-8")
            os.replace(staged_path, DATASET_PATH)
            os.replace(info_tmp, DATASET_INFO_PATH)
        return info
    finally:
        staged_path.unlink(missing_ok=True)
        info_tmp.unlink(missing_ok=True)


@app.post("/api/dataset/sample")
def load_sample_dataset() -> dict:
    """Load the bundled synthetic sample CSV through the same profiling pipeline as uploads."""
    if CURRENT_JOB_ID is not None:
        raise HTTPException(409, "a training job is running; wait for it to finish first")
    if not SAMPLE_DATASET_PATH.is_file():
        raise HTTPException(404, "sample dataset is not available on this server")
    return _commit_profiled_dataset(SAMPLE_DATASET_PATH, SAMPLE_DATASET_PATH.name)


@app.post("/api/dataset")
def upload_dataset(file: UploadFile = File(...)) -> dict:
    if CURRENT_JOB_ID is not None:
        raise HTTPException(409, "a training job is running; wait for it to finish first")
    name = Path(file.filename or "dataset.csv").name
    if Path(name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "upload a .csv, .tsv or .txt file")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    tmp_path = RAW_DIR / f"upload_{token}.tmp"
    try:
        total = 0
        with tmp_path.open("wb") as out:
            while True:
                chunk = file.file.read(64 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DATASET_UPLOAD_BYTES:
                    limit_mb = MAX_DATASET_UPLOAD_BYTES // (1024 * 1024)
                    raise HTTPException(413, f"file exceeds maximum allowed size ({limit_mb} MB)")
                out.write(chunk)
        return _commit_profiled_dataset(tmp_path, name)
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/jobs", status_code=202)
def start_job(req: JobRequest) -> dict:
    global CURRENT_JOB_ID
    info = load_dataset_info()
    if info is None:
        raise HTTPException(400, "upload a dataset first")
    if req.target not in {c["name"] for c in info["columns"]}:
        raise HTTPException(400, f"column '{req.target}' is not in the dataset")
    models = normalize_requested_models(req.models, req.model)
    columns = {c["name"] for c in info["columns"]}
    exclude = list(dict.fromkeys(req.exclude))
    if req.target in exclude:
        raise HTTPException(400, "the target column cannot also be excluded")
    unknown_cols = [c for c in exclude if c not in columns]
    if unknown_cols:
        raise HTTPException(400, f"columns to exclude are not in the dataset: {', '.join(unknown_cols)}")
    if len(columns) - len(exclude) < 2:
        raise HTTPException(400, "keep at least one feature column besides the target")
    if req.mode not in MODES:
        raise HTTPException(400, f"mode must be one of: {', '.join(MODES)}")
    if not 2 <= req.max_categories <= 1000:
        raise HTTPException(400, "max categories must be between 2 and 1000")
    if not 1 <= req.tune_budget <= 200:
        raise HTTPException(400, "tuning budget must be between 1 and 200 candidates")

    with JOBS_LOCK:
        if CURRENT_JOB_ID is not None:
            raise HTTPException(409, "another training job is already running")
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id, "target": req.target, "dataset": info["filename"], "models": models,
            "trained_models": [], "n_models": len(models), "best_run_id": None, "exclude": exclude,
            "mode": req.mode, "max_categories": req.max_categories, "tune_budget": req.tune_budget,
            "status": "running", "error": None, "run_id": None, "run_ids": [],
            "started_at": now_iso(), "finished_at": None,
            "steps": build_steps(models),
        }
        JOBS[job_id] = job
        CURRENT_JOB_ID = job_id
    threading.Thread(target=run_job, args=(job_id, req.target), daemon=True).start()
    return snapshot(job)


@app.get("/api/jobs/current")
def current_job() -> dict:
    job_id = CURRENT_JOB_ID
    return {"job": snapshot(JOBS[job_id]) if job_id else None}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    if job_id not in JOBS:
        raise HTTPException(404, "job not found (the server may have restarted)")
    return snapshot(JOBS[job_id])


@app.get("/api/runs")
def list_runs() -> list[dict]:
    return list(reversed(read_log()))  # newest first


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict:
    run = run_or_404(run_id)
    metrics = read_run_metrics(run_id)
    files = {}
    for name in RUN_FILES:
        path = OUTPUT_DIR / run_id / name
        if path.exists():
            entry = {"size": path.stat().st_size}
            if name.endswith(".png"):
                dims = png_size(path)
                if dims:
                    entry["width"], entry["height"] = dims
            files[name] = entry
    return {
        **run,
        "model": metrics.get("model", "xgboost"),
        "model_file": metrics.get("model_file", MODELS[DEFAULT_MODEL].filename),
        "hyperparameters": metrics.get("hyperparameters"),
        "tuning": metrics.get("tuning"),                      # None for default-mode and older runs
        "leakage_warnings": metrics.get("leakage_warnings", []),
        "preprocessing": metrics.get("preprocessing"),        # None for runs made before it was recorded
        "roc_auc": metrics.get("metrics", {}).get("roc_auc"),
        "baseline_accuracy": metrics.get("metrics", {}).get("baseline_accuracy"),
        "excluded_columns": metrics.get("excluded_columns", []),
        "threshold_source": metrics.get("threshold_source"),  # None for runs made before CV thresholds
        "negative_class": metrics.get("negative_class"),
        "n_train": metrics.get("n_train"),
        "n_test": metrics.get("n_test"),
        "n_features": metrics.get("n_features"),
        "threshold_curve": metrics.get("threshold_curve", []),
        "files": files,
    }


@app.get("/api/runs/{run_id}/files/{name}")
def get_run_file(run_id: str, name: str, download: bool = False) -> FileResponse:
    if not RUN_ID_RE.match(run_id) or name not in RUN_FILES:
        raise HTTPException(404, "file not found")
    path = OUTPUT_DIR / run_id / name
    if not path.exists():
        raise HTTPException(404, "file not found for this run")
    return FileResponse(path, media_type=RUN_FILES[name],
                        filename=f"{run_id}_{name}" if download else None)


@app.get("/api/experiments_log.csv")
def get_log_file() -> FileResponse:
    if not LOG_PATH.exists():
        raise HTTPException(404, "no runs logged yet")
    return FileResponse(LOG_PATH, media_type="text/csv", filename="experiments_log.csv")


# --------------------------------------------------------------------------- #
# Inference registry & prediction endpoints
# --------------------------------------------------------------------------- #
PREDICTIONS: dict[str, bytes] = {}
PREDICTIONS_LOCK = threading.Lock()


class RowPredictRequest(BaseModel):
    bundle_id: str
    row: dict[str, object]


def _read_json_file(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _expected_fields_from_spec(spec: dict | None) -> list[dict]:
    if not spec or not isinstance(spec.get("expected_columns"), list):
        return []
    cols_meta = spec.get("columns", {})
    fields = []
    for entry in spec["expected_columns"]:
        name = entry["name"]
        col_info = cols_meta.get(name, {})
        cats = col_info.get("categories")
        fields.append({
            "name": name,
            "type": entry.get("type", "categorical"),
            "is_code": bool(entry.get("is_code", False)),
            "encoding": entry.get("encoding", ""),
            "default": entry.get("default"),
            "options": cats[:50] if isinstance(cats, list) else [],
        })
    return fields


def _scan_predict_registry() -> tuple[list[dict], dict[str, tuple[Path, str]]]:
    """Discover trained model bundles under models/ and outputs/run_* safely."""
    bundles: list[dict] = []
    lookup: dict[str, tuple[Path, str]] = {}

    if MODELS_DIR.is_dir():
        for folder in sorted(p for p in MODELS_DIR.iterdir() if p.is_dir() and not p.name.startswith(".")):
            supported, reason = check_prediction_support(folder)
            spec = _read_json_file(folder / "preprocessing.json") if supported else None
            legacy_meta = _read_json_file(folder / "metadata.json")
            run_metrics = _read_json_file(folder / "run_metrics.json")
            fields = _expected_fields_from_spec(spec)
            target = (
                (spec or {}).get("target", {}).get("column")
                or (legacy_meta or {}).get("target")
                or (run_metrics or {}).get("target")
                or ""
            )
            pos = (spec or {}).get("target", {}).get("positive_class") or (legacy_meta or {}).get("positive_class")
            neg = (spec or {}).get("target", {}).get("negative_class") or (legacy_meta or {}).get("negative_class")

            # Enumerate models either from MODELS filenames on disk or legacy metadata.json.
            seen_keys: set[str] = set()
            for key, mspec in MODELS.items():
                if not (folder / mspec.filename).is_file():
                    continue
                seen_keys.add(key)
                mfile = _read_json_file(folder / f"{key}_metrics.json")
                if not mfile and run_metrics and run_metrics.get("model") == key:
                    mfile = run_metrics
                legacy_entry = ((legacy_meta or {}).get("models") or {}).get(key, {})
                bid = f"models:{folder.name}:{key}"
                threshold = (mfile or {}).get("best_threshold")
                if threshold is None:
                    threshold = legacy_entry.get("threshold")
                metrics = (mfile or {}).get("metrics") or {
                    "f1": legacy_entry.get("test_f1"),
                    "accuracy": legacy_entry.get("test_accuracy"),
                    "roc_auc": legacy_entry.get("test_roc_auc"),
                }
                lookup[bid] = (folder, key)
                bundles.append({
                    "id": bid,
                    "source": "models",
                    "dataset": folder.name,
                    "target": target,
                    "model_key": key,
                    "model_label": mspec.label,
                    "supported": supported,
                    "reason": "" if supported else (reason or LEGACY_UNSUPPORTED_MESSAGE),
                    "threshold": threshold,
                    "positive_class": pos,
                    "negative_class": neg,
                    "metrics": metrics,
                    "expected_columns": fields,
                })

            if legacy_meta and isinstance(legacy_meta.get("models"), dict):
                for key, legacy_entry in legacy_meta["models"].items():
                    if key in seen_keys or key not in MODELS:
                        continue
                    mspec = MODELS[key]
                    bid = f"models:{folder.name}:{key}"
                    lookup[bid] = (folder, key)
                    bundles.append({
                        "id": bid,
                        "source": "models",
                        "dataset": folder.name,
                        "target": target,
                        "model_key": key,
                        "model_label": legacy_entry.get("label") or mspec.label,
                        "supported": False,
                        "reason": LEGACY_UNSUPPORTED_MESSAGE,
                        "threshold": legacy_entry.get("threshold"),
                        "positive_class": pos,
                        "negative_class": neg,
                        "metrics": {
                            "f1": legacy_entry.get("test_f1"),
                            "accuracy": legacy_entry.get("test_accuracy"),
                            "roc_auc": legacy_entry.get("test_roc_auc"),
                        },
                        "expected_columns": [],
                    })

    if OUTPUT_DIR.is_dir():
        for folder in sorted((p for p in OUTPUT_DIR.iterdir() if p.is_dir() and RUN_ID_RE.match(p.name)), reverse=True):
            run_metrics = _read_json_file(folder / "run_metrics.json")
            key = (run_metrics or {}).get("model") or DEFAULT_MODEL
            if key not in MODELS:
                continue
            mspec = MODELS[key]
            if not (folder / mspec.filename).is_file():
                continue
            supported, reason = check_prediction_support(folder)
            spec = _read_json_file(folder / "preprocessing.json") if supported else None
            bid = f"runs:{folder.name}:{key}"
            lookup[bid] = (folder, key)
            bundles.append({
                "id": bid,
                "source": "outputs",
                "dataset": folder.name,
                "target": (run_metrics or {}).get("target", ""),
                "model_key": key,
                "model_label": (run_metrics or {}).get("model_label") or mspec.label,
                "supported": supported,
                "reason": "" if supported else (reason or LEGACY_UNSUPPORTED_MESSAGE),
                "threshold": (run_metrics or {}).get("best_threshold"),
                "positive_class": (run_metrics or {}).get("positive_class"),
                "negative_class": (run_metrics or {}).get("negative_class"),
                "metrics": (run_metrics or {}).get("metrics") or {},
                "expected_columns": _expected_fields_from_spec(spec),
            })

    return bundles, lookup


def _load_bundle_or_400(bundle_id: str):
    _, lookup = _scan_predict_registry()
    if bundle_id not in lookup:
        raise HTTPException(404, f"unknown model bundle '{bundle_id}'")
    folder, model_key = lookup[bundle_id]
    try:
        return load_bundle(
            folder,
            model_key=model_key,
            allowed_roots=(MODELS_DIR.resolve(), OUTPUT_DIR.resolve()),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (FileNotFoundError, PermissionError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/predict/models")
def list_predict_models() -> dict:
    bundles, _ = _scan_predict_registry()
    return {
        "bundles": bundles,
        "limits": {
            "max_file_bytes": MAX_PREDICT_FILE_BYTES,
            "max_rows": MAX_PREDICT_ROWS,
        },
    }


@app.post("/api/predict")
def predict_csv_endpoint(
    bundle_id: str = Form(...),
    file: UploadFile = File(...),
) -> dict:
    bundle = _load_bundle_or_400(bundle_id)
    name = Path(file.filename or "input.csv").name
    if Path(name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "upload a .csv, .tsv or .txt file")

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = file.file.read(64 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_PREDICT_FILE_BYTES:
            limit_mb = MAX_PREDICT_FILE_BYTES // (1024 * 1024)
            raise HTTPException(413, f"file exceeds maximum allowed size ({limit_mb} MB)")
        chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw.strip():
        raise HTTPException(400, "uploaded CSV is empty")

    try:
        df = read_csv_bytes(raw, max_rows=MAX_PREDICT_ROWS)
        out_df, warnings = predict_dataframe(bundle, df, include_inputs=True)
    except InputValidationError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, f"could not process CSV: {exc}") from exc

    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
    pred_id = uuid.uuid4().hex[:12]
    with PREDICTIONS_LOCK:
        if len(PREDICTIONS) >= MAX_STORED_PREDICTIONS:
            oldest = next(iter(PREDICTIONS))
            PREDICTIONS.pop(oldest, None)
        PREDICTIONS[pred_id] = csv_bytes

    preview_limit = 200
    preview_rows = [
        {
            "row": int(i + 1),
            "probability": float(out_df["probability"].iloc[i]),
            "predicted_label": str(out_df["predicted_label"].iloc[i]),
        }
        for i in range(min(len(out_df), preview_limit))
    ]
    positive_count = int((out_df["predicted_label"] == bundle.positive_class).sum())
    return {
        "prediction_id": pred_id,
        "bundle_id": bundle_id,
        "model_label": bundle.model_label,
        "threshold": float(bundle.threshold),
        "positive_class": bundle.positive_class,
        "negative_class": bundle.negative_class,
        "n_rows": int(len(out_df)),
        "positive_count": positive_count,
        "warnings": warnings,
        "preview_limit": preview_limit,
        "rows": preview_rows,
        "download_url": f"/api/predict/{pred_id}/download",
    }


@app.post("/api/predict/row")
def predict_row_endpoint(req: RowPredictRequest) -> dict:
    bundle = _load_bundle_or_400(req.bundle_id)
    try:
        return predict_one(bundle, req.row)
    except InputValidationError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/predict/{prediction_id}/download")
def download_predictions(prediction_id: str) -> Response:
    with PREDICTIONS_LOCK:
        payload = PREDICTIONS.get(prediction_id)
    if payload is None:
        raise HTTPException(404, "prediction file not found or expired")
    return Response(
        content=payload,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="predictions.csv"'},
    )


# --------------------------------------------------------------------------- #
# Front-end
# --------------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
