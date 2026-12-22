# MiniML

[![CI](https://github.com/himendrafadh/MINIML/actions/workflows/ci.yml/badge.svg)](https://github.com/himendrafadh/MINIML/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)

**MiniML** is an automated, Dockerized tabular binary-classification pipeline with 4-layer leakage protection, flexible 1–6 model comparison, SHAP explainability, and zero training-serving skew.

<!-- Add demo GIF / screenshot here -->

---

## Quickstart

### Run with Docker Compose (recommended)

```bash
git clone https://github.com/himendrafadh/MINIML.git
cd MINIML
docker compose up --build
```

Open **http://localhost:8501** and click **"Load sample dataset"** to load the bundled 400-row synthetic CSV (`samples/sample_customer_churn.csv`, including built-in space traps, `NA`/`NULL`/`?` tokens, boolean text, and an ID column) and run the entire pipeline—profiling, cleaning, multi-model training, evaluation plots, SHAP, and strict inference—in seconds without preparing your own file.

### Run Locally (without Docker)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn server:app --app-dir src --port 8501
```

### Run Automated Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

---

## Key Engineering Features

| Problem | Solution in MiniML |
|---|---|
| **Dirty tabular CSVs break naive pipelines** | **Automated Cleaning & Tiered Encoding (`src/preprocess.py`):** auto-detects delimiter (`,`, `;`, `\t`, `\|`) and encoding (`utf-8-sig`/`latin-1`), strips whitespace and neutralizes `" "` *space traps*, normalizes null tokens (`NA`, `NULL`, `?`, etc.) and boolean text, imputes median/mode on the training split only, and encodes categoricals via **one-hot** (`<= 50` unique values) or **frequency encoding** (`> 50` values, configurable with `--max-categories`). |
| **Inflated metrics from data leakage** | **4-Layer Leakage Guard:** **L1** manual domain exclusion (`--exclude` / UI checklist); **L2** auto-drop when numeric correlation or categorical error reduction reaches `\|corr\| >= 0.98`; **L3** heuristic warnings for outcome-like column names and single-feature CV ROC-AUC `>= 0.95`; **L4** post-training SHAP dominance audit flagging any source column carrying `>= 50%` of total `\|SHAP\|`. |
| **Training-serving skew in production** | **Zero Training-Serving Skew (`preprocessing.json` v1):** Stage 1 persists all fitted rules (imputers, category lists, frequencies, exact `feature_columns`, `expected_columns`) as JSON—never pickle. Stage 3 (`src/predict.py`) validates required columns, numeric types, and finite values, flags unseen categories/extra columns with warnings, and achieves `max_abs_diff = 0.00e+00` between evaluation and serving. |
| **Rigid, biased model comparisons** | **Flexible 1–6 Model Training & Honest Evaluation (`src/train.py`, `src/tuning.py`):** train any subset of **1–6 models** (`xgboost`, `lightgbm`, `catboost`, `random_forest`, `logistic_regression`, `hist_gradient_boosting`) in `default` or `tuned` mode (random search scored by CV PR-AUC with early stopping). Performs a **stratified 80/20 split first** and sweeps **out-of-fold F1 thresholds (`0.05–0.95`)** strictly on the 80% training split. |
| **Opaque models & English-only UX** | **Explainability & Bilingual Web UI (`src/static/`):** generates Confusion Matrix, ROC Curve, Precision-Recall Curve, threshold sweep, and SHAP summary plots (Tree/Linear/Permutation explainer per model), served through a zero-build Vanilla JS interface with **EN/ID** localization, light/dark themes, and batch CSV + single-row prediction forms. |

---

## System Architecture

```mermaid
flowchart LR
    UI["Web UI (Vanilla JS, EN/ID)<br/>Load Sample / Upload CSV / Predict"] --> API["FastAPI Backend<br/>src/server.py"]
    API -->|"subprocess"| S1["Stage 1: src/preprocess.py<br/>80/20 Split · Cleaning · Tiered Encoding<br/>Leakage Guard L1–L3"]
    S1 -->|"train/test.parquet<br/>preprocessing.json (v1)"| S2["Stage 2: src/train.py & tuning.py<br/>1–6 Model Registry · OOF F1 Threshold<br/>Leakage Guard L4 (SHAP) · DIY Logger"]
    S2 -->|"outputs/run_TIMESTAMP/<br/>experiments_log.csv"| API
    S1 -.->|"preprocessing.json"| S3["Stage 3: src/predict.py<br/>Strict Schema Validation<br/>Zero-Skew Inference (in-process)"]
    S2 -.->|"model artifacts"| S3
    API --> S3
```

- **Stage 1 & Stage 2** run as isolated subprocesses from FastAPI so the web layer stays decoupled from ML libraries while remaining directly callable from the CLI.
- **Stage 3** runs in-process for low-latency batch CSV and single-row scoring via `/api/predict` and `/api/predict/row`.
- **Single-command deployment:** `docker-compose.yml` packages the API, UI, ML stack, and `samples/` in one non-root container with a `/api/health` check.

---

## Empirical Proof: Leakage Guard Impact & Verification

### Before vs. After Leakage Guard (Default Mode, Holdout Test Accuracy)

| Dataset | Rows (Holdout) | Baseline (Majority) | Model | With Leakage (Invalid) | After Guard (Valid Holdout) | Leakage Source & Layer |
|---|---|---|---|---|---|---|
| **Telco Customer Churn** (`Churn Label`) | 7,043 (1,409) | 73.5% | CatBoost | **98.8%** | **77.3%** (`F1 0.630`, `PR-AUC 0.670`, `ROC-AUC 0.854`) | `Churn Value` auto-dropped by **L2** (`\|corr\| = 1.00`); `Churn Score`, `Churn Reason`, `CLTV` excluded via **L1/L3** |
| **Bank Marketing** (`deposit`) | 11,162 (2,233) | 52.6% | XGBoost | **86.3%** (`F1 0.867`, `ROC-AUC 0.931`) | **72.4%** (`F1 0.715`, `PR-AUC 0.798`, `ROC-AUC 0.796`) | `duration` (call length known only after call ends) excluded via **L1** domain knowledge |
| **Bank Marketing** (`deposit`) | 11,162 (2,233) | 52.6% | CatBoost | **85.8%** (`F1 0.860`, `ROC-AUC 0.927`) | **72.8%** (`F1 0.714`, `PR-AUC 0.790`, `ROC-AUC 0.792`) | Same `duration` post-call leakage exclusion |

> A lower score after removing post-outcome columns reflects **honest, pre-event generalization**—not model degradation.

### Automated Verification (`pytest -v` & GitHub Actions CI)

All **11/11** tests in `tests/test_pipeline.py` pass automatically in CI on Python 3.11 (`.github/workflows/ci.yml`), covering:

- Space-trap (`" "`), `NA`/`NULL`/`?`, boolean token, and `+/-inf` normalization across preprocessing and UI profiling.
- Tiered encoding boundaries (`<= 50` unique values → `one_hot`, `> 50` → `frequency` as `*_freq`).
- Leakage Guard Layer 2 auto-drop for positive and negative correlations (`|corr| >= 0.98`) and ID-like integer columns.
- Flexible `--models` parsing, deduplication, API HTTP 400 validation, dynamic ranking, and comparison chart generation.
- End-to-end **zero training-serving skew** (`max_abs_diff < 1e-12`, observed `0.00e+00`) for both batch CSV and single-row predictions.
- Strict schema validation rejecting missing required columns, non-numeric strings, and non-finite numbers.
- Sample dataset loading (`POST /api/dataset/sample`) and active-job conflict guard (HTTP 409).

---

## Project Structure & CLI Usage

```text
.
├── .github/workflows/ci.yml         # GitHub Actions CI (Python 3.11, pytest -v)
├── samples/
│   └── sample_customer_churn.csv    # 400-row public synthetic demo dataset with dirty cells
├── src/
│   ├── preprocess.py                # Stage 1: cleaning, 80/20 split, L1–L3 guard, preprocessing.json
│   ├── models.py                    # Unified 6-model registry (build, save, load, SHAP config)
│   ├── tuning.py                    # Stratified CV random search (PR-AUC) + early stopping
│   ├── train.py                     # Stage 2: flexible 1–6 model training, OOF F1, SHAP, DIY logger
│   ├── predict.py                   # Stage 3: strict schema validation & zero-skew inference
│   ├── server.py                    # FastAPI REST API + static file server
│   └── static/                      # Vanilla JS UI (index.html, app.js, style.css, favicon.svg)
├── tests/
│   └── test_pipeline.py             # 11 fast unit & end-to-end synthetic tests
├── data/                            # Raw & processed datasets (runtime uploads are gitignored)
├── models/                          # Saved benchmark bundles (telco_churn, bank_marketing, ...)
├── notebook.ipynb                   # Interactive walkthrough synchronized with src/
├── notebook_example-case.ipynb      # Telco Churn & Bank Marketing case-study report
├── Dockerfile                       # Slim Python 3.11 production image (includes samples/)
├── docker-compose.yml               # Single-service Compose setup on port 8501 (non-root)
├── requirements.txt                 # Production runtime dependencies
└── requirements-dev.txt             # Dev/test dependencies (pytest)
```

### Standalone CLI Examples

```bash
# Stage 1: Preprocess, split 80/20 first, and write preprocessing.json
python src/preprocess.py \
  --target churn \
  --input samples/sample_customer_churn.csv \
  --max-categories 50 \
  --leakage-threshold 0.98

# Stage 2: Train a subset of models (1–6 keys, comma-separated, or 'all')
python src/train.py \
  --target churn \
  --models lightgbm,xgboost,catboost \
  --mode default \
  --export-dir models/sample_churn

# Stage 2 (tuned mode with CV random search on training rows only)
python src/train.py --target churn --models all --mode tuned --tune-budget 20 --tune-time 180

# Stage 3: Strict batch inference on raw CSV rows
python src/predict.py \
  --model models/sample_churn \
  --input new_customers.csv \
  --output predictions.csv
```

> Legacy `--model <key>` is still supported as an alias for `--models`.

### Key API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Container liveness probe |
| `GET` / `POST` | `/api/dataset` | Read current profile or upload a `.csv`/`.tsv`/`.txt` (max 50 MB) |
| `POST` | `/api/dataset/sample` | Load `samples/sample_customer_churn.csv` through the same profiling pipeline |
| `GET` | `/api/models` | List all 6 registered models |
| `POST` | `/api/jobs` | Start training (`target`, `models: [...]`, optional `exclude`, `mode`, `tune_budget`, `max_categories`) |
| `GET` | `/api/jobs/current`, `/api/jobs/{job_id}` | Poll running job status, logs, trained models, and `best_run_id` |
| `GET` | `/api/runs`, `/api/runs/{run_id}` | Inspect experiment history, metrics, threshold curve, and leakage warnings |
| `GET` | `/api/runs/{run_id}/files/{name}` | Fetch plots, model artifact, or `run_metrics.json` |
| `GET` | `/api/experiments_log.csv` | Download the append-only DIY experiment log |
| `GET` | `/api/predict/models` | Discover inference-ready bundles and expected raw input schemas |
| `POST` | `/api/predict`, `/api/predict/row` | Run strict batch CSV (max 10 MB / 50k rows) or single-row JSON inference |
| `GET` | `/api/predict/{prediction_id}/download` | Download generated `predictions.csv` |

Interactive Swagger documentation is available at `/api/docs`.

---

## Design Decisions & Scope Limitations

### Engineering Trade-offs

- **DIY file-based experiment logger instead of MLflow:** recording runs in `outputs/experiments_log.csv` and `outputs/run_YYYYMMDD_HHMMSS/` with Python's standard library (`csv`, `json`, `pathlib`) eliminates extra tracking servers and databases, keeping the entire stack in **one lightweight Docker container**.
- **Single-worker in-memory job & download state:** active job tracking (`JOBS`) and temporary prediction CSV buffers (`PREDICTIONS`) are stored in-memory with `threading.Lock` rather than adding Redis or a message broker. The server intentionally runs as a single Uvicorn worker (`--workers 1`); restarting the process clears in-memory job history while all finished runs remain persisted on disk in `outputs/`.
- **Vanilla JS frontend:** no build step or SPA framework—FastAPI serves `src/static/` directly, keeping the UI readable, fast, and easy to containerize.
- **Strict artifact safety:** `.joblib` models are loaded exclusively from the app's own `models/` and `outputs/` directories, and legacy bundles without `preprocessing.json` are disabled instead of guessing encodings.

### Scope Limitations

- **Tabular binary classification only (IID):** assumes independent rows evaluated with a stratified random 80/20 split.
- **Not supported:** regression, multi-class targets (3+ classes), unstructured data (images, audio, raw free text), or pure time-series forecasting requiring chronological/temporal splits.
- **Domain leakage still requires judgment:** automated guards catch exact/near-exact proxies (`|corr| >= 0.98`), suspicious names, single-feature dominance (`AUC >= 0.95`), and SHAP dominance (`>= 50%`), but post-outcome columns with moderate correlation (like `duration` in Bank Marketing) should still be excluded explicitly.
