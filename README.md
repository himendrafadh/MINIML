# Mini-MLaaS Platform: Universal AutoML Web App with DIY Experiment Tracker

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![JavaScript](https://img.shields.io/badge/Vanilla%20JS-UI-F7DF1E?logo=javascript&logoColor=black)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-EB5B2D)
![LightGBM](https://img.shields.io/badge/LightGBM-Classifier-2E7D32)
![CatBoost](https://img.shields.io/badge/CatBoost-Classifier-FFCC00)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-8A2BE2)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)

---

## Project Overview

**Mini-MLaaS** is a Dockerized, end-to-end *Machine Learning as a Service* platform. Upload **any binary-classification CSV** through a lightweight web UI (FastAPI backend, plain HTML/CSS/JavaScript frontend), pick the column to predict and a model (or all six at once), and the platform runs a two-stage pipeline: universal data cleaning, then imbalance-aware training with an F1-optimised decision threshold and SHAP explanations. Choosing "compare all models" trains XGBoost, Random Forest, Logistic Regression, HistGradientBoosting, LightGBM and CatBoost on the same split and ranks them side by side.

Instead of using MLflow or another tracking server, the project includes a **custom experiment logger written from scratch with standard Python file I/O**. Every run is recorded, reproducible and inspectable with nothing more than a CSV reader. The project combines **software engineering** (modular CLI stages, process isolation, containerisation, no extra dependencies for tracking) with **machine learning** (class-imbalance handling, threshold optimisation, explainability).

---

## Key Features

- **Universal AutoML.** Accepts any binary-classification CSV and cleans it automatically:
  - splits the data 80/20 **first**, then learns every cleaning decision (columns to drop, column types, fill values, categories, frequencies) on the training rows only and applies it unchanged to the test rows
  - drops ID-like columns (every or nearly every value unique), constant columns and empty columns
  - neutralises the `" "` *space trap* in every text column (for example, IBM Telco's `TotalCharges`) and casts numeric-looking text to float, also when it contains placeholders such as `NULL`, `NA` or `?`
  - treats integer codes stored as text with many distinct values (for example, Hotel Booking's `agent` and `company` IDs) as categories, not quantities
  - imputes missing values (median for numeric; mode for categorical, or an explicit `missing` category when at least 5% is missing)
  - encodes categoricals in tiers: **one-hot** up to `--max-categories` distinct values (default 50), **frequency encoding** above that, so columns such as `country` are kept without blowing up the feature count
  - encodes the target to `1/0`, recognising `Yes/No`, `True/False` and `1/0` labels and otherwise treating the minority class as positive
  - drops any feature that almost exactly matches the target (numeric correlation ≥ 0.98, or text categories that determine the target) as a guard against data leakage
  - **flags, without dropping,** columns that may leak: names ending in an outcome word (`*_status`, `*_score`, `*_date`, `*_reason`, ...) or sharing a word with the target, columns that predict the target almost on their own (single-column ROC-AUC ≥ 0.95), and a single column carrying at least half of the model's SHAP importance. The run page lists them with a button to train again without them
  - records how every column was handled, and why, in `data/processed/metadata.json` and in each run's `run_metrics.json`
  - auto-detects the separator (`,` `;` tab `|`) and the encoding (UTF-8 or Latin-1)
- **Six models, one comparison.** Pick one model or train all six on the same split:

  | Model | Library | Class imbalance | SHAP explainer | Saved as |
  |---|---|---|---|---|
  | XGBoost | `xgboost` | `scale_pos_weight` | Tree | `xgboost_model.json` |
  | Random Forest | `scikit-learn` | `class_weight="balanced"` | Tree (fast approximation; exact values take minutes on deep forests) | `random_forest_model.joblib` |
  | Logistic Regression | `scikit-learn` (with `StandardScaler`) | `class_weight="balanced"` | Linear | `logistic_regression_model.joblib` |
  | HistGradientBoosting | `scikit-learn` | `class_weight="balanced"` | Permutation (sampled, up to 300 rows) | `hist_gradient_boosting_model.joblib` |
  | LightGBM | `lightgbm` | `scale_pos_weight` | Tree | `lightgbm_model.txt` |
  | CatBoost | `catboost` | `scale_pos_weight` | Tree | `catboost_model.cbm` |

  - the comparison page ranks the models by F1, marks the best F1 and best PR-AUC, and links to each run; any runs can also be compared later by ticking them on the **Runs** page
- **Two training modes.**
  - **default**: all models share the same `max_depth=5`, `learning_rate=0.05` and `n_estimators=150` wherever they have an equivalent. Fast, and a fair baseline for comparing models
  - **tuned**: a random search per model (default 20 candidates, `--tune-budget`) scored by PR-AUC with 3-fold cross-validation **on the training rows only**. The default setting is always one of the candidates. Boosting models early-stop on a validation split carved out of each fold's training part. The search space depends on the dataset size: under 10k training rows it stays shallow and strongly regularised, from 50k rows it may grow deep trees; training sets above 50k rows are searched on a stratified 50k sample. A time limit per model (`--tune-time`, default 180 s, checked between folds) keeps runs bounded
  - in tuned mode the decision threshold comes from the out-of-fold predictions of the chosen candidate, so no second cross-validation is needed and the test set is still unused
  - the chosen hyperparameters, the mode and the search report (candidates tried, CV PR-AUC of the chosen and the default setting) are stored per run
- **Zero-Dependency DIY Tracker.** A custom logger built only on `csv`, `json` and `pathlib`:
  - appends every run's model, hyperparameters and metrics to a central `outputs/experiments_log.csv`
  - saves the evaluation plots, SHAP plot, model file and full metrics (`run_metrics.json`) in a timestamped folder: `outputs/run_YYYYMMDD_HHMMSS/`
- **Dynamic ML Optimization.**
  - calculates `scale_pos_weight = #negatives / #positives` from the training data (or uses balanced class weights for the scikit-learn models)
  - sweeps decision thresholds from **0.05 to 0.95** on `predict_proba()` output and keeps the one with the **highest F1-Score**; the sweep runs on **5-fold cross-validation predictions of the training set**, so the test set is only used for the final scores (`--cv-folds 0` falls back to the test set)
  - reports F1, Precision, Recall, PR-AUC, ROC-AUC, Accuracy and the baseline accuracy (always predicting the larger class)
  - saves a confusion matrix, ROC curve and precision-recall curve, each marking the chosen threshold
- **Explainable AI (XAI).** Generates a SHAP summary plot for every run, so you can see which features drive the model's predictions.
- **Web UI without a UI framework.** FastAPI serves a JSON API and a plain HTML/CSS/JavaScript frontend:
  - a column explorer that profiles every column (type, distinct values, missing values, mini distribution) and only lets you pick columns with exactly two classes as the target
  - an **Exclude columns** checklist for leakage the pipeline cannot detect on its own (columns only known after the outcome); excluded columns are recorded with every run (`preprocess.py --exclude=<column>` on the command line)
  - **Training settings**: mode (default or tuned), settings to try per model, and the one-hot limit. Every setting is passed to the pipeline explicitly and stored with the run, so training from the UI never silently falls back to other preprocessing defaults
  - training runs as a background job with live per-step progress and logs
  - a run page with scores, evaluation plots, SHAP, the F1-by-threshold curve and file downloads
  - light and dark themes, keyboard navigation and a mobile layout
- **Batch & single-row prediction (Inference).** Saves the fitted preprocessing rules as JSON (`preprocessing.json`, schema version 1) alongside every new run so new raw rows go through the exact same transform path as training:
  - predicts from raw CSV files or a dynamically built single-row form on the **Predict** page (`#/predict`), via REST API, or via `src/predict.py`
  - validates missing required columns, non-numeric values in numeric columns (reporting exact row numbers), unseen categories (all-zero one-hot or `0.0` frequency with warnings) and unknown columns (ignored with warnings)
  - marks legacy models trained without `preprocessing.json` as disabled (`"tidak mendukung prediksi, latih ulang"`) instead of guessing column mappings
- **Containerized.** Ships as a single Docker Compose service with a healthcheck, ready to run with one command.

---

## What Can It Predict?

The pipeline is universal for one kind of problem: **binary classification on tabular data**. Any question that can be phrased as

> *Will this [customer / patient / transaction / machine ...] [do X / have Y]? Yes or no.*

and answered from information known **before** the outcome happens can be trained without changing any code. Telco churn and Bank Marketing in the notebook are two examples from different domains.

| Domain | Example question | Public dataset (target column) |
|---|---|---|
| Business & marketing | Will the customer cancel the subscription? | IBM Telco Customer Churn (`Churn Label`) |
| | Will the client open a term deposit after the call? | Bank Marketing (`deposit` / `y`) |
| | Will the guest cancel the hotel booking? | Hotel Booking Demand (`is_canceled`) |
| Finance | Will the borrower default? | Default of Credit Card Clients, German Credit |
| | Is this transaction fraudulent? | Credit Card Fraud (`Class`) |
| | Will the loan be approved? | Loan Prediction (`Loan_Status`) |
| Healthcare | Does the patient have diabetes? | Pima Indians Diabetes (`Outcome`) |
| | Is the tumour malignant? | Breast Cancer Wisconsin (`diagnosis`) |
| | Is there heart disease / a stroke risk? | Heart Disease (`target`), Stroke Prediction (`stroke`) |
| HR & education | Will the employee leave? | IBM HR Attrition (`Attrition`) |
| | Will the student drop out or graduate on time? | student performance / dropout datasets |
| Industry | Will the machine fail? | AI4I Predictive Maintenance (`Machine failure`) |
| Other | Will it rain tomorrow? | Rain in Australia (`RainTomorrow`) |
| | Is the water safe to drink? | Water Potability (`Potability`) |
| | Is the website a phishing site? | Phishing Websites (`Result`) |

### Targets that are not yes/no yet

A numeric or multi-class target can still be used after turning it into a yes/no question before uploading, for example:

- wine quality 0 to 10: *is the quality good (7 or higher)?*
- house price: *is the price above the median?*
- exam score: *did the student pass (60 or higher)?*
- match result win/draw/loss: *did the home team win?*

The original column must then be removed or excluded, because it contains the answer.

### Not supported (yet)

- **Regression**, predicting a number directly (a price, next month's sales).
- **Multi-class targets**, choosing one of three or more classes at once. The pipeline stops with a clear message.
- **Non-tabular data**: images, audio, free text, or several tables that first need to be joined.
- **Time series forecasting**: the split is random, not by time, so future rows could leak into training.

### Works, but needs care

- **Date and long free-text columns** are dropped automatically as high-cardinality text. Derive useful parts first (for example month and weekday from a date).
- **Very small datasets** (a few dozen rows) give unstable scores, and a class with fewer than 2 rows stops the stratified split.
- **Leakage that only domain knowledge can reveal** (a column recorded after the outcome, such as `duration` in Bank Marketing) is not caught automatically. Tick it under **Exclude columns** before training.

---

## System Architecture / Data Flow

```mermaid
flowchart LR
    A[Browser UI<br/>HTML · CSS · JS] -->|POST /api/dataset| S[src/server.py<br/>FastAPI]
    S -->|saved as data/raw/dataset.csv| B[src/preprocess.py<br/>Universal cleaning]
    B -->|train.parquet / test.parquet| C[src/train.py --model ...<br/>once per chosen model<br/>F1 threshold + plots + SHAP]
    C --> D[DIY Logger<br/>experiments_log.csv<br/>outputs/run_TIMESTAMP/]
    D -->|GET /api/runs| S
    S --> E[Browser UI<br/>Scores · plots · SHAP · downloads]
```

1. **Upload:** the browser sends the file to `POST /api/dataset`; `src/server.py` saves it to `data/raw/dataset.csv` and returns a profile of every column, used to pick the target.
2. **Stage 1, Preprocess:** `src/preprocess.py --target <col>` validates, cleans and encodes the data, then writes a stratified 80/20 split to Parquet.
3. **Stage 2, Train:** `src/train.py --target <col> --model <name>` trains the chosen model, optimises the threshold and generates the evaluation plots and the SHAP plot. In comparison mode the server runs this stage once per model, all on the same split.
4. **Log:** the DIY logger creates `outputs/run_TIMESTAMP/` and appends a row to `outputs/experiments_log.csv` for every model.
5. **Display:** the UI polls the job, then opens the new run page (one model) or the comparison page (several models), which read the log and run folders through `GET /api/runs/<run_id>`.

> The server runs each stage with `subprocess.run` in a background thread, so the web layer stays fully decoupled from the ML code. Each stage is also a standalone CLI tool with `argparse`. Only one training job runs at a time.

### API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Liveness probe (used by the Docker healthcheck) |
| `GET` | `/api/dataset` | Profile of the current dataset (404 if none) |
| `POST` | `/api/dataset` | Upload a CSV (multipart `file`) and profile its columns |
| `GET` | `/api/models` | The models that can be trained (key, label, default) |
| `POST` | `/api/jobs` | Start the pipeline: `{"target": "<column>", "models": ["xgboost", ...], "exclude": ["<column>", ...]}` (`models` defaults to `["xgboost"]`, several models = comparison; `exclude` lists columns to leave out, default none). Optional: `"mode": "default" \| "tuned"`, `"tune_budget": 20` (1 to 200), `"max_categories": 50` (2 to 1000) |
| `GET` | `/api/jobs/current` | The job that is running right now, or `null` |
| `GET` | `/api/jobs/{job_id}` | Job status, per-step logs and the resulting run ids |
| `GET` | `/api/runs` | Every row of `experiments_log.csv`, newest first |
| `GET` | `/api/runs/{run_id}` | One run: metrics, threshold curve, available files |
| `GET` | `/api/runs/{run_id}/files/{name}` | A plot, the model or `run_metrics.json` (`?download=true` to save) |
| `GET` | `/api/experiments_log.csv` | The raw experiment log |
| `GET` | `/api/predict/models` | List available bundles in `models/` and `outputs/` with expected input schema and legacy support status |
| `POST` | `/api/predict` | Upload a raw CSV (`bundle_id`, `file`, max 10 MB / 50,000 rows) and return preview scores, warnings and download URL |
| `POST` | `/api/predict/row` | Score a single JSON row (`{"bundle_id": "...", "row": {...}}`) |
| `GET` | `/api/predict/{prediction_id}/download` | Download full `predictions.csv` for a scored batch |

Interactive API docs (Swagger UI) are served at `/api/docs`.

---

## Folder Structure

```text
.
├── data/
│   ├── raw/                      # Telco_customer_churn.csv, bank.csv (notebook datasets);
│   │                             #   dataset.csv + dataset_info.json = last upload in the web UI
│   ├── processed/                # train.parquet, test.parquet, metadata.json (web UI pipeline)
│   └── clean/                    # telco_churn_clean.csv, bank_marketing_clean.csv (written by the notebook)
├── docs/screenshots/             # Images used in this README
├── models/
│   ├── telco/                    # 6 trained models + metadata.json (written by the notebook);
│   └── bank/                     #   accuracy_mode/ in each holds the best model tuned for accuracy
├── notebook.ipynb                # Analysis report for both datasets: audit, leakage, EDA, 6 models, SHAP
├── src/
│   ├── server.py                 # FastAPI: JSON API, background jobs, static files
│   ├── static/                   # Frontend: index.html, style.css, app.js (vanilla JS)
│   ├── preprocess.py             # Stage 1: universal validation & preprocessing (fits + transforms, writes preprocessing.json)
│   ├── models.py                 # Model registry: build, save, load, uniform predict_proba and SHAP config
│   ├── tuning.py                 # Random search + early stopping on CV folds of the training split
│   ├── train.py                  # Stage 2: model training + DIY experiment logger
│   └── predict.py                # Stage 3: CLI & core inference loader using preprocessing.json
├── outputs/
│   ├── experiments_log.csv       # Central log of every run
│   └── run_YYYYMMDD_HHMMSS/
│       ├── confusion_matrix.png  # Confusion matrix at the chosen threshold
│       ├── roc_curve.png         # ROC curve with the operating point
│       ├── pr_curve.png          # Precision-recall curve with the operating point
│       ├── shap_summary.png      # SHAP summary plot
│       ├── preprocessing.json    # Fitted preprocessing rules (schema v1)
│       ├── <model>_model.<ext>   # Trained model (format depends on the model, see the table above)
│       └── run_metrics.json      # Full metrics + threshold/F1 curve
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Quick Start (How to Run)

### Option A: Docker (recommended)

```bash
git clone https://github.com/himendrafadh/Dockerized-ML-Training-Pipeline.git
cd Dockerized-ML-Training-Pipeline
docker compose up --build
```

Then open the web UI at **http://localhost:8501**

1. On **New run**, upload a binary-classification `.csv`.
2. In the column explorer, pick the column to predict (only columns with exactly two values can be selected).
   Optionally open **Exclude columns** and tick any column the model must not learn from, for example `duration` in the Bank Marketing data, which is only known after the call has ended.
3. Under **Choose the model**, pick one model or **Compare all models**.
4. Click the train button, follow the progress, then review the run page or the comparison. All runs are listed under **Runs**, where you can tick any two or more to compare them.

### Option B: Local Python environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --app-dir src --port 8501
```

You can also run each stage directly from the command line:

```bash
python src/preprocess.py --target Churn --input data/raw/dataset.csv --max-categories 50
python src/train.py --target Churn --model catboost --max-depth 5 --learning-rate 0.05 --n-estimators 150
python src/train.py --target Churn --model catboost --mode tuned --tune-budget 20 --tune-time 180
python src/predict.py --model models/telco_churn --input data/raw/new_customers.csv --output predictions.csv
```

`--model` in `train.py` accepts `xgboost` (default), `random_forest`, `logistic_regression`, `hist_gradient_boosting`, `lightgbm` and `catboost`. `--mode` is `default` (the fixed `--max-depth`/`--learning-rate`/`--n-estimators`) or `tuned` (random search with cross-validation on the training rows; the fixed values are its starting candidate). Pass `--export-dir models/<dataset>` to export a prediction-ready bundle directly into `models/`.

---

## Prediction & `preprocessing.json`

### How to run inference

1. **Web UI:** open **Predict** (`#/predict`), pick a supported model bundle, then upload a `.csv` (to get probabilities, labels, warnings and a `Download predictions.csv` button) or fill out the **Single row form** built dynamically from `preprocessing.json`.
2. **CLI:** run `python src/predict.py --model <dir> --input baru.csv --output prediksi.csv` (pass `--model-name <key>` if the folder holds multiple models).
3. **HTTP API:** call `GET /api/predict/models`, upload a CSV to `POST /api/predict` (then fetch `GET /api/predict/{prediction_id}/download`), or send JSON to `POST /api/predict/row`.

### Format of `preprocessing.json`

Every `preprocess.py` run writes `preprocessing.json` (never pickle), fitted strictly on the 80% training split, alongside `run_metrics.json` in `outputs/run_*/` and in `models/<dataset>/` when applicable:

- `preprocessing_version`: schema version integer (`1`) checked before transforming data.
- `target`: `{"column", "positive_class", "negative_class", "reason"}`.
- `expected_columns`: ordered list of required raw input columns (`name`, `type`, `is_code`, `encoding`, `default`).
- `dropped_columns` & `excluded_columns`: columns dropped automatically (ID-like, constant, correlation leakage) or manually via `--exclude` (ignored if still present in new CSVs).
- `code_columns`: numeric columns preserved as categorical codes (for example `agent`, `company`).
- `whitespace_handling`: whitespace stripping, blank-to-NaN rules, and null tokens (`NULL`, `NA`, `?`, etc.).
- `columns`: per-column fitted rule (`raw_type`, `encoding`, `fill` median/mode from training rows only, ordered `categories` / `encoded_categories` for `one_hot`, `frequencies` map for `frequency`, and `feature_names`).
- `feature_columns`: exact final column order passed to the model.

### Design Trade-offs & Known Limitations

- **Single-worker in-memory state (`JOBS`, `PREDICTIONS`):** background job tracking and temporary downloadable prediction CSV buffers are kept in-memory (with `threading.Lock`) instead of introducing Redis or an external job queue. The server is designed to run as a single Uvicorn worker (`--workers 1`); multiple workers would not share job status or cached download IDs.
- **IID tabular split assumption:** preprocessing and evaluation use a stratified 80/20 random split (`train_test_split(..., stratify=y)`), which is appropriate for independent tabular observations (`churn`, `campaign outcome`, `diagnosis`). For strictly time-ordered forecasting problems, sort and split chronologically before uploading or calling the CLI.
- **Unseen categories under `drop_first` one-hot encoding:** categorical columns up to `--max-categories` drop their first sorted category during training to stay compact. Any unseen category encountered at inference time maps to an all-zero one-hot vector (mathematically equivalent to the dropped reference level) or `0.0` in frequency-encoded columns, and is explicitly surfaced in the `warnings` list of `src/predict.py`, `/api/predict`, and the Predict UI.
- **Legacy models & upload bounds:** older bundles in `models/telco/`, `models/bank/`, and pre-update `outputs/run_*/` folders have no `preprocessing.json`. They appear disabled in the UI (`"tidak mendukung prediksi, latih ulang"`) and are rejected cleanly by `predict.py` and `/api/predict`; retrain them to enable inference. Scikit-learn `.joblib` models are loaded exclusively from the application's own `models/` and `outputs/` directories. Dataset uploads (`POST /api/dataset`) are capped at 50 MB and batch prediction uploads (`POST /api/predict`) at 10 MB / 50,000 rows.

### Option C: The analysis notebook

`notebook.ipynb` analyses two datasets with the same code as the app (`src/preprocess.py`, `src/models.py`): **Part A, Telco Customer Churn** (7,043 rows, 26.5% positive) and **Part B, Bank Marketing** (`data/raw/bank.csv`, 11,162 rows, 47.4% positive). Shared steps are written once as functions, so both datasets are treated identically:

1. data-quality audit (blank cells, constant and ID columns, disguised missing values such as `unknown`, sentinels such as `pdays = -1`)
2. leakage check: the same model trained with and without the suspect columns
3. exploratory data analysis
4. cleaning, then a stratified 80/20 split
5. a majority-class baseline
6. all six models with 5-fold cross-validation; the decision threshold is chosen on out-of-fold predictions, so the test score stays unbiased
7. evaluation curves and SHAP for the best model
8. accuracy mode vs business mode
9. saving the models to `models/<dataset>/` and the cleaned datasets to `data/clean/`

**Part C** compares the two datasets and closes with the overall conclusions.

```bash
pip install -r requirements-notebook.txt
jupyter lab notebook.ipynb
```

**Telco** results on the 1,409-customer test set (business mode, best model: CatBoost):

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| CatBoost | 0.777 | 0.640 | 0.860 |
| Logistic Regression | 0.776 | 0.629 | 0.848 |
| HistGradientBoosting | 0.768 | 0.629 | 0.850 |
| Random Forest | 0.767 | 0.621 | 0.848 |
| LightGBM | 0.762 | 0.629 | 0.850 |
| XGBoost | 0.750 | 0.631 | 0.851 |
| Baseline (always "No") | 0.735 | 0.000 | 0.500 |

These scores use the **business mode** (class weights + F1-tuned threshold), which catches 279 of the 374 churners in the test set. The notebook also reports an **accuracy mode** (no class weights, threshold tuned for accuracy): every model lands between 0.801 and 0.811 accuracy, the best by cross-validation being Logistic Regression at 0.803, but it catches only 201 churners. About 0.81 is the honest ceiling for this dataset; the notebook shows that keeping the leakage columns pushes accuracy to 0.988, which is why scores of 85% and above on Telco churn should be treated with suspicion.

**Bank Marketing** results (`duration` excluded: the length of the sales call is only known after the call has ended):

| | Best model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|
| Business mode | LightGBM | 0.687 | 0.705 | 0.795 |
| Accuracy mode | HistGradientBoosting | 0.737 | 0.683 | 0.797 |
| Baseline (always "no") | | 0.526 | 0.000 | 0.500 |
| With `duration` (leakage, not valid) | CatBoost | 0.856 | | 0.928 |

Raw accuracy cannot be compared across the two datasets: Telco starts from a 0.735 baseline and Bank from 0.526. Measured as the gain over the baseline, the Bank model learns more (+21.1 points in accuracy mode, against +6.9 for Telco).

### Running on a remote machine (SSH)

The UI listens on the remote machine, so `localhost:8501` in your laptop's browser will not reach it. Forward the port from your laptop:

```bash
ssh -L 8501:localhost:8501 <user>@<remote-host>
```

Keep that session open and browse to **http://localhost:8501** on your laptop.

### Troubleshooting

- **Permission errors in `outputs/` or `data/`:** the container runs as UID:GID `1000:1000` so the files it writes belong to you. If your user id is different (`id -u`, `id -g`), start it with `APP_UID=$(id -u) APP_GID=$(id -g) docker compose up --build`. Files left over from older root-run containers can be fixed once with `sudo chown -R $USER: outputs data`.
- **"Target must have exactly 2 classes":** pick a column with exactly two distinct values; the column explorer only enables those.
- **"Each class needs at least 2 samples":** the rarer class is too small for a stratified 80/20 split. Use more data or another target.

---

## Default vs Tuned

Same 80/20 split per dataset, same preprocessing (one-hot limit 50), scores on the test split. All tuning (hyperparameters and threshold) uses cross-validation on the training rows only. Times are wall-clock seconds per model on a Ryzen 7 PRO 7840U laptop (CPU only), including tuning, threshold choice, final fit, plots and SHAP. Baseline = accuracy of always predicting the larger class.

**Hotel Booking Demand** (`is_canceled`, 119,390 rows, baseline 0.630; `reservation_status_date` excluded, `reservation_status` dropped by the leakage guard)

| Model | Mode | Accuracy | F1 | PR-AUC | ROC-AUC | Time (s) |
|---|---|---|---|---|---|---|
| XGBoost | default | 0.858 | 0.814 | 0.909 | 0.937 | 12 |
| XGBoost | tuned | 0.894 | 0.861 | 0.945 | 0.963 | 147 |
| Random Forest | default | 0.835 | 0.783 | 0.876 | 0.909 | 13 |
| Random Forest | tuned | 0.889 | 0.854 | 0.942 | 0.960 | 117 |
| Logistic Regression | default | 0.811 | 0.760 | 0.853 | 0.897 | 11 |
| Logistic Regression | tuned | 0.809 | 0.760 | 0.853 | 0.897 | 12 |
| HistGradientBoosting | default | 0.855 | 0.811 | 0.908 | 0.937 | 25 |
| HistGradientBoosting | tuned | 0.887 | 0.853 | 0.939 | 0.959 | 203 |
| LightGBM | default | 0.863 | 0.814 | 0.908 | 0.937 | 10 |
| LightGBM | tuned | 0.887 | 0.850 | 0.938 | 0.958 | 123 |
| CatBoost | default | 0.856 | 0.811 | 0.907 | 0.936 | 18 |
| CatBoost | tuned | 0.886 | 0.847 | 0.936 | 0.957 | 192 |

For reference, the version before frequency encoding and tuning (`country`, `agent` and `company` dropped, default settings) scored F1 0.748 and PR-AUC 0.861 with XGBoost. Part of the gain comes from `country`, which is partly leakage in this dataset: a guest's country is only confirmed at check-in, so many cancelled bookings keep the default `PRT`. The pipeline cannot detect this on its own (`country` carries about 14% of the SHAP importance, less than `deposit_type`), so decide yourself whether to exclude it.

**Telco Customer Churn** (`Churn Label`, 7,043 rows, baseline 0.735; `Churn Score`, `Churn Reason` and `CLTV` excluded)

| Model | Mode | Accuracy | F1 | PR-AUC | ROC-AUC | Time (s) |
|---|---|---|---|---|---|---|
| XGBoost | default | 0.755 | 0.633 | 0.661 | 0.849 | 7 |
| XGBoost | tuned | 0.772 | 0.632 | 0.665 | 0.856 | 19 |
| Random Forest | default | 0.779 | 0.626 | 0.651 | 0.848 | 8 |
| Random Forest | tuned | 0.779 | 0.626 | 0.664 | 0.855 | 37 |
| Logistic Regression | default | 0.779 | 0.629 | 0.639 | 0.848 | 6 |
| Logistic Regression | tuned | 0.785 | 0.626 | 0.639 | 0.848 | 6 |
| HistGradientBoosting | default | 0.772 | 0.622 | 0.652 | 0.847 | 14 |
| HistGradientBoosting | tuned | 0.768 | 0.635 | 0.667 | 0.855 | 35 |
| LightGBM | default | 0.760 | 0.633 | 0.658 | 0.849 | 8 |
| LightGBM | tuned | 0.779 | 0.632 | 0.667 | 0.854 | 15 |
| CatBoost | default | 0.773 | 0.630 | 0.670 | 0.854 | 10 |
| CatBoost | tuned | 0.776 | 0.619 | 0.672 | 0.858 | 51 |

On Telco, tuning raises PR-AUC and ROC-AUC slightly for most models but F1 barely moves and drops for CatBoost (0.630 to 0.619). With 7,043 rows the default settings are already close to what the data allows.

**Bank Marketing** (`deposit`, 11,162 rows, baseline 0.526; `duration` excluded)

| Model | Mode | Accuracy | F1 | PR-AUC | ROC-AUC | Time (s) |
|---|---|---|---|---|---|---|
| XGBoost | default | 0.724 | 0.715 | 0.798 | 0.796 | 1.1 |
| XGBoost | tuned | 0.722 | 0.716 | 0.798 | 0.796 | 32.4 |
| Random Forest | default | 0.639 | 0.690 | 0.764 | 0.764 | 1.6 |
| Random Forest | tuned | 0.704 | 0.705 | 0.789 | 0.788 | 24.2 |
| Logistic Regression | default | 0.652 | 0.686 | 0.759 | 0.758 | 0.3 |
| Logistic Regression | tuned | 0.663 | 0.684 | 0.760 | 0.758 | 0.5 |
| HistGradientBoosting | default | 0.706 | 0.716 | 0.792 | 0.794 | 1.8 |
| HistGradientBoosting | tuned | 0.702 | 0.715 | 0.801 | 0.799 | 39.8 |
| LightGBM | default | 0.687 | 0.705 | 0.794 | 0.795 | 0.9 |
| LightGBM | tuned | 0.708 | 0.716 | 0.796 | 0.795 | 17.7 |
| CatBoost | default | 0.728 | 0.714 | 0.790 | 0.792 | 3.4 |
| CatBoost | tuned | 0.703 | 0.714 | 0.796 | 0.798 | 121.1 |

On Bank Marketing (without `duration`), tuning helps Random Forest most (+0.025 PR-AUC, +0.015 F1) and brings LightGBM and HistGradientBoosting up slightly in PR-AUC, while F1 among the gradient boosters sits tightly around 0.714–0.716.

**Breast Cancer Wisconsin** (`target`, 569 rows from `sklearn.datasets.load_breast_cancer`, baseline 0.632; `worst perimeter` flagged by the single-feature AUC warning at 0.963)

| Model | Mode | Accuracy | F1 | PR-AUC | ROC-AUC | Time (s) |
|---|---|---|---|---|---|---|
| XGBoost | default | 0.947 | 0.959 | 0.996 | 0.993 | 0.9 |
| XGBoost | tuned | 0.921 | 0.934 | 0.995 | 0.992 | 3.8 |
| Random Forest | default | 0.921 | 0.936 | 0.996 | 0.993 | 1.8 |
| Random Forest | tuned | 0.965 | 0.973 | 0.996 | 0.993 | 26.5 |
| Logistic Regression | default | 0.982 | 0.986 | 0.997 | 0.995 | 0.3 |
| Logistic Regression | tuned | 0.974 | 0.979 | 0.997 | 0.996 | 0.2 |
| HistGradientBoosting | default | 0.956 | 0.966 | 0.994 | 0.991 | 1.0 |
| HistGradientBoosting | tuned | 0.947 | 0.959 | 0.994 | 0.990 | 26.1 |
| LightGBM | default | 0.930 | 0.943 | 0.993 | 0.989 | 0.5 |
| LightGBM | tuned | 0.956 | 0.966 | 0.993 | 0.990 | 8.2 |
| CatBoost | default | 0.956 | 0.966 | 0.997 | 0.994 | 2.1 |
| CatBoost | tuned | 0.956 | 0.966 | 0.997 | 0.995 | 88.1 |

On this 569-row dataset (114 test rows), a linear model (Logistic Regression) already reaches 0.986 F1 and 0.997 PR-AUC. Even with the conservative `< 10k` search space, tuned XGBoost (0.959 to 0.934 F1), Logistic Regression (0.986 to 0.979) and HistGradientBoosting (0.966 to 0.959) score lower than default on the 114-row test split, while Random Forest and LightGBM improve: with ~450 training rows, CV selection can still pick a candidate and threshold that underperform on a small hold-out sample.

---

## Experiment Log Format

`outputs/experiments_log.csv` gets one new row per run. Example from the IBM Telco churn dataset (target `Churn Label`, leakage columns `Churn Score`, `Churn Reason` and `CLTV` removed before upload):

| Timestamp | Target_Column | Model | Max_Depth | Learning_Rate | N_Estimators | Scale_Pos_Weight | Best_Threshold | F1_Score | Precision | Recall | PR_AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| run_20261110_203046 | Churn Label | XGBoost | 5 | 0.05 | 150 | 2.768562 | 0.54 | 0.634146 | 0.541667 | 0.764706 | 0.661896 |
| run_20261110_203052 | Churn Label | Logistic Regression | | | | | 0.61 | 0.631953 | 0.566879 | 0.713904 | 0.640272 |
| run_20261110_203103 | Churn Label | CatBoost | 5 | 0.05 | 150 | 2.768562 | 0.54 | 0.64918 | 0.548983 | 0.794118 | 0.674606 |

The columns after `PR_AUC` are `Mode` (`default` or `tuned`), `Accuracy`, `ROC_AUC`, `Train_Seconds` (search, threshold and final fit) and `Hyperparameters` (the settings actually used, as JSON; in tuned mode this includes the searched ones such as `min_child_weight` or `subsample`).

- Hyperparameter cells are left empty when the model has no such setting (Logistic Regression uses none of them; the scikit-learn models use balanced class weights instead of `Scale_Pos_Weight`).
- Logs written by an older version are upgraded automatically on the next run: missing columns are added, old rows get `Model = XGBoost` (the only model at the time) and `Mode = default`, and the other new cells stay empty.
- Class labels, the full F1-by-threshold sweep, the tuning report, the leakage warnings and the preprocessing settings of that run (one-hot limit, how each column was encoded, which columns were dropped and why) are stored per run in `run_metrics.json`.

---

## Screenshots

### Web UI: Column Explorer, Target, Excluded Columns and Model Choice
![Column explorer with target deposit, duration excluded and compare-all selected](docs/screenshots/ui_upload.png)

### Model Comparison
![Six models ranked by F1 on the same split](docs/screenshots/ui_compare.png)

### Web UI: Run Page
![Run page with scores and evaluation plots](docs/screenshots/ui_results.png)

### Explainability Tab (SHAP)
![SHAP summary plot with reading guide](docs/screenshots/shap_summary.png)

> Screenshots taken from a "compare all models" run on the Bank Marketing dataset (`data/raw/bank.csv`, target `deposit`, with `duration` excluded because it is only known after the call).

---

## Tech Stack

| Layer | Tools |
|---|---|
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, vanilla JavaScript (no framework, no build step) |
| ML / Data | XGBoost, LightGBM, CatBoost, scikit-learn, Pandas, NumPy, PyArrow |
| Explainability | SHAP, Matplotlib |
| Experiment Tracking | Custom DIY logger (Python `csv` / `json` / `pathlib`) |
| Deployment | Docker, Docker Compose |

---

## Engineering Notes

- **Why no MLflow?** Building the tracker by hand shows the core ideas behind experiment tracking (run IDs, saved artifacts, a log you only ever add to) without depending on a separate tracking server.
- **Leakage awareness:** the pipeline drops features that almost exactly match the target and flags suspicious ones on the run page, but it cannot know when a value was recorded. Columns derived from the outcome (for example, a vendor-provided "churn score") should still be excluded. If F1 looks too good (above about 0.95), check the warnings and the top feature in the SHAP tab first.
- **No peeking at the test set.** The 20% test split is used once, for the final scores. Column decisions, encodings and fill values are learned on the training rows; hyperparameters and the decision threshold come from cross-validation on the training rows. The only exception is `--cv-folds 0` (or a class with a single training row), which picks the threshold on the test set and says so on the run page.
- **Why a plain JavaScript frontend?** No framework and no build step: FastAPI serves three static files, so the whole UI is readable in one sitting and the container needs nothing beyond Python.
- **Job state is in memory.** Restarting the server forgets running jobs, but every finished run is safe on disk in `outputs/`.
- **One registry for all models.** `src/models.py` describes each model once (builder, saver, SHAP explainer, which shared settings apply). Adding a model means adding one entry there plus its description in the UI.
- **Model file formats.** XGBoost, LightGBM and CatBoost are saved in their own data formats. The scikit-learn models are saved with `joblib`, which is pickle-based: only load `.joblib` files you created yourself or trust.
- **Unbiased test scores.** Choosing the threshold on the test set would make the test scores optimistic, so the app and the notebook both choose it from out-of-fold predictions on the training set. The app and the notebook therefore report identical scores for the same data and model (for example CatBoost on Telco: threshold 0.58, accuracy 0.777, F1 0.640).
- **Comparison mode stops at the first failure.** Models trained before the failure stay in the log and are offered for comparison on the job page.
