# Explainable Credit Default Risk Validation Platform

An ML model that predicts whether a credit card customer will default on their next
payment, wrapped in the kind of explainability and governance layer a **model risk
analyst** would review — not just a predictive model, but evidence for *why* it should
be trusted.

Dataset: [UCI "Default of Credit Card Clients"](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (30,000 customers).

## Status

- **Milestone 1 (core) — done**: feature engineering, XGBoost training with 5-fold
  stratified CV, model validation (ROC-AUC, KS, PR curve, calibration + Brier + ECE,
  confusion matrix), SHAP global/local/dependence explainability, and a Streamlit
  dashboard with an interactive threshold explorer, data explorer, and a
  "Validate New Customer" live-scoring page.
- **Milestone 2 (governance layer) — done**: MLflow experiment tracking, bias
  analysis, drift monitoring (Evidently), auto-generated model card (Markdown + PDF),
  and SHAP stability (V1 vs V2) comparison — all wired into the dashboard's Governance
  tab, plus real-time status badges on the Overview page.
- **Milestone 3 (model selection + audit trail) — done**: a baseline comparison
  (Logistic Regression, Decision Tree, Random Forest, XGBoost) evaluated on the same
  CV folds and holdout split, so XGBoost's selection is evidence-based rather than
  assumed — surfaced on the Model Performance page and in the model card. Plus a
  per-customer Decision Log (probability, risk tier, top-3 SHAP drivers) as an audit
  trail, in Governance.

## Architecture

**Build pipeline** (`run_pipeline.py`):

```text
Raw Data (UCI .xls)
      │
Cleaning (invalid EDUCATION/MARRIAGE codes -> "other")
      │
Feature Engineering (utilization, avg/max payment delay, repayment ratio, ...)
      │
Model Selection (Logistic Regression / Decision Tree / Random Forest / XGBoost,
                  same CV folds + holdout split -> pick XGBoost on evidence)
      │
Train XGBoost (+ 5-fold stratified CV, tracked in MLflow)
      │
Evaluation (ROC-AUC, KS, PR, calibration, Brier, ECE, confusion matrix, predictions.csv)
      │
SHAP Analysis (global importances, per-customer decomposition, dependence data)
      │
Decision Log (per-customer audit trail: probability, risk tier, top-3 SHAP drivers)
      │
Bias Analysis ── Drift Monitoring ── SHAP Stability (V1 vs V2)
      │
Model Card (Markdown + PDF, includes model-selection rationale)
      │
Persist Artifacts (models/*.json, *.csv, *.npz, reports/*)
      │
Streamlit Dashboard
```

**Governance / monitoring flow**:

```text
Reference Dataset (sampled) ──────► Drift Detection (Evidently) ─────┐
                                                                       │
Current Dataset (simulated shift) ──► SHAP Stability (V1 vs V2) ──────┤
                                                                       ▼
                                                              Model Card
                                                                       │
                                                      Bias Analysis ───┤
                                                                       ▼
                                                                  Dashboard
```

## Project layout

```
data/
  raw/                UCI source file
  processed/          cleaned + feature-engineered dataset
src/
  data.py             load, clean, feature-engineer
  model_selection.py  baseline comparison (LR / Decision Tree / Random Forest / XGBoost) +
                       Model Selection Report (protocol, rationale, why-not-the-others)
  train.py            XGBoost training + 5-fold stratified CV + MLflow tracking
  evaluate.py         model validation metrics + predictions.csv
  explain.py          SHAP global/local/dependence helpers + risk_tier
  decision_log.py     per-customer audit trail (probability, risk tier, top SHAP drivers)
  bias.py             fairness analysis by age/sex/education
  drift.py            simulated reference/current drift monitoring (Evidently)
  stability.py        SHAP V1 vs V2 feature-rank drift
  model_card.py       auto-generated model card (Markdown + PDF)
  report_utils.py     shared Markdown -> PDF renderer used by model_card.py and model_selection.py
models/                all persisted artifacts the dashboard reads (regenerable)
reports/               drift_report.html, model_selection_report.md/.pdf, model_card.md/.pdf
mlflow.db, mlruns/      local MLflow tracking store + artifacts
dashboard/
  app.py              Streamlit app
run_pipeline.py         runs the full pipeline end to end
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Run

```bash
python run_pipeline.py          # builds all artifacts in models/ and reports/
streamlit run dashboard/app.py  # launches the dashboard at localhost:8501
mlflow ui --backend-store-uri sqlite:///mlflow.db   # optional: browse experiment runs
```

## Dashboard sections

- **Overview** — AUC, model status, KS, prediction-drift status, top SHAP features,
  plus live warnings if bias or drift checks are flagged.
- **Model Performance** — model-selection comparison table (LR / Decision Tree /
  Random Forest / XGBoost, same CV folds + holdout split) with a downloadable full
  Model Selection Report (protocol, precise numeric rationale vs. the closest
  competitor, why-not-the-others), then the selected model's AUC, KS, Brier, ECE,
  5-fold CV results, ROC/PR/calibration curves, confusion matrix.
- **Validation & Thresholds** — interactive threshold slider with live precision,
  recall, approval rate, and default-capture rate.
- **Explainability** — Global (feature importance, beeswarm), Local (per-customer
  waterfall/force plots + natural-language reasons), Dependence Plots.
- **Data Explorer** — feature distributions and summary statistics.
- **Validate New Customer** — live model inference + SHAP explanation for a
  hand-entered customer profile (inference only, no retraining).
- **Governance** — Bias (default-rate parity by age/sex/education), Drift (Evidently
  feature/prediction drift + missing values, with the full HTML report embedded),
  SHAP Stability (V1 vs V2 feature-rank drift table), Decision Log (filterable,
  downloadable per-customer audit trail), Model Card (downloadable PDF).

## Notes on scope / honesty about the data

The UCI dataset is a single static snapshot with no real time axis. Anywhere the
platform shows "current vs reference" style comparisons (drift monitoring, SHAP
stability between model versions), that comparison is **simulated** — via a
reference/current split with an injected covariate shift, or a bootstrap-resampled
retrain — and is labeled as such in the UI and model card. It demonstrates the
monitoring *mechanism* a real deployment would use, not real production drift.
