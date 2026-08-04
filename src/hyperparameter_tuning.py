"""Hyperparameter tuning for the selected production model (XGBoost) via RandomizedSearchCV.

Searches only against the training set, using the exact same 5-fold stratified CV (same
random_state) already used for model selection and validation elsewhere in this project,
so the result is directly comparable. The test set is touched exactly once, at the end,
to report one final honest number for the tuned model -- never during the search itself,
to avoid leaking test-set information into hyperparameter selection.

Only XGBoost is tuned. The other 3 candidates in model_selection.py already lost the
model-selection comparison -- there's no production reason to invest search budget in
models that won't be deployed.
"""

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import loguniform
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from src.data import load_processed
from src.report_utils import markdown_to_pdf
from src.train import N_FOLDS, RANDOM_STATE, XGB_PARAMS, split_data

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"

N_ITER = 100
ADOPTION_THRESHOLD = 0.005  # CV AUC improvement below this isn't worth the added complexity

PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 200, 300, 400, 500],
    "max_depth": [3, 4, 5, 6, 7, 8],
    "learning_rate": loguniform(0.01, 0.3),
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5, 7, 10],
    "reg_lambda": loguniform(0.1, 10),
    "reg_alpha": loguniform(0.01, 10),
}


def cv_auc_for_params(params: dict, X_train, y_train) -> tuple:
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    aucs = []
    for tr_idx, val_idx in skf.split(X_train, y_train):
        m = XGBClassifier(**params)
        m.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        proba = m.predict_proba(X_train.iloc[val_idx])[:, 1]
        aucs.append(roc_auc_score(y_train.iloc[val_idx], proba))
    return float(np.mean(aucs)), float(np.std(aucs))


def build_report_markdown(result: dict) -> str:
    lines = [
        "# Hyperparameter Tuning Report",
        "",
        "## Objective",
        "",
        "Search for improved XGBoost hyperparameters beyond the sane defaults used for model "
        "selection, without leaking test-set information into the search and without adopting "
        "a tuned configuration unless the improvement is meaningful, not just non-zero.",
        "",
        "## Method",
        "",
        f"- **Search:** RandomizedSearchCV, {result['n_iter']} iterations, {result['n_folds']}-fold "
        f"stratified CV (random_state={RANDOM_STATE}) on the training set only.",
        "- **Scoring:** ROC-AUC, consistent with every other selection decision in this project.",
        f"- **Search space:** {', '.join(PARAM_DISTRIBUTIONS.keys())}.",
        "- **Test-set discipline:** the holdout test set is touched exactly once, after the search "
        "is complete, to report one final number for the tuned model -- never during the search.",
        "",
        "## Results",
        "",
        "| | CV AUC | Test AUC |",
        "|---|---|---|",
        f"| Baseline (untuned defaults) | {result['baseline_cv_auc_mean']:.4f} +/- {result['baseline_cv_auc_std']:.4f} | {result['baseline_test_auc']:.4f} |",
        f"| Tuned (RandomizedSearchCV) | {result['tuned_cv_auc_mean']:.4f} +/- {result['tuned_cv_auc_std']:.4f} | {result['tuned_test_auc']:.4f} |",
        f"| **Improvement** | **{result['cv_auc_improvement']:+.4f}** | **{result['test_auc_improvement']:+.4f}** |",
        "",
        f"Search took {result['search_seconds']:.1f}s for {result['n_iter']} x {result['n_folds']} = "
        f"{result['n_iter'] * result['n_folds']} model fits.",
        "",
        "## Best Hyperparameters Found",
        "",
        *[f"- **{k}:** {v}" for k, v in result["tuned_params"].items()],
        "",
        "## Adoption Decision",
        "",
        result["recommendation"],
        "",
        f"Threshold used: a CV AUC improvement below {result['adoption_threshold']} is considered "
        "marginal relative to the added complexity and reduced interpretability of a searched "
        "configuration versus simple, documented defaults.",
        "",
    ]
    return "\n".join(lines)


def run() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_processed()
    X_train, X_test, y_train, y_test, _, _ = split_data(df)

    print("Computing baseline (untuned) CV AUC...")
    baseline_cv_mean, baseline_cv_std = cv_auc_for_params(XGB_PARAMS, X_train, y_train)
    baseline_model = XGBClassifier(**XGB_PARAMS)
    baseline_model.fit(X_train, y_train)
    baseline_test_auc = float(roc_auc_score(y_test, baseline_model.predict_proba(X_test)[:, 1]))
    print(f"  Baseline CV AUC: {baseline_cv_mean:.4f} +/- {baseline_cv_std:.4f}")
    print(f"  Baseline test AUC: {baseline_test_auc:.4f}")

    fixed_params = {k: v for k, v in XGB_PARAMS.items() if k not in PARAM_DISTRIBUTIONS}
    fixed_params["n_jobs"] = 1  # avoid nested parallelism; RandomizedSearchCV parallelizes across fits instead

    print(f"\nRunning RandomizedSearchCV ({N_ITER} iterations, {N_FOLDS}-fold CV, training set only)...")
    search = RandomizedSearchCV(
        estimator=XGBClassifier(**fixed_params),
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=N_ITER,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    start = time.perf_counter()
    search.fit(X_train, y_train)
    search_seconds = time.perf_counter() - start

    tuned_cv_mean = float(search.best_score_)
    tuned_cv_std = float(search.cv_results_["std_test_score"][search.best_index_])
    tuned_params = {**fixed_params, **search.best_params_}
    tuned_params["n_jobs"] = -1

    print(f"\nTuned CV AUC: {tuned_cv_mean:.4f} +/- {tuned_cv_std:.4f}  (search took {search_seconds:.1f}s)")

    tuned_model = XGBClassifier(**tuned_params)
    tuned_model.fit(X_train, y_train)
    tuned_test_auc = float(roc_auc_score(y_test, tuned_model.predict_proba(X_test)[:, 1]))
    print(f"Tuned test AUC: {tuned_test_auc:.4f}")

    cv_improvement = tuned_cv_mean - baseline_cv_mean
    test_improvement = tuned_test_auc - baseline_test_auc
    recommend_adoption = cv_improvement > ADOPTION_THRESHOLD

    result = {
        "search_method": "RandomizedSearchCV",
        "n_iter": N_ITER,
        "n_folds": N_FOLDS,
        "search_seconds": search_seconds,
        "baseline_params": XGB_PARAMS,
        "baseline_cv_auc_mean": baseline_cv_mean,
        "baseline_cv_auc_std": baseline_cv_std,
        "baseline_test_auc": baseline_test_auc,
        "tuned_params": tuned_params,
        "tuned_cv_auc_mean": tuned_cv_mean,
        "tuned_cv_auc_std": tuned_cv_std,
        "tuned_test_auc": tuned_test_auc,
        "cv_auc_improvement": cv_improvement,
        "test_auc_improvement": test_improvement,
        "adoption_threshold": ADOPTION_THRESHOLD,
        "recommend_adoption": recommend_adoption,
        "recommendation": (
            f"Adopt the tuned hyperparameters as the new production configuration -- CV AUC "
            f"improved by {cv_improvement:+.4f}, above the {ADOPTION_THRESHOLD} threshold "
            f"considered meaningful."
            if recommend_adoption
            else
            f"Keep the existing, simpler defaults -- CV AUC improvement from tuning was only "
            f"{cv_improvement:+.4f}, below the {ADOPTION_THRESHOLD} threshold considered "
            f"meaningful relative to the added complexity and reduced interpretability of a "
            f"searched configuration."
        ),
    }

    with open(MODELS_DIR / "tuning_results.json", "w") as f:
        json.dump(result, f, indent=2, default=str)

    report_md = build_report_markdown(result)
    (REPORTS_DIR / "hyperparameter_tuning_report.md").write_text(report_md, encoding="utf-8")
    markdown_to_pdf(report_md, REPORTS_DIR / "hyperparameter_tuning_report.pdf")

    print(f"\n{result['recommendation']}")
    print(f"Saved -> {MODELS_DIR / 'tuning_results.json'}")
    print(f"Saved -> {REPORTS_DIR / 'hyperparameter_tuning_report.md'}, {REPORTS_DIR / 'hyperparameter_tuning_report.pdf'}")
    return result


if __name__ == "__main__":
    run()
