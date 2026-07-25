"""Model validation: ROC-AUC, KS, PR curve, calibration (+Brier/ECE), confusion matrix.

Also writes predictions.csv, the single source of truth the dashboard reads from
(no recomputation on page load, and it powers the live threshold slider).
"""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

from src.data import FEATURE_COLS, TARGET_COL, load_processed

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MLFLOW_TRACKING_URI = f"sqlite:///{(Path(__file__).resolve().parent.parent / 'mlflow.db').as_posix()}"
DEFAULT_THRESHOLD = 0.5
N_CALIBRATION_BINS = 10


def log_metrics_to_mlflow(metrics: dict):
    run_id_path = MODELS_DIR / "mlflow_run_id.txt"
    if not run_id_path.exists():
        return
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    run_id = run_id_path.read_text().strip()
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(
            {
                "auc": metrics["auc"],
                "ks_statistic": metrics["ks_statistic"],
                "brier_score": metrics["brier_score"],
                "ece": metrics["ece"],
                "auc_ci_low": metrics["bootstrap_ci"]["auc"]["ci_95_low"],
                "auc_ci_high": metrics["bootstrap_ci"]["auc"]["ci_95_high"],
            }
        )


def ks_statistic(y_true: np.ndarray, proba: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, proba)
    return float(np.max(tpr - fpr))


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, n_bins: int = N_CALIBRATION_BINS) -> float:
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(proba, bin_edges) - 1, 0, n_bins - 1)
    ece = 0.0
    n = len(proba)
    for b in range(n_bins):
        mask = bin_ids == b
        if not mask.any():
            continue
        bin_conf = proba[mask].mean()
        bin_acc = y_true[mask].mean()
        ece += (mask.sum() / n) * abs(bin_conf - bin_acc)
    return float(ece)


def bootstrap_confidence_intervals(y_true: np.ndarray, proba: np.ndarray, n_bootstrap: int = 2000, random_state: int = 42) -> dict:
    """95% CIs on AUC/KS/Brier via resampling the test set — a bare point estimate like
    "AUC = 0.781" doesn't say how much that number would move on a different sample of
    customers; the CI does."""
    rng = np.random.RandomState(random_state)
    n = len(y_true)
    aucs, kss, briers = [], [], []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        y_s, p_s = y_true[idx], proba[idx]
        if y_s.sum() == 0 or y_s.sum() == n:
            continue
        aucs.append(roc_auc_score(y_s, p_s))
        kss.append(ks_statistic(y_s, p_s))
        briers.append(brier_score_loss(y_s, p_s))

    def ci(values):
        lo, hi = np.percentile(values, [2.5, 97.5])
        return {"point_estimate": float(np.mean(values)), "ci_95_low": float(lo), "ci_95_high": float(hi)}

    return {"n_bootstrap": len(aucs), "auc": ci(aucs), "ks_statistic": ci(kss), "brier_score": ci(briers)}


def load_model() -> XGBClassifier:
    model = XGBClassifier()
    model.load_model(MODELS_DIR / "xgb_model.json")
    return model


def run():
    df = load_processed()
    split_df = pd.read_csv(MODELS_DIR / "split.csv")
    df = df.merge(split_df, on="customer_id", how="inner")

    model = load_model()
    X_all = df[FEATURE_COLS]
    proba_all = model.predict_proba(X_all)[:, 1]

    predictions = pd.DataFrame(
        {
            "customer_id": df["customer_id"],
            "y_true": df[TARGET_COL],
            "probability": proba_all,
            "y_pred": (proba_all >= DEFAULT_THRESHOLD).astype(int),
            "split": df["split"],
            "age": df["AGE"],
            "sex": df["SEX"].map({1: "Male", 2: "Female"}),
            "education": df["EDUCATION"],
        }
    )
    predictions.to_csv(MODELS_DIR / "predictions.csv", index=False)

    test_mask = df["split"] == "test"
    y_test = df.loc[test_mask, TARGET_COL].to_numpy()
    proba_test = proba_all[test_mask.to_numpy()]
    y_pred_test = (proba_test >= DEFAULT_THRESHOLD).astype(int)

    auc = roc_auc_score(y_test, proba_test)
    ks = ks_statistic(y_test, proba_test)
    brier = brier_score_loss(y_test, proba_test)
    ece = expected_calibration_error(y_test, proba_test)
    cm = confusion_matrix(y_test, y_pred_test).tolist()

    fpr, tpr, roc_thresh = roc_curve(y_test, proba_test)
    precision, recall, pr_thresh = precision_recall_curve(y_test, proba_test)
    prob_true, prob_pred = calibration_curve(y_test, proba_test, n_bins=N_CALIBRATION_BINS, strategy="uniform")

    np.savez(
        MODELS_DIR / "curves.npz",
        fpr=fpr, tpr=tpr, roc_thresh=roc_thresh,
        precision=precision, recall=recall, pr_thresh=pr_thresh,
        prob_true=prob_true, prob_pred=prob_pred,
        y_test=y_test, proba_test=proba_test,
    )

    print("Computing bootstrap confidence intervals (2000 resamples)...")
    bootstrap_ci = bootstrap_confidence_intervals(y_test, proba_test)

    metrics = {
        "auc": float(auc),
        "ks_statistic": float(ks),
        "brier_score": float(brier),
        "ece": float(ece),
        "confusion_matrix": cm,
        "threshold": DEFAULT_THRESHOLD,
        "n_test": int(test_mask.sum()),
        "default_rate_test": float(y_test.mean()),
        "bootstrap_ci": bootstrap_ci,
    }
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    log_metrics_to_mlflow(metrics)

    print(json.dumps(metrics, indent=2))
    print(f"Saved metrics/curves/predictions -> {MODELS_DIR}")
    return metrics


if __name__ == "__main__":
    run()
