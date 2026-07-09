"""SHAP stability: train a simulated "V2" retrain, compare feature-rank drift against V1.

V2 is trained on a bootstrap-resampled variant of the training data (simulating what a
retrain on a fresh sample of next month's data might look like, since this dataset has
no real temporal axis). Both versions' SHAP global importances are computed on the same
held-out test set so the comparison isn't confounded by different evaluation data.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.utils import resample
from xgboost import XGBClassifier

from src.data import FEATURE_COLS, TARGET_COL, load_processed
from src.explain import load_shap_bundle, global_importance
from src.train import XGB_PARAMS, make_model

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

V2_RANDOM_STATE = 123
TOP_N_OVERLAP = 10
DRIFT_FLAG_JACCARD_THRESHOLD = 0.6


def train_v2(X_train: pd.DataFrame, y_train: pd.Series) -> XGBClassifier:
    X_res, y_res = resample(X_train, y_train, replace=True, n_samples=len(X_train), random_state=V2_RANDOM_STATE)
    model = make_model()
    model.set_params(random_state=V2_RANDOM_STATE)
    model.fit(X_res, y_res)
    return model


def run() -> dict:
    df = load_processed()
    split_df = pd.read_csv(MODELS_DIR / "split.csv")
    df = df.merge(split_df, on="customer_id", how="inner")
    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test = test_df[FEATURE_COLS]

    print("Training simulated V2 model (bootstrap-resampled retrain)...")
    model_v2 = train_v2(X_train, y_train)
    model_v2.save_model(MODELS_DIR / "xgb_model_v2.json")

    explainer_v2 = shap.TreeExplainer(model_v2)
    shap_values_v2 = explainer_v2.shap_values(X_test)

    bundle_v1 = load_shap_bundle()
    imp_v1 = global_importance(bundle_v1).reset_index(drop=True)
    imp_v1["rank"] = imp_v1.index + 1

    imp_v2 = pd.DataFrame(
        {"feature": FEATURE_COLS, "mean_abs_shap": np.abs(shap_values_v2).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp_v2["rank"] = imp_v2.index + 1

    table = imp_v1[["feature", "rank"]].rename(columns={"rank": "v1_rank"}).merge(
        imp_v2[["feature", "rank"]].rename(columns={"rank": "v2_rank"}), on="feature"
    )
    table["delta_rank"] = table["v2_rank"] - table["v1_rank"]
    table = table.sort_values("v1_rank")

    top_v1 = set(imp_v1.head(TOP_N_OVERLAP)["feature"])
    top_v2 = set(imp_v2.head(TOP_N_OVERLAP)["feature"])
    jaccard = len(top_v1 & top_v2) / len(top_v1 | top_v2)
    drift_detected = jaccard < DRIFT_FLAG_JACCARD_THRESHOLD

    report = {
        "top_n_compared": TOP_N_OVERLAP,
        "jaccard_overlap": jaccard,
        "drift_flag_threshold": DRIFT_FLAG_JACCARD_THRESHOLD,
        "shap_drift_detected": drift_detected,
        "rank_table": table.to_dict(orient="records"),
        "v1_top_features": list(imp_v1.head(TOP_N_OVERLAP)["feature"]),
        "v2_top_features": list(imp_v2.head(TOP_N_OVERLAP)["feature"]),
    }

    with open(MODELS_DIR / "stability_report.json", "w") as f:
        json.dump(report, f, indent=2)

    status = "DRIFT DETECTED" if drift_detected else "stable"
    print(f"Top-{TOP_N_OVERLAP} SHAP feature overlap (Jaccard) = {jaccard:.2f} -> {status}")
    print(f"Saved -> {MODELS_DIR / 'stability_report.json'}")
    return report


if __name__ == "__main__":
    run()
