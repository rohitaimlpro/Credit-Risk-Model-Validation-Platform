"""Train the XGBoost credit-default classifier with 5-fold stratified CV, tracked in MLflow."""

import json
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from src.data import FEATURE_COLS, TARGET_COL, load_processed

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MLFLOW_TRACKING_URI = f"sqlite:///{(Path(__file__).resolve().parent.parent / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "credit-default-risk"

XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    reg_lambda=1.0,
    eval_metric="auc",
    random_state=42,
    n_jobs=-1,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5


def make_model() -> XGBClassifier:
    return XGBClassifier(**XGB_PARAMS)


def split_data(df: pd.DataFrame):
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    ids = df["customer_id"]
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, ids, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test, id_train, id_test


def cross_validate(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_aucs = []
    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        model = make_model()
        model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        proba = model.predict_proba(X_train.iloc[val_idx])[:, 1]
        auc = roc_auc_score(y_train.iloc[val_idx], proba)
        fold_aucs.append(auc)
        print(f"  fold {fold_idx + 1}/{N_FOLDS} AUC = {auc:.4f}")

    return {
        "n_folds": N_FOLDS,
        "fold_auc": fold_aucs,
        "auc_mean": float(np.mean(fold_aucs)),
        "auc_std": float(np.std(fold_aucs)),
    }


def run():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_processed()
    X_train, X_test, y_train, y_test, id_train, id_test = split_data(df)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")
    print(f"Running {N_FOLDS}-fold stratified CV on training set...")
    cv_results = cross_validate(X_train, y_train)
    print(f"CV AUC: {cv_results['auc_mean']:.4f} +/- {cv_results['auc_std']:.4f}")

    with open(MODELS_DIR / "cv_results.json", "w") as f:
        json.dump(cv_results, f, indent=2)

    with mlflow.start_run(run_name=f"xgb_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}") as run:
        mlflow.log_params(XGB_PARAMS)
        mlflow.log_params({"random_state": RANDOM_STATE, "test_size": TEST_SIZE, "n_folds": N_FOLDS})
        mlflow.log_metric("cv_auc_mean", cv_results["auc_mean"])
        mlflow.log_metric("cv_auc_std", cv_results["auc_std"])
        for i, fold_auc in enumerate(cv_results["fold_auc"]):
            mlflow.log_metric("cv_fold_auc", fold_auc, step=i)

        print("Fitting final model on full training split...")
        model = make_model()
        model.fit(X_train, y_train)
        model.save_model(MODELS_DIR / "xgb_model.json")
        mlflow.xgboost.log_model(model, artifact_path="model")

        with open(MODELS_DIR / "mlflow_run_id.txt", "w") as f:
            f.write(run.info.run_id)

    with open(MODELS_DIR / "features.json", "w") as f:
        json.dump(
            {
                "features": FEATURE_COLS,
                "target": TARGET_COL,
                "xgb_params": XGB_PARAMS,
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "training_date": datetime.now(timezone.utc).isoformat(),
            },
            f,
            indent=2,
            default=str,
        )

    split_df = pd.DataFrame(
        {
            "customer_id": pd.concat([id_train, id_test]),
            "split": ["train"] * len(id_train) + ["test"] * len(id_test),
        }
    )
    split_df.to_csv(MODELS_DIR / "split.csv", index=False)

    print(f"Saved model + metadata -> {MODELS_DIR}")
    return model, X_train, X_test, y_train, y_test, id_train, id_test


if __name__ == "__main__":
    run()
