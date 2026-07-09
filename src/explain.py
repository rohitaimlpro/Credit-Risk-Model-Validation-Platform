"""SHAP explainability: global importances, local (per-customer) explanations, dependence data."""

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from src.data import FEATURE_COLS, TARGET_COL, load_processed

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MLFLOW_TRACKING_URI = f"sqlite:///{(Path(__file__).resolve().parent.parent / 'mlflow.db').as_posix()}"

# Human-readable labels for natural-language SHAP explanations.
FEATURE_LABELS = {
    "LIMIT_BAL": "Credit limit",
    "SEX": "Sex",
    "EDUCATION": "Education level",
    "MARRIAGE": "Marital status",
    "AGE": "Age",
    "PAY_0": "Most recent payment delay",
    "PAY_2": "Payment delay (2 months ago)",
    "PAY_3": "Payment delay (3 months ago)",
    "PAY_4": "Payment delay (4 months ago)",
    "PAY_5": "Payment delay (5 months ago)",
    "PAY_6": "Payment delay (6 months ago)",
    "BILL_AMT1": "Latest bill amount",
    "BILL_AMT2": "Bill amount (2 months ago)",
    "BILL_AMT3": "Bill amount (3 months ago)",
    "BILL_AMT4": "Bill amount (4 months ago)",
    "BILL_AMT5": "Bill amount (5 months ago)",
    "BILL_AMT6": "Bill amount (6 months ago)",
    "PAY_AMT1": "Latest repayment amount",
    "PAY_AMT2": "Repayment amount (2 months ago)",
    "PAY_AMT3": "Repayment amount (3 months ago)",
    "PAY_AMT4": "Repayment amount (4 months ago)",
    "PAY_AMT5": "Repayment amount (5 months ago)",
    "PAY_AMT6": "Repayment amount (6 months ago)",
    "UTILIZATION": "Credit utilization",
    "AVG_BILL_AMT": "Average bill amount",
    "AVG_PAY_AMT": "Average repayment amount",
    "MAX_DELAY": "Worst payment delay (6mo)",
    "AVG_DELAY": "Average payment delay (6mo)",
    "MONTHS_DELAYED": "Months delinquent (6mo)",
    "REPAYMENT_RATIO": "Repayment-to-bill ratio",
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def risk_tier(probability: float) -> str:
    if probability < 0.3:
        return "Low"
    if probability < 0.6:
        return "Medium"
    return "High"


def load_model() -> XGBClassifier:
    model = XGBClassifier()
    model.load_model(MODELS_DIR / "xgb_model.json")
    return model


def run():
    df = load_processed()
    split_df = pd.read_csv(MODELS_DIR / "split.csv")
    df = df.merge(split_df, on="customer_id", how="inner")
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    model = load_model()
    X_test = test_df[FEATURE_COLS]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(np.asarray(base_value).ravel()[0])

    np.savez(
        MODELS_DIR / "shap_values.npz",
        shap_values=shap_values,
        base_value=base_value,
        feature_names=np.array(FEATURE_COLS),
        X_test=X_test.to_numpy(),
        customer_ids=test_df["customer_id"].to_numpy(),
        y_true=test_df[TARGET_COL].to_numpy(),
    )
    print(f"SHAP values shape: {shap_values.shape}, base_value(log-odds)={base_value:.4f}")
    print(f"Saved -> {MODELS_DIR / 'shap_values.npz'}")

    log_summary_plot_to_mlflow(shap_values, X_test)
    return shap_values, base_value


def log_summary_plot_to_mlflow(shap_values, X_test):
    run_id_path = MODELS_DIR / "mlflow_run_id.txt"
    if not run_id_path.exists():
        return
    import matplotlib.pyplot as plt

    fig = plt.figure()
    shap.summary_plot(shap_values, X_test, feature_names=FEATURE_COLS, show=False)
    fig_path = MODELS_DIR / "shap_summary_plot.png"
    fig.savefig(fig_path, bbox_inches="tight", dpi=120)
    plt.close(fig)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    run_id = run_id_path.read_text().strip()
    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifact(str(fig_path))


def load_shap_bundle():
    data = np.load(MODELS_DIR / "shap_values.npz", allow_pickle=True)
    return {
        "shap_values": data["shap_values"],
        "base_value": float(data["base_value"]),
        "feature_names": list(data["feature_names"]),
        "X_test": data["X_test"],
        "customer_ids": data["customer_ids"],
        "y_true": data["y_true"],
    }


def global_importance(bundle: dict) -> pd.DataFrame:
    mean_abs = np.abs(bundle["shap_values"]).mean(axis=0)
    out = pd.DataFrame({"feature": bundle["feature_names"], "mean_abs_shap": mean_abs})
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def decompose(shap_row, base_value: float, feature_names, feature_values, top_n: int = 5) -> dict:
    """Decompose one prediction into ordered, telescoping probability-point deltas.

    Sorting by |shap value| and walking base->final in that order is exactly what SHAP's own
    waterfall plot does; because sigmoid(cumulative) is telescoping, each step's probability
    delta is exact for that ordering even though only the top N are shown individually.
    """
    shap_row = np.asarray(shap_row)
    final_logit = base_value + shap_row.sum()
    probability = float(sigmoid(final_logit))
    base_probability = float(sigmoid(base_value))

    order = np.argsort(-np.abs(shap_row))
    cum = base_value
    steps = []
    for idx in order:
        prev_prob = sigmoid(cum)
        cum += shap_row[idx]
        new_prob = sigmoid(cum)
        steps.append(
            {
                "feature": feature_names[idx],
                "label": FEATURE_LABELS.get(feature_names[idx], feature_names[idx]),
                "value": float(feature_values[idx]),
                "shap_value": float(shap_row[idx]),
                "delta_pct_points": float((new_prob - prev_prob) * 100),
            }
        )

    positive = [s for s in steps if s["shap_value"] > 0][:top_n]
    negative = [s for s in steps if s["shap_value"] < 0][:top_n]

    return {
        "probability": probability,
        "base_probability": base_probability,
        "positive_reasons": positive,
        "negative_reasons": negative,
        "all_steps": steps,
    }


def local_reasons(bundle: dict, row_idx: int, top_n: int = 5) -> dict:
    result = decompose(
        bundle["shap_values"][row_idx],
        bundle["base_value"],
        bundle["feature_names"],
        bundle["X_test"][row_idx],
        top_n=top_n,
    )
    result["customer_id"] = int(bundle["customer_ids"][row_idx])
    result["y_true"] = int(bundle["y_true"][row_idx])
    return result


def dependence_data(bundle: dict, feature: str):
    idx = bundle["feature_names"].index(feature)
    return bundle["X_test"][:, idx], bundle["shap_values"][:, idx]


if __name__ == "__main__":
    run()
