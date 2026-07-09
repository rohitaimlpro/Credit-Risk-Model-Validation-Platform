"""Data / prediction / target drift monitoring via Evidently.

The UCI dataset is a single static snapshot with no real time axis, so "reference"
(last period) vs "current" (this period) is SIMULATED: two random samples of the same
data, with a covariate shift injected into the current sample (AGE shifted older,
BILL_AMT1 scaled up) to make drift demonstrable. Predictions for both samples are
recomputed live through the trained model so "prediction drift" genuinely reflects the
injected feature shift, not a stale artifact.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset
from xgboost import XGBClassifier

from src.data import FEATURE_COLS, TARGET_COL, load_processed

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"

SAMPLE_SIZE = 5000
RANDOM_STATE_REF = 10
RANDOM_STATE_CUR = 20
AGE_SHIFT_YEARS = 12
BILL_SCALE = 1.35


def load_model() -> XGBClassifier:
    model = XGBClassifier()
    model.load_model(MODELS_DIR / "xgb_model.json")
    return model


def build_reference_and_current(df: pd.DataFrame, model: XGBClassifier):
    reference = df.sample(SAMPLE_SIZE, random_state=RANDOM_STATE_REF).copy()
    current = df.sample(SAMPLE_SIZE, random_state=RANDOM_STATE_CUR).copy()

    # Simulated covariate shift in the "current" batch.
    current["AGE"] = current["AGE"] + AGE_SHIFT_YEARS
    current["BILL_AMT1"] = current["BILL_AMT1"] * BILL_SCALE

    monitored_cols = FEATURE_COLS + [TARGET_COL]

    reference["prediction"] = model.predict_proba(reference[FEATURE_COLS])[:, 1]
    current["prediction"] = model.predict_proba(current[FEATURE_COLS])[:, 1]

    return reference[monitored_cols + ["prediction"]], current[monitored_cols + ["prediction"]]


def missing_value_summary(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    return {
        "reference_missing": {c: int(reference[c].isna().sum()) for c in reference.columns},
        "current_missing": {c: int(current[c].isna().sum()) for c in current.columns},
        "total_reference_missing": int(reference.isna().sum().sum()),
        "total_current_missing": int(current.isna().sum().sum()),
    }


def run() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_processed()
    model = load_model()
    reference, current = build_reference_and_current(df, model)

    ref_ds = Dataset.from_pandas(reference, data_definition=DataDefinition())
    cur_ds = Dataset.from_pandas(current, data_definition=DataDefinition())

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(current_data=cur_ds, reference_data=ref_ds)
    snapshot.save_html(str(REPORTS_DIR / "drift_report.html"))

    result = snapshot.dict()
    columns = []
    drifted_count = 0
    for m in result["metrics"]:
        if m["metric_name"].startswith("ValueDrift(column="):
            col = m["config"]["column"]
            value = float(m["value"])
            threshold = float(m["config"].get("threshold", 0.1))
            method = m["config"].get("method", "")
            drifted = value > threshold
            drifted_count += int(drifted)
            columns.append(
                {
                    "column": col,
                    "kind": "target" if col == TARGET_COL else ("prediction" if col == "prediction" else "feature"),
                    "method": method,
                    "value": value,
                    "threshold": threshold,
                    "status": "⚠ Drifted" if drifted else "✓ Stable",
                }
            )

    summary = {
        "simulated": True,
        "note": "Reference/current are random samples of the same static dataset; AGE and BILL_AMT1 "
        "were artificially shifted in 'current' to demonstrate drift detection mechanics.",
        "reference_size": SAMPLE_SIZE,
        "current_size": SAMPLE_SIZE,
        "n_columns_monitored": len(columns),
        "n_columns_drifted": drifted_count,
        "columns": sorted(columns, key=lambda c: -c["value"]),
        "missing_values": missing_value_summary(reference, current),
        "html_report": "reports/drift_report.html",
    }

    with open(MODELS_DIR / "drift_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Drifted columns: {drifted_count}/{len(columns)}")
    print(f"Saved -> {MODELS_DIR / 'drift_summary.json'} and {REPORTS_DIR / 'drift_report.html'}")
    return summary


if __name__ == "__main__":
    run()
