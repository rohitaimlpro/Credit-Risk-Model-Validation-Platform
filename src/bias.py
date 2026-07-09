"""Bias / fairness analysis: default rate & prediction comparison across demographic groups.

Reads models/predictions.csv (test split) — no retraining, no live model access needed.
"""

import json
from pathlib import Path

import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

DEVIATION_FLAG_THRESHOLD = 0.05  # absolute default-rate deviation from overall that triggers a flag

EDUCATION_LABELS = {1: "Graduate School", 2: "University", 3: "High School", 4: "Other"}


def age_bucket(age: int) -> str:
    if age < 25:
        return "Age < 25"
    if age <= 40:
        return "Age 25-40"
    return "Age > 40"


def _group_stats(df: pd.DataFrame, group_col: str, overall_rate: float) -> list[dict]:
    rows = []
    for group_val, g in df.groupby(group_col):
        default_rate = float(g["y_true"].mean())
        predicted_rate = float(g["y_pred"].mean())
        deviation = default_rate - overall_rate
        rows.append(
            {
                "group": str(group_val),
                "n": int(len(g)),
                "default_rate": default_rate,
                "predicted_default_rate": predicted_rate,
                "deviation_from_overall": deviation,
                "flagged": abs(deviation) > DEVIATION_FLAG_THRESHOLD,
            }
        )
    return sorted(rows, key=lambda r: r["group"])


def run() -> dict:
    predictions = pd.read_csv(MODELS_DIR / "predictions.csv")
    test = predictions[predictions["split"] == "test"].copy()

    test["age_group"] = test["age"].apply(age_bucket)
    test["education_label"] = test["education"].map(EDUCATION_LABELS).fillna("Other")

    overall_rate = float(test["y_true"].mean())

    report = {
        "overall_default_rate": overall_rate,
        "deviation_flag_threshold": DEVIATION_FLAG_THRESHOLD,
        "by_age_group": _group_stats(test, "age_group", overall_rate),
        "by_sex": _group_stats(test, "sex", overall_rate),
        "by_education": _group_stats(test, "education_label", overall_rate),
    }

    with open(MODELS_DIR / "bias_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Saved -> {MODELS_DIR / 'bias_report.json'}")
    return report


if __name__ == "__main__":
    run()
