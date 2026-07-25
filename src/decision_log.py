"""Model Decision Log: a per-prediction audit trail for the scored test-set customers.

Mimics the kind of record an organization keeps for reviewed model decisions —
customer, probability, risk tier, the top SHAP drivers behind that specific score, and
which model version produced it. `scored_at` is a single batch timestamp (when this
pipeline run scored the customers), not a per-row fabricated time, since these are
batch-scored, not streaming, predictions.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.explain import FEATURE_LABELS, load_shap_bundle, risk_tier
from src.model_card import MODEL_VERSION

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
TOP_N_REASONS = 3


def top_features_for_row(shap_row: np.ndarray, feature_names: list) -> list:
    order = np.argsort(-np.abs(shap_row))[:TOP_N_REASONS]
    return [FEATURE_LABELS.get(feature_names[i], feature_names[i]) for i in order]


def run() -> pd.DataFrame:
    bundle = load_shap_bundle()
    scored_at = datetime.now(timezone.utc).isoformat()

    rows = []
    for i in range(len(bundle["customer_ids"])):
        proba = float(1.0 / (1.0 + np.exp(-(bundle["base_value"] + bundle["shap_values"][i].sum()))))
        top_feats = top_features_for_row(bundle["shap_values"][i], bundle["feature_names"])
        rows.append(
            {
                "customer_id": int(bundle["customer_ids"][i]),
                "probability": round(proba, 4),
                "risk_tier": risk_tier(proba),
                "top_feature_1": top_feats[0] if len(top_feats) > 0 else "",
                "top_feature_2": top_feats[1] if len(top_feats) > 1 else "",
                "top_feature_3": top_feats[2] if len(top_feats) > 2 else "",
                "actual_default": int(bundle["y_true"][i]),
                "model_version": MODEL_VERSION,
                "scored_at": scored_at,
            }
        )

    log_df = pd.DataFrame(rows).sort_values("probability", ascending=False).reset_index(drop=True)
    log_df.to_csv(MODELS_DIR / "decision_log.csv", index=False)

    summary = {
        "scored_at": scored_at,
        "n_customers": len(log_df),
        "risk_tier_counts": log_df["risk_tier"].value_counts().to_dict(),
    }
    with open(MODELS_DIR / "decision_log_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Logged {len(log_df)} decisions -> {MODELS_DIR / 'decision_log.csv'}")
    print(json.dumps(summary, indent=2))
    return log_df


if __name__ == "__main__":
    run()
