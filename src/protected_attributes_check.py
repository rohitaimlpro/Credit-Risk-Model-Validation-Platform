"""Fair-lending check: does the model rely on protected characteristics as direct inputs?

SEX and MARRIAGE are used as raw model features (inherited from the UCI dataset's
original schema). In real US consumer credit, using sex or marital status as a direct
model input is generally prohibited under the Equal Credit Opportunity Act (ECOA)
regardless of whether it's statistically predictive — "statistically useful" and
"regulatorily permissible" are different bars. This check quantifies what it would
actually cost, in AUC, to remove them — the answer determines whether excluding them
is a costless fix or a real trade-off, which is itself a governance-relevant finding.
"""

import json
from pathlib import Path

from sklearn.metrics import roc_auc_score

from src.data import FEATURE_COLS, load_processed
from src.train import make_model, split_data

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

PROTECTED_COLS = ["SEX", "MARRIAGE"]


def run() -> dict:
    df = load_processed()
    X_train, X_test, y_train, y_test, _, _ = split_data(df)

    reduced_cols = [c for c in FEATURE_COLS if c not in PROTECTED_COLS]

    model_full = make_model()
    model_full.fit(X_train[FEATURE_COLS], y_train)
    auc_full = float(roc_auc_score(y_test, model_full.predict_proba(X_test[FEATURE_COLS])[:, 1]))

    model_reduced = make_model()
    model_reduced.fit(X_train[reduced_cols], y_train)
    auc_reduced = float(roc_auc_score(y_test, model_reduced.predict_proba(X_test[reduced_cols])[:, 1]))

    result = {
        "protected_columns_checked": PROTECTED_COLS,
        "note": (
            "SEX and MARRIAGE are used as direct model inputs, inherited from the UCI "
            "dataset's original schema. In real US consumer credit this would generally "
            "conflict with ECOA (Equal Credit Opportunity Act), independent of predictive "
            "value. This check quantifies the AUC cost of removing them."
        ),
        "auc_with_protected_attributes": auc_full,
        "auc_without_protected_attributes": auc_reduced,
        "auc_cost_of_removal": auc_full - auc_reduced,
        "recommendation": (
            "Exclude SEX and MARRIAGE from the production feature set."
            if abs(auc_full - auc_reduced) < 0.01
            else "Removal has a non-trivial AUC cost; would require compliance sign-off "
            "on whether the trade-off is acceptable, not a data science decision alone."
        ),
    }

    with open(MODELS_DIR / "protected_attributes_check.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"AUC with SEX/MARRIAGE:    {auc_full:.4f}")
    print(f"AUC without SEX/MARRIAGE: {auc_reduced:.4f}")
    print(f"Cost of removal:          {auc_full - auc_reduced:+.4f}")
    print(f"Recommendation: {result['recommendation']}")
    print(f"Saved -> {MODELS_DIR / 'protected_attributes_check.json'}")
    return result


if __name__ == "__main__":
    run()
