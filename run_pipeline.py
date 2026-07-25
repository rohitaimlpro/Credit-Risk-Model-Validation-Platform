"""Runs the full pipeline: data -> model selection -> train -> evaluate -> explain -> governance layer."""

from src import (
    bias,
    data,
    decision_log,
    drift,
    evaluate,
    explain,
    model_card,
    model_selection,
    protected_attributes_check,
    stability,
    train,
)


def main():
    print("=== 1/11 Feature engineering ===")
    data.run()

    print("\n=== 2/11 Model selection (baseline comparison + significance test) ===")
    model_selection.run()

    print("\n=== 3/11 Training final model (XGBoost + 5-fold CV, tracked in MLflow) ===")
    train.run()

    print("\n=== 4/11 Evaluation (+ bootstrap confidence intervals) ===")
    evaluate.run()

    print("\n=== 5/11 SHAP explainability ===")
    explain.run()

    print("\n=== 6/11 Decision log (audit trail) ===")
    decision_log.run()

    print("\n=== 7/11 Bias analysis (+ significance testing) ===")
    bias.run()

    print("\n=== 8/11 Protected attributes fair-lending check ===")
    protected_attributes_check.run()

    print("\n=== 9/11 Drift monitoring (simulated, Evidently) ===")
    drift.run()

    print("\n=== 10/11 SHAP stability (V1 vs V2, simulated retrain) ===")
    stability.run()

    print("\n=== 11/11 Model card (Markdown + PDF) ===")
    model_card.run()

    print("\nPipeline complete. Artifacts written to models/ and reports/.")


if __name__ == "__main__":
    main()
