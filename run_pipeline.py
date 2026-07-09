"""Runs the full pipeline: data -> model selection -> train -> evaluate -> explain -> governance layer."""

from src import bias, data, decision_log, drift, evaluate, explain, model_card, model_selection, stability, train


def main():
    print("=== 1/10 Feature engineering ===")
    data.run()

    print("\n=== 2/10 Model selection (baseline comparison) ===")
    model_selection.run()

    print("\n=== 3/10 Training final model (XGBoost + 5-fold CV, tracked in MLflow) ===")
    train.run()

    print("\n=== 4/10 Evaluation ===")
    evaluate.run()

    print("\n=== 5/10 SHAP explainability ===")
    explain.run()

    print("\n=== 6/10 Decision log (audit trail) ===")
    decision_log.run()

    print("\n=== 7/10 Bias analysis ===")
    bias.run()

    print("\n=== 8/10 Drift monitoring (simulated, Evidently) ===")
    drift.run()

    print("\n=== 9/10 SHAP stability (V1 vs V2, simulated retrain) ===")
    stability.run()

    print("\n=== 10/10 Model card (Markdown + PDF) ===")
    model_card.run()

    print("\nPipeline complete. Artifacts written to models/ and reports/.")


if __name__ == "__main__":
    main()
