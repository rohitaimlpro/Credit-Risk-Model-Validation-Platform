"""Explainable Credit Default Risk Validation Platform — Streamlit dashboard.

Reads persisted artifacts from models/ (produced by run_pipeline.py). No retraining
happens on page load, except the "Validate New Customer" page, which does live
*inference* only (model + explainer are loaded once via st.cache_resource).
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from xgboost import XGBClassifier

from src.data import FEATURE_COLS, RAW_FEATURE_COLS, engineer_features, load_processed
from src.explain import FEATURE_LABELS, decompose, dependence_data, global_importance, load_shap_bundle, risk_tier

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

st.set_page_config(page_title="Credit Risk Validation Dashboard", layout="wide")


# --------------------------------------------------------------------------------------
# Cached data / model loaders
# --------------------------------------------------------------------------------------

@st.cache_data
def get_metrics():
    with open(MODELS_DIR / "metrics.json") as f:
        return json.load(f)


@st.cache_data
def get_cv_results():
    with open(MODELS_DIR / "cv_results.json") as f:
        return json.load(f)


@st.cache_data
def get_feature_meta():
    with open(MODELS_DIR / "features.json") as f:
        return json.load(f)


@st.cache_data
def get_predictions():
    return pd.read_csv(MODELS_DIR / "predictions.csv")


@st.cache_data
def get_curves():
    data = np.load(MODELS_DIR / "curves.npz")
    return {k: data[k] for k in data.files}


@st.cache_data
def get_processed_df():
    return load_processed()


def _load_json_optional(path: Path):
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


@st.cache_data
def get_bias_report():
    return _load_json_optional(MODELS_DIR / "bias_report.json")


@st.cache_data
def get_drift_summary():
    return _load_json_optional(MODELS_DIR / "drift_summary.json")


@st.cache_data
def get_stability_report():
    return _load_json_optional(MODELS_DIR / "stability_report.json")


@st.cache_data
def get_model_card_markdown():
    path = REPORTS_DIR / "model_card.md"
    return path.read_text(encoding="utf-8") if path.exists() else None


@st.cache_data
def get_model_comparison():
    return _load_json_optional(MODELS_DIR / "model_comparison.json")


@st.cache_data
def get_model_selection_report_markdown():
    path = REPORTS_DIR / "model_selection_report.md"
    return path.read_text(encoding="utf-8") if path.exists() else None


@st.cache_data
def get_decision_log():
    path = MODELS_DIR / "decision_log.csv"
    return pd.read_csv(path) if path.exists() else None




@st.cache_resource
def get_shap_bundle():
    return load_shap_bundle()


@st.cache_resource
def get_model():
    model = XGBClassifier()
    model.load_model(MODELS_DIR / "xgb_model.json")
    return model


@st.cache_resource
def get_live_explainer(_model):
    return shap.TreeExplainer(_model)


def status_badge(auc: float) -> str:
    return "✓ Healthy" if auc >= 0.75 else "⚠ Needs Review"


def render_shap_explanation(row: dict, base_value: float):
    """Render a local SHAP explanation with the baseline shown explicitly, so the
    displayed contributors read as movements FROM the baseline TO the final probability,
    not additions on top of the final number. Only the largest individual contributors
    are listed (not all features), so a residual line makes the arithmetic reconcile
    exactly for anyone who checks it: baseline + shown + residual = final probability.
    """
    base_prob = 1 / (1 + np.exp(-base_value))
    displayed_sum = sum(r["delta_pct_points"] for r in row["positive_reasons"]) + sum(
        r["delta_pct_points"] for r in row["negative_reasons"]
    )
    full_gap = (row["probability"] - base_prob) * 100
    residual = full_gap - displayed_sum
    n_shown = len(row["positive_reasons"]) + len(row["negative_reasons"])
    n_other = len(FEATURE_COLS) - n_shown

    bc1, bc2 = st.columns(2)
    bc1.metric("Model Baseline", f"{base_prob * 100:.0f}%",
               help="Average predicted probability across all customers, before looking at anything specific about this one.")
    bc2.metric("Predicted Probability", f"{row['probability'] * 100:.0f}%")

    cc1, cc2 = st.columns(2)
    with cc1:
        st.write("**Largest contributors toward higher risk** (movement from baseline)")
        for r in row["positive_reasons"]:
            st.write(f"+ {r['label']}  ({r['delta_pct_points']:+.1f} pts)")
    with cc2:
        st.write("**Largest contributors toward lower risk** (movement from baseline)")
        for r in row["negative_reasons"]:
            st.write(f"- {r['label']}  ({r['delta_pct_points']:+.1f} pts)")

    st.caption(
        f"Baseline ({base_prob * 100:.1f}%) + shown contributors ({displayed_sum:+.1f} pts) + "
        f"{n_other} other, smaller factors combined ({residual:+.1f} pts) = predicted probability "
        f"({row['probability'] * 100:.1f}%). Only the largest individual contributors are listed above."
    )


# --------------------------------------------------------------------------------------
# Sidebar navigation
# --------------------------------------------------------------------------------------

SECTIONS = [
    "Overview",
    "Model Performance",
    "Validation & Thresholds",
    "Explainability",
    "Data Explorer",
    "Validate New Customer",
    "Governance",
]

st.sidebar.title("Credit Risk Validation")
section = st.sidebar.radio("Navigate", SECTIONS)

metrics = get_metrics()
cv_results = get_cv_results()
feature_meta = get_feature_meta()
predictions = get_predictions()
curves = get_curves()

# --------------------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------------------

if section == "Overview":
    st.title("Credit Risk Validation Dashboard")

    bundle = get_shap_bundle()
    top_features = global_importance(bundle).head(5)
    drift_summary = get_drift_summary()
    bias_report = get_bias_report()

    if drift_summary:
        pred_drift_col = next((c for c in drift_summary["columns"] if c["column"] == "prediction"), None)
        pred_drift_label = "⚠ Drifted" if pred_drift_col and "Drift" in pred_drift_col["status"] else "✓ Stable"
    else:
        pred_drift_label = "N/A"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUC", f"{metrics['auc']:.3f}")
    c2.metric("Model Status", status_badge(metrics["auc"]))
    c3.metric("KS Statistic", f"{metrics['ks_statistic']:.3f}")
    c4.metric("Prediction Drift", pred_drift_label)

    if bias_report:
        n_flagged = sum(
            1 for section_name in ("by_age_group", "by_sex", "by_education")
            for g in bias_report.get(section_name, []) if g["flagged"]
        )
        if n_flagged:
            st.warning(f"⚠ {n_flagged} demographic group(s) flagged for default-rate deviation — see Governance > Bias.")
    if drift_summary and drift_summary["n_columns_drifted"] > 0:
        st.warning(
            f"⚠ {drift_summary['n_columns_drifted']}/{drift_summary['n_columns_monitored']} monitored columns show drift (simulated) — see Governance > Drift."
        )

    st.subheader("Top SHAP Features")
    fig = px.bar(
        top_features.assign(label=top_features["feature"].map(lambda f: FEATURE_LABELS.get(f, f))),
        x="mean_abs_shap", y="label", orientation="h",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, xaxis_title="Mean |SHAP value|", yaxis_title="")
    st.plotly_chart(fig, width='stretch')

    st.subheader("Customer Explanation (example)")
    row = decompose(
        bundle["shap_values"][0], bundle["base_value"], bundle["feature_names"], bundle["X_test"][0], top_n=3
    )
    render_shap_explanation(row, bundle["base_value"])
    st.caption("See the Explainability page to inspect any test-set customer, or Validate New Customer to score a new one.")

# --------------------------------------------------------------------------------------
# Model Performance
# --------------------------------------------------------------------------------------

elif section == "Model Performance":
    st.title("Model Performance")

    comparison = get_model_comparison()
    if comparison:
        st.subheader("Model Selection")
        st.caption(comparison["selection_rationale"])
        comp_df = pd.DataFrame(comparison["results"])
        comp_display = comp_df.rename(columns={
            "model": "Model", "cv_auc_mean": "CV AUC (mean)", "cv_auc_std": "CV AUC (std)",
            "test_auc": "Test AUC", "test_brier": "Test Brier", "train_seconds": "Train Time (s)", "selected": "Selected",
        })
        st.dataframe(
            comp_display.style.format({
                "CV AUC (mean)": "{:.4f}", "CV AUC (std)": "{:.4f}", "Test AUC": "{:.4f}",
                "Test Brier": "{:.4f}", "Train Time (s)": "{:.2f}",
            }),
            width='stretch',
        )
        comp_fig = px.bar(comp_df, x="model", y="test_auc", title="Test AUC by candidate model", range_y=[0, 1])
        st.plotly_chart(comp_fig, width='stretch')

        sig = comparison.get("significance_test")
        if sig:
            st.write(f"**Is the top-2 gap statistically significant?** Paired bootstrap ({sig['n_bootstrap']} resamples) "
                      f"on {sig['compared']}: observed diff {sig['observed_auc_diff']:+.4f}, "
                      f"95% CI [{sig['ci_95_low']:+.4f}, {sig['ci_95_high']:+.4f}]")
            if sig["significant_at_0.05"]:
                st.success("✓ Statistically significant — the gap is unlikely to be sampling noise.")
            else:
                st.warning("⚠ Not statistically significant on this holdout set alone — the AUC gap should not be oversold as decisive on its own.")

        selection_report_md = get_model_selection_report_markdown()
        if selection_report_md:
            with st.expander("Full Model Selection Report (protocol, candidates, why-not-the-others)"):
                st.markdown(selection_report_md)
                pdf_path = REPORTS_DIR / "model_selection_report.pdf"
                if pdf_path.exists():
                    st.download_button(
                        "Download Model Selection Report (PDF)", data=pdf_path.read_bytes(),
                        file_name="model_selection_report.pdf", mime="application/pdf",
                    )
        st.divider()

    st.subheader(f"Selected Model Performance ({comparison['selected_model'] if comparison else 'XGBoost'})")
    boot_ci = metrics.get("bootstrap_ci", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUC (holdout)", f"{metrics['auc']:.3f}",
               help=f"95% CI: {boot_ci['auc']['ci_95_low']:.3f}-{boot_ci['auc']['ci_95_high']:.3f}" if boot_ci.get("auc") else None)
    c2.metric("KS Statistic", f"{metrics['ks_statistic']:.3f}",
               help=f"95% CI: {boot_ci['ks_statistic']['ci_95_low']:.3f}-{boot_ci['ks_statistic']['ci_95_high']:.3f}" if boot_ci.get("ks_statistic") else None)
    c3.metric("Brier Score", f"{metrics['brier_score']:.3f}",
               help=f"95% CI: {boot_ci['brier_score']['ci_95_low']:.3f}-{boot_ci['brier_score']['ci_95_high']:.3f}" if boot_ci.get("brier_score") else "Lower is better; 0 = perfectly calibrated & confident")
    c4.metric("ECE", f"{metrics['ece']:.3f}", help="Expected Calibration Error — lower is better")
    if boot_ci:
        st.caption(f"95% confidence intervals (hover the ⓘ icons) from a {boot_ci.get('n_bootstrap', 2000)}-resample bootstrap of the holdout set.")

    st.subheader("5-Fold Stratified Cross-Validation")
    cv1, cv2 = st.columns(2)
    cv1.metric("CV AUC (mean)", f"{cv_results['auc_mean']:.3f}")
    cv2.metric("CV AUC (std)", f"{cv_results['auc_std']:.3f}")
    fold_df = pd.DataFrame({"fold": range(1, cv_results["n_folds"] + 1), "auc": cv_results["fold_auc"]})
    st.plotly_chart(px.bar(fold_df, x="fold", y="auc", range_y=[0, 1], title="AUC per fold"), width='stretch')

    st.subheader("ROC Curve")
    roc_fig = go.Figure()
    roc_fig.add_trace(go.Scatter(x=curves["fpr"], y=curves["tpr"], mode="lines", name="ROC"))
    roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="Random"))
    roc_fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    st.plotly_chart(roc_fig, width='stretch')

    st.subheader("Precision-Recall Curve")
    pr_fig = go.Figure()
    pr_fig.add_trace(go.Scatter(x=curves["recall"], y=curves["precision"], mode="lines"))
    pr_fig.update_layout(xaxis_title="Recall", yaxis_title="Precision")
    st.plotly_chart(pr_fig, width='stretch')

    st.subheader("Calibration Curve")
    cal_fig = go.Figure()
    cal_fig.add_trace(go.Scatter(x=curves["prob_pred"], y=curves["prob_true"], mode="lines+markers", name="Model"))
    cal_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="Perfectly calibrated"))
    cal_fig.update_layout(xaxis_title="Mean predicted probability", yaxis_title="Observed default rate")
    st.plotly_chart(cal_fig, width='stretch')

    st.subheader("Confusion Matrix (threshold = 0.5)")
    cm = np.array(metrics["confusion_matrix"])
    cm_fig = px.imshow(
        cm, text_auto=True, x=["Pred: No Default", "Pred: Default"], y=["True: No Default", "True: Default"],
        color_continuous_scale="Blues",
    )
    st.plotly_chart(cm_fig, width='stretch')

# --------------------------------------------------------------------------------------
# Validation & Thresholds
# --------------------------------------------------------------------------------------

elif section == "Validation & Thresholds":
    st.title("Validation & Thresholds")
    st.caption("Business trade-off explorer — move the threshold to see its effect on approvals and risk capture.")

    threshold = st.slider("Decision threshold (probability >= threshold -> predicted default)", 0.0, 1.0, 0.5, 0.01)

    test_preds = predictions[predictions["split"] == "test"].copy()
    test_preds["y_pred_live"] = (test_preds["probability"] >= threshold).astype(int)

    tp = int(((test_preds["y_true"] == 1) & (test_preds["y_pred_live"] == 1)).sum())
    fp = int(((test_preds["y_true"] == 0) & (test_preds["y_pred_live"] == 1)).sum())
    fn = int(((test_preds["y_true"] == 1) & (test_preds["y_pred_live"] == 0)).sum())
    tn = int(((test_preds["y_true"] == 0) & (test_preds["y_pred_live"] == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    approval_rate = (test_preds["y_pred_live"] == 0).mean()
    default_capture_rate = recall

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precision", f"{precision:.3f}")
    c2.metric("Recall", f"{recall:.3f}")
    c3.metric("Approval Rate", f"{approval_rate:.1%}", help="Fraction of customers NOT flagged as default risk")
    c4.metric("Default Capture Rate", f"{default_capture_rate:.1%}", help="Fraction of actual defaulters correctly flagged")

    cm_live = np.array([[tn, fp], [fn, tp]])
    cm_fig = px.imshow(
        cm_live, text_auto=True, x=["Pred: No Default", "Pred: Default"], y=["True: No Default", "True: Default"],
        color_continuous_scale="Blues", title=f"Confusion Matrix @ threshold={threshold:.2f}",
    )
    st.plotly_chart(cm_fig, width='stretch')

# --------------------------------------------------------------------------------------
# Explainability
# --------------------------------------------------------------------------------------

elif section == "Explainability":
    st.title("Explainability")
    bundle = get_shap_bundle()
    tab_global, tab_local, tab_dep = st.tabs(["Global", "Local", "Dependence Plots"])

    with tab_global:
        st.subheader("Global Feature Importance")
        imp = global_importance(bundle)
        imp["label"] = imp["feature"].map(lambda f: FEATURE_LABELS.get(f, f))
        st.plotly_chart(
            px.bar(imp.head(15), x="mean_abs_shap", y="label", orientation="h")
            .update_layout(yaxis={"categoryorder": "total ascending"}, xaxis_title="Mean |SHAP value|", yaxis_title=""),
            width='stretch',
        )

        st.subheader("Beeswarm / Summary Plot")
        explanation = shap.Explanation(
            values=bundle["shap_values"],
            base_values=np.full(len(bundle["shap_values"]), bundle["base_value"]),
            data=bundle["X_test"],
            feature_names=bundle["feature_names"],
        )
        import matplotlib.pyplot as plt

        fig = plt.figure()
        shap.plots.beeswarm(explanation, max_display=15, show=False)
        st.pyplot(fig, clear_figure=True)

    with tab_local:
        st.subheader("Local Explanation")
        n_test = len(bundle["customer_ids"])
        idx = st.selectbox(
            "Select a test-set customer",
            options=list(range(n_test)),
            format_func=lambda i: f"Customer #{bundle['customer_ids'][i]} (actual: {'Default' if bundle['y_true'][i] == 1 else 'No default'})",
        )
        row = decompose(bundle["shap_values"][idx], bundle["base_value"], bundle["feature_names"], bundle["X_test"][idx])
        render_shap_explanation(row, bundle["base_value"])

        import matplotlib.pyplot as plt

        row_explanation = shap.Explanation(
            values=bundle["shap_values"][idx],
            base_values=bundle["base_value"],
            data=bundle["X_test"][idx],
            feature_names=bundle["feature_names"],
        )
        wc1, wc2 = st.columns(2)
        with wc1:
            st.write("**Waterfall Plot**")
            fig_w = plt.figure()
            shap.plots.waterfall(row_explanation, max_display=12, show=False)
            st.pyplot(fig_w, clear_figure=True)
        with wc2:
            st.write("**Force Plot**")
            shap.plots.force(
                bundle["base_value"], bundle["shap_values"][idx], bundle["X_test"][idx],
                feature_names=bundle["feature_names"], matplotlib=True, show=False,
            )
            fig_f = plt.gcf()
            st.pyplot(fig_f, clear_figure=True)

    with tab_dep:
        st.subheader("SHAP Dependence Plot")
        feature = st.selectbox("Feature", options=bundle["feature_names"], index=bundle["feature_names"].index("PAY_0"))
        fvals, svals = dependence_data(bundle, feature)
        dep_fig = px.scatter(x=fvals, y=svals, labels={"x": FEATURE_LABELS.get(feature, feature), "y": "SHAP value"})
        st.plotly_chart(dep_fig, width='stretch')
        st.caption("Positive SHAP values push the prediction toward higher default risk.")

# --------------------------------------------------------------------------------------
# Data Explorer
# --------------------------------------------------------------------------------------

elif section == "Data Explorer":
    st.title("Data Explorer")
    df = get_processed_df()

    st.subheader("Feature Distributions")
    dc1, dc2 = st.columns(2)
    with dc1:
        st.plotly_chart(px.histogram(df, x="AGE", nbins=40, title="Age"), width='stretch')
        st.plotly_chart(px.histogram(df, x="PAY_0", title="Most Recent Payment Delay (PAY_0)"), width='stretch')
    with dc2:
        st.plotly_chart(px.histogram(df, x="LIMIT_BAL", nbins=40, title="Credit Limit"), width='stretch')
        st.plotly_chart(px.histogram(df, x="BILL_AMT1", nbins=40, title="Latest Bill Amount"), width='stretch')

    st.subheader("Dataset Summary")
    st.dataframe(df[FEATURE_COLS + ["default"]].describe().T, width='stretch')

# --------------------------------------------------------------------------------------
# Validate New Customer
# --------------------------------------------------------------------------------------

elif section == "Validate New Customer":
    st.title("Validate New Customer")
    st.caption("Enter a customer's profile to get a live prediction, risk tier, and SHAP-based explanation. This runs live inference (no retraining) against the trained model.")

    model = get_model()
    explainer = get_live_explainer(model)

    with st.form("new_customer_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            limit_bal = st.number_input("Credit Limit", min_value=0, value=200000, step=10000)
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
            sex = st.selectbox("Sex", options=[1, 2], format_func=lambda v: "Male" if v == 1 else "Female")
        with c2:
            education = st.selectbox("Education", options=[1, 2, 3, 4], format_func=lambda v: {1: "Graduate School", 2: "University", 3: "High School", 4: "Other"}[v])
            marriage = st.selectbox("Marital Status", options=[1, 2, 3], format_func=lambda v: {1: "Married", 2: "Single", 3: "Other"}[v])
            pay_0 = st.slider("Most Recent Payment Delay (months)", -2, 8, 0)
        with c3:
            bill_amt1 = st.number_input("Latest Bill Amount", min_value=0, value=50000, step=1000)
            pay_amt1 = st.number_input("Latest Repayment Amount", min_value=0, value=5000, step=500)

        submitted = st.form_submit_button("Score Customer")

    if submitted:
        raw = {
            "LIMIT_BAL": limit_bal, "SEX": sex, "EDUCATION": education, "MARRIAGE": marriage, "AGE": age,
            "PAY_0": pay_0, "PAY_2": pay_0, "PAY_3": pay_0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
            "BILL_AMT1": bill_amt1, "BILL_AMT2": bill_amt1, "BILL_AMT3": bill_amt1,
            "BILL_AMT4": bill_amt1, "BILL_AMT5": bill_amt1, "BILL_AMT6": bill_amt1,
            "PAY_AMT1": pay_amt1, "PAY_AMT2": pay_amt1, "PAY_AMT3": pay_amt1,
            "PAY_AMT4": pay_amt1, "PAY_AMT5": pay_amt1, "PAY_AMT6": pay_amt1,
        }
        row_df = engineer_features(pd.DataFrame([raw]))[FEATURE_COLS]

        proba = float(model.predict_proba(row_df)[0, 1])
        shap_row = explainer.shap_values(row_df)[0]
        base_value = explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_value = float(np.asarray(base_value).ravel()[0])

        result = decompose(shap_row, base_value, FEATURE_COLS, row_df.to_numpy()[0])
        tier = risk_tier(proba)

        st.metric("Risk Tier", tier)
        st.caption(f"Model calibration (holdout set): Brier score {metrics['brier_score']:.3f}, ECE {metrics['ece']:.3f} — lower is better for both.")
        render_shap_explanation(result, base_value)

        st.info("Note: PAY_2..PAY_6 and BILL_AMT2..6 / PAY_AMT2..6 are approximated from the values you entered for simplicity — this form collects a summary profile, not 6 months of raw history.")

# --------------------------------------------------------------------------------------
# Governance (Milestone 2)
# --------------------------------------------------------------------------------------

elif section == "Governance":
    st.title("Governance")
    tab_bias, tab_drift, tab_stability, tab_log, tab_card = st.tabs(
        ["Bias", "Drift", "SHAP Stability", "Decision Log", "Model Card"]
    )

    with tab_bias:
        protected = _load_json_optional(MODELS_DIR / "protected_attributes_check.json")
        if protected:
            st.subheader("Fair Lending Check: Protected Attributes as Model Inputs")
            st.warning(f"⚠ {protected['note']}")
            pc1, pc2, pc3 = st.columns(3)
            pc1.metric("AUC with SEX/MARRIAGE", f"{protected['auc_with_protected_attributes']:.4f}")
            pc2.metric("AUC without SEX/MARRIAGE", f"{protected['auc_without_protected_attributes']:.4f}")
            pc3.metric("Cost of removal", f"{protected['auc_cost_of_removal']:+.4f}")
            st.write(f"**Recommendation:** {protected['recommendation']}")
            st.divider()

        bias_report = get_bias_report()
        if not bias_report:
            st.info("Run `python -m src.bias` (or the full pipeline) to generate this report.")
        else:
            st.caption(f"Overall test-set default rate: {bias_report['overall_default_rate']:.1%}. "
                       f"Groups are flagged when their default rate deviates more than "
                       f"{bias_report['deviation_flag_threshold']:.0%} (absolute) from the overall rate. "
                       f"A separate Fisher's exact test (alpha=0.05) checks whether each group's deviation is "
                       f"statistically distinguishable from noise, rather than relying on the threshold alone.")
            st.info("ℹ Statistical significance and practical significance are different things: with large group "
                    "sizes, small deviations can be statistically significant without being a meaningful fairness "
                    "concern, and with 9 groups tested at alpha=0.05, some significant results are expected by "
                    "chance alone even with no real effect.")
            for title, key in [("Age Group", "by_age_group"), ("Sex", "by_sex"), ("Education", "by_education")]:
                st.subheader(title)
                gdf = pd.DataFrame(bias_report[key])
                gdf_display = gdf.rename(columns={
                    "group": "Group", "n": "N", "default_rate": "Default Rate",
                    "predicted_default_rate": "Predicted Default Rate",
                    "deviation_from_overall": "Deviation", "flagged": "Flagged",
                    "p_value": "p-value", "significant_at_0.05": "Statistically Significant",
                })
                fig = px.bar(gdf, x="group", y="default_rate", title=f"Default Rate by {title}")
                fig.add_hline(y=bias_report["overall_default_rate"], line_dash="dash", annotation_text="Overall")
                st.plotly_chart(fig, width='stretch')
                st.dataframe(gdf_display[["Group", "N", "Default Rate", "Predicted Default Rate", "Deviation", "Flagged", "p-value", "Statistically Significant"]].style.format({
                    "Default Rate": "{:.1%}", "Predicted Default Rate": "{:.1%}", "Deviation": "{:+.1%}", "p-value": "{:.4f}",
                }), width='stretch')
                flagged = gdf[gdf["flagged"]]
                significant = gdf[gdf["significant_at_0.05"]]
                if len(flagged):
                    st.warning(f"⚠ Threshold-flagged: {', '.join(flagged['group'])}")
                if len(significant):
                    st.caption(f"Statistically significant (Fisher's exact): {', '.join(significant['group'])}")

    with tab_drift:
        drift_summary = get_drift_summary()
        if not drift_summary:
            st.info("Run `python -m src.drift` (or the full pipeline) to generate this report.")
        else:
            st.info(f"ℹ {drift_summary['note']}")
            dc1, dc2, dc3 = st.columns(3)
            dc1.metric("Reference size", drift_summary["reference_size"])
            dc2.metric("Current size", drift_summary["current_size"])
            dc3.metric("Columns drifted", f"{drift_summary['n_columns_drifted']}/{drift_summary['n_columns_monitored']}")

            cols_df = pd.DataFrame(drift_summary["columns"])
            st.dataframe(
                cols_df.rename(columns={"column": "Column", "kind": "Type", "method": "Method", "value": "Drift Score", "threshold": "Threshold", "status": "Status"}),
                width='stretch',
            )

            total_missing = drift_summary["missing_values"]["total_reference_missing"] + drift_summary["missing_values"]["total_current_missing"]
            st.write(f"**Missing values:** {'✓ None detected' if total_missing == 0 else f'⚠ {total_missing} missing values detected'}")

            html_path = ROOT / drift_summary["html_report"]
            if html_path.exists():
                with st.expander("Full Evidently HTML report"):
                    st.iframe(str(html_path), height=800)

    with tab_stability:
        stability_report = get_stability_report()
        if not stability_report:
            st.info("Run `python -m src.stability` (or the full pipeline) to generate this report.")
        else:
            jaccard = stability_report["jaccard_overlap"]
            if stability_report["shap_drift_detected"]:
                st.error(f"⚠ SHAP Drift Detected — top-{stability_report['top_n_compared']} feature overlap (Jaccard) = {jaccard:.2f}, below threshold {stability_report['drift_flag_threshold']:.2f}")
            else:
                st.success(f"✓ SHAP explanations stable — top-{stability_report['top_n_compared']} feature overlap (Jaccard) = {jaccard:.2f}")

            st.caption("V2 is a simulated retrain (bootstrap-resampled training data), since this dataset has no real second time period.")
            rank_df = pd.DataFrame(stability_report["rank_table"])
            rank_df["label"] = rank_df["feature"].map(lambda f: FEATURE_LABELS.get(f, f))
            st.dataframe(
                rank_df[["label", "v1_rank", "v2_rank", "delta_rank"]].rename(
                    columns={"label": "Feature", "v1_rank": "V1 Rank", "v2_rank": "V2 Rank", "delta_rank": "Δ Rank"}
                ),
                width='stretch',
            )

    with tab_log:
        decision_log = get_decision_log()
        if decision_log is None:
            st.info("Run `python -m src.decision_log` (or the full pipeline) to generate this report.")
        else:
            st.caption(
                "Per-customer audit trail for all test-set predictions: probability, risk tier, and the "
                "top-3 SHAP drivers behind that specific score, as of the last pipeline run."
            )
            tier_filter = st.multiselect(
                "Filter by risk tier", options=["Low", "Medium", "High"], default=["High", "Medium", "Low"]
            )
            filtered = decision_log[decision_log["risk_tier"].isin(tier_filter)]
            st.dataframe(
                filtered.rename(columns={
                    "customer_id": "Customer ID", "probability": "Probability", "risk_tier": "Risk Tier",
                    "top_feature_1": "Top Factor 1", "top_feature_2": "Top Factor 2", "top_feature_3": "Top Factor 3",
                    "actual_default": "Actual Default", "model_version": "Model Version", "scored_at": "Scored At",
                }),
                width='stretch', height=400,
            )
            st.download_button(
                "Download Decision Log (CSV)", data=decision_log.to_csv(index=False),
                file_name="decision_log.csv", mime="text/csv",
            )

    with tab_card:
        card_md = get_model_card_markdown()
        if not card_md:
            st.info("Run `python -m src.model_card` (or the full pipeline) to generate this report.")
        else:
            st.markdown(card_md)
            pdf_path = REPORTS_DIR / "model_card.pdf"
            if pdf_path.exists():
                st.download_button(
                    "Download Model Card (PDF)", data=pdf_path.read_bytes(),
                    file_name="model_card.pdf", mime="application/pdf",
                )
