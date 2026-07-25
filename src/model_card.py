"""Auto-generate a model card (Markdown + PDF) from the pipeline's own artifacts."""

import hashlib
import json
from pathlib import Path

from src.report_utils import markdown_to_pdf

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"

MODEL_VERSION = "v1.0"

KNOWN_LIMITATIONS = [
    "Trained on a single static snapshot (UCI 'Default of Credit Card Clients', 2005, Taiwan) — "
    "not representative of current populations, currencies, or credit products.",
    "Class imbalance: only ~22% of customers defaulted in the training data; minority-class recall "
    "should be monitored, not just accuracy/AUC.",
    "Drift monitoring and SHAP stability (V1 vs V2) in this platform use SIMULATED reference/current "
    "splits and a bootstrap-resampled retrain, since the source dataset has no real time axis. "
    "These demonstrate the monitoring mechanism, not real production drift.",
    "Bias screening uses Fisher's exact test per group plus a threshold-based flag, but does not "
    "compute a formal adverse impact ratio (e.g. the 4/5ths rule) or correct for multiple comparisons "
    "across the 9 groups tested — at alpha=0.05 across 9 tests, some 'significant' results are "
    "expected by chance alone, which is a standard refinement for a formal fair-lending review.",
    "SEX and MARRIAGE are used as direct model inputs (see Fair Lending Check below) — in real US "
    "consumer credit this would generally conflict with ECOA regardless of predictive value.",
    "Threshold (0.5 default, adjustable in-dashboard) was not tuned against a specific business cost "
    "matrix for false positives vs false negatives.",
]

INTENDED_USE = (
    "Educational / portfolio demonstration of an end-to-end credit-default risk model validation "
    "workflow: model development, performance validation, SHAP explainability, bias screening, drift "
    "monitoring, and model-risk documentation practices."
)

OUT_OF_SCOPE_USE = (
    "Must NOT be used for real lending, underwriting, or credit-limit decisions without full "
    "regulatory review, revalidation on current representative data, formal fair-lending testing, "
    "and sign-off from a qualified model risk / compliance function."
)


def dataset_hash() -> str:
    csv_path = DATA_DIR / "credit_data.csv"
    if not csv_path.exists():
        return "unknown"
    h = hashlib.sha256()
    with open(csv_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _load_json(name: str) -> dict:
    path = MODELS_DIR / name
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def build_card() -> dict:
    metrics = _load_json("metrics.json")
    cv_results = _load_json("cv_results.json")
    features = _load_json("features.json")
    bias = _load_json("bias_report.json")
    drift = _load_json("drift_summary.json")
    stability = _load_json("stability_report.json")
    comparison = _load_json("model_comparison.json")
    protected = _load_json("protected_attributes_check.json")

    all_bias_groups = [
        g for section in ("by_age_group", "by_sex", "by_education") for g in bias.get(section, [])
    ]

    return {
        "model_version": MODEL_VERSION,
        "selected_model": comparison.get("selected_model"),
        "selection_rationale": comparison.get("selection_rationale"),
        "model_comparison": comparison.get("results", []),
        "significance_test": comparison.get("significance_test", {}),
        "training_date": features.get("training_date", "unknown"),
        "features_used": features.get("features", []),
        "n_features": len(features.get("features", [])),
        "dataset_version_hash": dataset_hash(),
        "n_train": features.get("n_train"),
        "n_test": features.get("n_test"),
        "auc": metrics.get("auc"),
        "cv_auc_mean": cv_results.get("auc_mean"),
        "cv_auc_std": cv_results.get("auc_std"),
        "ks_statistic": metrics.get("ks_statistic"),
        "brier_score": metrics.get("brier_score"),
        "ece": metrics.get("ece"),
        "bootstrap_ci": metrics.get("bootstrap_ci", {}),
        "flagged_bias_groups": [g for g in all_bias_groups if g.get("flagged")],
        "significant_bias_groups": [g for g in all_bias_groups if g.get("significant_at_0.05")],
        "n_bias_groups_tested": len(all_bias_groups),
        "protected_attrs": protected,
        "drift_columns_flagged": drift.get("n_columns_drifted"),
        "drift_columns_monitored": drift.get("n_columns_monitored"),
        "shap_drift_detected": stability.get("shap_drift_detected"),
        "shap_stability_jaccard": stability.get("jaccard_overlap"),
        "known_limitations": KNOWN_LIMITATIONS,
        "intended_use": INTENDED_USE,
        "out_of_scope_use": OUT_OF_SCOPE_USE,
    }


def to_markdown(card: dict) -> str:
    lines = [
        "# Model Card: Credit Default Risk Model",
        "",
        f"**Model Version:** {card['model_version']}  ",
        f"**Training Date:** {card['training_date']}  ",
        f"**Dataset Version (hash):** {card['dataset_version_hash']}  ",
        f"**Train / Test Size:** {card['n_train']} / {card['n_test']}  ",
        "",
        "## Model Selection",
        "",
        f"**Selected model:** {card['selected_model']}  " if card["selected_model"] else "Model comparison not yet run.",
        "",
        card["selection_rationale"] or "",
        "",
        "| Model | CV AUC | Test AUC | Brier | Train Time | Selected |",
        "|---|---|---|---|---|---|",
        *[
            f"| {r['model']} | {r['cv_auc_mean']:.4f} +/- {r['cv_auc_std']:.4f} | {r['test_auc']:.4f} | "
            f"{r['test_brier']:.4f} | {r['train_seconds']:.2f}s | {'Yes' if r['selected'] else 'No'} |"
            for r in card["model_comparison"]
        ],
        "",
        "Full evaluation protocol and why-not-the-others rationale: `reports/model_selection_report.md`.",
        "",
    ]

    sig = card.get("significance_test") or {}
    if sig:
        lines += [
            f"**Is the top-2 gap statistically significant?** Paired bootstrap ({sig.get('n_bootstrap')} resamples) "
            f"on {sig.get('compared')}: observed diff {sig.get('observed_auc_diff', 0):+.4f}, "
            f"95% CI [{sig.get('ci_95_low', 0):+.4f}, {sig.get('ci_95_high', 0):+.4f}] -> "
            + ("**significant**" if sig.get("significant_at_0.05") else "**not significant** — the holdout AUC gap alone should not be oversold."),
            "",
        ]

    ci = card.get("bootstrap_ci") or {}
    lines += [
        "## Performance (Selected Model)",
        "",
        f"- **AUC (holdout):** {card['auc']:.4f}" + (f" (95% CI: {ci['auc']['ci_95_low']:.4f}-{ci['auc']['ci_95_high']:.4f})" if ci.get("auc") else "") if card["auc"] is not None else "- AUC: n/a",
        f"- **CV AUC (5-fold):** {card['cv_auc_mean']:.4f} +/- {card['cv_auc_std']:.4f}" if card["cv_auc_mean"] is not None else "- CV AUC: n/a",
        f"- **KS Statistic:** {card['ks_statistic']:.4f}" + (f" (95% CI: {ci['ks_statistic']['ci_95_low']:.4f}-{ci['ks_statistic']['ci_95_high']:.4f})" if ci.get("ks_statistic") else "") if card["ks_statistic"] is not None else "- KS: n/a",
        f"- **Brier Score:** {card['brier_score']:.4f}" + (f" (95% CI: {ci['brier_score']['ci_95_low']:.4f}-{ci['brier_score']['ci_95_high']:.4f})" if ci.get("brier_score") else "") if card["brier_score"] is not None else "- Brier: n/a",
        f"- **Expected Calibration Error:** {card['ece']:.4f}" if card["ece"] is not None else "- ECE: n/a",
        "",
        "95% confidence intervals from 2,000-resample bootstrap of the holdout set — a bare point "
        "estimate doesn't say how much these numbers would move on a different sample of customers.",
        "",
        "## Features Used",
        "",
        f"{card['n_features']} features: " + ", ".join(card["features_used"]),
        "",
        "## Fair Lending Check: Protected Attributes as Model Inputs",
        "",
    ]

    prot = card.get("protected_attrs") or {}
    if prot:
        lines += [
            prot.get("note", ""),
            "",
            f"- AUC with SEX/MARRIAGE included: {prot.get('auc_with_protected_attributes', 0):.4f}",
            f"- AUC with SEX/MARRIAGE excluded: {prot.get('auc_without_protected_attributes', 0):.4f}",
            f"- Cost of removal: {prot.get('auc_cost_of_removal', 0):+.4f}",
            f"- **Recommendation:** {prot.get('recommendation', '')}",
            "",
        ]
    else:
        lines += ["Not yet computed — run `python -m src.protected_attributes_check`.", ""]

    n_sig = len(card.get("significant_bias_groups", []))
    n_flagged = len(card["flagged_bias_groups"])
    n_tested = card.get("n_bias_groups_tested", 0)
    lines += [
        "## Governance Signals",
        "",
        f"- **Bias — threshold flag (>5pp deviation):** {n_flagged} of {n_tested} groups "
        + (f"({', '.join(g['group'] for g in card['flagged_bias_groups'])})" if card["flagged_bias_groups"] else ""),
        f"- **Bias — statistically significant (Fisher's exact, alpha=0.05):** {n_sig} of {n_tested} groups "
        + (f"({', '.join(g['group'] for g in card['significant_bias_groups'])}). "
           "Note: statistical significance and practical/business significance are different things — with large "
           "group sizes, small deviations can be 'significant' without being a meaningful fairness concern; "
           "with only 9 tests at alpha=0.05, some significant results are also expected by chance alone."
           if card["significant_bias_groups"] else ""),
        f"- **Drift:** {card['drift_columns_flagged']}/{card['drift_columns_monitored']} monitored columns flagged as drifted (simulated reference/current split)"
        if card["drift_columns_flagged"] is not None else "- Drift: not yet computed",
        f"- **SHAP stability (V1 vs V2):** Jaccard top-10 overlap = {card['shap_stability_jaccard']:.2f} -> "
        + ("DRIFT DETECTED" if card["shap_drift_detected"] else "stable")
        if card["shap_stability_jaccard"] is not None else "- SHAP stability: not yet computed",
        "- **Decision log:** per-customer audit trail (probability, risk tier, top-3 SHAP drivers) available at models/decision_log.csv",
        "",
        "## Known Limitations",
        "",
        *[f"- {l}" for l in card["known_limitations"]],
        "",
        "## Intended Use",
        "",
        card["intended_use"],
        "",
        "## Out-of-Scope Use",
        "",
        card["out_of_scope_use"],
        "",
    ]
    return "\n".join(lines)


def run() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    card = build_card()
    md_text = to_markdown(card)

    md_path = REPORTS_DIR / "model_card.md"
    md_path.write_text(md_text, encoding="utf-8")

    pdf_path = REPORTS_DIR / "model_card.pdf"
    markdown_to_pdf(md_text, pdf_path)

    with open(MODELS_DIR / "model_card.json", "w") as f:
        json.dump(card, f, indent=2, default=str)

    print(f"Saved -> {md_path}, {pdf_path}")
    return card


if __name__ == "__main__":
    run()
