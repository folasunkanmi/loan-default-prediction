# Responsible AI Statement

**Version:** 1.2.0

This project is an **educational and research demonstration**. It is not a production credit-decision system and must not be used as one.

## Core principles applied

1. **Transparency** — Model selection, threshold, metrics, and data provenance are recorded in machine-readable form (`reports/model_comparison.json` and the joblib artefact).
2. **Leakage prevention** — Test data is never used for model or threshold selection. `borrower_score` is excluded because of potential target leakage.
3. **Explainability** — SHAP (and labelled coefficient approximations for linear models) are exposed in the Streamlit interface so individual predictions can be inspected.
4. **Honest evaluation** — Documentation repeatedly states that the dataset is a balanced curated sample and that reported metrics do not estimate real-world lending performance.
5. **Human oversight** — Risk tiers and model decisions are presented as aids for learning and review, not as autonomous underwriting decisions.

## Known limitations (must be acknowledged by any user)

| Area | Status |
|------|--------|
| Calibration | Not systematically measured |
| Fairness / disparate impact | Not audited |
| Protected attributes | Not present in the dataset |
| Regulatory compliance | Not claimed |
| Production monitoring & drift detection | Framework sketched; requires live infrastructure |
| Causal claims from SHAP | Not supported |

## Responsible lending considerations

- Automated credit scoring systems can encode historical bias present in training data.
- A model trained on a balanced educational sample cannot be assumed fair or accurate on real applicant populations.
- Any real deployment would require: independent validation on institution-specific data, fairness testing, calibration, adverse-action reason codes, human appeal processes, and legal review under applicable credit and data-protection laws.

## Recommended practice for researchers and practitioners

- Cite the specific software version (see `CITATION.cff`).
- Report both validation and test metrics, and state the dataset composition.
- Do not present this model’s metrics as evidence of commercial or regulatory readiness.
- When extending the work, document any changes to data, features, or evaluation protocol.
