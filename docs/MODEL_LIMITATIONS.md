# Model Limitations

**Version:** 1.2.1

1. **Dataset is balanced by construction.** Real consumer default rates are typically much lower; precision, recall, and threshold behaviour will differ in production portfolios.
2. **No calibration analysis** is shipped. Treat predicted probabilities as ranking scores unless you verify calibration yourself.
3. **No fairness audit.** Protected attributes are absent; disparate impact is unknown.
4. **Feature set is limited** relative to full institutional underwriting data (no bank-internal bureau scores beyond what the curated sample provides; `borrower_score` deliberately dropped).
5. **Single geographic / temporal regime** (historical US Lending Club). Macroeconomic shifts can invalidate the model.
6. **SHAP attributions are associative**, not causal.
7. **Educational interfaces only.** Streamlit and FastAPI endpoints must not be used as automated credit decision systems.
8. **Monitoring is a local scaffold.** Drift and live performance tracking require production traffic and outcome labels.

These limitations are intentional honesty constraints for a research and portfolio project.
