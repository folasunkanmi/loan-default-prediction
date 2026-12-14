# Data Dictionary (Real Lending Club Schema)

**Version:** 1.2.1

| Column | Type | Description | Notes |
|--------|------|-------------|-------|
| loan_amnt | numeric | Requested loan amount (USD) | |
| annual_inc | numeric | Self-reported annual income (USD) | |
| dti | numeric | Debt-to-income ratio | |
| payment_inc_ratio | numeric | Payment relative to income | |
| revol_bal | numeric | Revolving balance | |
| revol_util | numeric | Revolving utilisation (%) | |
| open_acc | numeric | Number of open credit lines | |
| grade | numeric | Loan grade encoded numerically (1–7) | |
| emp_length | numeric | Employment length (years) | |
| term | categorical | Loan term (e.g. `36 months`) | One-hot encoded |
| purpose | categorical | Loan purpose | One-hot encoded |
| home_ownership | categorical | Home ownership status | One-hot encoded |
| delinq_2yrs_zero | categorical / binary | 1 if no delinquencies in last 2 years | |
| pub_rec_zero | categorical / binary | 1 if no public records | |
| outcome | string (raw) | `default` or `paid off` | Used only to build target |
| default | binary target | 1 = default, 0 = paid off | Constructed |
| borrower_score | — | **Excluded** | Potential leakage / unclear timing |

Synthetic schema fields (FICO, interest rate, etc.) are documented in `src/features/preprocessing.py` and used only when the synthetic generator is active.
