# Contributing

Thank you for your interest in improving this educational loan-default prediction project.

## Development setup

```bash
git clone https://github.com/folasunkanmi/loan-default-prediction.git
cd loan-default-prediction
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,app,api]"
pytest tests/ -v
```

## Guidelines

1. **Do not** use the test set for model selection, threshold tuning, or feature decisions.
2. **Do not** fabricate metrics, datasets, or deployment claims.
3. Preserve the real Lending Club sample provenance and the exclusion of `borrower_score`.
4. Keep Python ≥ 3.11 compatibility.
5. Add or update tests for any behavioural change.
6. Update `CHANGELOG.md` and, when appropriate, the version in `pyproject.toml`, `src/config/settings.py`, and `CITATION.cff`.

## Pull requests

- Target `main` (or the current integration branch announced in issues).
- Ensure CI passes (pytest on 3.11 and 3.12, including artefact smoke tests).
- Describe the motivation, the evaluation impact (if any), and how to reproduce local checks.

## Code style

- Prefer clear, typed, documented functions.
- Ruff / Black configuration is present in `pyproject.toml`.

## Security

Never commit secrets, API keys, or personal data. See `SECURITY.md`.
