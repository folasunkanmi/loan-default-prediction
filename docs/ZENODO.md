# Archival and DOI (Zenodo)

This project is prepared for formal citation via GitHub + Zenodo integration. **No DOI has been issued yet.** Do not invent or claim a DOI until Zenodo provides one.

## Steps to obtain a DOI

1. Create a GitHub release for the desired version (e.g. `v1.2.0`) with release notes pointing to `CHANGELOG.md`.
2. Connect the repository to Zenodo:
   - Log in to [https://zenodo.org](https://zenodo.org) with your GitHub account.
   - Enable the repository under Zenodo’s GitHub settings.
3. (Re)publish the GitHub release; Zenodo archives the release and mints a DOI.
4. Copy the DOI into `CITATION.cff` under a `doi:` field and update the recommended citation text in the README.
5. Prefer citing the **versioned** DOI (and software version) in academic work so readers can retrieve the exact artefact set.

## Release checklist (semantic versioning)

- [ ] Tests and CI green on the release commit
- [ ] `VERSION` / `pyproject.toml` / `CITATION.cff` / README / CHANGELOG synchronized
- [ ] Model artefact and `reports/model_comparison.json` consistent
- [ ] No secrets in the tree
- [ ] Release notes summarise user-facing changes
- [ ] After Zenodo DOI: update `CITATION.cff` and README citation block

## Citation after DOI

Once issued, a typical form is:

```text
Afolayan, F. O. (2026). Loan Default Prediction & Credit Risk Intelligence (v1.2.0).
Zenodo. https://doi.org/10.5281/zenodo.XXXXXXX
```

Replace `XXXXXXX` with the real Zenodo record ID.
