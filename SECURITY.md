# Security Policy

## Supported versions

| Version | Supported |
|---------|-----------|
| 1.2.x   | Yes |
| 1.1.x   | Best-effort |
| < 1.1   | No |

## Reporting a vulnerability

Please open a private security advisory on GitHub or contact the repository owner via the email listed on their GitHub profile. Do not open a public issue for sensitive reports.

## Scope

This is an educational ML repository. It does not currently run authenticated production services with user data. Nonetheless:

- Do not commit credentials, tokens, or `.env` files containing secrets.
- Model artefacts and datasets in this repo contain no personal identifiable information beyond the public Lending Club sample fields.
- Dependency vulnerabilities should be reported; Dependabot / similar tools are recommended for consumers of the project.

## Hardening recommendations for any future deployment

- Run the API behind authentication and rate limiting.
- Keep model artefacts and logs outside public web roots.
- Validate and sanitise all prediction inputs.
- Monitor for data drift and adversarial input patterns.
