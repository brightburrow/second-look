# Contributing to Second Look

Thank you for helping. Second Look handles sensitive health information and produces material that patients will take to their doctors. Contributions are held to a high bar for **safety, privacy, and verifiability**.

## Ground rules

- **Never commit real patient data.** This includes "anonymized" records. Use the fictional cases in `benchmarks/amber_cove_cedar/` and `benchmarks/synthetic_holdout/`, or create new fictional ones.
- **Never commit secrets.** API keys belong in `~/.config/second-look/credentials.env` (via `second-look keys`) or in environment variables, never in code, tests, or logs.
- **Never commit benchmark answer keys** (`gold_rubric.json`) or held-out task files. They are gitignored on purpose so they can't leak into model training data.
- **Don't weaken the safety checks.** Changes that relax the quote, number, safety-wording, or recomputation checks (Stages 6A–6C) need a clear reason and tests that show the change is safe.

## Development setup

```bash
git clone https://github.com/brightburrow/second-look.git
cd second-look
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Before opening a pull request

Run the full offline check. It needs no network access or API keys:

```bash
NO_NETWORK=1 ./verify.sh
```

This runs:

- the test suite
- the negative-control mutation suite (M01–M12)
- a config parse check
- a scan of the workspace and git history for leaked secrets and personal paths

Your pull request should pass all of these.

Also:

- **Add tests** for any behavior you change. Bug fixes should include a regression test.
- **Update the docs**: `README.md`, the relevant file in `docs/`, and `CHANGELOG.md` under an "Unreleased" heading.
- **Keep patient-facing wording plain.** Report templates live in `templates/`.

## Reporting bugs and suggesting features

- **Bugs and feature requests:** [open an issue](https://github.com/brightburrow/second-look/issues). Please don't paste real medical records or API keys into issues.
- **Security or privacy vulnerabilities:** follow [SECURITY.md](SECURITY.md) and don't open a public issue.

## License

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
