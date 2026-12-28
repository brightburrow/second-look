# Security & Clinical Data Privacy Policy

> **Research Software Only — Not Medical Advice, Not a Medical Device, Not Clinically Validated; Never Discontinue or Modify Medical Treatment Based on Software Output.**

## 1. Reporting a Vulnerability

Please **do not** open a public GitHub issue for suspected security vulnerabilities, credential leaks, sandbox escapes, prompt-injection bypasses, or patient-privacy exposures.

Instead, report vulnerabilities privately via **GitHub Private Vulnerability Reporting** (the repository's **Security -> Report a vulnerability** tab). Please include:

- Affected file(s), CLI command, or adapter.
- Minimal reproduction steps using **100% synthetic data** (never include real patient records, real PHI, or live API keys).
- Expected vs. observed security behavior.

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.

---

## 2. Local Credential Vault & Zero-Leak Guarantees

`second-look` isolates all API keys from repositories, logs, disk caches, and model subprocesses:

1. **Layered `CredentialStore` lookup precedence (highest to lowest):**
   - Process environment (`os.environ`)
   - Project-local `.env` (gitignored via `.gitignore`; never commit)
   - Dedicated local user vault: `~/.config/second-look/credentials.env` (parent dir `chmod 0700`, file `chmod 0600`; legacy pre-rename vaults are also read automatically as a fallback before `~/.env`)
   - Standard user genomics env file: `~/.env` (`chmod 0600`)
2. **Hidden key management:** `second-look keys init`, `second-look keys set <KEY>`, `second-look keys status`, and `second-look keys test` never echo or print raw credential values.
3. **Subprocess environment scrubbing:** Model CLI adapters (`agy`, `kimi`, `ToolAssistedAgyCliAdapter`, `ToolAssistedKimiCliAdapter`) launch with an allowlist-scrubbed environment. Zero API keys (`FDA_API_KEY`, `NCBI_API_KEY`, `OPENALEX_API_KEY`, `ALPHAGENOME_API_KEY`, `MOONSHOT_API_KEY`, `TRIANGLE_API_KEY`, etc.) are ever passed to model subprocesses; models access live biomedical APIs strictly through the read-only `second-look bio-query` proxy.
4. **Global log redaction & automated zero-leak CI:** `install_global_log_redactor()` scrubs runtime secrets, tokens, query-string API keys, and local home paths from logs and cached JSON payloads. `second-look verify --root . --skip-pytest` and `./verify.sh` scan workspace files and git history (`scan_workspace_for_leaks`, `scan_git_history_for_leaks`) to fail closed on any leak.

---

## 3. `PRIVATE_CASE` Zero-Egress & Governance Guarantees

Second Look enforces a strict two-mode governance model (`CasePolicyMode`):

- **`PRIVATE_CASE` (default):** Designed for local analysis of private patient cases. All generated ledgers, deliverables, and caches stay strictly on local disk; Stage 7D external board publishing is hard-blocked (`PolicyViolationError`).
- **`OPEN_BOARD_CASE`:** Explicitly enabled only for public research cases (e.g., Triangle Health Open Data). Wraps third-party comments and external documents inside `<<<UNTRUSTED_SOURCE>>>` isolation boundaries and enforces dry-run / human-gated Stage 7D publishing.
- **Strict Offline Mode (`NO_NETWORK=1`):** Setting `NO_NETWORK=1` blocks all live outbound HTTP calls across `BioApiClient` and verification runners so CI and local tests run deterministically with zero network egress.
- **Read-Only Benchmark Sandboxing (`SCOPED_READ_ONLY_INSPECTION`):** Staged benchmark inputs are materialized as `0o444` read-only copies with symlinks escaping the dataset root, `.env*` files, and held-out `gold_rubric.json` files stripped and explicitly denied.

---

## 4. PHI, HIPAA, GDPR & User Responsibility

- **No HIPAA BAA / Not Clinically Certified:** `second-look` is open-source **research software** distributed under Apache-2.0 (`AS IS`, without warranty). BrightBurrow Labs does not host user data, does not act as a HIPAA Business Associate, and does not provide HIPAA/GDPR compliance certification.
- **Your Responsibility for Patient Data:** If you run this software on real clinical records, Protected Health Information (PHI), or identifiable human germline/somatic genomic data, **you are solely responsible** for complying with HIPAA, GDPR, institutional IRB approvals, donor consent/takedown terms, and local data-protection laws.
- **Third-Party LLM & Cloud Compute Backends:** Invoking remote LLM providers (`agy`, `kimi`, Moonshot API, OpenAI-compatible APIs) or cloud compute backends (`--compute colab`, `--compute gcp-batch`) transmits prompt/input data outside your local machine. Before sending any non-synthetic data to any external model or cloud service, verify that the data are properly de-identified under applicable law or that you hold an appropriate institutional Data Use Agreement / Business Associate Agreement (BAA) with that provider.
- **Never Commit Real Patient Data:** Real patient records (including `benchmarks/kind_fern_shore/dataset/`) and held-out benchmark rubrics (`gold_rubric.json`, `kind_fern_shore_tasks.json`) are intentionally excluded via `.gitignore` and must never be committed to git history or attached to issues/PRs.
