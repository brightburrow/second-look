# Example output: `amber-cove-cedar` (fictional patient)

[← Back to README](../../../README.md)

These are the unedited final files from one full `second-look run` on the **fully fictional** `amber-cove-cedar` pancreatic cancer case in [`benchmarks/amber_cove_cedar/dataset/`](../../../benchmarks/amber_cove_cedar/dataset/). No real patient data is involved.

- **Model:** `gemini-4-neon-xhigh` (through the `agy` CLI), with `--live-bio-pull`
- **Result:** `COMPLETED`. All verification checks passed after 3 verify-and-revise cycles. Details are in [docs/benchmarks.md](../../benchmarks.md#3-full-pipeline-run-end-to-end).
- **Integrity:** run `shasum -a 256 -c SHA256SUMS.txt` in this folder to confirm the files are unchanged.

| File | Written for | Format |
|---|---|---|
| Patient Guide | The patient and family | [Markdown](channel_c_patient_guide.md) · [PDF](channel_c_patient_guide.pdf) |
| Clinical Brief | The oncology team | [Markdown](channel_a_clinical_brief.md) · [PDF](channel_a_clinical_brief.pdf) |
| Research Dossier | Researchers and specialists | [Markdown](channel_b_frontier_dossier.md) · [PDF](channel_b_frontier_dossier.pdf) |
| Lab trend chart | Everyone | [PNG](figures/lab_trajectory.png) |
| FDA adverse-event (FAERS) chart | Clinicians and researchers | [PNG](figures/faers_audit.png) |
| Citations | Everyone | [BibTeX](refs.bib) |
| Structured case record | Developers | [`case_ledger.json`](case_ledger.json) |

> [!IMPORTANT]
> This output comes from a single run of research software on a fictional case. Read it as a demonstration of the format, not as medical guidance.
