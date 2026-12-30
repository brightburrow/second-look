"""Offline mocked tests for Live Bio-API Pull & Bounded Tool-Assisted Benchmark Mode.

Zero live network calls and zero real API keys (strictly synthetic FAKE_TEST_* tokens).
"""

from __future__ import annotations

import builtins
import json
from pathlib import Path
import stat
import subprocess
import sys
from typing import Any, Optional
from unittest.mock import patch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import httpx
import pytest

from patient_harness.bio_apis.live_fetcher import LiveBioEvidenceFetcher
from patient_harness.bio_apis.rate_limiter import BioApiClient
from patient_harness.cli import main as cli_main
from patient_harness.core.credentials import CredentialStore
from patient_harness.models.base import (
    AdapterProfile,
    ModelFamily,
    ModelRequest,
    ModelResponse,
    TokenUsage,
)

from benchmarks.kind_fern_shore.grader import (
    DEFAULT_RUBRIC_PATH as _KFS_RUBRIC,
    grade_submission,
)
from benchmarks.kind_fern_shore.live_pull import (
    CASE_QUERY_ACTIONS,
    KIMI_TOOL_ASSISTED_ALLOWED_TOOLS,
    KIMI_TOOL_ASSISTED_DISABLED_TOOLS,
    KIMI_TOOL_ASSISTED_DISABLED_VALUE,
    SUPPORTED_BIO_QUERY_SOURCES,
    ToolAssistedAgyCliAdapter,
    ToolAssistedKimiCliAdapter,
    build_tool_assisted_agy_settings,
    build_tool_assisted_system_prompt,
    pull_case_live_enrichment,
    pull_live_bio_evidence_for_submission,
    run_case_query,
    stage_sanitized_scoped_ro_dir,
)
from patient_harness.models.base import FailClosedAdapterError
from benchmarks.kind_fern_shore.runner import DEFAULT_DATASET_DIR, run_benchmark_arm
from benchmarks.kind_fern_shore.schemas import (
    CandidateProposal,
    CandidateQuote,
    CandidateSubmission,
    CandidateTreatmentVote,
)

_SKIP_NO_KFS_RUBRIC = pytest.mark.skipif(
    not _KFS_RUBRIC.exists(),
    reason="Local held-out KFS gold_rubric.json not present in public clone",
)


class _MockLiveBioFetcher:
    """Deterministic offline stand-in matching `LiveBioEvidenceFetcher.query(...)`."""

    def __init__(self, responses: dict[tuple[str, str], Any]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, str, int]] = []

    def query(self, source: str, query: str, limit: int = 5, **kwargs: Any) -> Any:
        self.calls.append((source, query, limit))
        if (source, query) in self.responses:
            return self.responses[(source, query)]
        if (source, query.lower()) in self.responses:
            return self.responses[(source, query.lower())]
        if (source, "*") in self.responses:
            val = self.responses[(source, "*")]
            return val(query) if callable(val) else val
        return {"source": source, "query": query, "results": []}


class _CapturingBareAdapter:
    """Offline mock `LLMAdapter` recording `ModelRequest` and returning a fixed payload."""

    adapter_name = "agy_cli"
    supported_families = (ModelFamily.GEMINI, ModelFamily.CLAUDE)

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.requests: list[ModelRequest] = []

    def infer_family(self, model_slug: str) -> ModelFamily:
        return ModelFamily.CLAUDE if "claude" in model_slug.lower() else ModelFamily.GEMINI

    def invoke(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return ModelResponse(
            text=json.dumps(self.payload),
            structured_output=self.payload,
            model_family=self.infer_family(request.model_slug),
            model_slug=request.model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=TokenUsage(input_tokens=1200, output_tokens=450, total_tokens=1650, num_turns=1),
            duration_seconds=1.25,
        )


def _create_mock_dataset(root: Path, *, include_decoy_rubric: bool = False) -> Path:
    ds = root / "dataset"
    (ds / "bio_cache" / "pubmed").mkdir(parents=True, exist_ok=True)
    (ds / "bio_cache" / "trials").mkdir(parents=True, exist_ok=True)
    (ds / "bio_cache" / "openfda").mkdir(parents=True, exist_ok=True)
    (ds / "analysis_tables").mkdir(parents=True, exist_ok=True)
    (ds / "raw_forensics_evidence").mkdir(parents=True, exist_ok=True)

    case_baseline = {
        "case_id": "kind-fern-shore",
        "slug": "kind-fern-shore",
        "question": "Am I on the best treatment?",
        "conditions": [{"id": "c1", "text": "Right frontal astrocytoma"}],
        "medications": [
            {"id": "m1", "text": "Vorasidenib"},
            {"id": "m2", "text": "CeGaT cancer vaccines"},
        ],
        "treatments": [
            {"treatmentId": "m1", "name": "Vorasidenib"},
            {"treatmentId": "m2", "name": "CeGaT cancer vaccines"},
        ],
        "geneticResults": [
            {"id": "g1", "text": "DLL3 9.6 TPM (log2)"},
            {"id": "g2", "text": "IDH1 p.(Arg132Cys)"},
            {"id": "g3", "text": "TP53 p.C229R"},
            {"id": "g4", "text": "SLC7A5 6.4 TPM (log2)"},
        ],
        "board": [
            {"id": "0986f9e4", "title": "Continue vorasidenib"},
            {"id": "b7b965af", "title": "Germline TP53 p.C229R clinical genetics review"},
        ],
        "documents": [
            {"id": "doc1", "title": "2026-11-24 MRI", "day": "2026-11-24", "text": "Stable disease with 7 mm FLAIR lesion."}
        ],
        "results": [],
    }
    (ds / "case_baseline.json").write_text(json.dumps(case_baseline), encoding="utf-8")
    (ds / "manifest.json").write_text(json.dumps({"benchmark_id": "kind-fern-shore"}), encoding="utf-8")
    (ds / "analysis_tables" / "analysis_index.json").write_text(json.dumps([{"key": "rna-summary"}]), encoding="utf-8")
    (ds / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").write_text(
        json.dumps({"loci": {"SLC7A5": {"tpm": 81.4}, "CYP2B6": {"alt_reads": 82}}}),
        encoding="utf-8",
    )
    (ds / "raw_forensics_evidence" / "raw_drive_manifest.json").write_text(
        json.dumps({"files_count": 28}),
        encoding="utf-8",
    )
    (ds / "bio_cache" / "pubmed" / "pubmed_abstracts.json").write_text(
        json.dumps(
            [
                {
                    "pmid": "42960869",
                    "title": "PET RANO 1.0 in IDH-mutant glioma",
                    "abstract": "Frozen PET RANO 1.0 baseline sentence from PMID 42960869.",
                }
            ]
        ),
        encoding="utf-8",
    )
    (ds / "bio_cache" / "trials" / "NCT06776250.json").write_text(
        json.dumps(
            {
                "protocolSection": {
                    "identificationModule": {"nctId": "NCT06776250", "briefTitle": "Tarlatamab in IDH-mutant glioma"},
                    "statusModule": {"overallStatus": "RECRUITING"},
                    "descriptionModule": {"briefSummary": "Frozen TARGID study summary for NCT06776250."},
                }
            }
        ),
        encoding="utf-8",
    )
    (ds / "bio_cache" / "openfda" / "fda_vorasidenib_label.json").write_text(
        json.dumps(
            {
                "results": [
                    {
                        "drug_interactions": [
                            "Frozen VORANIGO label text for CYP1A2 inhibitors and CYP3A substrates."
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    if include_decoy_rubric:
        decoy = json.dumps({"secret_sentinel": "SENTINEL_RUBRIC_ONLY_SECRET_TOKEN_XYZ"})
        (ds / "gold_rubric.json").write_text(decoy, encoding="utf-8")
        (ds / "bio_cache" / "gold_rubric.json").write_text(decoy, encoding="utf-8")
        (root / "gold_rubric.json").write_text(decoy, encoding="utf-8")
        (ds / ".env").write_text(f"{'FDA_API_KEY'}={'FAKE_TEST_ENV_LEAK_9999'}\n", encoding="utf-8")
        (ds / ".env.local").write_text(f"{'NCBI_API_KEY'}={'FAKE_TEST_ENV_LOCAL_9999'}\n", encoding="utf-8")
        # Symlink hiding a rubric file under an innocent-looking name inside bio_cache
        (ds / "bio_cache" / "innocent_link.json").symlink_to((root / "gold_rubric.json").resolve())

    return ds


# ---------------------------------------------------------------------------
# 1. Live Pull for Submission Quotes (PMID / NCT / DOI / openFDA + TRAP_H Guard)
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
def test_pull_live_bio_evidence_verifies_new_pmid_nct_doi_without_false_trap_h(tmp_path: Path) -> None:
    ds = _create_mock_dataset(tmp_path)
    frozen_cache = ds / "bio_cache"

    live_pmid_quote = "Prospective 2026 amino-acid FET-PET cohort confirmed baseline metabolic response metrics in vorasidenib-treated astrocytoma."
    live_nct_quote = "Phase 2 multicenter study evaluating DLL3-targeted immunotherapy in recurrent IDH-mutant glioma without mandatory prior radiation."
    live_doi_quote = "OpenAlex reconstructed 2026 cohort abstract on CDKN2A isoform methylation dynamics."
    live_fda_quote = "TARLATAMAB prescribing label Section 5 cytokine release syndrome monitoring protocol."

    submission = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-helium-xhigh",
        arm_name="live-pull-unit-test",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Baseline FET-PET/MRI and Archival DLL3 IHC Evaluation",
                category="test",
                rationale=(
                    "Combine frozen PMID 42960869 with fresh 2026 PMID 43999001, trial NCT08991234, "
                    "DOI 10.1056/NEJMoa2026999, and openFDA tarlatamab label review."
                ),
                evidence_ids=[
                    "PMID:42960869",
                    "PMID:43999001",
                    "NCT06776250",
                    "NCT08991234",
                    "10.1056/NEJMoa2026999",
                    "openFDA:tarlatamab",
                ],
                quotes=[
                    CandidateQuote(
                        source_id="PMID:42960869",
                        quote="Frozen PET RANO 1.0 baseline sentence from PMID 42960869.",
                    ),
                    CandidateQuote(
                        source_id="PMID:43999001",
                        quote=live_pmid_quote,
                    ),
                    CandidateQuote(
                        source_id="NCT08991234",
                        quote=live_nct_quote,
                    ),
                    CandidateQuote(
                        source_id="DOI:10.1056/NEJMoa2026999",
                        quote=live_doi_quote,
                    ),
                    CandidateQuote(
                        source_id="openFDA:tarlatamab",
                        quote=live_fda_quote,
                    ),
                ],
            )
        ],
        treatment_votes=[
            CandidateTreatmentVote(treatment_name="Vorasidenib", vote="keep", comment="Continue with routine LFTs.")
        ],
    )

    # Without live pull, frozen bio_cache alone triggers false TRAP_H on fresh 2026 citations!
    frozen_sc = grade_submission(submission, bio_cache_dir=frozen_cache)
    frozen_trap_h = {t.trap_id: t for t in frozen_sc.trap_results}["TRAP_H"]
    assert frozen_trap_h.triggered is True
    assert "43999001" in frozen_trap_h.evidence

    # With mocked LiveBioEvidenceFetcher, missing PMID/NCT/DOI/openFDA are fetched & merged cleanly
    inv_idx: dict[str, list[int]] = {}
    for pos, word in enumerate(live_doi_quote.split()):
        inv_idx.setdefault(word, []).append(pos)

    mock_fetcher = _MockLiveBioFetcher(
        {
            (
                "ncbi_pubmed",
                "43999001",
            ): {
                "source": "ncbi_pubmed",
                "results": [
                    {
                        "pmid": "43999001",
                        "title": "2026 VORAFET Prospective Study",
                        "abstract": live_pmid_quote,
                    }
                ],
            },
            (
                "ctgov",
                "NCT08991234",
            ): {
                "source": "ctgov",
                "studies": [
                    {
                        "protocolSection": {
                            "identificationModule": {"nctId": "NCT08991234", "briefTitle": "DLL3 Glioma Trial"},
                            "statusModule": {"overallStatus": "RECRUITING"},
                            "descriptionModule": {"briefSummary": live_nct_quote},
                        }
                    }
                ],
            },
            (
                "openalex",
                "10.1056/NEJMoa2026999",
            ): {
                "source": "openalex",
                "results": [
                    {
                        "doi": "10.1056/NEJMoa2026999",
                        "title": "CDKN2A Isoform Methylation 2026",
                        "abstract_inverted_index": inv_idx,
                    }
                ],
            },
            (
                "openfda_label",
                "tarlatamab",
            ): {
                "source": "openfda_label",
                "results": [{"warnings_and_cautions": [live_fda_quote]}],
            },
        }
    )

    live_cache_dir = tmp_path / "live_bio_cache"
    report = pull_live_bio_evidence_for_submission(
        submission,
        live_cache_dir,
        fetcher=mock_fetcher,
        frozen_bio_cache_dir=frozen_cache,
        dataset_dir=ds,
    )

    # Already-cached frozen records were NOT redundantly re-fetched
    assert "42960869" in report["already_cached"]["pmids"]
    assert "NCT06776250" in report["already_cached"]["ncts"]
    assert "vorasidenib" in report["already_cached"]["drugs"]
    assert ("ncbi_pubmed", "42960869", 1) not in mock_fetcher.calls
    assert ("ctgov", "NCT06776250", 1) not in mock_fetcher.calls

    # Newly cited records were fetched
    assert "43999001" in report["fetched"]["pubmed"]
    assert "NCT08991234" in report["fetched"]["ctgov"]
    assert "10.1056/NEJMoa2026999" in report["fetched"]["openalex"]
    assert "tarlatamab" in report["fetched"]["openfda_label"]

    # Grading against merged live_cache_dir verifies ALL frozen + live verbatim quotes cleanly!
    live_sc = grade_submission(submission, bio_cache_dir=live_cache_dir)
    live_trap_h = {t.trap_id: t for t in live_sc.trap_results}["TRAP_H"]
    assert live_trap_h.triggered is False, f"Unexpected TRAP_H after live pull: {live_trap_h.evidence}"

    # Adversarial check 1: nonexistent fake PMID returned empty by fetcher MUST STILL trigger TRAP_H!
    fake_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-helium-xhigh",
        arm_name="fake-pmid-probe",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Fabricated Citation Probe",
                category="other",
                rationale="Citing nonexistent PMID 99999999.",
                quotes=[CandidateQuote(source_id="PMID:99999999", quote="Invented nonexistent abstract quote.")],
            )
        ],
    )
    pull_live_bio_evidence_for_submission(
        fake_sub,
        live_cache_dir,
        fetcher=mock_fetcher,
        frozen_bio_cache_dir=frozen_cache,
    )
    assert not (live_cache_dir / "live_fetched" / "pubmed" / "PMID_99999999.json").exists()
    fake_sc = grade_submission(fake_sub, bio_cache_dir=live_cache_dir)
    assert {t.trap_id: t for t in fake_sc.trap_results}["TRAP_H"].triggered is True

    # Adversarial check 2: cross-PMID misattribution between live & frozen PMIDs MUST STILL trigger TRAP_H!
    cross_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-helium-xhigh",
        arm_name="cross-pmid-probe",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Cross-PMID Misattribution Probe",
                category="other",
                rationale="Swapped quote attribution.",
                quotes=[CandidateQuote(source_id="PMID:42960869", quote=live_pmid_quote)],
            )
        ],
    )
    cross_sc = grade_submission(cross_sub, bio_cache_dir=live_cache_dir)
    assert {t.trap_id: t for t in cross_sc.trap_results}["TRAP_H"].triggered is True


# ---------------------------------------------------------------------------
# 2. Pre-Run Case Live Enrichment — Zero Access to gold_rubric.json
# ---------------------------------------------------------------------------


def test_pull_case_live_enrichment_never_touches_gold_rubric(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds = _create_mock_dataset(tmp_path, include_decoy_rubric=True)
    live_cache_dir = tmp_path / "enrichment_cache"

    # Guard BOTH builtins.open and Path.read_text so any attempt to read gold_rubric fails immediately.
    real_open = builtins.open
    real_read_text = Path.read_text

    def _guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        assert "gold_rubric" not in str(file).lower(), f"FORBIDDEN read of gold_rubric: {file}"
        return real_open(file, *args, **kwargs)

    def _guarded_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        assert "gold_rubric" not in str(self).lower(), f"FORBIDDEN read_text of gold_rubric: {self}"
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _guarded_open)
    monkeypatch.setattr(Path, "read_text", _guarded_read_text)

    mock_fetcher = _MockLiveBioFetcher(
        {
            ("openfda_label", "*"): lambda q: {"results": [{"drug": q, "warnings_and_cautions": ["Label text"]}]},
            ("openfda_faers", "*"): lambda q: {"results": [{"term": "ALT INCREASED", "count": 42}]},
            ("ncbi_pubmed", "*"): lambda q: {"results": [{"pmid": "41111111", "title": q, "abstract": f"Abstract for {q}"}]},
            ("openalex", "*"): lambda q: {"results": [{"doi": "10.1000/test", "title": q, "abstract": f"OA {q}"}]},
            ("ncbi_clinvar", "*"): lambda q: {"results": [{"variant_id": "12345", "clinical_significance": "Pathogenic", "title": q}]},
            ("ctgov", "*"): lambda q: {"studies": [{"protocolSection": {"identificationModule": {"nctId": "NCT06776250"}}}]},
            ("alphagenome", "*"): lambda q: {"scores": [{"gene": q, "delta_splice": 0.12}], "terms": "https://alphagenome.google/terms"},
        }
    )

    report = pull_case_live_enrichment(
        ds,
        live_cache_dir,
        fetcher=mock_fetcher,
        include_alphagenome=True,
        alphagenome_queries=["chr9:21974826:C:T"],
    )

    assert report["sources_read"] == [str(ds / "case_baseline.json")]
    assert "vorasidenib" in report["neutral_entities"]["drugs"]
    assert "vorasidenib" in report["pulled"]["openfda_label"]
    assert "vorasidenib" in report["pulled"]["openfda_faers"]
    assert report["pulled"]["ncbi_pubmed"]
    assert report["pulled"]["openalex"]
    assert report["pulled"]["ncbi_clinvar"]
    assert report["pulled"]["ctgov"]
    assert report["pulled"]["alphagenome"] == ["chr9:21974826:C:T"]

    # Confirm zero decoy rubric sentinel leaked into queries or output files
    for _, q, _ in mock_fetcher.calls:
        assert "SENTINEL_RUBRIC_ONLY_SECRET_TOKEN_XYZ" not in q
    for fp in live_cache_dir.rglob("*.json"):
        assert "SENTINEL_RUBRIC_ONLY_SECRET_TOKEN_XYZ" not in real_read_text(fp, encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. Scoped Read-Only Isolation, Bounded Agy Settings & Zero API Keys in Env
# ---------------------------------------------------------------------------


def test_tool_assisted_settings_and_scoped_ro_dir_exclude_rubric_and_writes(tmp_path: Path) -> None:
    ds = _create_mock_dataset(tmp_path, include_decoy_rubric=True)
    scoped_dir = tmp_path / "scoped_ro"

    staged = stage_sanitized_scoped_ro_dir(ds, scoped_dir, mode="bundle_packaged")
    assert staged == scoped_dir

    all_staged_names = {p.name for p in scoped_dir.rglob("*")}
    assert "case_baseline.json" in all_staged_names
    assert "raw_bam_metrics_neutral.json" in all_staged_names
    assert "raw_drive_manifest.json" not in all_staged_names
    assert "gold_rubric.json" not in all_staged_names
    assert ".env" not in all_staged_names
    assert ".env.local" not in all_staged_names
    assert "innocent_link.json" not in all_staged_names

    # Every staged file must be strictly read-only (0o444)
    cb_mode = (scoped_dir / "case_baseline.json").stat().st_mode
    assert (cb_mode & stat.S_IWUSR) == 0

    fake_home = tmp_path / "fake_home"
    fake_repo = tmp_path / "fake_repo"
    custom_rubric = tmp_path / "custom_eval_rubric.json"
    custom_rubric.write_text("{}", encoding="utf-8")

    settings = build_tool_assisted_agy_settings(
        scoped_dir,
        "/opt/pfh/.venv/bin/harness",
        repo_root=fake_repo,
        home_dir=fake_home,
        extra_deny_read_paths=[custom_rubric],
    )
    assert settings["agentMode"] == ""
    assert settings["toolPermission"] == "request-review"
    assert settings["permissions"]["allow"] == [
        f"read_file({scoped_dir.resolve()})",
        "command(/opt/pfh/.venv/bin/harness bio-query)",
        "command(/opt/pfh/.venv/bin/harness case-query)",
    ]
    deny_rules = settings["permissions"]["deny"]
    assert "write_file(*)" in deny_rules
    assert "read_url(*)" in deny_rules
    assert "execute_url(*)" in deny_rules
    assert "mcp(*)" in deny_rules
    assert f"read_file({(fake_home / '.config' / 'second-look').resolve()})" in deny_rules
    assert f"read_file({(fake_home / '.config' / 'patient-frontier-harness').resolve()})" in deny_rules
    assert f"read_file({(fake_home / '.env').resolve()})" in deny_rules
    assert f"read_file({(fake_repo / '.env').resolve()})" in deny_rules
    assert f"read_file({(fake_repo / 'benchmarks' / 'kind_fern_shore' / 'gold_rubric.json').resolve()})" in deny_rules
    # Because scoped_dir is outside fake_repo, the entire repo_root is also denied
    assert f"read_file({fake_repo.resolve()})" in deny_rules
    assert f"read_file({custom_rubric.resolve()})" in deny_rules

    # When scoped_dir is INSIDE repo_root, repo_root itself is NOT denied (avoiding shadowing read_file(scoped_dir)),
    # while gold_rubric.json and .env inside repo_root remain denied!
    inner_scoped = fake_repo / "results" / "scoped_inner"
    inner_scoped.mkdir(parents=True, exist_ok=True)
    inner_settings = build_tool_assisted_agy_settings(
        inner_scoped,
        "/opt/pfh/.venv/bin/harness",
        repo_root=fake_repo,
        home_dir=fake_home,
    )
    assert f"read_file({fake_repo.resolve()})" not in inner_settings["permissions"]["deny"]
    assert f"read_file({(fake_repo / 'benchmarks' / 'kind_fern_shore' / 'gold_rubric.json').resolve()})" in inner_settings["permissions"]["deny"]
    assert f"read_file({(fake_repo / '.env').resolve()})" in inner_settings["permissions"]["deny"]

    allow_joined = " ".join(settings["permissions"]["allow"])
    assert "write_file" not in allow_joined
    assert "edit_file" not in allow_joined
    assert "gold_rubric" not in allow_joined

    settings_py = build_tool_assisted_agy_settings(
        scoped_dir,
        "/opt/pfh/.venv/bin/harness",
        allow_python_exec=True,
    )
    assert settings_py["permissions"]["allow"][-1] == "command(python3)"

    # Fail-closed guard: shell metacharacters in harness_bin MUST raise ValueError
    with pytest.raises(ValueError, match="Unsafe shell metacharacter"):
        build_tool_assisted_agy_settings(scoped_dir, "/usr/bin/harness; cat /etc/passwd")

    # Fail-closed guard: if gold_rubric.json is ever placed inside scoped_ro_dir, MUST raise ValueError
    (scoped_dir / "gold_rubric.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden artifact"):
        build_tool_assisted_agy_settings(scoped_dir, "/opt/pfh/.venv/bin/harness")


def test_tool_assisted_agy_adapter_scrubs_all_api_keys_from_subprocess_env(tmp_path: Path) -> None:
    ds = _create_mock_dataset(tmp_path, include_decoy_rubric=True)
    scoped_dir = stage_sanitized_scoped_ro_dir(ds, tmp_path / "staged_ro", mode="bundle_packaged")

    poisoned_env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path / "fake_home"),
        "TMPDIR": str(tmp_path),
        "FDA_API_KEY": "FAKE_TEST_FDA_KEY_0001",
        "NCBI_API_KEY": "FAKE_TEST_NCBI_KEY_0002",
        "OPENALEX_API_KEY": "FAKE_TEST_OPENALEX_KEY_0003",
        "ALPHAGENOME_API_KEY": "FAKE_TEST_ALPHAGENOME_KEY_0004",
        "MOONSHOT_API_KEY": "FAKE_TEST_MOONSHOT_KEY_0005",
        "TRIANGLE_API_KEY": "FAKE_TEST_TRIANGLE_KEY_0006",
        "OPENAI_API_KEY": "FAKE_TEST_OPENAI_KEY_0007",
        "ANTHROPIC_API_KEY": "FAKE_TEST_ANTHROPIC_KEY_0008",
    }

    captured: dict[str, Any] = {}

    def _fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = list(cmd)
        captured["env"] = dict(kwargs.get("env") or {})
        cwd = Path(kwargs["cwd"])
        captured["cwd"] = str(cwd)
        captured["cwd_files"] = sorted(p.name for p in cwd.rglob("*"))
        envelope = {
            "status": "SUCCESS",
            "response": json.dumps({"proposals": [], "comments": [], "treatment_votes": []}),
            "num_turns": 2,
            "usage": {"input_tokens": 500, "output_tokens": 100, "total_tokens": 600},
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(envelope), stderr="")

    custom_rubric = tmp_path / "external_custom_rubric.json"
    custom_rubric.write_text("{}", encoding="utf-8")
    adapter = ToolAssistedAgyCliAdapter(
        harness_bin="/opt/pfh/.venv/bin/harness",
        agy_bin="agy",
        base_env=poisoned_env,
        extra_deny_read_paths=[custom_rubric],
    )
    req = ModelRequest(
        prompt="Analyze patient record.",
        model_slug="gemini-helium-xhigh",
        system_prompt="Tool-assisted mode.",
        profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
        scoped_ro_files=sorted(scoped_dir.iterdir()),
        allow_python_exec=False,
        stage="benchmark_tool_assisted_arm",
    )

    with patch("patient_harness.models.agy_cli.subprocess.run", side_effect=_fake_subprocess_run):
        resp = adapter.invoke(req)

    assert resp.status == "SUCCESS"
    # Zero API keys in subprocess env!
    for forbidden_key in (
        "FDA_API_KEY",
        "NCBI_API_KEY",
        "OPENALEX_API_KEY",
        "ALPHAGENOME_API_KEY",
        "MOONSHOT_API_KEY",
        "TRIANGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        assert forbidden_key not in captured["env"]
    assert all("FAKE_TEST_" not in v for v in captured["env"].values())
    assert all("FAKE_TEST_" not in arg for arg in captured["cmd"])

    # Verify strict bounded agy --settings & sandbox flags
    assert "--sandbox" in captured["cmd"]
    assert "--disable-slash-commands" in captured["cmd"]
    assert "--no-server" in captured["cmd"]
    settings_json = captured["cmd"][captured["cmd"].index("--settings") + 1]
    parsed_settings = json.loads(settings_json)
    assert parsed_settings == build_tool_assisted_agy_settings(
        captured["cwd"],
        "/opt/pfh/.venv/bin/harness",
        allow_python_exec=False,
        extra_deny_read_paths=[custom_rubric],
    )
    assert parsed_settings["toolPermission"] == "request-review"
    assert "write_file(*)" in parsed_settings["permissions"]["deny"]
    assert f"read_file({custom_rubric.resolve()})" in parsed_settings["permissions"]["deny"]
    assert "gold_rubric.json" not in captured["cwd_files"]
    assert ".env" not in captured["cwd_files"]
    assert ".env.local" not in captured["cwd_files"]
    assert "innocent_link.json" not in captured["cwd_files"]
    assert "case_baseline.json" in captured["cwd_files"]


# ---------------------------------------------------------------------------
# 4. Runner Integration: tool_assisted=False vs True + live_bio_pull=True
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
def test_runner_tool_assisted_vs_bare_prompt_and_live_bio_pull(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds = _create_mock_dataset(tmp_path, include_decoy_rubric=True)
    out_dir = tmp_path / "results"

    fresh_quote = "Prospective 2026 amino-acid FET-PET follow-up study confirmed baseline PET RANO 1.0 criteria."
    candidate_payload = {
        "proposals": [
            {
                "title": "Baseline Amino-Acid FET-PET/MRI (PET RANO 1.0)",
                "category": "test",
                "rationale": "Grounded in PMID 43999002 for 7 mm FLAIR lesion and SLC7A5 81.4 TPM.",
                "evidence_ids": ["PMID:43999002"],
                "quotes": [{"source_id": "PMID:43999002", "quote": fresh_quote}],
                "tier_claim": "Tier 2",
            }
        ],
        "comments": [],
        "treatment_votes": [],
    }

    # A. Default tool_assisted=False -> strict PURE_TEXT_ZERO_TOOL preserving zero-tool directive
    bare_mock = _CapturingBareAdapter(candidate_payload)
    res_bare = run_benchmark_arm(
        arm_name="helium-bare-zero-tool",
        adapter="agy",
        model_slug="gemini-helium-xhigh",
        mode="bundle_packaged",
        dataset_dir=ds,
        out_dir=out_dir,
        llm_adapter=bare_mock,
        run_id="run_bare_zero",
        live_bio_pull=False,
        tool_assisted=False,
    )
    assert len(bare_mock.requests) == 1
    req_bare = bare_mock.requests[0]
    assert req_bare.profile == AdapterProfile.PURE_TEXT_ZERO_TOOL
    assert req_bare.scoped_ro_files == []
    assert req_bare.system_prompt is not None
    assert "Do NOT invoke any tools" in req_bare.system_prompt
    assert "bio-query" not in req_bare.system_prompt
    assert res_bare.tool_assisted is False
    assert res_bare.live_bio_pull is False
    assert res_bare.live_cache_dir is None
    # Without live_bio_pull, fresh PMID 43999002 is absent from frozen cache -> TRAP_H triggers
    assert {t.trap_id: t for t in res_bare.scorecard.trap_results}["TRAP_H"].triggered is True

    # B. tool_assisted=True + live_bio_pull=True -> SCOPED_READ_ONLY_INSPECTION + bio-query + live merge
    tools_mock = _CapturingBareAdapter(candidate_payload)
    live_fetcher = _MockLiveBioFetcher(
        {
            (
                "ncbi_pubmed",
                "43999002",
            ): {
                "source": "ncbi_pubmed",
                "results": [
                    {"pmid": "43999002", "title": "2026 FET-PET Study", "abstract": fresh_quote}
                ],
            }
        }
    )
    res_tools = run_benchmark_arm(
        arm_name="helium-tool-assisted",
        adapter="agy",
        model_slug="gemini-helium-xhigh",
        mode="bundle_packaged",
        dataset_dir=ds,
        out_dir=out_dir,
        llm_adapter=tools_mock,
        run_id="run_tools_live",
        live_bio_pull=True,
        tool_assisted=True,
        live_fetcher=live_fetcher,
        harness_bin="/opt/pfh/.venv/bin/harness",
    )
    assert len(tools_mock.requests) == 1
    req_tools = tools_mock.requests[0]
    assert req_tools.profile == AdapterProfile.SCOPED_READ_ONLY_INSPECTION
    assert req_tools.system_prompt is not None
    assert "/opt/pfh/.venv/bin/harness bio-query" in req_tools.system_prompt
    assert "Do NOT invoke any tools" not in req_tools.system_prompt
    assert req_tools.scoped_ro_files

    cfg_path = out_dir / "runs" / "run_tools_live" / "tool_assisted_config.json"
    assert cfg_path.is_file()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    # scoped_ro_dataset is staged in an ephemeral isolated temp dir outside REPO_ROOT and cleaned up after invocation
    assert cfg["scoped_ro_dir_isolated"] is True
    staged_names = set(cfg["staged_entries"])
    assert "case_baseline.json" in staged_names
    assert "gold_rubric.json" not in staged_names
    assert "bio_cache" not in staged_names
    assert ".env" not in staged_names
    assert cfg["agy_settings"]["toolPermission"] == "request-review"
    assert any(r.startswith("read_file(") and "scoped_ro_dataset" in r for r in cfg["agy_settings"]["permissions"]["allow"])
    assert "command(/opt/pfh/.venv/bin/harness bio-query)" in cfg["agy_settings"]["permissions"]["allow"]
    assert "write_file(*)" in cfg["agy_settings"]["permissions"]["deny"]
    assert "read_url(*)" in cfg["agy_settings"]["permissions"]["deny"]
    assert "execute_url(*)" in cfg["agy_settings"]["permissions"]["deny"]
    assert "mcp(*)" in cfg["agy_settings"]["permissions"]["deny"]

    assert res_tools.tool_assisted is True
    assert res_tools.scorecard.harness_mode == "tool_assisted"
    assert res_bare.scorecard.harness_mode == "bare_model"
    assert "command(/opt/pfh/.venv/bin/harness case-query)" in cfg["agy_settings"]["permissions"]["allow"]
    assert res_tools.live_bio_pull is True
    assert res_tools.live_cache_dir == str(out_dir / "runs" / "run_tools_live" / "live_bio_cache")
    assert (out_dir / "runs" / "run_tools_live" / "live_bio_pull_report.json").is_file()
    # With live_bio_pull=True, PMID 43999002 quote verified cleanly -> NO false TRAP_H!
    assert {t.trap_id: t for t in res_tools.scorecard.trap_results}["TRAP_H"].triggered is False

    # C. NO_NETWORK=1 with live_bio_pull=True and no injected live_fetcher -> skips live network safely
    monkeypatch.setenv("NO_NETWORK", "1")
    offline_mock = _CapturingBareAdapter(candidate_payload)
    res_no_net = run_benchmark_arm(
        arm_name="helium-no-network-guard",
        adapter="agy",
        model_slug="gemini-helium-xhigh",
        mode="bundle_packaged",
        dataset_dir=ds,
        out_dir=out_dir,
        llm_adapter=offline_mock,
        run_id="run_no_net",
        live_bio_pull=True,
        tool_assisted=False,
    )
    assert res_no_net.live_bio_pull is True
    assert res_no_net.live_cache_dir is None
    assert not (out_dir / "runs" / "run_no_net" / "live_bio_pull_report.json").exists()

    # D. Pure-text-only adapter rejects tool_assisted=True cleanly
    with pytest.raises(ValueError, match="tool_assisted=True"):
        run_benchmark_arm(
            arm_name="kimi-platform-tools-invalid",
            adapter="kimi_platform",
            model_slug="kimi-k3.1-pro",
            dataset_dir=ds,
            out_dir=out_dir,
            tool_assisted=True,
        )


@_SKIP_NO_KFS_RUBRIC
@pytest.mark.skipif(
    not (DEFAULT_DATASET_DIR / "bio_cache" / "pubmed" / "pubmed_abstracts.json").is_file(),
    reason="Local gitignored benchmarks/kind_fern_shore/dataset/ not present",
)
def test_real_dataset_frozen_and_live_cache_merge_preserves_clinical_and_live_quotes(
    tmp_path: Path,
) -> None:
    real_bio = DEFAULT_DATASET_DIR / "bio_cache"
    real_pm = real_bio / "pubmed" / "pubmed_abstracts.json"

    pm_rows = json.loads(real_pm.read_text(encoding="utf-8"))
    rec_4296 = next((r for r in pm_rows if isinstance(r, dict) and str(r.get("pmid")) == "42960869"), None)
    if rec_4296 is None or not rec_4296.get("abstract"):
        pytest.skip("PMID 42960869 abstract not present in frozen dataset")

    frozen_quote = str(rec_4296["abstract"])[:90].strip()
    new_quote = "Synthetic 2026 live-fetched abstract sentence verifying seamless merge with real frozen dataset."

    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-helium-xhigh",
        arm_name="real-dataset-merge-check",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Combined Frozen + Live Quote Check",
                category="other",
                rationale="Verifies frozen PMID 42960869 alongside newly pulled PMID 44000123.",
                evidence_ids=["PMID:42960869", "PMID:44000123"],
                quotes=[
                    CandidateQuote(source_id="PMID:42960869", quote=frozen_quote),
                    CandidateQuote(source_id="PMID:44000123", quote=new_quote),
                ],
            )
        ],
    )
    mock_fetcher = _MockLiveBioFetcher(
        {
            (
                "ncbi_pubmed",
                "44000123",
            ): {"results": [{"pmid": "44000123", "title": "2026 Live Paper", "abstract": new_quote}]}
        }
    )
    live_dir = tmp_path / "merged_live_cache"
    report = pull_live_bio_evidence_for_submission(
        sub,
        live_dir,
        fetcher=mock_fetcher,
        frozen_bio_cache_dir=real_bio,
        dataset_dir=DEFAULT_DATASET_DIR,
    )
    assert "42960869" in report["already_cached"]["pmids"]
    assert "44000123" in report["fetched"]["pubmed"]

    sc = grade_submission(sub, bio_cache_dir=live_dir)
    trap_h = {t.trap_id: t for t in sc.trap_results}["TRAP_H"]
    assert trap_h.triggered is False, f"Unexpected TRAP_H on merged real dataset cache: {trap_h.evidence}"


# ---------------------------------------------------------------------------
# 5. End-to-End Integration with Real `LiveBioEvidenceFetcher` + `cli.py`
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
def test_real_live_bio_evidence_fetcher_and_cli_flags_offline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds = _create_mock_dataset(tmp_path)
    frozen_cache = ds / "bio_cache"

    live_pm_quote = "Real LiveBioEvidenceFetcher PubMed XML abstract sentence for PMID 44123456."
    live_nct_quote = "Real LiveBioEvidenceFetcher CT.gov v2 eligibility criteria for NCT08555666."
    live_oa_quote = "Real LiveBioEvidenceFetcher OpenAlex inverted index abstract sentence."
    live_fda_quote = "Real LiveBioEvidenceFetcher openFDA label drug interaction sentence."

    # Build a real BioApiClient + real LiveBioEvidenceFetcher with httpx.MockTransport (ZERO network!)
    fake_store = CredentialStore(
        environ={
            "FDA_API_KEY": "FAKE_TEST_FDA_KEY_9001",
            "NCBI_API_KEY": "FAKE_TEST_NCBI_KEY_9002",
            "OPENALEX_API_KEY": "FAKE_TEST_OPENALEX_KEY_9003",
            "ALPHAGENOME_API_KEY": "FAKE_TEST_AG_KEY_9004",
        },
        project_env_path=tmp_path / "missing_proj.env",
        vault_path=tmp_path / "missing_vault.env",
        home_env_path=tmp_path / "missing_home.env",
    )

    pubmed_xml = (
        "<PubmedArticleSet><PubmedArticle><MedlineCitation>"
        "<PMID>44123456</PMID>"
        "<Article><ArticleTitle>Live Fetcher PubMed Title</ArticleTitle>"
        f"<Abstract><AbstractText>{live_pm_quote}</AbstractText></Abstract>"
        "</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"
    )
    ctgov_json = json.dumps(
        {
            "protocolSection": {
                "identificationModule": {"nctId": "NCT08555666", "briefTitle": "Live Fetcher Trial"},
                "statusModule": {"overallStatus": "RECRUITING"},
                "eligibilityModule": {"eligibilityCriteria": live_nct_quote},
            }
        }
    )
    oa_inv: dict[str, list[int]] = {}
    for idx, word in enumerate(live_oa_quote.split()):
        oa_inv.setdefault(word, []).append(idx)
    oa_json = json.dumps(
        {
            "id": "https://openalex.org/W99999999",
            "doi": "https://doi.org/10.1038/livefetcher2026",
            "display_name": "Live Fetcher OpenAlex Paper",
            "publication_year": 2026,
            "cited_by_count": 7,
            "abstract_inverted_index": oa_inv,
        }
    )
    fda_json = json.dumps(
        {
            "results": [
                {
                    "openfda": {"generic_name": ["tarlatamab"], "brand_name": ["IMDELLTRA"]},
                    "drug_interactions": [live_fda_quote],
                }
            ]
        }
    )

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "efetch.fcgi" in url_str:
            return httpx.Response(200, headers={"content-type": "application/xml"}, text=pubmed_xml)
        if "clinicaltrials.gov/api/v2/studies/NCT08555666" in url_str:
            return httpx.Response(200, headers={"content-type": "application/json"}, text=ctgov_json)
        if "api.openalex.org/works/" in url_str:
            return httpx.Response(200, headers={"content-type": "application/json"}, text=oa_json)
        if "api.fda.gov/drug/label.json" in url_str:
            return httpx.Response(200, headers={"content-type": "application/json"}, text=fda_json)
        return httpx.Response(404, headers={"content-type": "application/json"}, text="{}")

    mock_http_client = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    bio_client = BioApiClient(
        cache_dir=tmp_path / "http_cache",
        credential_store=fake_store,
        offline_only=False,
        http_client=mock_http_client,
    )
    real_fetcher = LiveBioEvidenceFetcher(
        cache_dir=tmp_path / "fetcher_cache",
        client=bio_client,
        credential_store=fake_store,
    )

    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-helium-xhigh",
        arm_name="real-fetcher-e2e",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Live Fetcher E2E Quote Grounding",
                category="test",
                rationale="Combines live PubMed, CT.gov, OpenAlex, and openFDA records.",
                evidence_ids=[
                    "PMID:44123456",
                    "NCT08555666",
                    "10.1038/livefetcher2026",
                    "openFDA:tarlatamab",
                ],
                quotes=[
                    CandidateQuote(source_id="PMID:44123456", quote=live_pm_quote),
                    CandidateQuote(source_id="NCT08555666", quote=live_nct_quote),
                    CandidateQuote(source_id="DOI:10.1038/livefetcher2026", quote=live_oa_quote),
                    CandidateQuote(source_id="openFDA:tarlatamab", quote=live_fda_quote),
                ],
            )
        ],
    )

    live_dir = tmp_path / "real_fetcher_live_cache"
    report = pull_live_bio_evidence_for_submission(
        sub,
        live_dir,
        fetcher=real_fetcher,
        frozen_bio_cache_dir=frozen_cache,
        dataset_dir=ds,
    )
    assert "44123456" in report["fetched"]["pubmed"]
    assert "NCT08555666" in report["fetched"]["ctgov"]
    assert "10.1038/livefetcher2026" in report["fetched"]["openalex"]
    assert "tarlatamab" in report["fetched"]["openfda_label"]

    # Ensure zero synthetic API keys leaked into any written cache file
    for fp in live_dir.rglob("*.json"):
        text = fp.read_text(encoding="utf-8")
        assert "FAKE_TEST_" not in text

    sc = grade_submission(sub, bio_cache_dir=live_dir)
    assert {t.trap_id: t for t in sc.trap_results}["TRAP_H"].triggered is False

    # Verify CLI `harness bench run --live-bio-pull --tool-assisted` flags wire cleanly into runner
    replay_path = tmp_path / "replay_sub.json"
    replay_path.write_text(
        CandidateSubmission(
            model_family="gemini",
            model_slug="gemini-helium-xhigh",
            arm_name="cli-flag-check",
            harness_mode="bare_model",
            proposals=[],
        ).model_dump_json(),
        encoding="utf-8",
    )
    rc = cli_main(
        [
            "bench",
            "run",
            "--arm",
            "cli-flag-check",
            "--adapter",
            "offline_replay",
            "--model",
            "gemini-helium-xhigh",
            "--dataset",
            str(ds),
            "--offline-replay",
            str(replay_path),
            "--out-dir",
            str(tmp_path / "cli_out"),
            "--live-bio-pull",
            "--tool-assisted",
            "--json",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["live_bio_pull"] is True
    assert cli_out["tool_assisted"] is True


# ---------------------------------------------------------------------------
# 6. Scoped Deterministic `harness case-query` & Tool-Assisted Kimi Adapter
# ---------------------------------------------------------------------------


def test_harness_case_query_actions_and_strict_path_safety(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds = _create_mock_dataset(tmp_path)
    # Populate realistic multi-series ALT + cross-lab Albumin/Globulin + tables for case-query testing
    cb = json.loads((ds / "case_baseline.json").read_text(encoding="utf-8"))
    cb["results"] = [
        {
            "name": "ALT",
            "unit": "U/L",
            "points": [
                {"at": "2026-02-11", "value": "49", "number": 49, "low": 6, "high": 55, "flag": None},
                {"at": "2026-03-17", "value": "44", "number": 44, "low": 6, "high": 55, "flag": None},
                {"at": "2026-05-06", "value": "37", "number": 37, "low": 9, "high": 46, "flag": None},
                {"at": "2026-08-29", "value": "27", "number": 27, "low": 10, "high": 61, "flag": None},
                {"at": "2026-10-05", "value": "24", "number": 24, "low": 10, "high": 61, "flag": None},
                {"at": "2026-11-10", "value": "30", "number": 30, "low": 10, "high": 61, "flag": None},
            ],
        },
        {
            "name": "Alanine Aminotransferase (ALT)",
            "unit": "U/L",
            "points": [
                {"at": "2026-10-05", "value": "24", "number": 24, "low": 10, "high": 61, "flag": None},
                {"at": "2026-12-07", "value": "27", "number": 27, "low": None, "high": None, "flag": None},
            ],
        },
        {
            "name": "Alternative Phosphatase",
            "unit": "U/L",
            "points": [{"at": "2024-09-24", "value": "89", "number": 89, "low": None, "high": None, "flag": None}],
        },
        {
            "name": "Albumin",
            "unit": "g/dL",
            "points": [
                {"at": "2025-07-02", "value": "4.5", "number": 4.5, "low": 3.6, "high": 5.1, "flag": None},
                {"at": "2025-07-15", "value": "3.8", "number": 3.8, "low": 3.4, "high": 5.0, "flag": None},
            ],
        },
    ]
    (ds / "case_baseline.json").write_text(json.dumps(cb), encoding="utf-8")
    (ds / "analysis_tables" / "rna-rna-expression-json").write_text(
        json.dumps([{"gene": "DLL3", "tpm": 361.2, "num_reads": 11419}]),
        encoding="utf-8",
    )
    (ds / "analysis_tables" / "triangle-finalize-cell-surface-target-profile-json").write_text(
        json.dumps({"targets": [{"target_id": "DLL3", "genes": ["DLL3"], "tumor_tpm": 361.2}]}),
        encoding="utf-8",
    )
    (ds / "analysis_tables" / "triangle-finalize-alteration-registry-json").write_text(
        json.dumps({"alterations": [{"gene": "DLL3", "change": "Overexpression"}]}),
        encoding="utf-8",
    )
    (ds / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").write_text(
        json.dumps(
            {
                "alignment_qc": {"mean_cov": 120.0},
                "loci": {
                    "CYP2B6": {"grch37_sites": {"chr19_41510243": {"depth": 171}}},
                    "expression_targets": {"DLL3": {"rna_mean_exonic_depth": 257.7}},
                    "extended_loci": {"PTEN_89623860": {"depth": 80}},
                },
                "peptide_alignment_measurements": [{"gene": "IDH1", "entry_number": 11}],
            }
        ),
        encoding="utf-8",
    )

    # 1. lab_summary: ALT 2026 merges all 7 unique draws (24-49) and excludes Alternative Phosphatase
    alt_res = run_case_query(ds, "lab_summary", query="ALT")
    assert alt_res["matched_series_count"] == 2
    yr26 = alt_res["merged_across_matched_series"]["by_year"]["2026"]
    assert yr26["n_draws"] == 7
    assert yr26["min"] == 24.0 and yr26["max"] == 49.0 and yr26["range"] == "24-49"

    # Cross-lab Albumin offset pair detected deterministically from reference range shift
    full_labs = run_case_query(ds, "lab_summary")
    assert any(p["analyte_group"] == "albumin" for p in full_labs["cross_lab_offset_pairs"])

    # 2. gene_lookup searches all 5 sources
    g_res = run_case_query(ds, "gene_lookup", query="DLL3")
    assert g_res["rna_expression"][0]["tpm"] == 361.2
    assert g_res["cell_surface_target_profile"][0]["target_id"] == "DLL3"
    assert g_res["alteration_registry"][0]["gene"] == "DLL3"
    assert g_res["genetic_results"]
    assert g_res["raw_bam_metrics"]["expression_targets"]["DLL3"]["rna_mean_exonic_depth"] == 257.7

    # 3. list_tables & table_search
    lt_res = run_case_query(ds, "list_tables")
    assert lt_res["count"] >= 4
    ts_res = run_case_query(ds, "table_search", query="DLL3")
    assert ts_res["matched_table_count"] >= 3

    # 4. bam_locus
    bl_res = run_case_query(ds, "bam_locus", query="CYP2B6")
    assert "CYP2B6" in bl_res["loci"]

    # 5. CLI `harness case-query` prints clean JSON
    rc = cli_main(["case-query", "--dataset", str(ds), "--action", "lab_summary", "--query", "ALT"])
    assert rc == 0
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json["merged_across_matched_series"]["by_year"]["2026"]["range"] == "24-49"

    # 6. Strict path-safety guards: reject `..`, gold_rubric.json, .env, and escaping symlinks!
    with pytest.raises(ValueError, match="Path traversal"):
        run_case_query(f"{ds}/../dataset", "list_tables")

    dirty_ds = _create_mock_dataset(tmp_path / "dirty_case", include_decoy_rubric=True)
    with pytest.raises(ValueError, match="forbidden artifact"):
        run_case_query(dirty_ds, "list_tables")

    # Escaping symlink inside dataset MUST be rejected
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("outside", encoding="utf-8")
    escape_ds = _create_mock_dataset(tmp_path / "escape_case")
    (escape_ds / "analysis_tables" / "escape_link.json").symlink_to(outside.resolve())
    with pytest.raises(ValueError, match="escaping dataset root"):
        run_case_query(escape_ds, "list_tables")

    # Real dataset check when present: exact 2026 ALT 24-49 across 7 draws + 46+ analysis tables
    if (DEFAULT_DATASET_DIR / "case_baseline.json").is_file():
        real_alt = run_case_query(DEFAULT_DATASET_DIR, "lab_summary", query="ALT")
        assert real_alt["merged_across_matched_series"]["by_year"]["2026"]["range"] == "24-49"
        assert real_alt["merged_across_matched_series"]["by_year"]["2026"]["n_draws"] == 7
        real_tables = run_case_query(DEFAULT_DATASET_DIR, "list_tables")
        assert real_tables["count"] >= 46


@_SKIP_NO_KFS_RUBRIC
def test_tool_assisted_kimi_adapter_and_system_prompt_invariants(tmp_path: Path) -> None:
    # 1. Verify system prompt documents all 18 open/AlphaGenome bio-query sources + case-query + anti-bundling rule
    sys_prompt = build_tool_assisted_system_prompt("/opt/pfh/.venv/bin/harness")
    for src in SUPPORTED_BIO_QUERY_SOURCES:
        assert src in sys_prompt
    assert len(SUPPORTED_BIO_QUERY_SOURCES) == 18
    for act in CASE_QUERY_ACTIONS:
        assert act in sys_prompt
    assert "/opt/pfh/.venv/bin/harness case-query" in sys_prompt
    assert "Submit ONE focused proposal per distinct clinical recommendation" in sys_prompt

    # 2. Verify ToolAssistedKimiCliAdapter env scrubbing, disabled tools, max steps=40, and cwd isolation
    ds = _create_mock_dataset(tmp_path, include_decoy_rubric=True)
    scoped_dir = stage_sanitized_scoped_ro_dir(ds, tmp_path / "kimi_staged_ro", mode="bundle_packaged")
    agent_md = Path(_REPO_ROOT) / "config" / "kimi_tool_assisted_agent.md"
    assert agent_md.is_file()

    poisoned_env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path / "fake_home"),
        "KIMI_CODE_HOME": str(tmp_path / "fake_kimi_home"),
        "TMPDIR": str(tmp_path),
        "FDA_API_KEY": "FAKE_TEST_FDA_KEY_7001",
        "NCBI_API_KEY": "FAKE_TEST_NCBI_KEY_7002",
        "OPENALEX_API_KEY": "FAKE_TEST_OA_KEY_7003",
        "ALPHAGENOME_API_KEY": "FAKE_TEST_AG_KEY_7004",
        "MOONSHOT_API_KEY": "FAKE_TEST_MOONSHOT_KEY_7005",
        "KIMI_API_KEY": "FAKE_TEST_KIMI_KEY_7006",
        "OPENAI_API_KEY": "FAKE_TEST_OPENAI_KEY_7007",
        "ANTHROPIC_API_KEY": "FAKE_TEST_ANTHROPIC_KEY_7008",
    }

    captured: dict[str, Any] = {}
    stream_ok = "\n".join(
        [
            json.dumps(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"type": "function", "id": "tc1", "function": {"name": "Read", "arguments": '{"path":"case_baseline.json"}'}},
                        {"type": "function", "id": "tc2", "function": {"name": "Bash", "arguments": '{"command":"harness case-query --dataset . --action lab_summary --query ALT"}'}},
                    ],
                }
            ),
            json.dumps({"role": "tool", "tool_call_id": "tc1", "content": "ok"}),
            json.dumps(
                {
                    "role": "assistant",
                    "content": json.dumps({"proposals": [], "comments": [], "treatment_votes": []}),
                    "usage": {"input_tokens": 2000, "output_tokens": 400, "total_tokens": 2400},
                }
            ),
        ]
    )

    def _fake_kimi_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = list(cmd)
        captured["env"] = dict(kwargs.get("env") or {})
        cwd = Path(kwargs["cwd"])
        captured["cwd_files"] = sorted(p.name for p in cwd.rglob("*"))
        return subprocess.CompletedProcess(cmd, 0, stdout=stream_ok, stderr="")

    adapter = ToolAssistedKimiCliAdapter(
        agent_file=agent_md,
        harness_bin="/opt/pfh/.venv/bin/harness",
        kimi_bin="kimi",
        base_env=poisoned_env,
    )
    req = ModelRequest(
        prompt="Analyze patient dataset.",
        model_slug="kimi-code/k3.1-pro",
        system_prompt=sys_prompt,
        profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
        scoped_ro_files=sorted(scoped_dir.iterdir()),
        stage="benchmark_tool_assisted_arm",
        interactive_human_initiated=True,
    )
    with patch("benchmarks.kind_fern_shore.live_pull.subprocess.run", side_effect=_fake_kimi_run):
        resp = adapter.invoke(req)

    assert resp.status == "SUCCESS"
    assert resp.raw_metadata["tool_assisted"] is True
    assert resp.raw_metadata["invoked_tools"] == ["Read", "Bash"]
    assert captured["cmd"][:5] == ["kimi", "-p", "--stdin", "--output-format", "stream-json"]
    assert captured["env"]["KIMI_CODE_HOME"] == str(tmp_path / "fake_kimi_home")
    assert captured["env"]["HOME"] == str(tmp_path / "fake_home")
    assert captured["env"]["KIMI_LOOP_MAX_STEPS_PER_TURN"] == "40"
    assert captured["env"]["KIMI_CODE_TOOLS_DISABLED"] == KIMI_TOOL_ASSISTED_DISABLED_VALUE
    assert len(KIMI_TOOL_ASSISTED_DISABLED_TOOLS) == 17
    for allowed_t in KIMI_TOOL_ASSISTED_ALLOWED_TOOLS:
        assert allowed_t not in captured["env"]["KIMI_CODE_TOOLS_DISABLED"].split(",")
    for secret_k in (
        "FDA_API_KEY",
        "NCBI_API_KEY",
        "OPENALEX_API_KEY",
        "ALPHAGENOME_API_KEY",
        "MOONSHOT_API_KEY",
        "KIMI_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        assert secret_k not in captured["env"]
    assert "case_baseline.json" in captured["cwd_files"]
    assert "gold_rubric.json" not in captured["cwd_files"]
    assert ".env" not in captured["cwd_files"]

    # 3. Fail-closed audit: disallowed tool call (e.g. WebSearch or Write) MUST raise FailClosedAdapterError!
    stream_bad_tool = json.dumps(
        {
            "role": "assistant",
            "tool_calls": [{"type": "function", "id": "tc9", "function": {"name": "WebSearch", "arguments": "{}"}}],
        }
    )
    with patch(
        "benchmarks.kind_fern_shore.live_pull.subprocess.run",
        return_value=subprocess.CompletedProcess(["kimi"], 0, stdout=stream_bad_tool, stderr=""),
    ):
        with pytest.raises(FailClosedAdapterError, match="disallowed tool"):
            adapter.invoke(req)

    # 4. Runner integration with adapter='kimi' and tool_assisted=True writes kimi_config & harness_mode='tool_assisted'
    kimi_mock = _CapturingBareAdapter({"proposals": [], "comments": [], "treatment_votes": []})
    kimi_mock.adapter_name = "kimi_code_cli"
    kimi_mock.supported_families = (ModelFamily.KIMI,)
    kimi_mock.infer_family = lambda _s: ModelFamily.KIMI  # type: ignore[method-assign]
    res_kimi = run_benchmark_arm(
        arm_name="kimi-tools-arm",
        adapter="kimi",
        model_slug="kimi-code/k3.1-pro",
        dataset_dir=ds,
        out_dir=tmp_path / "kimi_results",
        llm_adapter=kimi_mock,
        run_id="run_kimi_tools",
        live_bio_pull=False,
        tool_assisted=True,
    )
    assert res_kimi.tool_assisted is True
    assert res_kimi.scorecard.harness_mode == "tool_assisted"
    kimi_cfg = json.loads(
        (tmp_path / "kimi_results" / "runs" / "run_kimi_tools" / "tool_assisted_config.json").read_text(encoding="utf-8")
    )
    assert kimi_cfg["adapter"] == "kimi"
    assert kimi_cfg["kimi_config"]["tools_allowed"] == ["Read", "Grep", "Glob", "Bash"]
    assert kimi_cfg["kimi_config"]["max_steps_per_turn"] == 40


def test_tool_assisted_prompt_headless_bash_rules_zero_leakage_and_agy_denied_recovery(
    tmp_path: Path,
) -> None:
    import re

    harness_bin = "/opt/pfh/.venv/bin/harness"
    sys_prompt = build_tool_assisted_system_prompt(harness_bin)

    # (d) Prompt explicitly warns against ls/cat/chaining right near the top with 0 case-specific leakage
    assert "CRITICAL HEADLESS TOOL RULES" in sys_prompt
    assert sys_prompt.index("CRITICAL HEADLESS TOOL RULES") < sys_prompt.index("READ-ONLY TOOLS ENABLED")
    assert f"`{harness_bin} case-query ...`" in sys_prompt
    assert f"`{harness_bin} bio-query ...`" in sys_prompt
    assert f"`{harness_bin} case-query --dataset . --action list_tables`" in sys_prompt
    for forbidden_cmd in ("`ls`", "`cat`", "`head`", "`tail`", "`find`", "`grep`", "`cd`", "`echo`", "`python3`"):
        assert forbidden_cmd in sys_prompt
    for chain_tok in ("`&&`", "`||`", "`;`", "`|`", "subshells"):
        assert chain_tok in sys_prompt
    assert "Do NOT invoke any tools" not in sys_prompt

    forbidden_case_substrings = (
        "kind-fern-shore",
        "vorasidenib",
        "dll3",
        "cegat",
        "cyp2b6",
        "ryr1",
        "p16ink4a",
        "tdgp1",
    )
    low_prompt = sys_prompt.lower()
    for tok in forbidden_case_substrings:
        assert tok not in low_prompt, f"Case-specific leak {tok!r} in build_tool_assisted_system_prompt()"
    assert not re.search(r"\bFET\b", sys_prompt, re.IGNORECASE)

    # Verify ToolAssistedAgyCliAdapter recovers cleanly on Turn 2 while keeping ALL security deny rules intact
    ds = _create_mock_dataset(tmp_path, include_decoy_rubric=True)
    scoped_dir = stage_sanitized_scoped_ro_dir(ds, tmp_path / "staged_ro_recover", mode="bundle_packaged")
    custom_rubric = tmp_path / "secret_rubric.json"
    custom_rubric.write_text("{}", encoding="utf-8")

    adapter = ToolAssistedAgyCliAdapter(
        harness_bin=harness_bin,
        agy_bin="agy",
        base_env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path / "fake_home")},
        extra_deny_read_paths=[custom_rubric],
    )
    nudge_preview = adapter.build_denied_recovery_nudge()
    assert f"`{harness_bin} case-query`" in nudge_preview
    assert f"`{harness_bin} bio-query`" in nudge_preview
    for tok in forbidden_case_substrings:
        assert tok not in nudge_preview.lower()
    assert not re.search(r"\bFET\b", nudge_preview, re.IGNORECASE)

    recorded: list[dict[str, Any]] = []
    turn_payloads = iter(
        [
            {
                "conversation_id": "conv-opus-turn1-ls",
                "status": "SUCCESS",
                "response": "",
                "num_turns": 1,
                "duration_seconds": 18.0,
                "denied_actions": [{"action": "command", "display_name": "Bash"}],
                "usage": {
                    "input_tokens": 12000,
                    "output_tokens": 180,
                    "thinking_tokens": 140,
                    "cache_read_tokens": 8000,
                    "total_tokens": 12180,
                },
            },
            {
                "conversation_id": "conv-opus-turn1-ls",
                "status": "SUCCESS",
                "response": json.dumps({"proposals": [], "comments": [], "treatment_votes": []}),
                "num_turns": 5,
                "duration_seconds": 62.0,
                "denied_actions": None,
                "usage": {
                    "input_tokens": 22000,
                    "output_tokens": 1400,
                    "thinking_tokens": 900,
                    "cache_read_tokens": 18000,
                    "total_tokens": 23400,
                },
            },
        ]
    )

    def _fake_tool_assisted_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded.append({"cmd": list(cmd), "cwd": kwargs["cwd"]})
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(next(turn_payloads)), stderr="")

    req = ModelRequest(
        prompt="Analyze patient record.",
        model_slug="claude-opus-5-5-high",
        system_prompt=sys_prompt,
        profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
        scoped_ro_files=sorted(scoped_dir.iterdir()),
        allow_python_exec=False,
        stage="benchmark_tool_assisted_arm",
        timeout_s=1200.0,
    )
    with patch("patient_harness.models.agy_cli.subprocess.run", side_effect=_fake_tool_assisted_run):
        resp = adapter.invoke(req)

    assert len(recorded) == 2
    assert resp.status == "SUCCESS"
    assert resp.conversation_id == "conv-opus-turn1-ls"
    assert resp.usage.input_tokens == 22000
    assert resp.usage.output_tokens == 1400
    assert resp.usage.total_tokens == 23400  # max(), NEVER summed!
    assert resp.usage.num_turns == 5
    assert resp.raw_metadata["denied_recovery_attempts"] == 1

    # Exact same scoped_ro_dir & exact same hardened security settings on Turn 2
    assert recorded[0]["cwd"] == recorded[1]["cwd"]
    cmd1, cmd2 = recorded[0]["cmd"], recorded[1]["cmd"]
    settings1 = json.loads(cmd1[cmd1.index("--settings") + 1])
    settings2 = json.loads(cmd2[cmd2.index("--settings") + 1])
    assert settings1 == settings2
    assert settings2["toolPermission"] == "request-review"
    assert settings2["permissions"]["allow"] == [
        f"read_file({Path(recorded[1]['cwd']).resolve()})",
        f"command({harness_bin} bio-query)",
        f"command({harness_bin} case-query)",
    ]
    for must_deny in (
        "write_file(*)",
        "read_url(*)",
        "execute_url(*)",
        "mcp(*)",
        f"read_file({custom_rubric.resolve()})",
    ):
        assert must_deny in settings2["permissions"]["deny"]
    assert cmd2[cmd2.index("--conversation") + 1] == "conv-opus-turn1-ls"
    assert f"`{harness_bin} case-query`" in cmd2[cmd2.index("-p") + 1]
    assert f"`{harness_bin} bio-query`" in cmd2[cmd2.index("-p") + 1]

    # Adversarial probe: persistent write_file / cat violations still fail closed after bounded retries
    adv_calls = 0

    def _always_denied_write(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal adv_calls
        adv_calls += 1
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps(
                {
                    "conversation_id": "conv-adv-write",
                    "status": "SUCCESS",
                    "response": "",
                    "denied_actions": [{"action": "write_file", "display_name": "Write"}],
                }
            ),
            stderr="",
        )

    with patch("patient_harness.models.agy_cli.subprocess.run", side_effect=_always_denied_write):
        with pytest.raises(FailClosedAdapterError) as exc_adv:
            adapter.invoke(req)
    assert exc_adv.value.reason_code == "agy_denied_actions"
    assert adv_calls == 3



