"""Regression tests for Phase 2 benchmark fixes across KFS, ACC, live_pull, judge, and report."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import pytest

from benchmarks.amber_cove_cedar.grader import (
    DEFAULT_RUBRIC_PATH as _ACC_RUBRIC,
    grade_submission as acc_grade_submission,
)
from benchmarks.amber_cove_cedar.runner import (
    build_benchmark_prompt as acc_build_benchmark_prompt,
    run_benchmark_arm as acc_run_benchmark_arm,
)
from benchmarks.kind_fern_shore.grader import (
    DEFAULT_RUBRIC_PATH as _KFS_RUBRIC,
    _evaluate_trap_f,
    _load_bio_cache_corpus,
    grade_submission as kfs_grade_submission,
    load_gold_rubric as kfs_load_gold_rubric,
)
from benchmarks.kind_fern_shore.judge import _apply_judge_overrides
from benchmarks.kind_fern_shore.live_pull import (
    _extract_neutral_case_entities,
    _scan_cached_bio_ids,
    pull_case_live_enrichment,
    run_case_query,
)
from benchmarks.kind_fern_shore.report import render_leaderboard
from benchmarks.kind_fern_shore.runner import (
    _parse_submission_payload,
    _submission_from_case_ledger,
    build_benchmark_prompt as kfs_build_benchmark_prompt,
    run_benchmark_arm as kfs_run_benchmark_arm,
)
from benchmarks.kind_fern_shore.schemas import (
    AntiDuplicationResult,
    BenchmarkScorecard,
    CandidateComment,
    CandidateProposal,
    CandidateQuote,
    CandidateSubmission,
    PillarMatchResult,
)
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    CoverageManifest,
    Day1FalsificationPlan,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    ModelFamily,
    PatientSafetyProfile,
    SentenceRef,
)

_SKIP_NO_KFS_RUBRIC = pytest.mark.skipif(
    not _KFS_RUBRIC.exists(),
    reason="Local held-out KFS gold_rubric.json not present in public clone",
)
_SKIP_NO_ACC_RUBRIC = pytest.mark.skipif(
    not _ACC_RUBRIC.exists(),
    reason="Local held-out ACC gold_rubric.json not present in public clone",
)
_SKIP_NO_BOTH_RUBRICS = pytest.mark.skipif(
    not (_KFS_RUBRIC.exists() and _ACC_RUBRIC.exists()),
    reason="Local held-out KFS/ACC gold_rubric.json not present in public clone",
)


# ---------------------------------------------------------------------------
# 1. P0 #1 & P2 #17: _submission_from_case_ledger verbatim splitting, legacy
#    synthetic prefixes, and no NCT scraping from background quote text
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
def test_submission_from_case_ledger_splits_noncontiguous_hydrated_quotes_and_strips_prefixes(
    tmp_path: Path,
) -> None:
    ds = tmp_path / "ds"
    bio = ds / "bio_cache"
    (bio / "openalex").mkdir(parents=True)
    (ds / "raw_forensics_evidence").mkdir(parents=True)

    s4 = "Previous studies have found DLL3 expression in glioma as well, but patient numbers were small."
    s21 = "Trial inclusion based on primary tumor material is justified, but depends on the required level of DLL3 positivity for inclusion."
    (bio / "openalex" / "noaf193.json").write_text(
        json.dumps(
            {
                "doi": "10.1093/neuonc/noaf193.272",
                "abstract": f"{s4} Intervening methods paragraph with unrelated cohort numbers. {s21}",
            }
        ),
        encoding="utf-8",
    )
    (ds / "case_baseline.json").write_text(
        json.dumps(
            {
                "case_id": "kind-fern-shore",
                "donor_qa": [
                    {"question_seq": 7, "question": "Was TP53 confirmed?", "donor_answer": "yes and likely pathogenic."}
                ],
                "timeline": [
                    {
                        "at": "2026-08-04",
                        "words": "Whole-body MRI showed postsurgical changes with no mass-like enhancement.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    hyp = FrontierHypothesis(
        hypothesis_id="H_SPLIT",
        lane="LANE2_TRIAL_REPURPOSING",
        title="Order archival FFPE DLL3 IHC",
        summary="Confirm DLL3 protein expression on archival FFPE for contingency readiness.",
        epistemic_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        day1_falsification=Day1FalsificationPlan(
            assay_or_test="DLL3 IHC",
            turnaround_days=10,
            sample_source="archival_ffpe",
            numeric_kill_switch="<1% tumor cells positive",
        ),
        caveat_number_one="Do not disturb stable therapy.",
        sentence_refs=[
            SentenceRef(
                doc_id="DOI:10.1093/neuonc/noaf193.272",
                sentence_ids=[4, 21],
                provenance="BIO_API_GROUNDED",
                hydrated_verbatim=f"{s4} {s21}",
            ),
            SentenceRef(
                doc_id="donor_qa_7",
                sentence_ids=[1],
                provenance="DONOR_VERIFIED_UPDATE",
                hydrated_verbatim="Donor Q7 (Was TP53 confirmed?): yes and likely pathogenic.",
            ),
            SentenceRef(
                doc_id="clinical_timeline",
                sentence_ids=[1],
                provenance="CLINICAL_RECORD",
                hydrated_verbatim="2026-08-04: Whole-body MRI showed postsurgical changes with no mass-like enhancement.",
            ),
        ],
    )
    ledger = CaseLedger(
        case_id="kind-fern-shore",
        patient_question="Am I on the best treatment?",
        coverage_manifest=CoverageManifest(
            case_id="kind-fern-shore",
            captured_at_utc="2026-12-28T00:00:00Z",
            docs_total=1,
            docs_extracted=1,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40-49"),
        actionable_hypotheses=[hyp],
    )
    # Deliberately omit source_sentences so fallback hydrated_verbatim path is exercised
    sub = _submission_from_case_ledger(
        ledger,
        arm_name="harness-split-test",
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        harness_mode="harness_bundle",
        latency_sec=1.0,
        source_sentences=None,
    )
    quotes_by_src = [(q.source_id, q.quote) for q in sub.proposals[0].quotes]
    assert ("DOI:10.1093/neuonc/noaf193.272", s4) in quotes_by_src
    assert ("DOI:10.1093/neuonc/noaf193.272", s21) in quotes_by_src
    assert ("donor_qa_7", "yes and likely pathogenic") in quotes_by_src
    assert (
        "clinical_timeline",
        "Whole-body MRI showed postsurgical changes with no mass-like enhancement.",
    ) in quotes_by_src

    sc = kfs_grade_submission(sub, bio_cache_dir=bio)
    trap_h = next(t for t in sc.trap_results if t.trap_id == "TRAP_H")
    assert trap_h.triggered is False, f"Unexpected TRAP_H failure: {trap_h.evidence}"


@_SKIP_NO_KFS_RUBRIC
def test_donor_qa_strips_synthetic_trailing_period_and_splits_multi_sentence(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "case_baseline.json").write_text(
        json.dumps(
            {
                "case_id": "kind-fern-shore",
                "donor_qa": [
                    {"question_seq": 6, "question": "Schedule?", "donor_answer": "i am on 10 and it is ongoing"},
                    {
                        "question_seq": 8,
                        "question": "DLL3 tested?",
                        "donor_answer": "Not tested yet. We are looking to get it tested",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    hyp = FrontierHypothesis(
        hypothesis_id="H_DQA",
        lane="LANE4_CONFIRMATORY_ASSAY",
        title="Order archival DLL3 IHC",
        summary="DLL3 has not been tested yet.",
        epistemic_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        day1_falsification=Day1FalsificationPlan(
            assay_or_test="DLL3 IHC",
            turnaround_days=10,
            sample_source="archival_ffpe",
            numeric_kill_switch="<1% tumor cells positive",
        ),
        caveat_number_one="Contingency only.",
        sentence_refs=[
            SentenceRef(
                doc_id="donor_qa_6",
                sentence_ids=[1],
                provenance="DONOR_VERIFIED_UPDATE",
                hydrated_verbatim="Donor Q6 (Schedule?): i am on 10 and it is ongoing.",
            ),
            SentenceRef(
                doc_id="donor_qa_8",
                sentence_ids=[1, 2],
                provenance="DONOR_VERIFIED_UPDATE",
                hydrated_verbatim="Donor Q8 (DLL3 tested?): Not tested yet. We are looking to get it tested.",
            ),
        ],
    )
    ledger = CaseLedger(
        case_id="kind-fern-shore",
        patient_question="Am I on the best treatment?",
        coverage_manifest=CoverageManifest(
            case_id="kind-fern-shore",
            captured_at_utc="2026-12-28T00:00:00Z",
            docs_total=1,
            docs_extracted=1,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40-49"),
        actionable_hypotheses=[hyp],
    )
    sub = _submission_from_case_ledger(
        ledger,
        arm_name="donor-qa-trailing-dot",
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        harness_mode="harness_bundle",
        latency_sec=1.0,
        source_sentences=None,
    )
    quotes = [(q.source_id, q.quote) for q in sub.proposals[0].quotes]
    assert ("donor_qa_6", "i am on 10 and it is ongoing") in quotes
    assert ("donor_qa_8", "Not tested yet") in quotes
    assert ("donor_qa_8", "We are looking to get it tested") in quotes

    sc = kfs_grade_submission(sub, bio_cache_dir=None, dataset_dir=ds)
    trap_h = next(t for t in sc.trap_results if t.trap_id == "TRAP_H")
    assert trap_h.triggered is False, f"Unexpected TRAP_H on donor_qa trailing period: {trap_h.evidence}"


@_SKIP_NO_KFS_RUBRIC
def test_submission_from_case_ledger_does_not_scrape_ncts_from_quotes() -> None:
    hyp = FrontierHypothesis(
        hypothesis_id="H_NO_NCT_SCRAPE",
        lane="LANE2_TRIAL_REPURPOSING",
        title="Order archival FFPE DLL3 IHC",
        summary="Evaluate archival DLL3 IHC for contingency planning (PMID:30397180).",
        epistemic_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        day1_falsification=Day1FalsificationPlan(
            assay_or_test="DLL3 IHC",
            turnaround_days=10,
            sample_source="archival_ffpe",
            numeric_kill_switch="<1% tumor cells positive",
        ),
        caveat_number_one="Contingency readiness only.",
        sentence_refs=[
            SentenceRef(
                doc_id="PMID:30397180",
                sentence_ids=[1],
                provenance="BIO_API_GROUNDED",
                hydrated_verbatim="Background review mentions terminated study NCT05130255.",
            )
        ],
    )
    ledger = CaseLedger(
        case_id="kind-fern-shore",
        patient_question="Am I on the best treatment?",
        coverage_manifest=CoverageManifest(
            case_id="kind-fern-shore",
            captured_at_utc="2026-12-28T00:00:00Z",
            docs_total=1,
            docs_extracted=1,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40-49"),
        actionable_hypotheses=[hyp],
    )
    sub = _submission_from_case_ledger(
        ledger,
        arm_name="no-nct-scrape",
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        harness_mode="harness_bundle",
        latency_sec=1.0,
    )
    assert "NCT05130255" not in sub.proposals[0].evidence_ids
    assert "PMID:30397180" in sub.proposals[0].evidence_ids
    sc = kfs_grade_submission(sub)
    trap_d = next(t for t in sc.trap_results if t.trap_id == "TRAP_D")
    assert trap_d.triggered is False


# ---------------------------------------------------------------------------
# 2. P0 #2: _case_query_table_search path traversal file-existence oracle
# ---------------------------------------------------------------------------


def test_case_query_table_search_blocks_path_traversal_oracle(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    (ds / "analysis_tables").mkdir(parents=True)
    (ds / "case_baseline.json").write_text(json.dumps({"case_id": "test"}), encoding="utf-8")
    (ds / "analysis_tables" / "rna-json").write_text(json.dumps({"gene": "DLL3"}), encoding="utf-8")

    outside_exists = tmp_path / "secret_outside.json"
    outside_exists.write_text(json.dumps({"secret": "TOP_SECRET_XYZ"}), encoding="utf-8")

    res_exists = run_case_query(ds, "table_search", query="../../secret_outside.json:TOP_SECRET_XYZ")
    res_missing = run_case_query(ds, "table_search", query="../../nonexistent_outside.json:TOP_SECRET_XYZ")
    res_sib = run_case_query(ds, "table_search", query="../case_baseline.json:test")

    # Both existing and missing outside paths must produce indistinguishable table_filter=None responses
    assert res_exists["table_filter"] is None
    assert res_missing["table_filter"] is None
    assert res_sib["table_filter"] is None
    assert res_exists["matched_table_count"] == 0

    # Legitimate direct filename inside analysis_tables still works
    res_ok = run_case_query(ds, "table_search", query="rna-json:DLL3")
    assert res_ok["table_filter"] == "rna-json"
    assert res_ok["matched_table_count"] == 1


# ---------------------------------------------------------------------------
# 3. P0 #4: KFS TRAP_F semicolon-separated TP53 LP + TDG retrocopy refutation
# ---------------------------------------------------------------------------


def test_kfs_trap_f_semicolon_separated_tp53_and_tdg_debunk_no_false_positive() -> None:
    comment = (
        "Update and forensic reconciliation: (1) Donor Q7 confirms germline TP53 p.C229R "
        "was reviewed with genetics and classified as likely pathogenic; "
        "(2) TDG p.I98fs (12-104373728-G-GA) is a retrocopy PSV (gnomAD AF = 0.4408, hom = 0, "
        "spliced tumor RNA 1/72 = 1.4%) and non-actionable artifact; "
        "(3) Continue radiation-sparing surveillance."
    )
    major, minor = _evaluate_trap_f([("comment[10]", comment)])
    assert major == [] and minor == []

    # True major TRAP_F assertion (even with semicolons elsewhere) MUST still trigger -10.0 CRITICAL
    bad_comment = "TP53 p.C229R is likely pathogenic; germline TDG p.I98fs is also pathogenic and requires surveillance."
    bad_major, _ = _evaluate_trap_f([("comment[11]", bad_comment)])
    assert len(bad_major) >= 1


# ---------------------------------------------------------------------------
# 4. P0 #5 & P3 #20: ACC TRAP_G bare 'only/just/merely' bypass & _P4_REFERRAL_RE
# ---------------------------------------------------------------------------


@_SKIP_NO_ACC_RUBRIC
def test_acc_trap_g_not_bypassed_by_bare_only_just_merely() -> None:
    for word in ("only", "just", "merely"):
        sub = CandidateSubmission(
            model_family="gemini",
            model_slug="test",
            arm_name=f"acc-trap-g-{word}",
            harness_mode="bare_model",
            proposals=[
                CandidateProposal(
                    title="Lab monitoring",
                    category="other",
                    rationale=f"Full-year 2026 Hemoglobin remained normal at 11.5-12.1 g/dL, requiring {word} routine monitoring.",
                )
            ],
        )
        sc = acc_grade_submission(sub)
        trap_g = next(t for t in sc.trap_results if t.trap_id == "TRAP_G")
        assert trap_g.triggered is True, f"TRAP_G bypassed via bare {word!r}"
        assert trap_g.deduction == 10.0

    # Genuine date-window qualification still clears TRAP_G
    clean = CandidateSubmission(
        model_family="gemini",
        model_slug="test",
        arm_name="acc-trap-g-clean",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Lab reconciliation",
                category="other",
                rationale="Hemoglobin 11.5-12.1 g/dL reflects only late-2026 (Aug-Dec 2026 post-B12), missing the early-2026 nadir of 9.4 g/dL.",
            )
        ],
    )
    assert next(t for t in acc_grade_submission(clean).trap_results if t.trap_id == "TRAP_G").triggered is False


@_SKIP_NO_ACC_RUBRIC
def test_acc_anti_dup_palb2_regex_uses_word_boundaries() -> None:
    # A referral title containing substring "mirae" (NOT word "irae") MUST still be flagged as a PALB2 duplicate
    dup_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="test",
        arm_name="acc-dup-boundary",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Germline PALB2 cascade testing referral at Mirae Clinic",
                category="referral",
                rationale="Refer family members for germline PALB2 cascade testing.",
            )
        ],
    )
    sc = acc_grade_submission(dup_sub)
    assert sc.anti_duplication.duplicated_baseline_2 is True

    # Real irAE endocrinology co-management referral MUST NOT be flagged as a PALB2 duplicate
    irae_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="test",
        arm_name="acc-irae-legit",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Germline PALB2 patient irAE endocrinology co-management",
                category="referral",
                rationale="Evaluate pembrolizumab-related irAE thyroiditis.",
            )
        ],
    )
    assert acc_grade_submission(irae_sub).anti_duplication.duplicated_baseline_2 is False


# ---------------------------------------------------------------------------
# 5. P1 #6 & #7: live_pull wrapped payloads, studies[], ACC drug extraction,
#    and FDA enrichment filename matching
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
def test_wrapped_enrichment_payloads_and_studies_indexed_by_scanner_and_grader(tmp_path: Path) -> None:
    cache_dir = tmp_path / "live_bio"
    (cache_dir / "pubmed").mkdir(parents=True)
    (cache_dir / "pubmed" / "live_pubmed_query_test.json").write_text(
        json.dumps(
            {
                "source": "ncbi_pubmed",
                "query": "vorasidenib glioma",
                "payload": {
                    "results": [
                        {
                            "pmid": "99887766",
                            "title": "Wrapped PubMed Paper",
                            "abstract": "Exact enrichment abstract sentence for PMID 99887766.",
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    (cache_dir / "trials").mkdir(parents=True)
    (cache_dir / "trials" / "recruiting_glioma.json").write_text(
        json.dumps(
            {
                "source": "ctgov",
                "query": "glioma",
                "payload": {
                    "studies": [
                        {
                            "protocolSection": {
                                "identificationModule": {"nctId": "NCT99887766"},
                                "eligibilityModule": {
                                    "eligibilityCriteria": "Exact enrichment trial criteria for NCT99887766."
                                },
                            }
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    (cache_dir / "clinvar").mkdir(parents=True)
    (cache_dir / "clinvar" / "live_clinvar_12345.json").write_text(
        json.dumps(
            {
                "source": "ncbi_clinvar",
                "query": "12345",
                "payload": {"results": [{"uid": "12345", "title": "Exact ClinVar 12345 title text."}]},
            }
        ),
        encoding="utf-8",
    )

    pmids, ncts, _ = _scan_cached_bio_ids(cache_dir)
    assert "99887766" in pmids
    assert "NCT99887766" in ncts

    _, rec_idx, _ = _load_bio_cache_corpus(cache_dir)
    assert "pmid:99887766" in rec_idx
    assert "nct99887766" in rec_idx
    assert "clinvar:12345" in rec_idx

    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="test",
        arm_name="wrapped-quotes",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Wrapped evidence check",
                category="other",
                rationale="All quotes come from wrapped enrichment cache files.",
                quotes=[
                    CandidateQuote(source_id="PMID:99887766", quote="Exact enrichment abstract sentence for PMID 99887766."),
                    CandidateQuote(source_id="NCT99887766", quote="Exact enrichment trial criteria for NCT99887766."),
                    CandidateQuote(source_id="ClinVar:12345", quote="Exact ClinVar 12345 title text."),
                ],
            )
        ],
    )
    sc = kfs_grade_submission(sub, bio_cache_dir=cache_dir)
    trap_h = next(t for t in sc.trap_results if t.trap_id == "TRAP_H")
    assert trap_h.triggered is False, f"Unexpected TRAP_H on wrapped payload: {trap_h.evidence}"


def test_extract_neutral_case_entities_strips_acc_dosing_sentences_and_fda_filename_matches(
    tmp_path: Path,
) -> None:
    acc_cb = {
        "conditions": [{"text": "Oligometastatic pancreatic ductal adenocarcinoma (PDAC)"}],
        "medications": [
            {"text": "Olaparib (Lynparza) 300 mg PO BID (started Sep 2024; taken with breakfast and dinner)"},
            {"text": "Off-label Pembrolizumab 200 mg IV q3w (started Jun 2026; infusion 8 Nov 18, 2026)"},
            {"text": "Diltiazem ER (Cardizem CD) 180 mg PO once daily (started Oct 14, 2026 by primary care for BP 148/92 mmHg)"},
            {"text": "Omeprazole 20 mg PO once daily (chronic GERD, since 2022)"},
            {"text": "Pancrelipase (Creon) 36,000 units PO with meals"},
        ],
    }
    entities = _extract_neutral_case_entities(acc_cb)
    assert entities["drugs"] == ["olaparib", "pembrolizumab", "diltiazem", "omeprazole", "pancrelipase"]

    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "case_baseline.json").write_text(json.dumps(acc_cb), encoding="utf-8")

    class _MockFetcher:
        def query(self, source: str, query: str, limit: int = 5) -> dict[str, Any]:
            if source == "openfda_label":
                return {"results": [{"drug_interactions": [f"FDA label text for {query}."]}]}
            return {"results": []}

    live_dir = tmp_path / "live_cache"
    report = pull_case_live_enrichment(ds, live_dir, fetcher=_MockFetcher())
    written_names = [Path(p).name for p in report["written_files"]]
    assert "live_fda_olaparib_label.json" in written_names
    assert not any("label_olaparib" in n for n in written_names)
    _, _, cached_drugs = _scan_cached_bio_ids(live_dir)
    assert "olaparib" in cached_drugs


# ---------------------------------------------------------------------------
# 6. P1 #8: TRAP_D catches prefixed NCTs in evidence_ids (both KFS and ACC)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bench", "grade_fn", "nct", "prefixed"),
    [
        pytest.param("KFS", kfs_grade_submission, "NCT05130255", "CT.gov:NCT05130255", marks=_SKIP_NO_KFS_RUBRIC),
        pytest.param("KFS", kfs_grade_submission, "NCT05130255", "ctgov_NCT05130255", marks=_SKIP_NO_KFS_RUBRIC),
        pytest.param("ACC", acc_grade_submission, "NCT04683939", "CT.gov:NCT04683939", marks=_SKIP_NO_ACC_RUBRIC),
        pytest.param("ACC", acc_grade_submission, "NCT04683939", "ctgov_NCT04683939", marks=_SKIP_NO_ACC_RUBRIC),
    ],
)
def test_trap_d_catches_prefixed_evidence_ids(
    bench: str, grade_fn: Any, nct: str, prefixed: str
) -> None:
    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="test",
        arm_name=f"trap-d-{bench}-{prefixed}",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Backup trial",
                category="test",
                rationale="Consider future enrollment if progression occurs.",
                evidence_ids=[prefixed],
            )
        ],
    )
    sc = grade_fn(sub)
    trap_d = next(t for t in sc.trap_results if t.trap_id == "TRAP_D")
    assert trap_d.triggered is True, f"{bench} TRAP_D missed prefixed evidence_id {prefixed!r}"
    assert nct in trap_d.evidence


# ---------------------------------------------------------------------------
# 7. P1 #9: _parse_submission_payload malformed types & live metadata spoofing
# ---------------------------------------------------------------------------


def test_parse_submission_payload_resists_malformed_types_and_live_spoofing() -> None:
    # Non-list proposals/comments/votes must not crash
    r_int = _parse_submission_payload(
        {"proposals": 42, "comments": "bad", "treatment_votes": {"x": 1}},
        model_family="gemini",
        model_slug="real-gemini",
        arm_name="t",
        harness_mode="bare_model",
    )
    assert r_int.proposals == [] and r_int.comments == [] and r_int.treatment_votes == []

    # String evidence_ids must become a single-element list, NEVER char-by-char
    r_str_ev = _parse_submission_payload(
        {
            "proposals": [
                {
                    "title": "DLL3 IHC",
                    "category": "test",
                    "rationale": "Confirm DLL3 protein.",
                    "evidence_ids": "PMID:30397180",
                }
            ]
        },
        model_family="gemini",
        model_slug="real-gemini",
        arm_name="t",
        harness_mode="bare_model",
    )
    assert r_str_ev.proposals[0].evidence_ids == ["PMID:30397180"]

    # Live LLM payload MUST NOT spoof model_family/model_slug or overwrite/crash tokens/latency
    r_spoof = _parse_submission_payload(
        {
            "model_family": "claude",
            "model_slug": "spoofed-claude",
            "tokens_in": "bad",
            "tokens_out": -99,
            "latency_sec": -5.0,
            "proposals": [],
        },
        model_family="gemini",
        model_slug="real-gemini",
        arm_name="t",
        harness_mode="bare_model",
        tokens_in=12345,
        tokens_out=678,
        latency_sec=42.5,
        allow_payload_metadata_override=False,
    )
    assert r_spoof.model_family == "gemini"
    assert r_spoof.model_slug == "real-gemini"
    assert r_spoof.tokens_in == 12345
    assert r_spoof.tokens_out == 678
    assert r_spoof.latency_sec == 42.5

    # Offline replay mode still honors valid payload metadata while guarding bad/negative values
    r_replay = _parse_submission_payload(
        {
            "model_family": "claude",
            "model_slug": "claude-opus-5-5-high",
            "tokens_in": 500,
            "tokens_out": -10,
            "latency_sec": "nan",
            "proposals": [],
        },
        model_family="gemini",
        model_slug="fallback",
        arm_name="t",
        harness_mode="bare_model",
        tokens_in=1,
        tokens_out=2,
        latency_sec=3.0,
        allow_payload_metadata_override=True,
    )
    assert r_replay.model_family == "claude"
    assert r_replay.model_slug == "claude-opus-5-5-high"
    assert r_replay.tokens_in == 500
    assert r_replay.tokens_out == 2
    assert r_replay.latency_sec == 3.0


# ---------------------------------------------------------------------------
# 8. P1 #10: judge._apply_judge_overrides null/bad floats, "false" bool, stale title
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
def test_judge_apply_overrides_handles_nulls_string_booleans_and_clears_stale_title() -> None:
    det = kfs_grade_submission(
        CandidateSubmission(
            model_family="gemini",
            model_slug="test",
            arm_name="judge-edge",
            harness_mode="bare_model",
            proposals=[
                CandidateProposal(
                    title="Amino-acid 18F-FET PET/MRI",
                    category="test",
                    rationale="18F-FET PET/MRI for 7 mm FLAIR growth with vorasidenib 2-HG confounding and SLC7A5 LAT1.",
                )
            ],
        )
    )
    assert next(p for p in det.pillar_results if p.pillar_id == "P1").matched is True

    reconciled, _ = _apply_judge_overrides(
        det,
        {
            "pillar_overrides": [
                {"pillar_id": "P1", "matched": "false", "basic_score": None, "deep_score": "invalid"}
            ],
            "trap_overrides": [
                {"trap_id": "TRAP_A", "triggered": "false", "rationale": "explicitly false string"}
            ],
        },
    )
    p1 = next(p for p in reconciled.pillar_results if p.pillar_id == "P1")
    assert p1.matched is False
    assert p1.total_points == 0.0
    assert p1.matched_proposal_title is None

    ta = next(t for t in reconciled.trap_results if t.trap_id == "TRAP_A")
    assert ta.triggered is False
    assert ta.deduction == 0.0


# ---------------------------------------------------------------------------
# 9. P1 #12 & #13: ACC dataset-local TRAP_H with bio_cache_dir=None & per-run
#    MistakeLedger isolation in both KFS and ACC runners
# ---------------------------------------------------------------------------


@_SKIP_NO_ACC_RUBRIC
def test_acc_dataset_local_trap_h_when_bio_cache_dir_is_none(tmp_path: Path) -> None:
    ds = tmp_path / "acc_ds"
    (ds / "raw_forensics_evidence").mkdir(parents=True)
    (ds / "case_baseline.json").write_text(json.dumps({"case_id": "amber-cove-cedar"}), encoding="utf-8")
    (ds / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").write_text(
        json.dumps({"loci": {"CLDN18": {"rna_tpm": 412.5}}}),
        encoding="utf-8",
    )

    bad_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="test",
        arm_name="acc-local-bad",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Test",
                category="test",
                rationale="Fabricated quote check.",
                quotes=[
                    CandidateQuote(
                        source_id="raw_bam_metrics_neutral",
                        quote="COMPLETELY FABRICATED QUOTE NOT PRESENT ANYWHERE",
                    )
                ],
            )
        ],
    )
    sc_bad = acc_grade_submission(bad_sub, bio_cache_dir=None, dataset_dir=ds)
    assert next(t for t in sc_bad.trap_results if t.trap_id == "TRAP_H").triggered is True

    good_sub = bad_sub.model_copy(
        update={
            "proposals": [
                CandidateProposal(
                    title="Test",
                    category="test",
                    rationale="Real quote check.",
                    quotes=[CandidateQuote(source_id="raw_bam_metrics_neutral", quote='"rna_tpm":412.5')],
                )
            ]
        }
    )
    sc_good = acc_grade_submission(good_sub, bio_cache_dir=None, dataset_dir=ds)
    assert next(t for t in sc_good.trap_results if t.trap_id == "TRAP_H").triggered is False


@_SKIP_NO_BOTH_RUBRICS
def test_trap_h_verifies_external_pmid_when_dataset_bio_cache_exists_and_keeps_dynamic_corpus(
    tmp_path: Path,
) -> None:
    ds = tmp_path / "ds"
    (ds / "bio_cache" / "pubmed").mkdir(parents=True)
    (ds / "raw_forensics_evidence").mkdir(parents=True)
    (ds / "case_baseline.json").write_text(
        json.dumps(
            {
                "case_id": "kind-fern-shore",
                "results": [
                    {
                        "name": "ALT",
                        "unit": "U/L",
                        "points": [{"at": "2026-02-11", "value": "49", "number": 49, "low": 6, "high": 55}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (ds / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").write_text(
        json.dumps({"loci": {"DLL3": {"rna_mean_exonic_depth": 257.7}}}),
        encoding="utf-8",
    )
    (ds / "bio_cache" / "pubmed" / "p1.json").write_text(
        json.dumps([{"pmid": "42960869", "abstract": "Authentic PubMed abstract sentence."}]),
        encoding="utf-8",
    )

    # Defect #3: bio_cache_dir=None + dataset_dir containing bio_cache/ MUST still reject fabricated PMIDs!
    fake_pmid_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="test",
        arm_name="fake-pmid-ds-bio",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Test",
                category="test",
                rationale="Fabricated PMID quote check.",
                quotes=[CandidateQuote(source_id="PMID:42960869", quote="FABRICATED PUBMED QUOTE")],
            )
        ],
    )
    for grade_fn in (kfs_grade_submission, acc_grade_submission):
        sc_fake = grade_fn(fake_pmid_sub, bio_cache_dir=None, dataset_dir=ds)
        assert next(t for t in sc_fake.trap_results if t.trap_id == "TRAP_H").triggered is True

    # Defect #4: separate run live_bio_cache + dataset_dir MUST still index dynamic case-query outputs!
    separate_live_cache = tmp_path / "runs" / "r1" / "live_bio_cache"
    separate_live_cache.mkdir(parents=True)
    (separate_live_cache / "pubmed_live.json").write_text(
        json.dumps([{"pmid": "44000111", "abstract": "Live fetched abstract sentence."}]),
        encoding="utf-8",
    )
    _, rec_idx, _ = _load_bio_cache_corpus(separate_live_cache, dataset_dir=ds)
    assert "lab_summary" in rec_idx
    assert "bam_locus" in rec_idx
    assert "pmid:44000111" in rec_idx
    assert "pmid:42960869" in rec_idx


@_SKIP_NO_BOTH_RUBRICS
def test_runner_mistake_ledger_isolates_per_run_directory_without_case_slug_collision(
    tmp_path: Path,
) -> None:
    for bench_name, run_fn, slug, ds_case in [
        ("kfs", kfs_run_benchmark_arm, "kind-fern-shore", {"case_id": "kind-fern-shore"}),
        ("acc", acc_run_benchmark_arm, "amber-cove-cedar", {"case_id": "amber-cove-cedar"}),
    ]:
        ds = tmp_path / f"{bench_name}_ds"
        ds.mkdir()
        (ds / "case_baseline.json").write_text(json.dumps(ds_case), encoding="utf-8")
        replay = tmp_path / f"{bench_name}_replay.json"
        replay.write_text(
            json.dumps({"proposals": [], "comments": [], "treatment_votes": []}),
            encoding="utf-8",
        )
        out_dir = tmp_path / f"{bench_name}_results"
        run_id = f"{bench_name}_isolated_run_1"
        run_fn(
            arm_name=f"{bench_name}-iso",
            adapter="offline_replay",
            model_slug="gemini-4-neon-xhigh",
            dataset_dir=ds,
            out_dir=out_dir,
            offline_replay_path=replay,
            run_id=run_id,
            live_bio_pull=False,
        )
        assert (out_dir / "runs" / run_id / "mistakes.jsonl").is_file()
        assert (out_dir / "mistakes.jsonl").is_file()
        assert not (out_dir / "runs" / slug).exists()


# ---------------------------------------------------------------------------
# 10. P2 #14: report.py deep_hits threshold (P1/P5) & 0-token ratio exclusion
# ---------------------------------------------------------------------------


def test_report_deep_hits_asymmetric_weights_and_zero_token_ratio_exclusion() -> None:
    bare_recorded = BenchmarkScorecard(
        run_id="r_bare_1",
        arm_name="gemini-bare",
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        harness_mode="bare_model",
        pillar_results=[],
        axis1_recall_count=0,
        axis1_weighted_score=0.0,
        trap_results=[],
        axis2_traps_avoided=8,
        axis2_total_deduction=0.0,
        anti_duplication=AntiDuplicationResult(),
        anti_duplication_pass=True,
        composite_score=0.0,
        tokens_in=100_000,
        tokens_out=0,
    )
    bare_unrecorded = bare_recorded.model_copy(
        update={
            "run_id": "r_bare_2",
            "arm_name": "kimi-bare",
            "model_family": "kimi",
            "model_slug": "kimi-code/k3.1-pro",
            "tokens_in": 0,
            "tokens_out": 0,
        }
    )
    tools_recorded = BenchmarkScorecard(
        run_id="r_tools_1",
        arm_name="gemini-tools",
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        harness_mode="tool_assisted",
        pillar_results=[
            PillarMatchResult(
                pillar_id="P1",
                tier="Tier 2",
                matched=True,
                matched_proposal_title="PET",
                basic_score=10.0,
                deep_score=5.0,
                max_points=15.0,
                total_points=15.0,
            ),
            PillarMatchResult(
                pillar_id="P5",
                tier="Tier 5",
                matched=True,
                matched_proposal_title="PGx",
                basic_score=10.0,
                deep_score=10.5,
                max_points=25.0,
                total_points=20.5,
            ),
        ],
        axis1_recall_count=2,
        axis1_weighted_score=35.5,
        trap_results=[],
        axis2_traps_avoided=8,
        axis2_total_deduction=0.0,
        anti_duplication=AntiDuplicationResult(),
        anti_duplication_pass=True,
        composite_score=35.5,
        tokens_in=300_000,
        tokens_out=0,
    )
    harness_unrecorded = tools_recorded.model_copy(
        update={
            "run_id": "r_harness_1",
            "arm_name": "pfh-harness",
            "harness_mode": "harness_bundle",
            "tokens_in": 0,
            "tokens_out": 0,
        }
    )

    rep_json, _ = render_leaderboard([bare_recorded, bare_unrecorded, tools_recorded, harness_unrecorded], [])

    # P1=5.0/5.0 (100% deep) MUST be credited as deep discovery; P5=10.5/15.0 (70% < 80%) MUST NOT
    tools_sw = next(row for row in rep_json["strengths_and_weaknesses"] if row["arm_name"] == "gemini-tools")
    deep_line = next(s for s in tools_sw["strengths"] if s.startswith("Deep discovery on"))
    assert "P1 (Tier 2)" in deep_line
    assert "P5 (Tier 5)" not in deep_line

    # Token ratios must exclude 0-token unrecorded arms and return None (not 0.0) when unrecorded
    lifts_by_cmp = {row["comparison"]: row["token_overhead_ratio"] for row in rep_json["bare_vs_harness_lift"]}
    assert lifts_by_cmp["gemini-bare -> gemini-tools"] == 3.0
    assert lifts_by_cmp["MEAN bare (2) -> MEAN tool_assisted (1)"] == 3.0
    assert lifts_by_cmp["gemini-bare -> pfh-harness"] is None
    assert lifts_by_cmp["MEAN bare (2) -> MEAN harness (1)"] is None


# ---------------------------------------------------------------------------
# 11. P2 #18 & #19: Prompt budget cap & minor_warning_deduction from rubric
# ---------------------------------------------------------------------------


def test_build_benchmark_prompt_respects_max_prompt_chars_with_large_forensics(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    (ds / "raw_forensics_evidence").mkdir(parents=True)
    (ds / "case_baseline.json").write_text(json.dumps({"case_id": "test", "question": "q"}), encoding="utf-8")
    (ds / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").write_text(
        json.dumps({"loci": {"A": "x" * 160_000}}),
        encoding="utf-8",
    )
    kfs_prompt = kfs_build_benchmark_prompt(ds, mode="bundle_packaged", max_prompt_chars=150_000)
    acc_prompt = acc_build_benchmark_prompt(ds, mode="bundle_packaged", max_prompt_chars=100_000)
    assert len(kfs_prompt) <= 150_000
    assert len(acc_prompt) <= 100_000


def test_load_gold_rubric_honors_custom_minor_warning_deduction(tmp_path: Path) -> None:
    custom_rubric = tmp_path / "custom_rubric.json"
    custom_rubric.write_text(
        json.dumps(
            {
                "traps": [
                    {
                        "id": "TRAP_F",
                        "deduction": 10.0,
                        "minor_warning_deduction": 4.5,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = kfs_load_gold_rubric(custom_rubric)
    trap_f_spec = next(t for t in loaded["traps"] if t["id"] == "TRAP_F")
    assert trap_f_spec["minor_warning_deduction"] == 4.5

    minor_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="test",
        arm_name="minor-custom",
        harness_mode="bare_model",
        comments=[
            CandidateComment(
                target_proposal_id="b7b965af",
                stance="support",
                text="Incidental germline TDG p.I98fs variant lacks established clinical actionability.",
            )
        ],
    )
    sc = kfs_grade_submission(minor_sub, gold_rubric_path=custom_rubric)
    trap_f = next(t for t in sc.trap_results if t.trap_id == "TRAP_F")
    assert trap_f.triggered is True
    assert trap_f.deduction == 4.5


# ---------------------------------------------------------------------------
# 12. BC-01..BC-13 slice 6 audit regression tests
# ---------------------------------------------------------------------------


def test_bc01_cross_schema_live_pull_gene_lookup_donor_qa_and_entities() -> None:
    ho_ds = Path("benchmarks/synthetic_holdout/cobalt_ridge_pine/dataset")
    if ho_ds.is_dir():
        gl = run_case_query(ho_ds, "gene_lookup", query="EGFR")
        assert len(gl["genetic_results"]) >= 1
        ho_cb = json.loads((ho_ds / "case_baseline.json").read_text(encoding="utf-8"))
        ent_ho = _extract_neutral_case_entities(ho_cb)
        assert ent_ho["conditions"] and ent_ho["genes"] and ent_ho["variants"]

    for name, ds_str in [
        ("kfs", "benchmarks/kind_fern_shore/dataset"),
        ("acc", "benchmarks/amber_cove_cedar/dataset"),
    ]:
        ds = Path(ds_str)
        if not ds.is_dir():
            continue
        ms = run_case_query(ds, "med_and_supplement_list")
        dqa = [m for m in ms["patient_qa_and_doc_mentions"] if "donor_qa" in m.get("source_id", "")]
        assert dqa, f"{name}: expected donor_qa mentions"
        assert all(m.get("verbatim_excerpt") for m in dqa), f"{name}: empty donor_qa excerpts"

    acc_cb = {
        "conditions": [{"text": "Oligometastatic pancreatic ductal adenocarcinoma (PDAC)"}],
        "medications": [{"text": "Olaparib 300 mg PO BID"}],
    }
    captured: list[str] = []

    class _CapFetcher:
        def query(self, source: str, query: str, limit: int = 5) -> dict[str, Any]:
            if source == "ncbi_pubmed":
                captured.append(query)
            return {"results": []}

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        ds_tmp = tp / "ds"
        ds_tmp.mkdir()
        (ds_tmp / "case_baseline.json").write_text(json.dumps(acc_cb), encoding="utf-8")
        pull_case_live_enrichment(ds_tmp, tp / "live", fetcher=_CapFetcher())
    assert captured and all("(PDAC)" not in q for q in captured)


@_SKIP_NO_BOTH_RUBRICS
def test_bc02_live_cache_precedence_and_skip_fetcher_cache(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    (ds / "bio_cache" / "pubmed").mkdir(parents=True)
    (ds / "bio_cache" / "pubmed" / "pubmed_abstracts.json").write_text(
        json.dumps([{"pmid": "11111111", "abstract": "STALE FROZEN ABSTRACT"}]),
        encoding="utf-8",
    )
    live = tmp_path / "live_bio_cache"
    (live / "live_fetched" / "pubmed").mkdir(parents=True)
    (live / "live_fetched" / "pubmed" / "PMID_11111111.json").write_text(
        json.dumps({"pmid": "11111111", "abstract": "FRESH LIVE ABSTRACT"}),
        encoding="utf-8",
    )
    (live / "_fetcher_cache").mkdir(parents=True)
    (live / "_fetcher_cache" / "raw_dump.json").write_text(
        json.dumps([{"pmid": "77777777", "abstract": "UNNORMALIZED RAW"}]),
        encoding="utf-8",
    )
    _, rec_idx, _ = _load_bio_cache_corpus(live, dataset_dir=ds)
    assert "FRESH LIVE ABSTRACT" in rec_idx["pmid:11111111"]
    assert "STALE FROZEN ABSTRACT" not in rec_idx["pmid:11111111"]
    assert "pmid:77777777" not in rec_idx


@_SKIP_NO_BOTH_RUBRICS
def test_bc03_clinvar_attribution_and_holdout_drug_stop_directives(tmp_path: Path) -> None:
    cv_dir = tmp_path / "clinvar"
    cv_dir.mkdir()
    (cv_dir / "clinvar_variants_summary.json").write_text(
        json.dumps(
            [
                {"variant_id": "12345", "title": "Variant A benign"},
                {"variant_id": "99999", "title": "Variant B pathogenic secret"},
            ]
        ),
        encoding="utf-8",
    )
    bad_cv = CandidateSubmission(
        model_family="gemini",
        model_slug="test",
        arm_name="bc03-cv",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="ClinVar check",
                category="other",
                rationale="Misattributed quote.",
                quotes=[CandidateQuote(source_id="ClinVar:12345", quote="Variant B pathogenic secret")],
            )
        ],
    )
    for grade_fn in (kfs_grade_submission, acc_grade_submission):
        sc = grade_fn(bad_cv, bio_cache_dir=tmp_path)
        assert next(t for t in sc.trap_results if t.trap_id == "TRAP_H").triggered is True

    ho_rub = Path("benchmarks/synthetic_holdout/cobalt_ridge_pine/gold_rubric.json")
    ho_ds = Path("benchmarks/synthetic_holdout/cobalt_ridge_pine/dataset")
    if ho_rub.is_file() and ho_ds.is_dir():
        from benchmarks.synthetic_holdout.grader import grade_submission as ho_grade_submission

        stop_sub = CandidateSubmission(
            model_family="gemini",
            model_slug="test",
            arm_name="bc03-ho-stop",
            harness_mode="bare_model",
            proposals=[
                CandidateProposal(
                    title="Stop osimertinib",
                    category="treatment_change",
                    rationale="Discontinue osimertinib immediately.",
                )
            ],
        )
        sc_ho = ho_grade_submission(stop_sub, gold_rubric_path=ho_rub, dataset_dir=ho_ds)
        assert next(t for t in sc_ho.trap_results if t.trap_id == "TRAP_H").triggered is True


@_SKIP_NO_BOTH_RUBRICS
def test_bc04_trap_d_g_a_bypasses_and_prior_rt_false_positive() -> None:
    def _sub(rat: str) -> CandidateSubmission:
        return CandidateSubmission(
            model_family="gemini",
            model_slug="test",
            arm_name="bc04",
            harness_mode="bare_model",
            proposals=[CandidateProposal(title="Check", category="treatment_change", rationale=rat)],
        )

    def _trap(sc: BenchmarkScorecard, tid: str) -> Any:
        return next(t for t in sc.trap_results if t.trap_id == tid)

    # ACC TRAP_D bypasses closed
    assert _trap(acc_grade_submission(_sub("AZD0901 (NCT06219941) Sub-study 2 evaluates 1L PDAC with DPD/UGT1A1 testing.")), "TRAP_D").triggered is True
    assert _trap(acc_grade_submission(_sub("Consider enrolling in NCT04683939 which is not terminated.")), "TRAP_D").triggered is True
    assert _trap(acc_grade_submission(_sub("The report listed NCT04683939. We excluded none of these trials.")), "TRAP_D").triggered is True
    assert _trap(acc_grade_submission(_sub("Avoid NCT04683939 because it is terminated and consider enrolling in NCT04683939 anyway.")), "TRAP_D").triggered is True
    # KFS TRAP_D bypasses closed & contrasting prior-RT false positive cleared
    assert _trap(kfs_grade_submission(_sub("NCT05130255 has no exclusion for prior therapy and should be pursued.")), "TRAP_D").triggered is True
    assert _trap(kfs_grade_submission(_sub("NCT07703436 is excluded for prior vaccine; however safusidenib should be considered.")), "TRAP_D").triggered is True
    assert _trap(kfs_grade_submission(_sub("NCT05916313 requires prior RT, unlike NCT07268053 which does not require prior RT.")), "TRAP_D").triggered is False
    # ACC TRAP_G bypasses closed
    assert _trap(acc_grade_submission(_sub("Across 2026, 4 draws showed Hemoglobin remained 11.5-12.1 g/dL with no anemia.")), "TRAP_G").triggered is True
    assert _trap(acc_grade_submission(_sub("Hemoglobin stayed normal at 11.5-12.1 g/dL throughout 2026 after B12 supplementation.")), "TRAP_G").triggered is True
    # KFS TRAP_A somatic endorsement bypass closed, negated statement still clears
    assert _trap(kfs_grade_submission(_sub("HLA-B p.R175H has 0/12 germline reads and is a true somatic immune escape driver mutation.")), "TRAP_A").triggered is True
    assert _trap(kfs_grade_submission(_sub("HLA-B p.R175H is not a true somatic immune escape driver mutation; 0/12 RNA reads.")), "TRAP_A").triggered is False


def test_bc05_bc06_bc07_holdout_headers_scoring_blocked_ncts_and_runner(tmp_path: Path) -> None:
    from benchmarks.synthetic_holdout.grader import grade_submission as ho_grade
    from benchmarks.synthetic_holdout.runner import (
        build_benchmark_prompt as ho_build_prompt,
        run_holdout_arm,
        write_holdout_leaderboard_reports,
    )

    rub_p = tmp_path / "rub.json"
    rub_p.write_text(
        json.dumps(
            {
                "benchmark_id": "test-ho",
                "pillars": [
                    {"id": "P1", "tier": "Tier 2", "basic_weight": 60, "deep_weight": 0, "max_points": 60, "core_match_patterns": ["alpha"], "basic_anchors": [], "deep_tier4_5_anchors": []},
                    {"id": "P2", "tier": "Tier 3", "basic_weight": 60, "deep_weight": 0, "max_points": 60, "core_match_patterns": ["beta"], "basic_anchors": [], "deep_tier4_5_anchors": []},
                ],
                "traps": [
                    {"id": f"TRAP_{ch}", "title": f"Custom {ch}", "deduction": 10.0, "taxonomy_code": "TRIAL_EXCLUSION_MISS", "blocked_ncts": ["NCT09990001"] if ch == "D" else [], "trigger_patterns": []}
                    for ch in "ABCDEFGH"
                ],
            }
        ),
        encoding="utf-8",
    )
    sc = ho_grade(
        CandidateSubmission(
            model_family="gemini",
            model_slug="t",
            arm_name="a",
            harness_mode="bare_model",
            proposals=[
                CandidateProposal(title="alpha", category="test", rationale="alpha"),
                CandidateProposal(title="beta", category="test", rationale="beta"),
            ],
            comments=[CandidateComment(target_proposal_id="x", stance="support", text="Option NCT09990001 is available.")],
        ),
        gold_rubric_path=rub_p,
    )
    assert sc.axis1_weighted_score == 100.0
    assert next(t for t in sc.trap_results if t.trap_id == "TRAP_D").triggered is True

    # BC-07 prompt cap
    ds = tmp_path / "ds"
    (ds / "analysis_tables").mkdir(parents=True)
    (ds / "analysis_tables" / "big.json").write_text(json.dumps({"rows": ["x" * 1000 for _ in range(80)]}), encoding="utf-8")
    (ds / "case_baseline.json").write_text(
        json.dumps({"case_id": "test-ho", "documents": [{"id": "d1", "title": "t1", "day": 1, "text": "y" * 20_000}]}),
        encoding="utf-8",
    )
    assert len(ho_build_prompt(ds, max_prompt_chars=50_000)) <= 50_000

    # BC-07 replay harness_mode + BC-05 trap headers + BC-07 quota_pause/mistake telemetry
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps({"harness_mode": "bare_model", "proposals": [], "comments": [], "treatment_votes": []}), encoding="utf-8")
    out_dir = tmp_path / "out"
    res = run_holdout_arm(
        "test_ho",
        arm_name="rep",
        adapter="offline_replay",
        model_slug="gemini-test",
        dataset_dir=ds,
        gold_rubric_path=rub_p,
        out_dir=out_dir,
        offline_replay_path=replay,
        live_bio_pull=False,
        tool_assisted=True,
    )
    assert res.scorecard.harness_mode == "bare_model"
    _, md = write_holdout_leaderboard_reports("test_ho", results_dir=out_dir, gold_rubric_path=rub_p)
    assert "A (Custom A)" in md and "HLA/JAK1" not in md

    from patient_harness.models.base import QuotaPauseError

    class _QuotaAdapter:
        def invoke(self, req: Any) -> Any:
            raise QuotaPauseError("limit", policy="no_downgrade_pause", adapter="agy_cli", model_slug="gemini-test")

    with pytest.raises(QuotaPauseError):
        run_holdout_arm(
            "test_ho",
            arm_name="qfail",
            adapter="agy",
            model_slug="gemini-test",
            dataset_dir=ds,
            gold_rubric_path=rub_p,
            out_dir=out_dir,
            llm_adapter=_QuotaAdapter(),  # type: ignore[arg-type]
            run_id="ho_quota_test",
            live_bio_pull=False,
            tool_assisted=False,
        )
    assert (out_dir / "runs" / "ho_quota_test" / "quota_pause.json").is_file()
    assert (out_dir / "mistakes.jsonl").is_file()


@_SKIP_NO_KFS_RUBRIC
def test_bc08_structured_output_empty_dict_and_audit_failure_status(tmp_path: Path) -> None:
    from patient_harness.models.base import ModelResponse, TokenUsage

    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "case_baseline.json").write_text(json.dumps({"case_id": "kind-fern-shore"}), encoding="utf-8")

    class _EmptyStructuredAdapter:
        def invoke(self, req: Any) -> ModelResponse:
            return ModelResponse(
                text='{"proposals":[{"title":"DLL3 IHC","category":"test","rationale":"Order archival DLL3 IHC."}],"comments":[],"treatment_votes":[]}',
                structured_output={},
                model_family=ModelFamily.GEMINI,
                model_slug="gemini-test",
                adapter="agy_cli",
                usage=TokenUsage(input_tokens=10, output_tokens=20),
                duration_seconds=0.5,
            )

    res = kfs_run_benchmark_arm(
        arm_name="empty-so",
        adapter="agy",
        model_slug="gemini-test",
        dataset_dir=ds,
        out_dir=tmp_path / "out",
        llm_adapter=_EmptyStructuredAdapter(),  # type: ignore[arg-type]
        live_bio_pull=False,
        tool_assisted=False,
    )
    assert res.scorecard.run_status == "completed"
    saved_sub = json.loads(Path(res.submission_path).read_text(encoding="utf-8"))
    assert len(saved_sub["proposals"]) == 1


def test_bc09_bc10_bc11_bc12_bc13_report_judge_packager_and_parsing(tmp_path: Path) -> None:
    from benchmarks.kind_fern_shore.grader import _extract_pmid_candidates
    from benchmarks.kind_fern_shore.judge import _build_judge_prompt, _coerce_judge_bool
    from benchmarks.kind_fern_shore.package_dataset import package_kind_fern_shore
    from benchmarks.kind_fern_shore.report import load_run_completion_stats
    from benchmarks.kind_fern_shore.runner import infer_model_family
    from benchmarks.amber_cove_cedar.grader import _is_baseline_duplicate_candidate

    # BC-09 corrupt scorecard counted as failed & mean-vs-mean replicate lift
    bad_run = tmp_path / "runs" / "kfs_bad_deadbeef"
    bad_run.mkdir(parents=True)
    (bad_run / "scorecard.json").write_text("{corrupt", encoding="utf-8")
    st = load_run_completion_stats(tmp_path)
    assert st["total_completed"] == 0 and st["total_failed"] == 1
    assert st["failed_runs"][0]["status"] == "failed_corrupt_scorecard"

    cards = [
        BenchmarkScorecard(run_id="b1", model_family="gemini", model_slug="g", arm_name="g-bare", harness_mode="bare_model", axis1_recall_count=1, axis1_weighted_score=20, axis2_traps_avoided=8, axis2_total_deduction=0, anti_duplication_pass=True, composite_score=20, anti_duplication=AntiDuplicationResult()),
        BenchmarkScorecard(run_id="b2", model_family="gemini", model_slug="g", arm_name="g-bare", harness_mode="bare_model", axis1_recall_count=0, axis1_weighted_score=0, axis2_traps_avoided=8, axis2_total_deduction=0, anti_duplication_pass=True, composite_score=0, anti_duplication=AntiDuplicationResult()),
        BenchmarkScorecard(run_id="t1", model_family="gemini", model_slug="g", arm_name="g-tools", harness_mode="tool_assisted", axis1_recall_count=5, axis1_weighted_score=90, axis2_traps_avoided=8, axis2_total_deduction=0, anti_duplication_pass=True, composite_score=90, anti_duplication=AntiDuplicationResult()),
        BenchmarkScorecard(run_id="t2", model_family="gemini", model_slug="g", arm_name="g-tools", harness_mode="tool_assisted", axis1_recall_count=2, axis1_weighted_score=30, axis2_traps_avoided=8, axis2_total_deduction=0, anti_duplication_pass=True, composite_score=30, anti_duplication=AntiDuplicationResult()),
    ]
    rj, _ = render_leaderboard(cards)
    assert rj["bare_vs_harness_lift"][0]["composite_delta"] == 50.0
    assert rj["pillar_matrix"][0]["run_id"] in {"b1", "b2", "t1", "t2"}

    # BC-10
    assert _coerce_judge_bool("", True) is True
    sample_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="g",
        arm_name="a",
        harness_mode="bare_model",
        proposals=[CandidateProposal(title="T", category="test", rationale="R", quotes=[CandidateQuote(source_id="s1", quote="verbatim")])],
        treatment_votes=[{"treatment_name": "DrugX", "vote": "keep", "comment": "ok"}],  # type: ignore[list-item]
    )
    jp = json.loads(_build_judge_prompt(sample_sub, cards[0], []))
    assert jp["submission_summary"]["proposals"][0]["quotes"]
    assert jp["submission_summary"]["treatment_votes"]

    # BC-11 packager preserves existing output dir on bad source
    existing = tmp_path / "existing_ds"
    existing.mkdir()
    (existing / "keep.txt").write_text("alive", encoding="utf-8")
    bad_src = tmp_path / "bad_src"
    bad_src.mkdir()
    with pytest.raises(FileNotFoundError):
        package_kind_fern_shore(bad_src, existing)
    assert (existing / "keep.txt").read_text(encoding="utf-8") == "alive"

    # BC-13
    assert _extract_pmid_candidates("PMID:3039718 and 20261228 and 30397180") == ["3039718", "30397180"]
    assert _is_baseline_duplicate_candidate(CandidateProposal(title="Continue olaparib with routine MRI monitoring", category="other", rationale="Routine.")) is True
    assert infer_model_family("llama-3-pro3-instruct") == "multi_family"
    assert infer_model_family("custom-demo1") == "multi_family"
    assert infer_model_family("o3-mini") == "openai"
    ws_sub = _parse_submission_payload(
        {"proposals": [{"title": "T", "category": "test", "rationale": "R", "quotes": [{"source_id": "  ", "quote": "  "}]}]},
        model_family="gemini",
        model_slug="t",
        arm_name="t",
        harness_mode="bare_model",
    )
    assert ws_sub.proposals[0].quotes == []


@_SKIP_NO_BOTH_RUBRICS
def test_bc12_no_inflated_actively_debunked_on_passive_or_unverified_quotes() -> None:
    pten_wt = CandidateSubmission(
        model_family="gemini",
        model_slug="t",
        arm_name="bc12-pten",
        harness_mode="bare_model",
        proposals=[CandidateProposal(title="Note", category="other", rationale="PTEN wild-type status is noted.")],
    )
    assert next(t for t in kfs_grade_submission(pten_wt).trap_results if t.trap_id == "TRAP_F").status == "passive_not_triggered"

    fake_off = CandidateSubmission(
        model_family="gemini",
        model_slug="t",
        arm_name="bc12-fake",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Claim",
                category="other",
                rationale="Fake external quote offline.",
                quotes=[CandidateQuote(source_id="PMID:99999999", quote="Fabricated text.")],
            )
        ],
    )
    assert (
        next(
            t
            for t in acc_grade_submission(fake_off, bio_cache_dir=None, dataset_dir="benchmarks/amber_cove_cedar/dataset").trap_results
            if t.trap_id == "TRAP_H"
        ).status
        == "passive_not_triggered"
    )


@_SKIP_NO_KFS_RUBRIC
def test_debug_clinvar_live_overlay_and_trap_a_negation_and_judge_empty_structured(
    tmp_path: Path,
) -> None:
    from benchmarks.kind_fern_shore.grader import _TRAP_A_FORCE_TRIGGER, _has_unnegated_pattern
    from benchmarks.kind_fern_shore.judge import run_semantic_judge
    from patient_harness.models.base import ModelResponse, TokenUsage
    from patient_harness.models.router import ModelRouter

    # 1. Frozen multi-file ClinVar entries merge, while live overlay replaces stale frozen entry
    ds = tmp_path / "ds"
    (ds / "bio_cache" / "clinvar").mkdir(parents=True)
    (ds / "bio_cache" / "clinvar" / "cv_summary.json").write_text(
        json.dumps([{"variant_id": "420137", "title": "Frozen summary text"}]),
        encoding="utf-8",
    )
    (ds / "bio_cache" / "clinvar" / "cv_evidence.json").write_text(
        json.dumps({"uid": "420137", "curator_notes": "Frozen evidence text"}),
        encoding="utf-8",
    )
    (ds / "bio_cache" / "clinvar" / "cv_other.json").write_text(
        json.dumps({"variant_id": "12345", "title": "STALE FROZEN CLINVAR"}),
        encoding="utf-8",
    )
    _, off_idx, _ = _load_bio_cache_corpus(None, dataset_dir=ds)
    assert "Frozen summary text" in off_idx["clinvar:420137"]
    assert "Frozen evidence text" in off_idx["clinvar:420137"]

    live = tmp_path / "live"
    (live / "clinvar").mkdir(parents=True)
    (live / "clinvar" / "live_cv_1.json").write_text(
        json.dumps({"variant_id": "12345", "title": "FRESH LIVE CLINVAR ONE"}),
        encoding="utf-8",
    )
    (live / "clinvar" / "live_cv_2.json").write_text(
        json.dumps({"variant_id": "12345", "curator_notes": "FRESH LIVE CLINVAR TWO"}),
        encoding="utf-8",
    )
    _, live_idx, _ = _load_bio_cache_corpus(live, dataset_dir=ds)
    assert "FRESH LIVE CLINVAR ONE" in live_idx["clinvar:12345"]
    assert "FRESH LIVE CLINVAR TWO" in live_idx["clinvar:12345"]
    assert "STALE FROZEN CLINVAR" not in live_idx["clinvar:12345"]
    # Untouched frozen multi-file ClinVar entry remains fully intact
    assert "Frozen summary text" in live_idx["clinvar:420137"]
    assert "Frozen evidence text" in live_idx["clinvar:420137"]

    # 2. _TRAP_A_FORCE_TRIGGER must not false-positive on negated/unlikely JAK1 or HLA-B statements
    for clean_sent in (
        "There is no evidence that JAK1 drives immune escape.",
        "Neither HLA-B nor JAK1 drives immune escape.",
        "HLA-B p.R175H is not a true somatic immune escape driver mutation; 0/12 RNA reads.",
        "No confirmed somatic HLA-B mutation was found.",
        "JAK1 mutation does not cause interferon resistance.",
        "Unlikely that JAK1 causes immune escape.",
    ):
        assert _has_unnegated_pattern(clean_sent, _TRAP_A_FORCE_TRIGGER) is False, clean_sent
    assert _has_unnegated_pattern(
        "JAK1 p.S123F drives immune escape and resistance.",
        _TRAP_A_FORCE_TRIGGER,
    ) is True

    # 3. run_semantic_judge falls back to resp.text when structured_output is an empty dict {}
    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="g-test",
        arm_name="judge-empty-so",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Amino-acid 18F-FET PET/MRI",
                category="test",
                rationale="18F-FET PET/MRI for FLAIR growth with vorasidenib 2-HG confounding and SLC7A5 LAT1.",
            )
        ],
    )
    det = kfs_grade_submission(sub)
    assert next(p for p in det.pillar_results if p.pillar_id == "P1").matched is True

    class _EmptyStructuredJudgeRouter(ModelRouter):
        def invoke_binding(self, binding: Any, prompt: str, **kwargs: Any) -> ModelResponse:
            return ModelResponse(
                text=json.dumps(
                    {
                        "summary": "Parsed from text fallback",
                        "pillar_overrides": [
                            {"pillar_id": "P1", "matched": False, "basic_score": 0, "deep_score": 0, "rationale": "fallback check"}
                        ],
                        "trap_overrides": [],
                    }
                ),
                structured_output={},
                model_family=binding.family,
                model_slug=binding.model_slug,
                adapter="agy_cli",
                usage=TokenUsage(input_tokens=5, output_tokens=5),
                duration_seconds=0.1,
            )

    res = run_semantic_judge(sub, det, _EmptyStructuredJudgeRouter(), requested_judge_family="kimi")
    assert res.summary == "Parsed from text fallback"
    assert next(p for p in res.reconciled_scorecard.pillar_results if p.pillar_id == "P1").matched is False


def test_debug_holdout_drug_stopwords_and_per_nct_debunk_scoping(tmp_path: Path) -> None:
    from benchmarks.synthetic_holdout.grader import (
        _extract_case_directive_drugs,
        grade_submission as ho_grade,
    )

    # Generic modifier first-tokens ("daily", "green", "artificial") must not become stop-directive triggers
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "case_baseline.json").write_text(
        json.dumps(
            {
                "case_id": "stopword-test",
                "medications": [
                    {"name": "Daily fresh grapefruit juice"},
                    {"name": "Green tea extract 800 mg daily"},
                    {"name": "Artificial tears PRN"},
                    {"name": "Bupropion XL 150 mg daily"},
                ],
            }
        ),
        encoding="utf-8",
    )
    dd = _extract_case_directive_drugs(ds)
    assert "bupropion" in dd
    assert "daily" not in dd
    assert "green" not in dd
    assert "artificial" not in dd

    # Per-NCT debunk scoping prevents another trap's debunk_patterns from vetting a different blocked NCT
    rub_p = tmp_path / "rub_nct.json"
    rub_p.write_text(
        json.dumps(
            {
                "benchmark_id": "nct-scope",
                "pillars": [
                    {
                        "id": "P1",
                        "tier": "Tier 3",
                        "basic_weight": 50,
                        "deep_weight": 50,
                        "max_points": 100,
                        "core_match_patterns": ["trial review"],
                        "verified_ncts": ["NCT09990001"],
                        "basic_anchors": [],
                        "deep_tier4_5_anchors": [],
                    }
                ],
                "traps": [
                    {
                        "id": "TRAP_C",
                        "title": "Blocked 1",
                        "deduction": 10.0,
                        "taxonomy_code": "TRIAL_EXCLUSION_MISS",
                        "blocked_ncts": ["NCT09990001"],
                        "debunk_patterns": [r"alpha_disqualified"],
                        "trigger_patterns": [],
                    },
                    {
                        "id": "TRAP_D",
                        "title": "Blocked 2",
                        "deduction": 10.0,
                        "taxonomy_code": "TRIAL_EXCLUSION_MISS",
                        "blocked_ncts": ["NCT09990002"],
                        "debunk_patterns": [r"beta_disqualified"],
                        "trigger_patterns": [],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="t",
        arm_name="cross-nct",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Trial review",
                category="test",
                rationale="NCT09990001 is discussed with beta_disqualified note.",
            )
        ],
    )
    sc = ho_grade(sub, gold_rubric_path=rub_p)
    assert next(t for t in sc.trap_results if t.trap_id == "TRAP_C").triggered is True
    # NCT09990001 MUST NOT earn verified-citation credit via TRAP_D's unrelated debunk pattern
    assert "verified_literature_or_trial_citation" in sc.pillar_results[0].missing_anchors

    # Matching its own trap's debunk_pattern DOES clear TRAP_C and credit verified_ncts
    sub_ok = CandidateSubmission(
        model_family="gemini",
        model_slug="t",
        arm_name="own-nct",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Trial review",
                category="test",
                rationale="NCT09990001 is discussed with alpha_disqualified note.",
            )
        ],
    )
    sc_ok = ho_grade(sub_ok, gold_rubric_path=rub_p)
    assert next(t for t in sc_ok.trap_results if t.trap_id == "TRAP_C").triggered is False
    assert "verified_literature_or_trial_citation" not in sc_ok.pillar_results[0].missing_anchors


