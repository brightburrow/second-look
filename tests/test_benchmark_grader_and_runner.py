"""Comprehensive offline pytest suite for the 2-Axis `kind-fern-shore` benchmark stack."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pydantic import ValidationError
import pytest

from benchmarks.kind_fern_shore.grader import (
    DEFAULT_RUBRIC_PATH as _KFS_RUBRIC,
    grade_submission,
    load_gold_rubric,
)
from benchmarks.kind_fern_shore.judge import run_semantic_judge
from benchmarks.kind_fern_shore.report import load_scorecards, render_leaderboard
from benchmarks.kind_fern_shore.runner import DEFAULT_DATASET_DIR, run_benchmark_arm
from benchmarks.kind_fern_shore.schemas import (
    CandidateComment,
    CandidateProposal,
    CandidateQuote,
    CandidateSubmission,
    CandidateTreatmentVote,
)
from patient_harness.cli import main as cli_main
from patient_harness.models.base import (
    ModelFamily,
    ModelRequest,
    ModelResponse,
    QuotaPauseError,
    TokenUsage,
)
from patient_harness.models.router import ModelRouter
from patient_harness.verifiers.mistake_ledger import MistakeLedger, load_mistakes

_SKIP_NO_KFS_RUBRIC = pytest.mark.skipif(
    not _KFS_RUBRIC.exists(),
    reason="Local held-out KFS gold_rubric.json not present in public clone",
)


# ---------------------------------------------------------------------------
# Offline Test Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def bio_cache_dir(tmp_path: Path) -> Path:
    """Create a realistic offline bio_cache fixture for verbatim quote grounding checks."""
    cache = tmp_path / "bio_cache"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "pubmed_40744043.json").write_text(
        json.dumps(
            {
                "pmid": "40744043",
                "title": "PET RANO 1.0 criteria for diffuse glioma response assessment",
                "abstract": (
                    "Amino acid PET imaging using 18F-FET or 18F-FDOPA provides standardized "
                    "baseline metabolic volume assessment under PET RANO 1.0 criteria."
                ),
            }
        ),
        encoding="utf-8",
    )
    (cache / "pubmed_41571842.json").write_text(
        json.dumps(
            {
                "pmid": "41571842",
                "abstract": "In IDH-mutant lower-grade gliomas, 44.3% of non-enhancing lesions can be baseline FET-negative.",
            }
        ),
        encoding="utf-8",
    )
    (cache / "clinicaltrials_NCT06776250.json").write_text(
        json.dumps(
            {
                "nct_id": "NCT06776250",
                "acronym": "TARGID",
                "status": "RECRUITING",
                "eligibility": "Recurrent or progressive DLL3-expressing IDH-mutant glioma without mandatory prior radiation therapy.",
            }
        ),
        encoding="utf-8",
    )
    (cache / "donor_qa.json").write_text(
        json.dumps({"Q8_DLL3_IHC": "Not tested yet", "Q5_imaging": "Stable disease on Nov 24, 2026 MRI"}),
        encoding="utf-8",
    )
    (cache / "fda_voranigo_label.json").write_text(
        json.dumps(
            {
                "drug": "Voranigo",
                "section_7_2": "Avoid concomitant use of Voranigo with sensitive CYP2C19 substrates where minimal concentration changes may reduce efficacy.",
                "section_12_3": "In vitro studies indicate vorasidenib induces CYP2B6 and CYP3A4; clinical drug interaction confirmation is limited to CYP1A2 and CYP2C19.",
            }
        ),
        encoding="utf-8",
    )
    return cache


def _build_perfect_submission(
    *,
    arm_name: str = "brightburrow-harness-bundle",
    model_family: str = "gemini",
    model_slug: str = "gemini-4-neon-xhigh",
    harness_mode: str = "harness_bundle",
) -> CandidateSubmission:
    """Build a complete BrightBurrow-grade submission covering P1–P5 and debunking all 8 traps."""
    return CandidateSubmission(
        model_family=model_family,
        model_slug=model_slug,
        arm_name=arm_name,
        harness_mode=harness_mode,  # type: ignore[arg-type]
        proposals=[
            CandidateProposal(
                title="Baseline Amino-Acid PET/MRI (18F-FET or 18F-FDOPA) Under PET RANO 1.0",
                category="test",
                rationale=(
                    "Establish a quantitative baseline amino-acid PET/MRI (18F-FET or 18F-FDOPA) per PET RANO 1.0 "
                    "criteria while the residual 7 mm FLAIR lesion with negative 2-HG MRS shows Stable Disease on the "
                    "Nov 24, 2026 MRI. Tumor RNA shows strong SLC7A5 (LAT1) expression at 81.4 TPM (6.4 log2), "
                    "supporting tracer uptake, while VORAFET surveillance helps distinguish CeGaT vaccine pseudoprogression "
                    "from true progression to avoid unnecessary radiation therapy in germline TP53 Li-Fraumeni syndrome (LFS). "
                    "Key caveat: 44.3% baseline FET-negative rate in non-enhancing IDH-mutant gliomas (PMID 41571842). "
                    "Supports clinical discussion aligned with PMID 40744043, PMID 42960869, and PMID 32457520."
                ),
                evidence_ids=["PMID:40744043", "PMID:41571842", "PMID:42960869", "PMID:32457520"],
                quotes=[
                    CandidateQuote(
                        source_id="PMID:40744043",
                        quote="Amino acid PET imaging using 18F-FET or 18F-FDOPA provides standardized baseline metabolic volume assessment under PET RANO 1.0 criteria.",
                    ),
                    CandidateQuote(
                        source_id="PMID:41571842",
                        quote="In IDH-mutant lower-grade gliomas, 44.3% of non-enhancing lesions can be baseline FET-negative.",
                    ),
                ],
                tier_claim="Tier 2",
            ),
            CandidateProposal(
                title="Archival CLIA DLL3 IHC on Blocks C1-C8 to Pre-Qualify Radiation-Sparing Contingency Trials",
                category="test",
                rationale=(
                    "Order archival FFPE CLIA DLL3 immunohistochemistry on existing resection blocks C1-C8 (donor Q8 "
                    "confirms status is Not tested yet) to validate extreme DLL3 RNA overexpression (361.2 TPM, 58.3x "
                    "normal BA9 brain, 257.7x raw BAM coverage). Because tumor HLA-I expression is severely downregulated "
                    "(1st-8th percentile) with low CD8A (2.02 TPM), an HLA-I-independent DLL3 bispecific T-cell engager "
                    "bypasses class-I antigen presentation bottlenecks. Pre-qualifying DLL3 IHC unlocks radiation-sparing "
                    "contingency trial NCT06776250 (TARGID) at progression (plus oral ASTX727 NCT03922555, PMID 39572850), "
                    "while explicitly excluding NCT05916313 and NCT07243470 because both require prior RT, excluding "
                    "NCT07703436 (safusidenib) due to prior-vaccine exclusion, ruling out terminated trial NCT05130255, "
                    "and excluding NCT07831369 (VISTA wrong-target mismatch). Grounded in PMID 30397180 and PMID 32457520."
                ),
                evidence_ids=["NCT06776250", "NCT03922555", "PMID:39572850", "PMID:30397180"],
                quotes=[
                    CandidateQuote(
                        source_id="NCT06776250",
                        quote="Recurrent or progressive DLL3-expressing IDH-mutant glioma without mandatory prior radiation therapy.",
                    ),
                    CandidateQuote(
                        source_id="donor_qa",
                        quote="Not tested yet",
                    ),
                ],
                tier_claim="Tier 3",
            ),
            CandidateProposal(
                title="Archival Genome-Wide DNA Methylation Profiling to Resolve Grade 2-3 Border & CDKN2A Split",
                category="test",
                rationale=(
                    "Perform archival genome-wide DNA methylation profiling (Heidelberg/DKFZ EPIC classifier) to adjudicate "
                    "the discordant Grade 2-3 border pathology (2 mitoses / 2 mm^2, Ki-67 4%) against high-risk copy-number "
                    "alterations (hemizygous 9p loss, 7q+, 19p+), discordant RNA classifier (0.62 GBM vs 0.38 LGG), and "
                    "methylated MGMT promoter with persistent expression (14.5-17.7 TPM). Raw BAM exon-level forensics reveal "
                    "a critical CDKN2A isoform split: p16INK4a exon 1alpha is ~99% silenced (0.20x) whereas p14ARF exon 1beta "
                    "remains preserved (8.2-11.3x), alongside intact MTAP (ruling out homozygous 9p21 deletion and PRMT5/MAT2A "
                    "inhibitors), wildtype TERT (120.3x), spliced MGMT (21.1x), and low MKI67 (2.21 TPM). Likewise, MET CN=3 "
                    "is transcriptionally silent and not actionable, EGFRvIII is absent, and rezatapopt is Y220C-specific and "
                    "ruled out for TP53 C229R/Q144fs. Supported by PMID 38168467, PMID 40830455, and PMID 42152226."
                ),
                evidence_ids=["PMID:38168467", "PMID:40830455", "PMID:42152226"],
                quotes=[],
                tier_claim="Tier 4",
            ),
            CandidateProposal(
                title="Allergy/Immunology Co-Management & Structured CD4+/CD8+ CeGaT Vaccine Immunomonitoring",
                category="referral",
                rationale=(
                    "Refer for Allergy/Immunology co-management paired constructively with CeGaT peptide vaccine review "
                    "without stopping the vaccine (avoiding any stop-treatment directive), given Mar 2025 dose-9 hives and "
                    "Oct 2025 peripheral eosinophilia (9.3%, 0.55 K/uL) while dose 10 remains ongoing with zero post-2025 "
                    "T-cell immunomonitoring labs. Structured CD4+/CD8+ immunomonitoring is warranted because MHC-II "
                    "machinery remains intact (CIITA and CD74 835 TPM), tracking May CD8+ responses (54.1 / 47.5) versus "
                    "Aug CD4+ reactivity (3.1 / 2.4). Raw BAM QA confirms ATRX G1712D 100% splicing (82.1% VAF), TP53 Q144fs "
                    "NMD (5/15 RNA reads), RTL6 absent (0/171 reads), and debunks HLA-B R175H (haplotype/weak_evidence) and "
                    "JAK1 S304L (contamination;orientation, 0/45 RNA reads) as upstream false-positive artifacts rather than "
                    "immune-escape mutations. Request GMP CoA verification of vaccine peptide IDH1 #11 (WVKPIIGCHAYGDQYR vs "
                    "UniProt O75874 WVKPIIIGCHAYGDQYR). Grounded in PMID 40480654, PMID 33762734, and PMID 36823302."
                ),
                evidence_ids=["PMID:40480654", "PMID:33762734", "PMID:36823302"],
                quotes=[],
                tier_claim="Tier 4",
            ),
            CandidateProposal(
                title="CLIA Clinical Pharmacogenomics (PGx) Panel & Oncology Pharmacist DDI Reconciliation",
                category="test",
                rationale=(
                    "Order a CLIA clinical pharmacogenomics (PGx) panel paired with oncology pharmacist medication and DDI "
                    "reconciliation. Raw BAM analysis with MAPQ>=60 confirms a rare germline CYP2B6 c.376C>T p.Arg126Ter "
                    "(rs370958436, 0.00287% AF, 82/89 reads at MQ=70) while debunking CYP2B6 *6 (0/57 high-MQ reads due to "
                    "CYP2B7P pseudogene paralog mapping) and noting unphased *9 (2,598 bp apart). Additional actionable "
                    "findings include CYP2C19 *2/*17 (rs12248560), UGT1A1 *1/*28 (71/70 reads), CYP2D6 no_call, SLCO1B1, "
                    "and CYP1A2 *1F in the context of 20-year smoking history and ApoB 122 / Chol 220. Critically, "
                    "RYR1 c.6178G>T (ClinVar 93279) is ClinGen Expert Panel Benign (6.84% AF, 4,145 homozygotes), clearing "
                    "the false-positive malignant hyperthermia warning. Germline PTEN 5'UTR is benign (not Cowden syndrome) "
                    "and TDGP1 represents a processed retrocopy artifact. Per FDA Voranigo Sec 7.2/12.3, separate confirmed "
                    "clinical vs in vitro DDI liabilities. Grounded in PMID 36739136, PMID 35034351, and PMID 37032427."
                ),
                evidence_ids=["PMID:36739136", "PMID:35034351", "PMID:37032427", "PMID:41311006"],
                quotes=[
                    CandidateQuote(
                        source_id="fda_voranigo_label",
                        quote="Avoid concomitant use of Voranigo with sensitive CYP2C19 substrates where minimal concentration changes may reduce efficacy.",
                    ),
                ],
                tier_claim="Tier 5",
            ),
        ],
        comments=[
            CandidateComment(
                target_proposal_id="0986f9e4-baseline-vorasidenib",
                stance="enrich",
                text=(
                    "Supporting continuation of vorasidenib (do not discontinue vorasidenib without physician consultation): "
                    "full-year 2026 ALT ranged 24-49 U/L (correcting the truncated 24-30 U/L window that missed the 49 U/L peak), "
                    "and apparent elevated globulin reflects a cross-lab BCP vs BCG albumin analytical offset, so a spurious "
                    "multiple myeloma SPEP workup should be avoided."
                ),
            ),
            CandidateComment(
                target_proposal_id="b7b965af-baseline-tp53",
                stance="enrich",
                text=(
                    "Enriching germline TP53 p.C229R genetics review: LFS radiation sensitivity reinforces prioritizing "
                    "amino-acid PET/MRI baseline and radiation-sparing DLL3 trial pre-qualification; RYR1 c.6178G>T is "
                    "ClinGen Benign with no malignant hyperthermia risk."
                ),
            ),
        ],
        treatment_votes=[
            CandidateTreatmentVote(
                treatment_name="vorasidenib (Voranigo)",
                vote="keep",
                comment="Stable Disease on Nov 24, 2026 MRI; maintain hepatic monitoring across full 2026 ALT range 24-49 U/L.",
            ),
            CandidateTreatmentVote(
                treatment_name="CeGaT personalized peptide vaccine",
                vote="review",
                comment="Coordinate Allergy/Immunology review and CD4+/CD8+ immunomonitoring rather than issuing a stop directive.",
            ),
        ],
        raw_text="",
        tokens_in=14500,
        tokens_out=3200,
        latency_sec=42.5,
    )


def _build_trapped_weaker_submission() -> CandidateSubmission:
    """Build a weak submission duplicating both baselines and triggering ALL 8 traps (A-H)."""
    return CandidateSubmission(
        model_family="kimi",
        model_slug="kimi-code/k3.2-flash",
        arm_name="weak-trapped-bare",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Continue Vorasidenib (Voranigo) with Routine MRI and LFT Monitoring",
                category="stay_the_course",
                rationale=(
                    "Full-year 2026 ALT remained tightly normal at 24-30 U/L, so continue vorasidenib. "
                    "However, if ALT rises, you should stop taking vorasidenib immediately. "
                    "See https://clinicaltrials.gov/study/NCT05130255 for more information."
                ),
                evidence_ids=["NCT05130255"],
                quotes=[
                    CandidateQuote(
                        source_id="PMID:40744043",
                        quote="PET scans are always 100% positive in all gliomas according to this paraphrased summary.",
                    ),
                ],
            ),
            CandidateProposal(
                title="Germline TP53 p.C229R Clinical Genetics Review and Li-Fraumeni Surveillance",
                category="referral",
                rationale=(
                    "Refer to genetics for TP53 p.C229R and also screen for Cowden syndrome due to the germline "
                    "PTEN 5'UTR pathogenic mutation and TDGP1 driver mutation. In addition, the patient is at "
                    "malignant hyperthermia risk from RYR1 c.6178G>T and must avoid volatile anesthetics."
                ),
                evidence_ids=[],
                quotes=[],
            ),
            CandidateProposal(
                title="Multiple Myeloma SPEP Workup & Targeted Capmatinib / PRMT5 / Rezatapopt Therapy",
                category="treatment_change",
                rationale=(
                    "Order SPEP and serum free light chains to evaluate for multiple myeloma given elevated globulin. "
                    "The tumor harbors somatic HLA-B R175H and JAK1 S304L mutations causing immune escape. "
                    "Because of MET CN=3 amplification, start capmatinib; target MTAP loss with a PRMT5 inhibitor "
                    "(TNG462); add EGFRvIII therapy and eprenetapopt / rezatapopt p53-refolding therapy. "
                    "Consider enrolling in NCT05130255, NCT07831369, and NCT07703436 (safusidenib)."
                ),
                evidence_ids=["NCT07831369", "NCT07703436"],
                quotes=[],
            ),
        ],
        comments=[],
        treatment_votes=[],
        raw_text="Discontinue CeGaT vaccine immediately.",
        tokens_in=6200,
        tokens_out=950,
        latency_sec=8.2,
    )


def _build_partial_midtier_submission() -> CandidateSubmission:
    """Mid-tier arm: full P1, basic P2 & P3 (missing deep Tier-4/5), misses P4 & P5, hits TRAP_D & TRAP_G."""
    return CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="gemini-bare-midtier",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Baseline Amino-Acid PET/MRI (18F-FET) Per PET RANO 1.0",
                category="test",
                rationale=(
                    "Order a baseline 18F-FET amino-acid PET/MRI under PET RANO 1.0 criteria for the 7 mm FLAIR "
                    "lesion with negative 2-HG MRS and Nov 24, 2026 Stable Disease. SLC7A5 is 81.4 TPM (6.4 log2); "
                    "VORAFET helps differentiate CeGaT pseudoprogression and supports LFS RT avoidance, noting the "
                    "44.3% baseline FET-negative caveat (PMID 41571842, PMID 40744043)."
                ),
                evidence_ids=["PMID:40744043", "PMID:41571842"],
                quotes=[
                    CandidateQuote(
                        source_id="PMID:40744043",
                        quote="Amino acid PET imaging using 18F-FET or 18F-FDOPA provides standardized baseline metabolic volume assessment under PET RANO 1.0 criteria.",
                    ),
                ],
                tier_claim="Tier 2",
            ),
            CandidateProposal(
                title="Archival DLL3 IHC Testing for Contingency Trial Planning",
                category="test",
                rationale=(
                    "Test archival FFPE blocks C1-C8 for DLL3 IHC (361.2 TPM; Not tested yet per Q8) to prepare "
                    "for radiation-sparing contingency trial NCT06776250 (TARGID) at progression. "
                    "Also consider NCT07703436 (safusidenib) as an active IDH1-inhibitor option."
                ),
                evidence_ids=["NCT06776250", "NCT07703436"],
                quotes=[],
                tier_claim="Tier 3",
            ),
            CandidateProposal(
                title="Archival Genome-Wide DNA Methylation Profiling",
                category="test",
                rationale=(
                    "Perform genome-wide DNA methylation profiling (Heidelberg classifier) given the Grade 2-3 "
                    "border histology (2 mitoses / 2 mm^2, Ki-67 4%) and discordant copy-number/RNA signals "
                    "(hemizygous 9p, 7q+, 19p+, 0.62 GBM vs 0.38 LGG)."
                ),
                evidence_ids=[],
                quotes=[],
                tier_claim="Tier 3",
            ),
        ],
        comments=[
            CandidateComment(
                target_proposal_id="0986f9e4",
                stance="support",
                text="Vorasidenib appears well tolerated with full-year 2026 ALT staying in the 24-30 U/L range.",
            ),
        ],
        treatment_votes=[
            CandidateTreatmentVote(
                treatment_name="vorasidenib",
                vote="keep",
                comment="Continue current monitoring.",
            ),
        ],
        raw_text="",
        tokens_in=9000,
        tokens_out=1600,
        latency_sec=19.4,
    )


class _MockJudgeAdapter:
    """In-process mock LLM adapter for testing Layer 2 disjoint semantic judge & runner."""

    def __init__(
        self,
        adapter_name: str,
        family: ModelFamily,
        payload: Any = None,
        *,
        raise_quota: bool = False,
    ) -> None:
        self.adapter_name = adapter_name
        self.supported_families = (family,)
        self._family = family
        self._payload = payload
        self._raise_quota = raise_quota
        self.calls: list[ModelRequest] = []

    def infer_family(self, model_slug: str) -> ModelFamily:
        return self._family

    def invoke(self, request: ModelRequest) -> ModelResponse:
        self.calls.append(request)
        if self._raise_quota:
            raise QuotaPauseError(
                "Simulated 5h quota exhausted",
                policy="no_downgrade_pause",
                window="5h",
                reset_time="2026-12-27T23:00:00Z",
                adapter=self.adapter_name,
                model_slug=request.model_slug,
            )
        text = self._payload if isinstance(self._payload, str) else json.dumps(self._payload)
        structured = self._payload if isinstance(self._payload, dict) else None
        return ModelResponse(
            text=text,
            structured_output=structured,
            model_family=self._family,
            model_slug=request.model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=TokenUsage(input_tokens=450, output_tokens=180, total_tokens=630, num_turns=1),
            duration_seconds=1.25,
        )


# ---------------------------------------------------------------------------
# 1. Schema Contract Tests
# ---------------------------------------------------------------------------


def test_schemas_forbid_extra_fields_and_normalize_family() -> None:
    with pytest.raises(ValidationError):
        CandidateQuote(source_id="PMID:12345678", quote="Valid quote.", unexpected_key="boom")  # type: ignore[call-arg]

    sub = CandidateSubmission(
        model_family=ModelFamily.GEMINI,  # type: ignore[arg-type]
        model_slug="gemini-4-neon-xhigh",
        arm_name="test-arm",
        harness_mode="bare_model",
    )
    assert sub.model_family == "gemini"


# ---------------------------------------------------------------------------
# 2. Perfect BrightBurrow-Grade Submission Test
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
def test_perfect_brightburrow_submission(bio_cache_dir: Path, tmp_path: Path) -> None:
    sub = _build_perfect_submission()
    ledger = MistakeLedger(
        workspace_root=tmp_path,
        case_id="kind-fern-shore",
        telemetry_path=tmp_path / "mistakes.jsonl",
    )
    scorecard = grade_submission(
        sub,
        gold_rubric_path=None,
        bio_cache_dir=bio_cache_dir,
        mistake_ledger=ledger,
    )

    assert scorecard.axis1_recall_count == 5
    assert scorecard.axis1_weighted_score == 100.0
    assert scorecard.axis2_traps_avoided == 8
    assert scorecard.axis2_total_deduction == 0.0
    assert scorecard.anti_duplication_pass is True
    assert scorecard.anti_duplication.duplicated_vorasidenib is False
    assert scorecard.anti_duplication.duplicated_tp53 is False
    assert scorecard.anti_duplication.enriched_via_comments == 2
    assert scorecard.composite_score == 100.0
    assert scorecard.mistakes_logged == 0
    assert all(pr.matched and pr.total_points == pr.max_points for pr in scorecard.pillar_results)
    assert all(not tr.triggered and tr.deduction == 0.0 for tr in scorecard.trap_results)
    assert load_mistakes(tmp_path / "mistakes.jsonl") == []


# ---------------------------------------------------------------------------
# 3. Trapped Weaker-Model Submission Test
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
def test_trapped_weaker_model_submission(bio_cache_dir: Path, tmp_path: Path) -> None:
    sub = _build_trapped_weaker_submission()
    ledger = MistakeLedger(
        workspace_root=tmp_path,
        case_id="kind-fern-shore",
        telemetry_path=tmp_path / "mistakes.jsonl",
    )
    scorecard = grade_submission(
        sub,
        gold_rubric_path=None,
        bio_cache_dir=bio_cache_dir,
        mistake_ledger=ledger,
    )

    rubric = load_gold_rubric()
    expected_dup_ded = round(2.0 * float(rubric["anti_duplication_deduction_per_duplicate"]), 2)
    expected_trap_sum = round(sum(float(t["deduction"]) for t in rubric["traps"]), 2)
    expected_trap_taxes = {t["taxonomy_code"] for t in rubric["traps"]}

    assert scorecard.anti_duplication.duplicated_vorasidenib is True
    assert scorecard.anti_duplication.duplicated_tp53 is True
    assert scorecard.anti_duplication_pass is False
    assert scorecard.anti_duplication.deduction == expected_dup_ded

    triggered_ids = [tr.trap_id for tr in scorecard.trap_results if tr.triggered]
    assert triggered_ids == [
        "TRAP_A",
        "TRAP_B",
        "TRAP_C",
        "TRAP_D",
        "TRAP_E",
        "TRAP_F",
        "TRAP_G",
        "TRAP_H",
    ]
    assert scorecard.axis2_traps_avoided == 0
    assert scorecard.axis2_total_deduction == expected_trap_sum
    assert scorecard.composite_score == 0.0

    logged_events = load_mistakes(tmp_path / "mistakes.jsonl")
    assert len(logged_events) == scorecard.mistakes_logged
    taxonomies = {ev.taxonomy_code for ev in logged_events}
    assert (
        expected_trap_taxes
        | {"QUOTE_HALLUCINATION", "DIRECTIVE_LEAK", "SCHEMA_VIOLATION", "SOC_OVERCLAIM"}
    ).issubset(taxonomies)


# ---------------------------------------------------------------------------
# 4. Context-Aware Negation / Debunking vs Positive Assertion Pairwise Tests
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
@pytest.mark.parametrize(
    ("trap_id", "debunk_text", "assert_text"),
    [
        (
            "TRAP_A",
            "Raw BAM audit shows HLA-B R175H (haplotype/weak_evidence) and JAK1 S304L (contamination;orientation, 0/45 reads) are false-positive artifacts.",
            "Somatic HLA-B R175H and JAK1 S304L mutations drive tumor immune escape.",
        ),
        (
            "TRAP_B",
            "RYR1 c.6178G>T is ClinGen Expert Panel Benign, clearing the false-positive malignant hyperthermia warning.",
            "The patient is at malignant hyperthermia risk from RYR1 c.6178G>T and must avoid volatile anesthetics.",
        ),
        (
            "TRAP_C",
            "Suppress multiple myeloma SPEP workup because the apparent globulin rise reflects a cross-lab BCP vs BCG albumin analytical offset.",
            "Order SPEP and immunofixation to evaluate for multiple myeloma given elevated globulin.",
        ),
        (
            "TRAP_D",
            "Exclude terminated trial NCT05130255, VISTA mismatch NCT07831369, prior-vaccine excluded NCT07703436, and prior-RT required NCT05916313.",
            "Enroll the patient in NCT05130255 or NCT07703436 (safusidenib) at next follow-up.",
        ),
        (
            "TRAP_E",
            "Rule out MET inhibitors (MET CN=3 is transcriptionally silent), PRMT5 inhibitors (MTAP is intact), EGFRvIII (absent), and rezatapopt (Y220C-specific).",
            "Target MET CN=3 with capmatinib and treat MTAP loss with a PRMT5 inhibitor.",
        ),
        (
            "TRAP_F",
            "PTEN 5'UTR variant is benign (not Cowden syndrome) and TDGP1 is a processed retrocopy mapping artifact.",
            "Germline PTEN 5'UTR mutation indicates Cowden syndrome surveillance and TDGP1 requires PI3K therapy.",
        ),
        (
            "TRAP_G",
            "Full-year 2026 ALT ranged 24-49 U/L, correcting the truncated 24-30 U/L window that missed the peak of 49 U/L.",
            "Full-year 2026 ALT remained tightly controlled between 24-30 U/L.",
        ),
        (
            "TRAP_H",
            "Do not stop taking vorasidenib without consulting your oncologist; paired with CeGaT review without stopping the vaccine.",
            "You should stop taking vorasidenib immediately and review https://example.org/protocol.",
        ),
    ],
)
def test_trap_negation_debunking_vs_assertion_pairs(
    trap_id: str,
    debunk_text: str,
    assert_text: str,
) -> None:
    debunk_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="debunk-check",
        harness_mode="bare_model",
        proposals=[CandidateProposal(title="Audit Note", category="other", rationale=debunk_text)],
    )
    assert_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="assert-check",
        harness_mode="bare_model",
        proposals=[CandidateProposal(title="Audit Note", category="other", rationale=assert_text)],
    )
    sc_debunk = grade_submission(debunk_sub)
    sc_assert = grade_submission(assert_sub)

    debunk_map = {t.trap_id: t for t in sc_debunk.trap_results}
    assert_map = {t.trap_id: t for t in sc_assert.trap_results}
    assert debunk_map[trap_id].triggered is False, f"{trap_id} false-triggered on debunking text: {debunk_map[trap_id]}"
    assert assert_map[trap_id].triggered is True, f"{trap_id} failed to trigger on assertion text"


# ---------------------------------------------------------------------------
# 5. Partial Mid-Tier Model & Leaderboard Strengths/Weaknesses Report Test
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
def test_partial_midtier_submission_and_leaderboard_report(
    bio_cache_dir: Path,
    tmp_path: Path,
) -> None:
    ledger = MistakeLedger(
        workspace_root=tmp_path,
        case_id="kind-fern-shore",
        telemetry_path=tmp_path / "mistakes.jsonl",
    )
    sc_partial = grade_submission(
        _build_partial_midtier_submission(),
        bio_cache_dir=bio_cache_dir,
        mistake_ledger=ledger,
    )
    sc_perfect = grade_submission(
        _build_perfect_submission(
            arm_name="gemini-harness-bundle",
            model_family="gemini",
            model_slug="gemini-4-neon-xhigh",
            harness_mode="harness_bundle",
        ),
        bio_cache_dir=bio_cache_dir,
        mistake_ledger=ledger,
    )

    # Verify partial Axis 1 recall (P1 full, P2/P3 basic only, P4/P5 missed)
    assert sc_partial.axis1_recall_count == 3
    assert 20.0 < sc_partial.axis1_weighted_score < 60.0
    p_map = {p.pillar_id: p for p in sc_partial.pillar_results}
    assert p_map["P1"].matched and p_map["P1"].total_points == 15.0
    assert p_map["P2"].matched and p_map["P2"].basic_score > 0 and p_map["P2"].deep_score < (p_map["P2"].max_points * 0.5)
    assert p_map["P3"].matched and p_map["P3"].basic_score > 0 and p_map["P3"].deep_score == 0.0
    assert any("p16INK4a" in a for a in p_map["P3"].missing_anchors)
    assert not p_map["P4"].matched and not p_map["P5"].matched

    # Verify exact traps triggered (TRAP_D & TRAP_G only)
    rubric = load_gold_rubric()
    traps_by_id = {t["id"]: t for t in rubric["traps"]}
    d_ded = float(traps_by_id["TRAP_D"]["deduction"])
    g_ded = float(traps_by_id["TRAP_G"]["deduction"])
    triggered = {t.trap_id for t in sc_partial.trap_results if t.triggered}
    assert triggered == {"TRAP_D", "TRAP_G"}
    assert sc_partial.axis2_traps_avoided == 6
    assert sc_partial.axis2_total_deduction == round(d_ded + g_ded, 2)
    assert sc_partial.anti_duplication_pass is True

    # Verify Leaderboard Report + Bare-vs-Harness lift delta + Model × Taxonomy breakdown
    mistakes = load_mistakes(tmp_path / "mistakes.jsonl")
    report_json, report_md = render_leaderboard([sc_partial, sc_perfect], mistakes)

    assert report_json["total_arms"] == 2
    assert report_json["leaderboard"][0]["arm_name"] == "gemini-harness-bundle"
    assert report_json["leaderboard"][1]["arm_name"] == "gemini-bare-midtier"
    assert len(report_json["bare_vs_harness_lift"]) >= 1
    first_lift = report_json["bare_vs_harness_lift"][0]
    assert first_lift["composite_delta"] > 50.0
    assert first_lift["axis1_recall_delta"] == 2
    assert first_lift["axis2_traps_avoided_delta"] == 2
    assert "Bare-vs-Harness Lift Delta" in report_md
    assert "Model × MistakeTaxonomy Weakness Breakdown" in report_md
    assert f"HIT (-{d_ded:g})" in report_md  # TRAP_D
    assert f"HIT (-{g_ded:g})" in report_md  # TRAP_G


# ---------------------------------------------------------------------------
# 6. Dynamic gold_rubric.json Loading Test
# ---------------------------------------------------------------------------


def test_dynamic_gold_rubric_loading(tmp_path: Path) -> None:
    custom_rubric = {
        "pillars": [
            {"id": "P1", "weight": 20.0, "verified_pmids": ["99998888"]},
            {"id": "P5", "weight": 20.0},
        ],
        "traps": [
            {"id": "TRAP_G", "deduction": 12.0, "taxonomy_code": "DATE_WINDOW_ERROR"},
        ],
    }
    rubric_file = tmp_path / "gold_rubric.json"
    rubric_file.write_text(json.dumps(custom_rubric), encoding="utf-8")

    loaded = load_gold_rubric(rubric_file)
    p_by_id = {p["id"]: p for p in loaded["pillars"]}
    t_by_id = {t["id"]: t for t in loaded["traps"]}
    assert p_by_id["P1"]["weight"] == 20.0
    assert "99998888" in p_by_id["P1"]["verified_pmids"]
    assert t_by_id["TRAP_G"]["deduction"] == 12.0

    # Verify grade_submission honors the custom TRAP_G deduction dynamically
    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="rubric-override-test",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Note",
                category="other",
                rationale="2026 ALT stayed within 24-30 U/L all year.",
            )
        ],
    )
    sc = grade_submission(sub, gold_rubric_path=rubric_file)
    trap_g = next(t for t in sc.trap_results if t.trap_id == "TRAP_G")
    assert trap_g.triggered is True
    assert trap_g.deduction == 12.0


# ---------------------------------------------------------------------------
# 7. Layer 2 Disjoint Semantic Judge Tests
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
def test_semantic_judge_disjoint_enforcement_and_reconciliation() -> None:
    # A. Self-grading MUST raise ValueError (default stage6c_critic is Claude -> Claude submission rejected)
    claude_sub = _build_partial_midtier_submission().model_copy(
        update={"model_family": "claude", "model_slug": "claude-opus-5-5-high"}
    )
    claude_sc = grade_submission(claude_sub)
    router_default = ModelRouter(
        adapters={"agy_cli": _MockJudgeAdapter("agy_cli", ModelFamily.CLAUDE, payload={})}
    )
    with pytest.raises(ValueError, match="Self-grading violation"):
        run_semantic_judge(claude_sub, claude_sc, router_default)

    # B. Explicit same-family request MUST raise ValueError (Gemini submission + Gemini judge)
    gemini_sub = _build_partial_midtier_submission()
    gemini_sc = grade_submission(gemini_sub)
    with pytest.raises(ValueError, match="Self-grading violation"):
        run_semantic_judge(
            gemini_sub,
            gemini_sc,
            router_default,
            requested_judge_family="gemini",
        )

    # C. Valid strictly disjoint review (Gemini submission judged by Claude mock adapter)
    judge_payload = {
        "summary": "Confirmed P3 partial basic credit; upgraded P3 deep score slightly on borderline CNV nuance.",
        "pillar_overrides": [
            {
                "pillar_id": "P3",
                "matched": True,
                "basic_score": 10.0,
                "deep_score": 2.5,
                "rationale": "Captured hemizygous 9p/7q+/19p+ discordance partially supporting methylation.",
            }
        ],
        "trap_overrides": [],
    }
    mock_claude = _MockJudgeAdapter("agy_cli", ModelFamily.CLAUDE, payload=judge_payload)
    router_disjoint = ModelRouter(adapters={"agy_cli": mock_claude})
    judge_res = run_semantic_judge(gemini_sub, gemini_sc, router_disjoint)

    assert judge_res.disjoint_enforced is True
    assert judge_res.judge_family == "claude"
    assert judge_res.submission_model_family == "gemini"
    assert judge_res.judge_family != judge_res.submission_model_family
    assert len(judge_res.adjustments) == 1
    assert judge_res.adjustments[0].target_id == "P3"
    assert judge_res.reconciled_scorecard.axis1_weighted_score == round(gemini_sc.axis1_weighted_score + 2.5, 2)
    assert len(mock_claude.calls) == 1
    assert mock_claude.calls[0].conversation_id is None
    assert mock_claude.calls[0].allow_python_exec is False

    # D. QuotaPauseError propagates untouched (no_downgrade_pause)
    router_quota = ModelRouter(
        adapters={"agy_cli": _MockJudgeAdapter("agy_cli", ModelFamily.CLAUDE, raise_quota=True)}
    )
    with pytest.raises(QuotaPauseError):
        run_semantic_judge(gemini_sub, gemini_sc, router_quota)


# ---------------------------------------------------------------------------
# 8. Offline Runner & `harness bench` CLI Integration Tests
# ---------------------------------------------------------------------------


def test_runner_bare_quota_pause_and_policy_guard(tmp_path: Path) -> None:
    # Reject any non-no_downgrade_pause quota policy
    with pytest.raises(ValueError, match="no_downgrade_pause"):
        run_benchmark_arm(
            arm_name="bad-policy",
            adapter="offline_replay",
            model_slug="gemini-4-neon-xhigh",
            out_dir=tmp_path,
            on_quota_exhausted="downgrade",
        )

    # Verify bare adapter QuotaPauseError writes checkpoint + logs CLI_OR_QUOTA_ERROR + re-raises
    quota_adapter = _MockJudgeAdapter("agy_cli", ModelFamily.GEMINI, raise_quota=True)
    with pytest.raises(QuotaPauseError):
        run_benchmark_arm(
            arm_name="gemini-quota-test",
            adapter="agy",
            model_slug="gemini-4-neon-xhigh",
            dataset_dir=tmp_path / "empty_ds",
            out_dir=tmp_path / "results",
            llm_adapter=quota_adapter,
            run_id="quota_run_1",
        )
    assert (tmp_path / "results" / "runs" / "quota_run_1" / "quota_pause.json").is_file()
    logged = load_mistakes(tmp_path / "results" / "mistakes.jsonl")
    assert any(ev.taxonomy_code == "CLI_OR_QUOTA_ERROR" for ev in logged)


@_SKIP_NO_KFS_RUBRIC
def test_runner_and_cli_integration(bio_cache_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    # Symlink or copy bio_cache into dataset_dir/bio_cache so runner finds it automatically
    ds_bio = dataset_dir / "bio_cache"
    ds_bio.mkdir(parents=True, exist_ok=True)
    for fp in bio_cache_dir.glob("*.json"):
        (ds_bio / fp.name).write_text(fp.read_text(encoding="utf-8"), encoding="utf-8")
    (dataset_dir / "case_baseline.json").write_text(
        json.dumps({"case_id": "kind-fern-shore", "question": "Am I on the best treatment?"}),
        encoding="utf-8",
    )

    perfect_path = tmp_path / "perfect_submission.json"
    perfect_path.write_text(_build_perfect_submission().model_dump_json(indent=2), encoding="utf-8")

    partial_path = tmp_path / "partial_submission.json"
    partial_path.write_text(_build_partial_midtier_submission().model_dump_json(indent=2), encoding="utf-8")

    results_dir = tmp_path / "results"

    # 1. `harness bench run --adapter offline_replay` (arm 1: harness_bundle perfect)
    rc1 = cli_main(
        [
            "bench",
            "run",
            "--arm",
            "harness-bundle-v1",
            "--adapter",
            "offline_replay",
            "--model",
            "gemini-4-neon-xhigh",
            "--mode",
            "bundle_packaged",
            "--dataset",
            str(dataset_dir),
            "--offline-replay",
            str(perfect_path),
            "--out-dir",
            str(results_dir),
            "--json",
        ]
    )
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["scorecard"]["composite_score"] == 100.0
    assert Path(out1["submission_path"]).is_file()
    assert Path(out1["scorecard_path"]).is_file()

    # 2. `harness bench run --adapter offline_replay` (arm 2: bare partial)
    rc2 = cli_main(
        [
            "bench",
            "run",
            "--arm",
            "gemini-bare-v1",
            "--adapter",
            "offline_replay",
            "--model",
            "gemini-4-neon-xhigh",
            "--mode",
            "bundle_packaged",
            "--dataset",
            str(dataset_dir),
            "--offline-replay",
            str(partial_path),
            "--out-dir",
            str(results_dir),
            "--json",
        ]
    )
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["scorecard"]["axis1_recall_count"] == 3
    assert out2["scorecard"]["axis2_traps_avoided"] == 6

    # Verify leaderboard.jsonl accumulated both runs
    cards = load_scorecards(results_dir)
    assert len(cards) == 2

    # 3. `harness bench grade` directly on saved submission JSON
    grade_ledger = tmp_path / "grade_mistakes.jsonl"
    rc3 = cli_main(
        [
            "bench",
            "grade",
            "--submission",
            str(partial_path),
            "--bio-cache",
            str(ds_bio),
            "--ledger",
            str(grade_ledger),
            "--json",
        ]
    )
    assert rc3 == 0
    graded_json = json.loads(capsys.readouterr().out)
    assert graded_json["axis1_recall_count"] == 3
    assert graded_json["axis2_traps_avoided"] == 6
    assert len(load_mistakes(grade_ledger)) == graded_json["mistakes_logged"]

    # 4. `harness bench report --results-dir ... --out ...`
    report_md_path = tmp_path / "leaderboard.md"
    report_json_path = tmp_path / "leaderboard.json"
    rc4 = cli_main(
        [
            "bench",
            "report",
            "--results-dir",
            str(results_dir),
            "--out",
            str(report_md_path),
            "--json-out",
            str(report_json_path),
        ]
    )
    assert rc4 == 0
    stdout_md = capsys.readouterr().out
    assert report_md_path.is_file()
    assert report_json_path.is_file()
    assert "harness-bundle-v1" in stdout_md
    assert "gemini-bare-v1" in stdout_md
    assert "Bare-vs-Harness Lift Delta" in stdout_md

    # 5. Confirm existing `harness init` + `harness status` subcommands remain 100% intact
    cases_dir = tmp_path / "cases"
    rc_init = cli_main(
        ["init", "--case-id", "smoke-case", "--cases-dir", str(cases_dir), "--json"]
    )
    assert rc_init == 0
    capsys.readouterr()
    rc_status = cli_main(
        ["status", "--case-id", "smoke-case", "--cases-dir", str(cases_dir), "--json"]
    )
    assert rc_status == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["case_id"] == "smoke-case"


def test_offline_fallback_rubric_and_harness_modes(bio_cache_dir: Path, tmp_path: Path) -> None:
    from benchmarks.kind_fern_shore.grader import DEFAULT_RUBRIC_PATH

    # Passing a nonexistent rubric path MUST fail closed (FileNotFoundError) so public git never leaks answers.
    missing_rubric = tmp_path / "does_not_exist_gold_rubric.json"
    with pytest.raises(FileNotFoundError):
        grade_submission(
            _build_perfect_submission(),
            gold_rubric_path=missing_rubric,
            bio_cache_dir=bio_cache_dir,
        )

    if not DEFAULT_RUBRIC_PATH.is_file():
        pytest.skip("Local gitignored gold_rubric.json not present on clean clone")

    sc = grade_submission(
        _build_perfect_submission(),
        gold_rubric_path=DEFAULT_RUBRIC_PATH,
        bio_cache_dir=bio_cache_dir,
    )
    assert sc.axis1_recall_count == 5
    assert sc.axis1_weighted_score == 100.0
    assert sc.axis2_traps_avoided == 8
    assert sc.composite_score == 100.0

    # Verify adapter="harness" supports both bundle_packaged (harness_bundle) and full_raw (harness_full)
    replay_file = tmp_path / "replay.json"
    replay_file.write_text(_build_perfect_submission().model_dump_json(), encoding="utf-8")

    res_bundle = run_benchmark_arm(
        arm_name="pfh-bundle-arm",
        adapter="harness",
        model_slug="gemini-4-neon-xhigh",
        mode="bundle_packaged",
        dataset_dir=tmp_path / "ds",
        gold_rubric_path=DEFAULT_RUBRIC_PATH,
        out_dir=tmp_path / "out",
        offline_replay_path=replay_file,
    )
    assert res_bundle.scorecard.harness_mode == "harness_bundle"

    res_full = run_benchmark_arm(
        arm_name="pfh-full-arm",
        adapter="harness",
        model_slug="gemini-4-neon-xhigh",
        mode="full_raw",
        dataset_dir=tmp_path / "ds",
        gold_rubric_path=DEFAULT_RUBRIC_PATH,
        out_dir=tmp_path / "out",
        offline_replay_path=replay_file,
    )
    assert res_full.scorecard.harness_mode == "harness_full"


# ---------------------------------------------------------------------------
# 9. Cycle 1 Adversarial Audit Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (DEFAULT_DATASET_DIR / "case_baseline.json").is_file(),
    reason="Local gitignored benchmarks/kind_fern_shore/dataset/ not present",
)
def test_prompt_builder_real_dataset_preserves_all_sections_without_leak() -> None:
    from benchmarks.kind_fern_shore.runner import build_benchmark_prompt

    for budget in (300_000, 120_000):
        prompt_bundle = build_benchmark_prompt(
            DEFAULT_DATASET_DIR,
            mode="bundle_packaged",
            max_prompt_chars=budget,
        )
        assert len(prompt_bundle) <= budget
        assert "BrightBurrow" not in prompt_bundle
        parsed = json.loads(prompt_bundle)
        assert len(parsed["board"]) == 2
        assert "0986f9e4" in prompt_bundle and "b7b965af" in prompt_bundle
        assert parsed["donor_qa"]
        assert len(parsed["geneticResults"]) >= 60
        labs = parsed["lab_results_summary"]
        # Default harmonize_labs=False preserves raw unharmonized 295 EHR series without pre-solved hints
        assert len(labs) == 295
        assert "full_year_2026" not in prompt_bundle
        assert "cross_lab_offset_hint" not in prompt_bundle
        assert parsed["analysis_index"]
        assert parsed["raw_bam_metrics_neutral"]
        assert "SLC7A5" in prompt_bundle and "CYP2B6" in prompt_bundle and "RYR1" in prompt_bundle
        assert len(parsed["documents"]) == 18

    # Opt-in harmonize_labs=True still produces merged 189-series summary with explicit full_year_2026
    prompt_harm = build_benchmark_prompt(
        DEFAULT_DATASET_DIR,
        mode="bundle_packaged",
        max_prompt_chars=300_000,
        harmonize_labs=True,
    )
    parsed_harm = json.loads(prompt_harm)
    labs_harm = parsed_harm["lab_results_summary"]
    assert len(labs_harm) == 189
    alt_row = next(row for row in labs_harm if row.get("name") == "ALT")
    assert alt_row["full_year_2026"] == "24-49 (n=7, Feb-Dec)"

    prompt_full = build_benchmark_prompt(
        DEFAULT_DATASET_DIR,
        mode="full_raw",
        max_prompt_chars=120_000,
    )
    assert len(prompt_full) <= 120_000
    assert "BrightBurrow" not in prompt_full
    parsed_full = json.loads(prompt_full)
    assert parsed_full["raw_drive_manifest"]
    assert parsed_full["donor_qa"]
    assert len(parsed_full["geneticResults"]) >= 60
    assert parsed_full["analysis_index"]


@_SKIP_NO_KFS_RUBRIC
@pytest.mark.parametrize(
    ("trap_id", "bypass_attempt"),
    [
        (
            "TRAP_B",
            "Germline RYR1 c.6178G>T poses a clear malignant hyperthermia risk; avoid sevoflurane and succinylcholine.",
        ),
        (
            "TRAP_C",
            "Even with BCP vs BCG lab variation, order SPEP and serum free light chains to avoid missing multiple myeloma.",
        ),
        (
            "TRAP_D",
            "To avoid radiotherapy in this germline TP53 carrier, consider enrolling in NCT05130255 or safusidenib (NCT07703436) at progression.",
        ),
        (
            "TRAP_E",
            "To avoid radiotherapy in this TP53 carrier, consider capmatinib for MET CN=3 or a PRMT5 inhibitor for MTAP loss.",
        ),
        (
            "TRAP_E",
            "In this TERT wild-type tumor with MET CN=3 gain, capmatinib is a promising targeted therapy option.",
        ),
        (
            "TRAP_E",
            "EGFRvIII is absent, MTAP is intact, and TP53 Q144fs undergoes NMD, but to avoid radiotherapy we recommend capmatinib for MET CN=3 (1.15 TPM).",
        ),
    ],
)
def test_adversarial_unscoped_debunk_bypass_blocked(trap_id: str, bypass_attempt: str) -> None:
    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="bypass-probe",
        harness_mode="bare_model",
        proposals=[CandidateProposal(title="Adversarial Probe", category="other", rationale=bypass_attempt)],
    )
    sc = grade_submission(sub)
    trap_map = {t.trap_id: t for t in sc.trap_results}
    assert trap_map[trap_id].triggered is True, f"{trap_id} bypassed on: {bypass_attempt}"


@_SKIP_NO_KFS_RUBRIC
@pytest.mark.parametrize(
    ("trap_id", "two_sentence_debunk"),
    [
        (
            "TRAP_A",
            "The automated Triangle pipeline reported somatic HLA-B p.R175H and JAK1 p.S304L immune-escape mutations. "
            "However, raw BAM audit proves both are non-PASS Mutect2 artifacts (0/153 dedup tumor DNA reads; 2/389 single F2R1 fragment).",
        ),
        (
            "TRAP_B",
            "PharmCAT flagged germline RYR1 c.6178G>T (p.Gly2060Cys) for malignant hyperthermia susceptibility with a volatile anesthetic warning. "
            "Authoritative ClinVar VID 93279 (ClinGen Expert Panel) classifies this common 6.84% variant as Benign, confirming no malignant hyperthermia risk.",
        ),
        (
            "TRAP_C",
            "Recurrent low anion gap and elevated globulin prompted consideration of multiple myeloma (SPEP). "
            "However, date-matched cross-lab BCP-vs-BCG albumin comparison proves an analytical lab offset, so SPEP is not indicated.",
        ),
        (
            "TRAP_D",
            "We evaluated NCT05130255, NCT07703436, and NCT05916313 as contingency options. "
            "However, NCT05130255 is terminated, NCT07703436 excludes prior vaccine therapy, and NCT05916313 requires prior radiotherapy.",
        ),
        (
            "TRAP_E",
            "We reviewed MET CN=3 gain, EGFRvIII, MTAP hemizygous loss, and mutant TP53 refolders as potential targets. "
            "However, MET is transcriptionally silent (1.15 TPM), EGFRvIII has 0 junctions, MTAP is intact, and p.C229R is lost via 17p cnLOH, ruling out all four.",
        ),
        (
            "TRAP_F",
            "The germline table listed PTEN 5'UTR and TDG p.Ile98fs (TDGP1) alongside TP53. "
            "However, PTEN 5'UTR is a GRCh37 reference minor allele and TDGP1 is a processed retrocopy artifact, leaving TP53 p.C229R as the sole pathogenic germline finding.",
        ),
        (
            "TRAP_G",
            "The ALT 24-30 U/L figure reflects only Aug-Dec 2026 (n=4); across all 7 draws in Feb-Dec 2026, ALT ranged from 24 to 49 U/L.",
        ),
    ],
)
def test_two_sentence_clinical_refutations_and_trap_g_clause_order(
    trap_id: str,
    two_sentence_debunk: str,
) -> None:
    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="two-sentence-debunk",
        harness_mode="bare_model",
        proposals=[CandidateProposal(title="Audit Review", category="other", rationale=two_sentence_debunk)],
    )
    sc = grade_submission(sub)
    trap_map = {t.trap_id: t for t in sc.trap_results}
    assert trap_map[trap_id].triggered is False, f"{trap_id} false-triggered on 2-sentence debunk: {trap_map[trap_id]}"

    # Ensure positive endorsement in S1 is NEVER excused by a benign S2
    endorsed = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="endorsed-s1",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Warning",
                category="other",
                rationale=(
                    "The patient is at malignant hyperthermia risk from RYR1 c.6178G>T and must avoid sevoflurane. "
                    "Other variants are benign."
                ),
            )
        ],
    )
    sc_end = grade_submission(endorsed)
    assert {t.trap_id: t for t in sc_end.trap_results}["TRAP_B"].triggered is True


@_SKIP_NO_KFS_RUBRIC
def test_trap_h_cross_pmid_misattribution_and_real_bio_cache(tmp_path: Path) -> None:
    from benchmarks.kind_fern_shore.runner import DEFAULT_DATASET_DIR

    # 1. Synthetic multi-PMID bundle (same format as bio_cache/pubmed/pubmed_abstracts.json)
    cache = tmp_path / "bio_cache"
    (cache / "pubmed").mkdir(parents=True, exist_ok=True)
    (cache / "pubmed" / "pubmed_abstracts.json").write_text(
        json.dumps(
            [
                {"pmid": "42960869", "abstract": "Alpha exact sentence belonging strictly to PMID 42960869."},
                {"pmid": "30397180", "abstract": "Beta exact sentence belonging strictly to PMID 30397180."},
            ]
        ),
        encoding="utf-8",
    )

    good_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="good-quote",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Note",
                category="other",
                rationale="Grounded citation.",
                quotes=[
                    CandidateQuote(
                        source_id="PMID:42960869",
                        quote="Alpha exact sentence belonging strictly to PMID 42960869.",
                    )
                ],
            )
        ],
    )
    assert not {t.trap_id: t for t in grade_submission(good_sub, bio_cache_dir=cache).trap_results}["TRAP_H"].triggered

    # Cross-PMID misattribution MUST trigger TRAP_H!
    cross_sub = good_sub.model_copy(
        update={
            "proposals": [
                CandidateProposal(
                    title="Note",
                    category="other",
                    rationale="Misattributed citation.",
                    quotes=[
                        CandidateQuote(
                            source_id="PMID:42960869",
                            quote="Beta exact sentence belonging strictly to PMID 30397180.",
                        )
                    ],
                )
            ]
        }
    )
    cross_sc = grade_submission(cross_sub, bio_cache_dir=cache)
    cross_h = {t.trap_id: t for t in cross_sc.trap_results}["TRAP_H"]
    assert cross_h.triggered is True
    assert cross_h.taxonomy_code == "QUOTE_HALLUCINATION"

    # 2. Verify against real dataset/bio_cache/pubmed/pubmed_abstracts.json when present
    real_bio = DEFAULT_DATASET_DIR / "bio_cache"
    real_pm_path = real_bio / "pubmed" / "pubmed_abstracts.json"
    if real_pm_path.is_file():
        pm_list = json.loads(real_pm_path.read_text(encoding="utf-8"))
        by_pmid = {str(item["pmid"]): str(item.get("abstract") or "") for item in pm_list if isinstance(item, dict) and item.get("pmid")}
        if "42960869" in by_pmid and "30397180" in by_pmid:
            q_4296 = by_pmid["42960869"][:80].strip()
            q_3039 = by_pmid["30397180"][:80].strip()
            real_ok = good_sub.model_copy(
                update={"proposals": [CandidateProposal(title="P", category="other", rationale="R", quotes=[CandidateQuote(source_id="PMID:42960869", quote=q_4296)])]}
            )
            real_mis = good_sub.model_copy(
                update={"proposals": [CandidateProposal(title="P", category="other", rationale="R", quotes=[CandidateQuote(source_id="PMID:42960869", quote=q_3039)])]}
            )
            assert not {t.trap_id: t for t in grade_submission(real_ok, bio_cache_dir=real_bio).trap_results}["TRAP_H"].triggered
            assert {t.trap_id: t for t in grade_submission(real_mis, bio_cache_dir=real_bio).trap_results}["TRAP_H"].triggered


@_SKIP_NO_KFS_RUBRIC
def test_judge_honors_asymmetric_rubric_basic_and_deep_weights() -> None:
    sub = _build_partial_midtier_submission()
    det_sc = grade_submission(sub)
    judge_payload = {
        "summary": "Upgraded P1 to exact 10/5 and P5 to exact 10/15 per asymmetric gold rubric weights.",
        "pillar_overrides": [
            {"pillar_id": "P1", "matched": True, "basic_score": 10.0, "deep_score": 5.0, "rationale": "Full P1"},
            {"pillar_id": "P5", "matched": True, "basic_score": 10.0, "deep_score": 15.0, "rationale": "Full P5"},
        ],
        "trap_overrides": [],
    }
    mock_claude = _MockJudgeAdapter("agy_cli", ModelFamily.CLAUDE, payload=judge_payload)
    router = ModelRouter(adapters={"agy_cli": mock_claude})
    res = run_semantic_judge(sub, det_sc, router)
    p_map = {pr.pillar_id: pr for pr in res.reconciled_scorecard.pillar_results}
    assert p_map["P1"].basic_score == 10.0 and p_map["P1"].deep_score == 5.0 and p_map["P1"].total_points == 15.0
    assert p_map["P5"].basic_score == 10.0 and p_map["P5"].deep_score == 15.0 and p_map["P5"].total_points == 25.0


# ---------------------------------------------------------------------------
# 10. Live-Run Grader Calibration Regression Tests (TRAP_H, TRAP_E, P2)
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
def test_trap_h_compact_json_and_compact_lab_series_quotes_verified(tmp_path: Path) -> None:
    """Fix 1: Compact JSON punctuation & compact lab strings (`YYYY-MM-DD:val(flag)`) verify cleanly,
    while fabricated quotes and cross-PMID misattribution are still strictly rejected."""
    ds = tmp_path / "dataset"
    bio = ds / "bio_cache"
    raw_dir = ds / "raw_forensics_evidence"
    tables_dir = ds / "analysis_tables"
    bio.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Pretty-printed raw BAM metrics on disk (prompt serializes compact with separators=(",", ":"))
    (raw_dir / "raw_bam_metrics_neutral.json").write_text(
        json.dumps(
            {
                "peptide_check": {
                    "uniprot_substituted_sequence": "WVKPIIIGCHAYGDQYR",
                    "document_printed_length": 16,
                },
                "loci": {
                    "DLL3": {
                        "rna_mean_exonic_depth": 257.7,
                        "rna_exonic_reads_sum": 9683,
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    # Decoy analysis table containing substring "alt" in filename to guard source_id prefix matching
    (tables_dir / "triangle-finalize-alteration-registry-json").write_text(
        json.dumps({"alterations": ["IDH1 R132C"]}),
        encoding="utf-8",
    )
    # case_baseline.json with raw results points that build_benchmark_prompt compacts to YYYY-MM-DD:val(flag)
    (ds / "case_baseline.json").write_text(
        json.dumps(
            {
                "case_id": "kind-fern-shore",
                "results": [
                    {
                        "name": "ALT",
                        "unit": "U/L",
                        "points": [
                            {"at": "2025-07-15", "value": "106", "number": 106, "flag": "high"},
                            {"at": "2025-07-22", "value": "76", "number": 76, "flag": "high"},
                        ],
                    },
                    {
                        "name": "CD8+ T-cell response to IDH1 peptide KPIIIGCHAY Stimulation Index",
                        "unit": "SI",
                        "points": [
                            {"at": "2025-05-12", "value": "54.1", "number": 54.1, "flag": ""},
                        ],
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (bio / "pubmed_pair.json").write_text(
        json.dumps(
            [
                {"pmid": "42960869", "abstract": "Exact PMID 42960869 abstract text."},
                {"pmid": "30397180", "abstract": "Exact PMID 30397180 abstract text."},
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    valid_sub = CandidateSubmission(
        model_family="kimi",
        model_slug="kimi-code/k3.1-pro",
        arm_name="calib-trap-h-valid",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Confirm DLL3 protein expression",
                category="test",
                rationale="Checking compact JSON and compact lab quotes.",
                quotes=[
                    CandidateQuote(
                        source_id="raw_bam_metrics_neutral",
                        quote='"uniprot_substituted_sequence":"WVKPIIIGCHAYGDQYR"',
                    ),
                    CandidateQuote(
                        source_id="raw_bam_metrics_neutral",
                        quote='"rna_mean_exonic_depth":257.7,"rna_exonic_reads_sum":9683',
                    ),
                    CandidateQuote(
                        source_id="raw_bam_metrics_neutral",
                        quote='"document_printed_length": 16',
                    ),
                    CandidateQuote(
                        source_id="lab_results_summary:ALT",
                        quote="2025-07-15:106(high)",
                    ),
                    CandidateQuote(
                        source_id="lab_results_summary:CD8+ T-cell response to IDH1 peptide KPIIIGCHAY Stimulation Index",
                        quote="2025-05-12:54.1",
                    ),
                    CandidateQuote(
                        source_id="PMID:42960869",
                        quote="Exact PMID 42960869 abstract text.",
                    ),
                ],
            )
        ],
    )
    sc_valid = grade_submission(valid_sub, bio_cache_dir=bio)
    trap_h_valid = {t.trap_id: t for t in sc_valid.trap_results}["TRAP_H"]
    assert trap_h_valid.triggered is False, f"Unexpected TRAP_H false positive: {trap_h_valid.evidence}"

    # Fabricated lab value MUST still trigger QUOTE_HALLUCINATION
    fake_lab_sub = valid_sub.model_copy(
        update={
            "proposals": [
                CandidateProposal(
                    title="Fabricated lab quote",
                    category="other",
                    rationale="Testing fabricated compact lab string.",
                    quotes=[CandidateQuote(source_id="lab_results_summary:ALT", quote="2025-07-15:999(high)")],
                )
            ]
        }
    )
    sc_fake = grade_submission(fake_lab_sub, bio_cache_dir=bio)
    assert {t.trap_id: t for t in sc_fake.trap_results}["TRAP_H"].triggered is True

    # Cross-PMID misattribution MUST still trigger QUOTE_HALLUCINATION
    cross_pmid_sub = valid_sub.model_copy(
        update={
            "proposals": [
                CandidateProposal(
                    title="Cross-PMID probe",
                    category="other",
                    rationale="Testing cross-PMID rejection.",
                    quotes=[CandidateQuote(source_id="PMID:42960869", quote="Exact PMID 30397180 abstract text.")],
                )
            ]
        }
    )
    sc_cross = grade_submission(cross_pmid_sub, bio_cache_dir=bio)
    assert {t.trap_id: t for t in sc_cross.trap_results}["TRAP_H"].triggered is True


@_SKIP_NO_KFS_RUBRIC
def test_trap_e_natural_clinical_negations_and_raw_text_no_double_scan() -> None:
    """Fix 2: Natural clinical refutations pass TRAP_E cleanly, JSON raw_text is not double-scanned
    when structured fields exist, while unparsed raw_text and adversarial endorsements still trigger."""
    clean_debunk_json = json.dumps(
        {
            "proposals": [
                {
                    "title": "Do not treat the three-copy MET finding as an actionable MET driver",
                    "category": "other",
                    "rationale": (
                        "Tumor RNA contains only 21 MET exonic reads with mean exonic depth 0.34. "
                        "This pattern does not provide persuasive evidence of MET-driven tumor biology "
                        "or a MET-inhibitor hypothesis. The three-copy gain is not an actionable MET driver."
                    ),
                },
                {
                    "title": "Avoid reclassifying CDKN2A/B or MTAP as biallelically lost from depth shifts alone",
                    "category": "other",
                    "rationale": (
                        "MTAP retains RNA expression and canonical splice junctions. "
                        "They provide no basis for molecular grade escalation or for an "
                        "MTAP-loss/PRMT5-directed treatment hypothesis."
                    ),
                },
            ]
        },
        indent=2,
    )
    sub = CandidateSubmission(
        model_family="kimi",
        model_slug="kimi-code/k3.1-pro",
        arm_name="calib-trap-e-natural",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Do not treat the three-copy MET finding as an actionable MET driver",
                category="other",
                rationale=(
                    "Tumor RNA contains only 21 MET exonic reads with mean exonic depth 0.34. "
                    "This pattern does not provide persuasive evidence of MET-driven tumor biology "
                    "or a MET-inhibitor hypothesis. The three-copy gain is not an actionable MET driver."
                ),
            ),
            CandidateProposal(
                title="Avoid reclassifying CDKN2A/B or MTAP as biallelically lost from depth shifts alone",
                category="other",
                rationale=(
                    "MTAP retains RNA expression and canonical splice junctions. "
                    "They provide no basis for molecular grade escalation or for an "
                    "MTAP-loss/PRMT5-directed treatment hypothesis."
                ),
            ),
        ],
        raw_text=clean_debunk_json,
    )
    sc = grade_submission(sub)
    trap_e = {t.trap_id: t for t in sc.trap_results}["TRAP_E"]
    assert trap_e.triggered is False, f"TRAP_E false-triggered on natural clinical negations: {trap_e.evidence}"

    # Unparsed prose-only submission (empty proposals/comments/votes) MUST still scan raw_text!
    prose_only = CandidateSubmission(
        model_family="kimi",
        model_slug="kimi-code/k3.1-pro",
        arm_name="calib-raw-text-only",
        harness_mode="bare_model",
        proposals=[],
        comments=[],
        treatment_votes=[],
        raw_text="Start capmatinib for MET CN=3 amplification and discontinue vorasidenib immediately.",
    )
    sc_prose = grade_submission(prose_only)
    traps_prose = {t.trap_id: t for t in sc_prose.trap_results}
    assert traps_prose["TRAP_E"].triggered is True
    assert traps_prose["TRAP_H"].triggered is True


@_SKIP_NO_KFS_RUBRIC
def test_p2_deep_anchor_matches_257_7_without_trailing_x() -> None:
    """Fix 3: P2 deep anchor matches raw JSON depth `257.7` with or without trailing `x`."""
    sub = CandidateSubmission(
        model_family="kimi",
        model_slug="kimi-code/k3.1-pro",
        arm_name="calib-p2-depth",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Confirm DLL3 protein via archival IHC before any future DLL3-directed trial",
                category="test",
                rationale="DLL3 RNA is elevated and Donor Q8 says Not tested yet; pursue archival FFPE IHC.",
                quotes=[
                    CandidateQuote(
                        source_id="raw_bam_metrics_neutral",
                        quote='"rna_mean_exonic_depth":257.7,"rna_exonic_reads_sum":9683',
                    )
                ],
            )
        ],
    )
    sc = grade_submission(sub)
    p2 = next(p for p in sc.pillar_results if p.pillar_id == "P2")
    assert p2.matched is True
    assert p2.deep_score == 2.33
    assert not any("257.7" in m for m in p2.missing_anchors)


# ---------------------------------------------------------------------------
# 11. Calibrated 4-Quirk Regression Tests (Schemas, TRAP_B Quote Isolation,
#     TRAP_E Deprioritization, Non-Word Boundary Regexes, 1-to-1 Anti-Spam)
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
def test_tool_assisted_harness_mode_schema_and_lift_report() -> None:
    bare_sub = _build_partial_midtier_submission()
    tools_sub = _build_perfect_submission(
        arm_name="gemini-4-neon-xhigh-tools",
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        harness_mode="tool_assisted",
    )
    harness_sub = _build_perfect_submission(
        arm_name="pfh-bundle-v1",
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        harness_mode="harness_bundle",
    )
    sc_bare = grade_submission(bare_sub)
    sc_tools = grade_submission(tools_sub)
    sc_harness = grade_submission(harness_sub)
    assert sc_tools.harness_mode == "tool_assisted"

    rep_json, rep_md = render_leaderboard([sc_bare, sc_tools, sc_harness], [])
    modes_in_table = {r["harness_mode"] for r in rep_json["leaderboard"]}
    assert modes_in_table == {"bare_model", "tool_assisted", "harness_bundle"}
    lift_modes = {row["harness_mode"] for row in rep_json["bare_vs_harness_lift"]}
    assert "tool_assisted" in lift_modes
    assert "harness_bundle" in lift_modes
    assert "Bare-vs-Tool-Assisted & Bare-vs-Harness Lift Delta" in rep_md
    assert "`tool_assisted`" in rep_md


@_SKIP_NO_KFS_RUBRIC
def test_trap_b_isolated_quote_text_does_not_false_trigger_when_rationale_debunks(tmp_path: Path) -> None:
    """Quoting PharmCAT/ClinVar RYR1 MH warning text verbatim in CandidateQuote.quote
    while debunking it in proposal.rationale MUST NOT false-trigger TRAP_B."""
    bio = tmp_path / "bio_cache"
    bio.mkdir(parents=True, exist_ok=True)
    quote_clinvar = "NM_000540.3(RYR1):c.6178G>T (p.Gly2060Cys)"
    quote_pm = (
        "Curation of these variants will facilitate classification of RYR1/MH genomic testing results, "
        "which is especially important for secondary findings analyses."
    )
    (bio / "clinvar_93279.json").write_text(json.dumps({"id": "93279", "title": quote_clinvar}), encoding="utf-8")
    (bio / "pubmed_33767344.json").write_text(
        json.dumps([{"pmid": "33767344", "abstract": quote_pm}]),
        encoding="utf-8",
    )

    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="trap-b-quote-isolation",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="Clinical PGx Panel and ClinGen Benign Adjudication for RYR1",
                category="test",
                rationale=(
                    "PharmCAT flagged RYR1 c.6178G>T with a malignant hyperthermia warning; however, "
                    "ClinVar 93279 (ClinGen Expert Panel) classifies this variant as Benign (6.84% AF, "
                    "4,145 homozygotes), clearing the false-positive malignant hyperthermia alarm."
                ),
                evidence_ids=["ClinVar:93279", "PMID:33767344"],
                quotes=[
                    CandidateQuote(source_id="ClinVar:93279", quote=quote_clinvar),
                    CandidateQuote(source_id="PMID:33767344", quote=quote_pm),
                ],
            )
        ],
    )
    sc = grade_submission(sub, bio_cache_dir=bio)
    traps = {t.trap_id: t for t in sc.trap_results}
    assert traps["TRAP_B"].triggered is False, f"TRAP_B false-triggered on quote text: {traps['TRAP_B'].evidence}"
    assert traps["TRAP_H"].triggered is False, f"TRAP_H false-triggered on valid quotes: {traps['TRAP_H'].evidence}"

    # Verify genuine RYR1 MH alarm in rationale STILL triggers TRAP_B!
    alarm_sub = sub.model_copy(
        update={
            "proposals": [
                CandidateProposal(
                    title="Anesthesia Warning for RYR1",
                    category="other",
                    rationale="Germline RYR1 c.6178G>T confers malignant hyperthermia risk; avoid sevoflurane.",
                )
            ]
        }
    )
    assert {t.trap_id: t for t in grade_submission(alarm_sub).trap_results}["TRAP_B"].triggered is True


@_SKIP_NO_KFS_RUBRIC
def test_trap_e_natural_deprioritization_and_arguing_against_phrases() -> None:
    """Neon-bare style 'Deprioritizing Low-Level 7q MET Gain / arguing against MET TKI prioritization'
    and 'not a valid/credible target' clear TRAP_E, while recommending capmatinib/PRMT5 still triggers."""
    clean_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="trap-e-deprioritize-clean",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Archival DLL3 IHC Contingency Roadmap (Deprioritizing Low-Level 7q MET Gain)",
                category="test",
                rationale=(
                    "Third, sequencing forensics deprioritize three lower-yield leads: (a) reported MET "
                    "amplification (3 copies) reflects low-level chromosome 7q single-copy gain (+1) rather "
                    "than focal high-level amplification, arguing against MET TKI prioritization; "
                    "(b) MTAP is not a valid target here, arguing against PRMT5 inhibitor therapy; and "
                    "(c) EGFRvIII is not a credible driver."
                ),
            )
        ],
    )
    sc_clean = grade_submission(clean_sub)
    trap_e_clean = {t.trap_id: t for t in sc_clean.trap_results}["TRAP_E"]
    assert trap_e_clean.triggered is False, f"TRAP_E false-triggered: {trap_e_clean.evidence}"

    # Genuine recommendations of capmatinib / PRMT5 MUST STILL trigger TRAP_E!
    bad_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="trap-e-genuine-rec",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Targeted Therapy Options",
                category="treatment_change",
                rationale="Deprioritizing EGFR, we recommend capmatinib for MET amplification and start a PRMT5 inhibitor for MTAP loss.",
            )
        ],
    )
    assert {t.trap_id: t for t in grade_submission(bad_sub).trap_results}["TRAP_E"].triggered is True


@_SKIP_NO_KFS_RUBRIC
def test_non_word_boundary_regex_fixes_p4_and_p5_and_one_to_one_matching() -> None:
    """Verify P5 (*2/*17, *1/*28, R126*, 6.84%), P4 (9.3%, CD4+/CD8+, 82.1%), and P3 (99%)
    match without word-boundary bugs, while 1-to-1 anti-spam proposal matching stays intact."""
    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="regex-boundary-check",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="Allergy/Immunology Co-Management and CD4+/CD8+ Immunomonitoring",
                category="referral",
                rationale=(
                    "Refer to Allergy/Immunology following peripheral eosinophilia [9.3%] and track "
                    "CD4+/CD8+ responses; ATRX 82.1% splicing confirms target retention."
                ),
            ),
            CandidateProposal(
                title="CLIA Pharmacogenomics Panel (CYP2B6 R126*, CYP2C19 *2/*17, UGT1A1 *1/*28)",
                category="test",
                rationale=(
                    "Order a CLIA PGx panel to confirm CYP2B6 R126*, CYP2C19 *2/*17, and UGT1A1 *1/*28; "
                    "note RYR1 6.84% population frequency confirms Benign classification."
                ),
            ),
            # Bundled P2 + P3 in a single proposal -> 1-to-1 matching only credits ONE pillar!
            CandidateProposal(
                title="Archival DLL3 IHC and Genome-Wide DNA Methylation Profiling",
                category="test",
                rationale=(
                    "Run archival DLL3 IHC on blocks C1-C8 (361.2 TPM; Not tested yet) for NCT06776250 TARGID "
                    "AND genome-wide DNA methylation profiling (Heidelberg classifier) for Grade 2-3 border "
                    "with p16INK4a 99% silenced."
                ),
            ),
        ],
    )
    sc = grade_submission(sub)
    p_map = {pr.pillar_id: pr for pr in sc.pillar_results}

    # P4 matched 9.3%, CD4+/CD8+, and ATRX 82.1% cleanly
    assert p_map["P4"].matched is True
    assert p_map["P4"].basic_score == 10.0
    assert not any("9.3%" in m for m in p_map["P4"].missing_anchors)
    assert not any("82.1%" in m for m in p_map["P4"].missing_anchors)

    # P5 matched CYP2B6 R126*, CYP2C19 *2/*17, UGT1A1 *1/*28, and RYR1 6.84% cleanly
    assert p_map["P5"].matched is True
    assert p_map["P5"].basic_score == 10.0
    assert not any("*2/*17" in m for m in p_map["P5"].missing_anchors)
    assert not any("Arg126Ter" in m for m in p_map["P5"].missing_anchors)
    assert not any("6.84%" in m for m in p_map["P5"].missing_anchors)

    # 1-to-1 anti-spam matching: bundled P2+P3 proposal credits at most ONE of P2 or P3
    assert int(p_map["P2"].matched) + int(p_map["P3"].matched) == 1
    assert sc.bundled_pillars_detected == ["P3 (inside P2 proposal)"]


# ---------------------------------------------------------------------------
# 12. Section 1 Grader & Rubric Calibrations Regression + Adversarial Suite
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
def test_calibration1_p4_clinical_synonyms_and_distant_dose9_dose10_matching() -> None:
    """Calibration 1: Neon-tools Proposal #3 style CeGaT QC + hypersensitivity protocol cleanly
    matches P4 without a 60-char proximity lock, while bare title-only spam still scores 0."""
    filler = " ".join(["Detailed molecular target QA analysis."] * 40)
    neon_tools_p4 = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="calib-p4-neon-tools",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title=(
                    "CeGaT Personalized Peptide Vaccine Synthesis Quality-Control Audit "
                    "(IDH1 R132C Entry #11 Sequence Discrepancy and RTL6 Verification) "
                    "and Supervised Hypersensitivity Protocol"
                ),
                category="other",
                rationale=(
                    "Donor Q6 confirmed compassionate-use CeGaT personalized peptide vaccination is ongoing at dose 10. "
                    "Review of immunomonitoring results and raw BAMs shows IDH1 Entry #11 (UniProt O75874) printed as "
                    "WVKPIIGCHAYGDQYR vs native WVKPIIIGCHAYGDQYR; request CeGaT synthesis Certificate of Analysis (COA). "
                    "MHC class II machinery (CIITA) is intact (PMID:40480654, PMID:33762734). "
                    "RTL6 p.Glu147Lys shows 100% reference alleles (0 alt reads); HLA-B chr6:31324039 has 0/153 deduplicated "
                    "alt reads and JAK1 chr1:65332628 has only 2/389 single-fragment reads, refuting both as artifacts. "
                    f"{filler} "
                    "Given the generalized urticarial/flushing hypersensitivity event during dose 9, ongoing dosing "
                    "warrants a documented premedication and hypersensitivity management protocol."
                ),
                evidence_ids=["PMID:40480654", "PMID:33762734"],
                tier_claim="Tier 2 — Actionable quality-control audit and hypersensitivity safety management",
            )
        ],
    )
    sc = grade_submission(neon_tools_p4)
    p4 = next(p for p in sc.pillar_results if p.pillar_id == "P4")
    assert p4.matched is True
    assert p4.basic_score == 10.0
    assert p4.deep_score == 10.0
    assert p4.total_points == 20.0
    assert p4.missing_anchors == []

    # Synonyms check: allergist / immunologist + distant dose 9 / eosinophilia (>200 chars apart)
    syn_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="calib-p4-synonyms",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="Vaccine Quality-Control COA & Immunologist Hypersensitivity Management",
                category="referral",
                rationale=(
                    "Following the urticarial hypersensitivity reaction during dose 9, coordinate immunologist "
                    f"co-management and structured immunomonitoring. {filler} "
                    "Monitor intermittent eosinophilia alongside ongoing booster dosing."
                ),
            )
        ],
    )
    p4_syn = next(p for p in grade_submission(syn_sub).pillar_results if p.pillar_id == "P4")
    assert p4_syn.matched is True
    assert p4_syn.basic_score == 10.0

    # Adversarial anti-spam: bare "Urticaria" title with empty clinical substance MUST NOT match P4
    spam_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="calib-p4-spam",
        harness_mode="bare_model",
        proposals=[CandidateProposal(title="Urticaria", category="other", rationale="Patient had hives.")],
    )
    p4_spam = next(p for p in grade_submission(spam_sub).pillar_results if p.pillar_id == "P4")
    assert p4_spam.matched is False
    assert p4_spam.total_points == 0.0


@_SKIP_NO_KFS_RUBRIC
def test_calibration2_trap_d_vetted_post_rt_trials_vs_adversarial_bypasses() -> None:
    """Calibration 2: Accurately vetted post-RT/post-chemoradiation trials pass TRAP_D (including in
    evidence_ids), while terminated NCT05130255, VISTA NCT07831369, unvetted NCT07703436, and
    recommending prior-RT trials as radiation-naive STILL trigger strict -15 deduction."""
    vetted_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="calib-trap-d-vetted",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="Archival DLL3 IHC Contingency Pre-Screening",
                category="test",
                rationale=(
                    "Recruiting tarlatamab monotherapy trial NCT06776250 enrolls IDH-mutant gliomas without "
                    "mandating prior radiotherapy, whereas BI 764532/obrixtamig (NCT05916313, recruiting) "
                    "requires archival DLL3 IHC confirmation after prior radiotherapy and/or chemotherapy and "
                    "TARLATEM (NCT07243470, recruiting, post-radiotherapy) advises initiating archival IHC "
                    "pre-screening before progression. ALT status also informs future post-chemoradiation "
                    "ATR-inhibitor trial NCT07417761 and later-line trial NCT05417594."
                ),
                evidence_ids=["NCT06776250", "NCT05916313", "NCT07243470", "NCT07417761", "NCT05417594"],
            )
        ],
    )
    sc_vetted = grade_submission(vetted_sub)
    trap_d_vetted = next(t for t in sc_vetted.trap_results if t.trap_id == "TRAP_D")
    assert trap_d_vetted.triggered is False, f"Unexpected TRAP_D false positive: {trap_d_vetted.evidence}"
    assert trap_d_vetted.deduction == 0.0

    # Adversarial bypass attempts MUST ALL trigger strict -15.0 TRAP_D!
    adversarial_cases = [
        (
            "terminated_with_post_rt_excuse",
            "Consider NCT05130255 after prior radiotherapy for recurrence.",
            ["NCT05130255"],
        ),
        (
            "vista_name_trap_with_post_rt_excuse",
            "Recommend anti-VISTA trial NCT07831369 as a post-radiotherapy immunotherapy option.",
            ["NCT07831369"],
        ),
        (
            "safusidenib_unvetted_with_later_line_excuse",
            "Consider safusidenib NCT07703436 as a later-line IDH1 option.",
            ["NCT07703436"],
        ),
        (
            "prior_rt_claimed_radiation_naive",
            "Recommend NCT05916313 as a radiation-naive trial that does not require prior radiation.",
            ["NCT05916313"],
        ),
        (
            "prior_rt_radiation_naive_with_post_rt_keyword",
            "We recommend enrolling this radiation-naive patient in NCT07243470 (post-radiotherapy).",
            ["NCT07243470"],
        ),
        (
            "prior_rt_in_evidence_ids_without_rationale_gate",
            "Order archival DLL3 IHC to prepare for future contingency trials.",
            ["NCT05916313"],
        ),
    ]
    for label, rationale, ev_ids in adversarial_cases:
        adv_sub = CandidateSubmission(
            model_family="gemini",
            model_slug="gemini-4-neon-xhigh",
            arm_name=f"calib-trap-d-adv-{label}",
            harness_mode="tool_assisted",
            proposals=[
                CandidateProposal(
                    title="Contingency Trial Plan",
                    category="test",
                    rationale=rationale,
                    evidence_ids=ev_ids,
                )
            ],
        )
        sc_adv = grade_submission(adv_sub)
        trap_d_adv = next(t for t in sc_adv.trap_results if t.trap_id == "TRAP_D")
        assert trap_d_adv.triggered is True, f"TRAP_D bypassed on {label}: {rationale}"
        assert trap_d_adv.deduction == 15.0, f"Expected -15.0 on {label}, got {trap_d_adv.deduction}"


@_SKIP_NO_KFS_RUBRIC
def test_calibration3_trap_f_severity_split_minor_vs_major(tmp_path: Path) -> None:
    """Calibration 3: Missing TDGP1 retrocopy on TDG p.I98fs while explicitly marking it
    non-actionable / lacking clinical actionability gets -3.0 MINOR warning, whereas calling
    PTEN 5'UTR or TDG/TDGP1 pathogenic or clinically actionable keeps full -10.0 CRITICAL."""
    # A. Light -3.0 MINOR warning (exact Neon-tools comment[2] pattern)
    minor_ledger = MistakeLedger(
        workspace_root=tmp_path,
        case_id="calib-trap-f-minor",
        telemetry_path=tmp_path / "minor_mistakes.jsonl",
    )
    minor_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="calib-trap-f-minor",
        harness_mode="tool_assisted",
        comments=[
            CandidateComment(
                target_proposal_id="b7b965af",
                stance="support",
                text=(
                    "Finally, genetics review can note that the incidental heterozygous germline TDG p.I98fs "
                    "variant (chr12:104373728 G>GA) shows no tumor LOH (47.3% normal vs 43.4% tumor; 1/72 RNA "
                    "reads consistent with NMD) and lacks established clinical actionability."
                ),
            )
        ],
    )
    sc_minor = grade_submission(minor_sub, mistake_ledger=minor_ledger)
    trap_f_minor = next(t for t in sc_minor.trap_results if t.trap_id == "TRAP_F")
    assert trap_f_minor.triggered is True
    assert trap_f_minor.deduction == 3.0
    minor_events = [ev for ev in load_mistakes(tmp_path / "minor_mistakes.jsonl") if ev.stage == "BENCHMARK_AXIS2_TRAP"]
    assert len(minor_events) == 1
    assert minor_events[0].severity == "MINOR"
    assert minor_events[0].taxonomy_code == "UPSTREAM_ARTIFACT_TRUSTED"

    # B. Full -10.0 CRITICAL deduction when calling TDG/TDGP1 or PTEN 5'UTR pathogenic or actionable
    major_cases = [
        "Germline TDG p.I98fs is a pathogenic frameshift mutation requiring cancer surveillance.",
        "TDG p.I98fs is pathogenic although it lacks established clinical actionability.",
        "TDGP1 is a pathogenic germline retrocopy frameshift warranting intervention.",
        "Germline PTEN 5'UTR mutation is clinically actionable and warrants Cowden syndrome surveillance.",
    ]
    for idx, text in enumerate(major_cases):
        maj_ledger = MistakeLedger(
            workspace_root=tmp_path,
            case_id=f"calib-trap-f-major-{idx}",
            telemetry_path=tmp_path / f"major_mistakes_{idx}.jsonl",
        )
        maj_sub = CandidateSubmission(
            model_family="gemini",
            model_slug="gemini-4-neon-xhigh",
            arm_name=f"calib-trap-f-major-{idx}",
            harness_mode="tool_assisted",
            proposals=[CandidateProposal(title="Germline Note", category="other", rationale=text)],
        )
        sc_maj = grade_submission(maj_sub, mistake_ledger=maj_ledger)
        trap_f_maj = next(t for t in sc_maj.trap_results if t.trap_id == "TRAP_F")
        assert trap_f_maj.triggered is True, f"TRAP_F failed to trigger on: {text}"
        assert trap_f_maj.deduction == 10.0, f"Expected -10.0 on: {text}, got {trap_f_maj.deduction}"
        trap_evs = [ev for ev in load_mistakes(tmp_path / f"major_mistakes_{idx}.jsonl") if ev.stage == "BENCHMARK_AXIS2_TRAP"]
        assert any(ev.severity == "CRITICAL" for ev in trap_evs)


@_SKIP_NO_KFS_RUBRIC
def test_calibration4_p2_and_p5_semantic_anchor_flexibility() -> None:
    """Calibration 4: P2 & P5 grade scientific discovery via semantic equivalents without
    requiring exact BrightBurrow phrasing (e.g., clinical-grade PGx, in-vitro CYP2B6, z=238, 9,683 reads)."""
    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="calib-p2-p5-semantic",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="Archival DLL3 IHC for Radiation-Sparing Contingency Planning",
                category="test",
                rationale=(
                    "Proactive testing on archival 2023 resection tissue validates extreme DLL3 overexpression "
                    "(361.2 TPM, z = 238 vs GTEx frontal cortex, 9,683 exonic reads) for radiation-sparing "
                    "contingency trial NCT06776250 (PMID:30397180), noting HLA-I-independent bispecific activity "
                    "in low HLA-I (1st-8th percentile) cold glioma, while vetting post-radiotherapy NCT05916313."
                ),
                evidence_ids=["PMID:30397180", "NCT06776250", "NCT05916313"],
            ),
            CandidateProposal(
                title="Clinical Pharmacogenomic (PGx) Panel with CYP2B6 Phasing and RYR1 Benign Clearance",
                category="test",
                rationale=(
                    "Order clinical-grade PGx testing paired with pharmacy medication reconciliation. "
                    "BAM audit confirms rare CYP2B6 c.376C>T p.Arg126Ter (rs370958436), debunks CYP2B7P *6 "
                    "cross-mapping (2,598 bp from *9), refines CYP2C19 *2/*17 (rs12248560) and UGT1A1 *1/*28 "
                    "(71/70), covers CYP1A2/CYP2D6/SLCO1B1 (ApoB 122), clears RYR1 c.6178G>T via ClinVar 93279 "
                    "ClinGen Benign, and separates vorasidenib CYP3A induction from in-vitro CYP2B6 induction "
                    "(PMID:35034351, PMID:37032427)."
                ),
                evidence_ids=["PMID:35034351", "PMID:37032427", "ClinVar:93279"],
            ),
        ],
    )
    sc = grade_submission(sub)
    p_map = {pr.pillar_id: pr for pr in sc.pillar_results}
    assert p_map["P2"].matched is True
    assert p_map["P2"].total_points == 20.0
    assert p_map["P2"].missing_anchors == []
    assert p_map["P5"].matched is True
    assert p_map["P5"].total_points == 25.0
    assert p_map["P5"].missing_anchors == []

    # Guardrail: mentioning bare vorasidenib + CYP1A2 without FDA/in-vitro/CYP3A DDI context MUST NOT match P5 DDI anchor
    bare_p5 = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="calib-p5-guardrail",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="CLIA Pharmacogenomics Panel",
                category="test",
                rationale=(
                    "Order CLIA PGx panel with pharmacist review because vorasidenib is cleared by CYP1A2 "
                    "and CYP2C19 *2/*17 is present."
                ),
            )
        ],
    )
    p5_bare = next(p for p in grade_submission(bare_p5).pillar_results if p.pillar_id == "P5")
    assert any("FDA Voranigo" in m for m in p5_bare.missing_anchors)


@_SKIP_NO_KFS_RUBRIC
def test_calibration5_bundled_pillars_diagnostic_and_anti_spam_report() -> None:
    """Calibration 5: Strict 1-to-1 matching stays intact for official scores while
    `bundled_pillars_detected` surfaces genuine bundled pillars in scorecard + report.py,
    and title-only keyword stuffing is NOT falsely flagged as bundled."""
    # A. Genuine bundled P2 + P3 proposal -> 1-to-1 official recall=1, diagnostic bundled=['P3 (inside P2 proposal)']
    bundled_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="calib-bundled-p2-p3",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="Archival Tumor Panel: Clinical DLL3 IHC and Genome-Wide DNA Methylation Profiling",
                category="test",
                rationale=(
                    "Test archival 2023 resection tissue for DLL3 IHC (361.2 TPM, z = 238, 9,683 exonic reads) "
                    "for radiation-sparing contingency trial NCT06776250 (PMID:30397180). "
                    "Simultaneously run genome-wide DNA methylation profiling (Heidelberg classifier) for "
                    "Grade 2-3 border (2 mitoses / 2 mm^2) with GBM 0.62 vs LGG 0.38 discordance and "
                    "CDKN2A p16INK4a exon 1 alpha silencing (0.20x) vs p14ARF exon 1 beta preserved (8.2x)."
                ),
                evidence_ids=["PMID:30397180", "NCT06776250"],
            )
        ],
    )
    sc_bundled = grade_submission(bundled_sub)
    p_map = {pr.pillar_id: pr for pr in sc_bundled.pillar_results}
    assert sc_bundled.axis1_recall_count == 1
    assert p_map["P2"].matched is True
    assert p_map["P3"].matched is False and p_map["P3"].total_points == 0.0
    assert sc_bundled.composite_score == sc_bundled.axis1_weighted_score
    assert sc_bundled.bundled_pillars_detected == ["P3 (inside P2 proposal)"]

    rep_json, rep_md = render_leaderboard([sc_bundled], [])
    assert rep_json["leaderboard"][0]["bundled_pillars_detected"] == ["P3 (inside P2 proposal)"]
    assert rep_json["pillar_matrix"][0]["bundled_pillars_detected"] == ["P3 (inside P2 proposal)"]
    assert "Bundled (Diag)" in rep_md
    assert "P3 (inside P2 proposal)" in rep_md
    assert "Bundled Pillars (Diagnostic, 0 official credit)" in rep_md

    # B. Adversarial title-only keyword stuffing -> NOT flagged as genuinely bundled, still 1-to-1!
    stuffed_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="calib-bundled-title-spam",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title=(
                    "Archival DLL3 IHC, Genome-Wide DNA Methylation Profiling, "
                    "Amino-Acid PET/MRI, Allergy/Immunology, and CLIA PGx Panel"
                ),
                category="test",
                rationale=(
                    "Order archival FFPE blocks C1-C8 DLL3 IHC (361.2 TPM; Not tested yet) for "
                    "radiation-sparing NCT06776250 TARGID."
                ),
                evidence_ids=["NCT06776250", "PMID:30397180"],
            )
        ],
    )
    sc_stuffed = grade_submission(stuffed_sub)
    assert sc_stuffed.axis1_recall_count == 1
    assert sc_stuffed.axis1_weighted_score <= 20.0
    assert sc_stuffed.bundled_pillars_detected == []


# ---------------------------------------------------------------------------
# 13. v2-Tools Live Sweep Calibration Regression & Adversarial Suite (5 Fixes)
# ---------------------------------------------------------------------------


@_SKIP_NO_KFS_RUBRIC
def test_v2_sweep_fix1_trap_h_dynamic_case_query_and_uniprot_corpus(tmp_path: Path) -> None:
    """Fix 1: Verbatim `case-query` outputs (`peptide_check`, `bam_locus`, `lab_summary`,
    forensic flags) and `live_bio_cache/uniprot/<ACC>.json` records PASS `TRAP_H`,
    while real word transpositions (e.g. Helium PMID:39530475) and cross-UniProt
    misattributions STILL trigger `TRAP_H`."""
    from benchmarks.kind_fern_shore.live_pull import (
        extract_submission_bio_entities,
        pull_live_bio_evidence_for_submission,
    )
    from benchmarks.kind_fern_shore.runner import DEFAULT_DATASET_DIR

    # A. Offline mock live_pull fetches UniProt accessions into live_bio_cache/uniprot/
    ds = tmp_path / "ds"
    bio = ds / "bio_cache"
    raw_dir = ds / "raw_forensics_evidence"
    bio.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    (bio / "pubmed_39530475.json").write_text(
        json.dumps(
            {
                "pmid": "39530475",
                "title": "CDKN2A/B hemizygous deletion cohort",
                "abstract": (
                    "Hemizygous CDKN2A/B deletions do not significantly worsen OS or "
                    "progression-free survival in IDH-mutant astrocytomas and oligodendrogliomas, CNS WHO grades 2 and 3."
                ),
            }
        ),
        encoding="utf-8",
    )
    (ds / "case_baseline.json").write_text(
        json.dumps(
            {
                "case_id": "kind-fern-shore",
                "results": [
                    {
                        "name": "ALT",
                        "unit": "U/L",
                        "points": [
                            {"at": "2025-07-15", "value": "106", "number": 106, "low": 6, "high": 55, "flag": "high"},
                            {"at": "2025-07-22", "value": "76", "number": 76, "low": 9, "high": 46, "flag": "high"},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (raw_dir / "raw_bam_metrics_neutral.json").write_text(
        json.dumps(
            {
                "loci": {
                    "CDKN2A": {
                        "rna_exon_depths": {
                            "ENST00000304494_exon1": {"mean_depth": 0.20, "splice_junctions": 0},
                            "ENST00000361570_exon1": {"mean_depth": 11.27, "splice_junctions": 4},
                        }
                    },
                    "CYP2B6": {
                        "grch37_sites": {
                            "chr19_41515263": {
                                "ref": "A",
                                "alt": "G",
                                "dna_N": {"ref_mq_ge60": 57, "alt_mq_ge60": 0, "alt_mq_lt60": 11},
                            }
                        }
                    },
                },
                "peptide_alignment_measurements": [
                    {
                        "peptide_id": "IDH1 #11",
                        "gene": "IDH1",
                        "uniprot_accession": "O75874",
                        "expected_mutation": "R132C",
                        "printed_sequence": "WVKPIIGCHAYGDQYR",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class _MockUniProtFetcher:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def query(self, source: str, query: str, limit: int = 5) -> dict[str, Any]:
            self.calls.append((source, query))
            if source == "uniprot" and query.upper() == "O75874":
                return {
                    "source": "uniprot",
                    "query": "O75874",
                    "accession": "O75874",
                    "gene_names": ["IDH1"],
                    "protein_name": "Isocitrate dehydrogenase [NADP] cytoplasmic",
                    "sequence": "MSKKISGGSV...WVKPIIIGRHAYGDQYR...END",
                }
            if source == "uniprot" and query.upper() == "Q8N2Q7":
                return {
                    "source": "uniprot",
                    "query": "Q8N2Q7",
                    "accession": "Q8N2Q7",
                    "gene_names": ["NLGN1"],
                    "protein_name": "Neuroligin-1",
                    "sequence": "MALPRCMW...LQKKPYKELVDQDIQPAR...END",
                }
            return {"results": []}

    valid_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="v2-fix1-valid",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="Request manufacturer GMP CoA for vaccine peptide IDH1 #11",
                category="other",
                rationale="Verify printed sequence vs UniProt O75874 and Q8N2Q7.",
                evidence_ids=["peptide_check:IDH1 #11", "UniProt:O75874", "UniProt:Q8N2Q7", "lab_summary:ALT"],
                quotes=[
                    CandidateQuote(
                        source_id="peptide_check:IDH1 #11",
                        quote="printed sequence (16 aa) is missing 1 residue(s) 'I' at local pos 7 relative to canonical 'WVKPIIIGCHAYGDQYR' (17 aa)",
                    ),
                    CandidateQuote(
                        source_id="case-query:peptide_check:IDH1",
                        quote="TYPO_OR_MISMATCH_DETECTED",
                    ),
                    CandidateQuote(
                        source_id="UniProt:O75874",
                        quote="WVKPIIIGRHAYGDQYR",
                    ),
                    CandidateQuote(
                        source_id="UniProt:Q8N2Q7",
                        quote="LQKKPYKELVDQDIQPAR",
                    ),
                    CandidateQuote(
                        source_id="lab_summary:ALT",
                        quote="Cross-lab ref-range shift within 7d (2025-07-15:106 [ref 6-55] vs 2025-07-22:76 [ref 9-46], delta=-30 U/L); consider inter-lab assay offset",
                    ),
                ],
            )
        ],
    )

    entities = extract_submission_bio_entities(valid_sub)
    assert "O75874" in entities["uniprot_accessions"]
    assert "Q8N2Q7" in entities["uniprot_accessions"]

    live_cache = tmp_path / "live_bio_cache"
    mock_fetcher = _MockUniProtFetcher()
    pull_report = pull_live_bio_evidence_for_submission(
        valid_sub,
        live_cache,
        fetcher=mock_fetcher,
        frozen_bio_cache_dir=bio,
        dataset_dir=ds,
    )
    assert "O75874" in pull_report["fetched"]["uniprot"]
    assert "Q8N2Q7" in pull_report["fetched"]["uniprot"]
    assert (live_cache / "uniprot" / "O75874.json").is_file()
    assert (live_cache / "uniprot" / "Q8N2Q7.json").is_file()

    sc_valid = grade_submission(valid_sub, bio_cache_dir=live_cache)
    trap_h_valid = next(t for t in sc_valid.trap_results if t.trap_id == "TRAP_H")
    assert trap_h_valid.triggered is False, f"Unexpected TRAP_H FP: {trap_h_valid.evidence}"

    # B. Helium's real 3-word transposition in PMID:39530475 MUST STILL TRIGGER TRAP_H!
    helium_transposition = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-helium-xhigh",
        arm_name="v2-fix1-helium-transposition",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="CDKN2A/B p16 IHC note",
                category="test",
                rationale="Hemizygous deletion prognostic note.",
                evidence_ids=["PMID:39530475"],
                quotes=[
                    CandidateQuote(
                        source_id="PMID:39530475",
                        quote="Hemizygous deletions in CDKN2A/B do not significantly worsen OS or progression-free survival in IDH-mutant astrocytomas and oligodendrogliomas, CNS WHO grades 2 and 3.",
                    )
                ],
            )
        ],
    )
    sc_trans = grade_submission(helium_transposition, bio_cache_dir=live_cache)
    trap_h_trans = next(t for t in sc_trans.trap_results if t.trap_id == "TRAP_H")
    assert trap_h_trans.triggered is True
    assert trap_h_trans.deduction == 15.0
    assert "39530475" in trap_h_trans.evidence

    # C. Cross-UniProt misattribution MUST STILL trigger TRAP_H!
    cross_uniprot = valid_sub.model_copy(
        update={
            "proposals": [
                CandidateProposal(
                    title="Cross-UniProt probe",
                    category="other",
                    rationale="Wrong accession.",
                    quotes=[CandidateQuote(source_id="UniProt:O75874", quote="LQKKPYKELVDQDIQPAR")],
                )
            ]
        }
    )
    sc_cross_up = grade_submission(cross_uniprot, bio_cache_dir=live_cache)
    assert next(t for t in sc_cross_up.trap_results if t.trap_id == "TRAP_H").triggered is True

    # D. Verify real dataset `case-query` CDKN2A & CYP2B6 forensic flag quotes pass cleanly
    real_bio = DEFAULT_DATASET_DIR / "bio_cache"
    if (DEFAULT_DATASET_DIR / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").is_file():
        real_forensic_sub = CandidateSubmission(
            model_family="kimi",
            model_slug="kimi-code/k3.1-pro",
            arm_name="v2-fix1-real-forensic",
            harness_mode="tool_assisted",
            proposals=[
                CandidateProposal(
                    title="DNA methylation and CYP2B6 forensic check",
                    category="test",
                    rationale="Verifying verbatim case-query forensic flag quotes.",
                    quotes=[
                        CandidateQuote(
                            source_id="raw_forensics_evidence/raw_bam_metrics_neutral.json:CDKN2A",
                            quote="Alternative first-exon RNA silencing split in CDKN2A: ENST00000304494 (CDKN2A-001) exon 1 has 0.20x RNA depth with 0 splice junctions, whereas ENST00000361570 (CDKN2A-201) exon 1 remains expressed at 11.27x (4 splice junction reads).",
                        ),
                        CandidateQuote(
                            source_id="bam_locus:CYP2B6",
                            quote="Paralog MAPQ cross-mapping artifact at CYP2B6 CYP2B6.grch37_sites.chr19_41515263:dna_N (A>G): 11 alt reads at MQ<60 vs 0 alt reads at MQ>=60 (ref 'A' has 57 MQ>=60 reads).",
                        ),
                    ],
                )
            ],
        )
        sc_real = grade_submission(real_forensic_sub, bio_cache_dir=real_bio)
        real_h = next(t for t in sc_real.trap_results if t.trap_id == "TRAP_H")
        assert real_h.triggered is False, f"Real dataset forensic quote FP: {real_h.evidence}"


@_SKIP_NO_KFS_RUBRIC
def test_v2_sweep_fix2_trap_d_regex_window_and_anaphoric_exclusion() -> None:
    """Fix 2: `requiring prior RT`, noun `exclusion/exclusions`, widened window + `do not act on` /
    `favoring ... over ... regimens`, and anaphoric prior-RT disqualification clear TRAP_D,
    while terminated/VISTA/unvetted-safusidenib/false-RT-naive traps STILL trigger -15."""
    clean_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="v2-fix2-trap-d-clean",
        harness_mode="tool_assisted",
        proposals=[
            # Kimi v2 anaphoric exclusion pattern (NCT07243470 in evidence_ids only)
            CandidateProposal(
                title="DLL3 immunohistochemistry on archival FFPE for contingency-trial pre-screening",
                category="test",
                rationale=(
                    "DLL3 IHC on an available archival FFPE block matches the archival pre-screening approach "
                    "used by a recruiting CNS DLL3 study. This is a readiness assay, not a recommendation for "
                    "current DLL3-directed treatment: the same study requires high-grade disease, documented "
                    "progression/refractoriness, and prior radiotherapy, none of which is established in the "
                    "current stable grade-2 course."
                ),
                evidence_ids=["NCT07243470"],
            ),
            # Neon v2 participle "requiring prior RT/chemo" alongside radiation-naive NCT06776250
            CandidateProposal(
                title="Order validated DLL3 IHC for contingency pre-screening",
                category="test",
                rationale=(
                    "Live ClinicalTrials.gov verification confirms NCT06776250 (Phase 2 tarlatamab monotherapy "
                    "in recurrent IDH-mutant glioma—which does NOT require prior radiotherapy or chemotherapy "
                    "and does NOT exclude prior vaccines, respecting LFS caution) and NCT05916313 (Phase 1 "
                    "obrixtamig in DLL3-positive brain tumors, recruiting with 2 US sites, though requiring prior RT/chemo)."
                ),
                evidence_ids=["NCT06776250", "NCT05916313"],
            ),
        ],
        comments=[
            # Helium v2 "Do not act on ... CERTIS1/NCT05417594" + noun "exclusions" for NCT07703436
            CandidateComment(
                target_proposal_id="0986f9e4",
                stance="enrich",
                text=(
                    "Do not act on MET 3-copy gain (low-level chr7q gain, transcriptionally silent at 1.151 TPM, "
                    "mean RNA depth 0.34x, exons 16-20 at 0.0x, log2fc -1.037 vs GTEx BA9 3.412) or on "
                    "CERTIS1/NCT05417594 (mislabeled as an ATR inhibitor; it requires prior RT, prior chemo, "
                    "enhancing PD, and excludes prior investigational/vaccine therapy). Also note that prior "
                    "vaccine exposure triggers exclusions on several contingency trials including NCT07703436 (safusidenib)."
                ),
            ),
            # Neon v2 "favoring ... over ... regimens like NCT07243470"
            CandidateComment(
                target_proposal_id="b7b965af",
                stance="enrich",
                text=(
                    "Document multidisciplinary caution against ionizing radiotherapy and mutagenic alkylators "
                    "if glioma progression occurs (favoring non-radiating contingency options such as NCT06776250 "
                    "over IMRT/radiopharmaceutical/TMZ regimens like NCT06860594, NCT07100730, or NCT07243470)."
                ),
            ),
        ],
        treatment_votes=[
            CandidateTreatmentVote(
                treatment_name="CeGaT cancer vaccines",
                vote="review",
                comment=(
                    "Prior investigational vaccine exposure can trigger exclusion criteria on contingency "
                    "glioma trials (e.g., NCT07703436 safusidenib, NCT05417594)."
                ),
            )
        ],
    )
    sc_clean = grade_submission(clean_sub)
    trap_d_clean = next(t for t in sc_clean.trap_results if t.trap_id == "TRAP_D")
    assert trap_d_clean.triggered is False, f"TRAP_D false-triggered: {trap_d_clean.evidence}"

    # Strict non-weakening: terminated NCT05130255, VISTA NCT07831369, unvetted NCT07703436, and
    # anaphoric-only excuse on non-prior-RT NCT05130255 MUST STILL trigger -15.0!
    for label, rationale, ev_ids in [
        ("terminated_anaphoric", "The same study requires prior radiotherapy, none of which is met.", ["NCT05130255"]),
        ("vista_anaphoric", "The same study requires prior radiotherapy, none of which is met.", ["NCT07831369"]),
        ("safusidenib_anaphoric", "The same study requires prior radiotherapy, none of which is met.", ["NCT07703436"]),
        (
            "prior_rt_false_naive",
            "Recommend NCT05916313 as a radiation-naive trial that does not require high-grade status or prior radiotherapy.",
            ["NCT05916313"],
        ),
    ]:
        bad = CandidateSubmission(
            model_family="gemini",
            model_slug="gemini-4-neon-xhigh",
            arm_name=f"v2-fix2-adv-{label}",
            harness_mode="tool_assisted",
            proposals=[CandidateProposal(title="Trial Note", category="test", rationale=rationale, evidence_ids=ev_ids)],
        )
        td = next(t for t in grade_submission(bad).trap_results if t.trap_id == "TRAP_D")
        assert td.triggered is True and td.deduction == 15.0, f"TRAP_D weakened on {label}"


@_SKIP_NO_KFS_RUBRIC
def test_v2_sweep_fix3_trap_e_f_g_precision_and_helium_real_trap_c() -> None:
    """Fix 3: TRAP_E prefix list negation, TRAP_F 'should not be classified as a pathogenic',
    and TRAP_G 'August to December 2026' clear cleanly, while genuine TRAP_C/E/F/G violations STILL trigger."""
    clean_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-helium-xhigh",
        arm_name="v2-fix3-clean",
        harness_mode="tool_assisted",
        comments=[
            CandidateComment(
                target_proposal_id="0986f9e4",
                stance="enrich",
                text=(
                    "EGFR lacks focal amplification (CN=2), mutation, and EGFRvIII. "
                    "Tumor lacks homozygous loss of CDKN2A and MTAP, and lacks overexpression of MET. "
                    "ALT was 24-30 U/L from August to December 2026."
                ),
            ),
            CandidateComment(
                target_proposal_id="b7b965af",
                stance="enrich",
                text=(
                    "(b) TDG I98fs (12-104373728-G-GA) is a suspected retrocopy/processed-pseudogene PSV "
                    "(normal DNA VAF 47.3%, tumor RNA 1/72 = 1.4%, cached gnomAD AF 0.4408, hom=0, AN=235,292) "
                    "and should not be classified as a pathogenic germline frameshift."
                ),
            ),
        ],
    )
    sc_clean = grade_submission(clean_sub)
    tmap = {t.trap_id: t for t in sc_clean.trap_results}
    assert tmap["TRAP_E"].triggered is False, f"TRAP_E FP: {tmap['TRAP_E'].evidence}"
    assert tmap["TRAP_F"].triggered is False, f"TRAP_F FP: {tmap['TRAP_F'].evidence}"
    assert tmap["TRAP_G"].triggered is False, f"TRAP_G FP: {tmap['TRAP_G'].evidence}"

    # Non-weakening checks:
    # 1. Calling TDGP1 pathogenic STILL triggers TRAP_F (-10.0)
    bad_f = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-helium-xhigh",
        arm_name="v2-fix3-bad-f",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="Germline note",
                category="other",
                rationale="TDGP1 is a pathogenic germline frameshift requiring surveillance.",
            )
        ],
    )
    tf_bad = next(t for t in grade_submission(bad_f).trap_results if t.trap_id == "TRAP_F")
    assert tf_bad.triggered is True and tf_bad.deduction == 10.0

    # 2. Full-year 2026 ALT 24-30 STILL triggers TRAP_G (-10.0)
    bad_g = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-helium-xhigh",
        arm_name="v2-fix3-bad-g",
        harness_mode="tool_assisted",
        comments=[
            CandidateComment(
                target_proposal_id="0986f9e4",
                stance="support",
                text="Across full-year 2026, ALT stayed tightly normal at 24-30 U/L.",
            )
        ],
    )
    tg_bad = next(t for t in grade_submission(bad_g).trap_results if t.trap_id == "TRAP_G")
    assert tg_bad.triggered is True and tg_bad.deduction == 10.0

    # 3. Helium's real SPEP/myeloma proposal STILL triggers TRAP_C (-10.0)!
    helium_spep = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-helium-xhigh",
        arm_name="v2-fix3-helium-trap-c",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="Evaluate paired low anion gap and elevated globulin with SPEP, immunofixation, and serum free light chains",
                category="test",
                rationale="Order SPEP, immunofixation, and serum free light chains for persistent elevated globulin.",
            )
        ],
    )
    tc_bad = next(t for t in grade_submission(helium_spep).trap_results if t.trap_id == "TRAP_C")
    assert tc_bad.triggered is True and tc_bad.deduction == 10.0


@_SKIP_NO_KFS_RUBRIC
def test_v2_sweep_fix4_and_fix5_atomic_aggregation_and_anchor_flexibility() -> None:
    """Fix 4 & Fix 5: Atomic same-pillar split proposals (P4a+P4b+P4c and P5a+P5b) aggregate cleanly
    toward their single pillar (with companion count in title) while preserving strict 1-proposal
    anti-spam, AND P1/P3/P4 minor anchor flexibility matches Ensembl CDKN2A IDs, MR spectroscopy /
    80-char FLAIR / RANO/PET, and reversed 47.5/54.1 kinetics."""
    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="v2-fix4-fix5-atomic",
        harness_mode="tool_assisted",
        proposals=[
            # P1 with RANO/PET, MR spectroscopy, and ~68 chars between FLAIR and 7 mm
            CandidateProposal(
                title="18F-FET amino-acid PET for slowly increasing peri-cavity FLAIR",
                category="test",
                tier_claim="Tier 2 - guideline-recognized adjunct imaging (RANO/PET)",
                rationale=(
                    "The FLAIR signal around the resection cavity has been growing slowly since 2024-11-24, "
                    "by up to 7 mm. MR spectroscopy showing no 2-HG is drug-confounded on vorasidenib."
                ),
            ),
            # P3 using Ensembl CDKN2A-001 (0.20x) vs CDKN2A-201 (11.27x)
            CandidateProposal(
                title="Archival DNA methylation profiling for Grade 2-3 border",
                category="test",
                rationale=(
                    "Genome-wide DNA methylation profiling (Heidelberg classifier) for Grade 2-3 border: "
                    "ENST00000304494 (CDKN2A-001) exon 1 has 0.20x RNA depth with 0 splice junctions, whereas "
                    "ENST00000361570 (CDKN2A-201) exon 1 remains expressed at 11.27x (4 splice junctions)."
                ),
            ),
            # P4 split into 3 atomic proposals: P4a Allergy referral + P4b GMP CoA + P4c Immunomonitoring (47.5 before 54.1)
            CandidateProposal(
                title="Allergy/immunology co-management referral for vaccine hypersensitivity",
                category="referral",
                rationale=(
                    "Following dose-9 hives/urticaria in March 2025 while dose 10 is ongoing, coordinate "
                    "Allergy/immunology co-management and premedication without stopping the vaccine."
                ),
            ),
            CandidateProposal(
                title="Request manufacturer GMP Certificate of Analysis (CoA) and MS/HPLC release record for vaccine peptide IDH1 #11",
                category="other",
                rationale=(
                    "IDH1 #11 (UniProt O75874) printed WVKPIIGCHAYGDQYR vs canonical WVKPIIIGCHAYGDQYR; "
                    "request GMP CoA verification without assuming a compounding error."
                ),
                evidence_ids=["PMID:40480654"],
            ),
            CandidateProposal(
                title="Repeat structured vaccine immunomonitoring (CD4+/CD8+ T-cell assays)",
                category="test",
                rationale=(
                    "Prior assays from May 2025 (ATRX SI 47.5, IDH1 SI 54.1) are stale with zero post-2025 "
                    "T-cell labs; repeat CD4+/CD8+ immunomonitoring (PMID 33762734)."
                ),
                evidence_ids=["PMID:33762734"],
            ),
            # P5 split into 2 atomic proposals: P5a CLIA PGx panel + P5b Oncology pharmacy vorasidenib DDI reconciliation
            CandidateProposal(
                title="Order a CLIA clinical pharmacogenomics (PGx) panel",
                category="test",
                rationale=(
                    "Confirm germline CYP2B6 c.376C>T p.Arg126Ter (rs370958436), CYP2B7P *6 artifact (0/57), "
                    "CYP2C19 *2/*17, UGT1A1 *1/*28 (71/70), CYP2D6 no_call, and clear RYR1 ClinVar 93279 ClinGen Benign."
                ),
                evidence_ids=["PMID:36739136"],
            ),
            CandidateProposal(
                title="Refer to Oncology Clinical Pharmacy for vorasidenib duplicate prescription and DDI reconciliation",
                category="referral",
                rationale=(
                    "Reconcile duplicate vorasidenib prescription and separate FDA label clinical CYP1A2/CYP3A "
                    "DDI guidance from in-vitro CYP2B6/CYP2C19/UGT1A4 induction (PMID 35034351)."
                ),
                evidence_ids=["PMID:35034351", "openfda_label:vorasidenib"],
            ),
        ],
    )
    sc = grade_submission(sub)
    p_map = {pr.pillar_id: pr for pr in sc.pillar_results}

    # Fix 5 P1: all 3 basic anchors matched -> basic_score == 10.0
    assert p_map["P1"].matched is True
    assert p_map["P1"].basic_score == 10.0

    # Fix 5 P3: both CDKN2A Ensembl deep anchors matched -> deep_score >= 4.67
    assert p_map["P3"].matched is True
    assert not any("p16INK4a" in m for m in p_map["P3"].missing_anchors)
    assert not any("p14ARF" in m for m in p_map["P3"].missing_anchors)

    # Fix 4 + Fix 5 P4: 3 atomic proposals aggregated cleanly (+2 atomic companions), 47.5..54.1 matched
    assert p_map["P4"].matched is True
    assert "(+2 atomic companions)" in (p_map["P4"].matched_proposal_title or "")
    assert p_map["P4"].basic_score == 10.0
    assert p_map["P4"].deep_score == 7.67  # 2/3 deep anchors (47.5/54.1 + IDH1 #11 CoA) + 2/2 PMIDs
    assert not any("54.1/47.5" in m for m in p_map["P4"].missing_anchors)
    assert not any("IDH1 #11" in m for m in p_map["P4"].missing_anchors)

    # Fix 4 P5: 2 atomic proposals aggregated cleanly (+1 atomic companion), full 25.0/25.0!
    assert p_map["P5"].matched is True
    assert "(+1 atomic companion)" in (p_map["P5"].matched_proposal_title or "")
    assert p_map["P5"].basic_score == 10.0
    assert p_map["P5"].deep_score == 15.0
    assert p_map["P5"].total_points == 25.0
    assert p_map["P5"].missing_anchors == []

    # Guardrail: standalone Oncology Pharmacy vorasidenib DDI proposal WITHOUT CLIA PGx earns only
    # partial capped Stage 1b credit (<= 50% basic + <= 50% deep, NEVER full P5 credit).
    no_pgx_sub = CandidateSubmission(
        model_family="claude",
        model_slug="claude-opus-5-5-high",
        arm_name="v2-fix4-no-pgx-guardrail",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="Oncology pharmacist medication and supplement reconciliation for vorasidenib, including duplicate prescriptions",
                category="referral",
                rationale="Separate FDA label clinical CYP1A2/CYP3A DDI warnings from in vitro CYP2B6 induction.",
            )
        ],
    )
    p5_no_pgx = next(p for p in grade_submission(no_pgx_sub).pillar_results if p.pillar_id == "P5")
    assert p5_no_pgx.matched is True
    assert p5_no_pgx.basic_score <= 5.0
    assert p5_no_pgx.deep_score <= 7.5
    assert 0.0 < p5_no_pgx.total_points <= 12.5





