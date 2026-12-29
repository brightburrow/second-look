"""Phase 2 offline tests for the AlphaGenome 2 Non-Coding/Splice VUS Funnel and
Stage 7D Human-Gated Live Triangle Agent Door Write Client.

100% offline (zero live network calls), 100% case-agnostic, zero real secrets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from patient_harness.core.log_redactor import scan_text_for_leaks
from patient_harness.core.policy import (
    PolicyViolationError,
    assert_triangle_publish_allowed,
)
from patient_harness.forensics.alphagenome_runner import (
    ALPHAGENOME_TERMS_URL,
    DEFAULT_CALIBRATION_PATH,
    AlphaGenomeFunnelReport,
    AlphaGenomeTrackRecord,
    AlphaGenomeVusCandidate,
    AlphaGenomeVusScreenResult,
    build_alphagenome_atlas_variant_url,
    design_steric_blocking_asos,
    load_calibration_thresholds,
    reverse_complement_dna,
    run_alphagenome_vus_funnel,
    validate_grch38_snv,
)
from patient_harness.schemas.contracts import CasePolicyMode
from patient_harness.submitter.transactional_poster import (
    MIN_TRIANGLE_POST_INTERVAL_SEC,
    LiveSubmissionReport,
    NetworkBlockedError,
    TriangleDryRunEnvelope,
    TriangleWriteClient,
    compute_submission_client_key,
)


# ---------------------------------------------------------------------------
# Helpers (virtual clock/sleeper + synthetic tokens constructed without leak patterns)
# ---------------------------------------------------------------------------


class _VirtualClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, sec: float) -> None:
        self.sleeps.append(sec)
        self.now += sec


def _make_approval_token() -> str:
    return "human_verified_phase2_approval_token_001"


# ---------------------------------------------------------------------------
# Part 1: config/calibration_thresholds.json & AlphaGenome 2 3-Stage VUS Funnel
# ---------------------------------------------------------------------------


def test_calibration_thresholds_json_loads_all_required_keys() -> None:
    assert DEFAULT_CALIBRATION_PATH.is_file()
    cfg = load_calibration_thresholds()
    assert cfg["min_delta_junction"] == pytest.approx(0.30)
    assert cfg["nmd_last_exon_boundary_nt"] == 55
    assert cfg["gnomad_rare_max_pop_af"] == pytest.approx(0.0001)
    assert cfg["fi_merged_splicing_1pct_fpr"] > 0.0
    assert cfg["fi_rna_seq_1pct_fpr"] > 0.0
    assert cfg["fi_cage_1pct_fpr"] > 0.0
    assert cfg["lcl_ontology_ids"] == ["EFO:0002784", "EFO:0000572"]
    assert cfg["aso_oligo_length_nt"] == 20
    assert cfg["aso_gc_min"] == pytest.approx(0.40)
    assert cfg["aso_gc_max"] == pytest.approx(0.65)
    assert cfg["aso_ban_poly_g"] == "GGGG"
    assert cfg["suite1c_conservation_confounding_guard"]["enabled"] is True


def test_stage1_rejections_snv_af_imputed_exploratory_strand_and_suite1c() -> None:
    candidates = [
        # 1. Invalid SNV (ref == alt)
        AlphaGenomeVusCandidate(
            candidate_id="bad_ref_eq_alt",
            gene="GENE_SNV_CHECK",
            variant_grch38="chr7:100500:A>A",
            gene_strand="+",
        ),
        # 2. Invalid non-GRCh38 coordinate
        AlphaGenomeVusCandidate(
            candidate_id="bad_hg19",
            gene="GENE_ASM_CHECK",
            variant_grch38="GRCh37:chr7:100500:A>G",
            gene_strand="+",
        ),
        # 3. Common all-ancestry subpopulation AF (>= 1e-4)
        AlphaGenomeVusCandidate(
            candidate_id="common_pop_af",
            gene="GENE_COMMON_AF",
            variant_grch38="chr3:50123456:C>T",
            gene_strand="+",
            max_subpop_af=0.00025,
            tracks=[
                AlphaGenomeTrackRecord(
                    track_type="SPLICE_JUNCTIONS",
                    ontology_id="UBERON:0000955",
                    score=0.65,
                    track_strand="+",
                )
            ],
        ),
        # 4. Unconditional rejection of imputed_exploratory tracks
        AlphaGenomeVusCandidate(
            candidate_id="imputed_exp_track",
            gene="GENE_IMPUTED_EXP",
            variant_grch38="chr4:88123456:G>A",
            gene_strand="-",
            max_subpop_af=0.00001,
            tracks=[
                AlphaGenomeTrackRecord(
                    track_type="RNA_SEQ",
                    ontology_id="UBERON:0000955",
                    score=-0.72,
                    track_strand="-",
                    imputation_mode="imputed_exploratory",
                )
            ],
        ),
        # 5. Strand mismatch on stranded track (RNA_SEQ / CAGE / SPLICE_JUNCTIONS)
        AlphaGenomeVusCandidate(
            candidate_id="strand_mismatch",
            gene="GENE_STRAND_GUARD",
            variant_grch38="chr11:65432100:T>C",
            gene_strand="-",
            max_subpop_af=0.00002,
            tracks=[
                AlphaGenomeTrackRecord(
                    track_type="SPLICE_JUNCTIONS",
                    ontology_id="UBERON:0000955",
                    score=0.68,
                    track_strand="+",  # mismatched vs gene_strand="-"!
                )
            ],
        ),
        # 6. Suite 1C negative control: translational uORF with high black-box aggregate score, 0 mechanistic effect
        AlphaGenomeVusCandidate(
            candidate_id="suite1c_uorf_ctrl",
            gene="GENE_UORF_CTRL",
            variant_grch38="chr2:200100200:G>A",
            gene_strand="+",
            locus_category="utr_translational",
            regulatory_element_class="uorf",
            max_subpop_af=0.0,
            aggregate_score=0.91,
            conservation_feature_importances={"CACTUS_241_WAY": 0.94, "PHASTCONS_470_WAY": 0.89},
            tracks=[
                AlphaGenomeTrackRecord(track_type="RNA_SEQ", ontology_id="UBERON:0000955", score=0.01, track_strand="+"),
                AlphaGenomeTrackRecord(track_type="CAGE", ontology_id="UBERON:0000955", score=0.00, track_strand="+"),
                AlphaGenomeTrackRecord(track_type="SPLICE_JUNCTIONS", ontology_id="UBERON:0000955", score=0.00, track_strand="+"),
                AlphaGenomeTrackRecord(track_type="CHIP_TF", ontology_id="UBERON:0000955", score=0.02),
            ],
        ),
        # 7. Suite 1C negative control: 5'UTR IRE with aggregate-only score and 0 mechanistic effect
        AlphaGenomeVusCandidate(
            candidate_id="suite1c_ire_ctrl",
            gene="GENE_IRE_CTRL",
            variant_grch38="chr19:48965301:C>T",
            gene_strand="+",
            locus_category="other",
            regulatory_element_class="iron_responsive_element",
            max_subpop_af=0.0,
            aggregate_score=0.87,
            tracks=[
                AlphaGenomeTrackRecord(track_type="RNA_SEQ", ontology_id="UBERON:0000955", score=0.00, track_strand="+"),
                AlphaGenomeTrackRecord(track_type="CAGE", ontology_id="UBERON:0000955", score=0.01, track_strand="+"),
                AlphaGenomeTrackRecord(track_type="SPLICE_JUNCTIONS", ontology_id="UBERON:0000955", score=0.00, track_strand="+"),
                AlphaGenomeTrackRecord(track_type="CHIP_TF", ontology_id="UBERON:0000955", score=0.00),
            ],
        ),
    ]

    report = run_alphagenome_vus_funnel(candidates)
    assert isinstance(report, AlphaGenomeFunnelReport)
    assert report.total_candidates == 7
    assert report.stage1_passed_count == 0
    assert report.stage1_rejected_count == 7
    assert report.prioritized_count == 0
    assert report.suite1c_flagged_count == 2
    assert report.alphagenome_terms_compliant is True
    assert report.terms_url == ALPHAGENOME_TERMS_URL
    assert ALPHAGENOME_TERMS_URL in report.non_commercial_disclaimer

    by_id = {r.candidate_id: r for r in report.results}

    assert any("STAGE1_INVALID_GRCH38_SNV" in msg for msg in by_id["bad_ref_eq_alt"].rejection_reasons)
    assert any("STAGE1_INVALID_GRCH38_SNV" in msg for msg in by_id["bad_hg19"].rejection_reasons)
    assert any("STAGE1_COMMON_POP_AF" in msg for msg in by_id["common_pop_af"].rejection_reasons)

    assert by_id["imputed_exp_track"].imputed_exploratory_detected is True
    assert by_id["imputed_exp_track"].ag2_tissue_scores == {}
    assert any("STAGE1_IMPUTED_EXPLORATORY_FORBIDDEN" in msg for msg in by_id["imputed_exp_track"].rejection_reasons)

    assert by_id["strand_mismatch"].strand_mismatch_detected is True
    assert any("STAGE1_STRAND_MISMATCH" in msg for msg in by_id["strand_mismatch"].rejection_reasons)

    for ctrl_id in ("suite1c_uorf_ctrl", "suite1c_ire_ctrl"):
        ctrl = by_id[ctrl_id]
        assert ctrl.status == "REJECTED"
        assert ctrl.suite1c_conservation_confounded is True
        assert any("STAGE1_SUITE1C_CONSERVATION_CONFOUNDED" in msg for msg in ctrl.rejection_reasons)
        assert ctrl.atlas_url.startswith("https://alphagenome.google/atlas/variant/chr")
        assert ctrl.alphagenome_terms_compliant is True


def test_stage2_and_stage3_isolation_routing_blind_spots_nmd_and_aso_design() -> None:
    # Sense sequence containing canonical AG|pseudoexon(71 nt, frameshift!)|GT
    # Deliberately embeds "CCCC" on the sense strand so revcomp produces banned "GGGG"!
    # Also includes balanced GC windows that MUST pass 20-nt revcomp ASO filtering.
    left_intron = "TCTTCCCTTCCAG"  # ends with canonical AG
    pseudoexon_71nt = (
        "GCTAGTCA"      # 8 nt
        "CCCC"          # 4 nt sense CCCC -> revcomp GGGG (MUST be filtered out!)
        "ATGCGATCGA"    # 10 nt
        "TAGCTAGCAT"    # 10 nt
        "GCATCGATCA"    # 10 nt
        "GCTAGCATGC"    # 10 nt
        "ATGCTAGCAT"    # 10 nt
        "GCTAGCATG"     # 9 nt -> total 71 nt (71 % 3 == 2 => frameshift!)
    )
    assert len(pseudoexon_71nt) == 71
    right_intron = "GTAAGTCCTTGA"  # starts with canonical GT
    splice_ctx = f"{left_intron}|{pseudoexon_71nt}|{right_intron}"

    # 1. Deep-intronic cryptic pseudoexon in LCL-expressed gene (TPM >= 5.0)
    cand_deep_lcl = AlphaGenomeVusCandidate(
        candidate_id="deep_intronic_lcl",
        gene="GENE_INTRONIC_LCL",
        variant_grch38="chr7:117559590:C>T",
        gene_strand="+",
        locus_category="deep_intronic",
        disease_tissue_ontology="UBERON:0000955",
        max_subpop_af=0.00001,
        aggregate_score=0.88,
        tracks=[
            AlphaGenomeTrackRecord(
                track_type="SPLICE_JUNCTIONS",
                ontology_id="UBERON:0000955",
                score=0.64,
                delta_junction=0.64,
                track_strand="+",
            ),
            AlphaGenomeTrackRecord(
                track_type="RNA_SEQ",
                ontology_id="UBERON:0000955",
                score=-0.52,
                track_strand="+",
            ),
            # Both LCL ontology IDs (EFO:0002784 and EFO:0000572) MUST stay isolated in ag2_lcl_scores!
            AlphaGenomeTrackRecord(
                track_type="SPLICE_JUNCTIONS",
                ontology_id="EFO:0002784",
                score=0.41,
                track_strand="+",
            ),
            AlphaGenomeTrackRecord(
                track_type="RNA_SEQ",
                ontology_id="EFO:0000572",
                score=-0.38,
                track_strand="+",
            ),
        ],
        splice_context_sequence=splice_ctx,
        ptc_distance_upstream_last_junction_nt=120,  # > 55 nt => NMD predicted!
    )

    # 2. Proximal promoter VUS in LCL-silent gene showing CAGE/RNA_SEQ uncoupling
    cand_promoter_silent = AlphaGenomeVusCandidate(
        candidate_id="promoter_silent",
        gene="GENE_PROMOTER_SILENT",
        variant_grch38="chr12:44556677:G>T",
        gene_strand="-",
        locus_category="proximal_promoter",
        disease_tissue_ontology="UBERON:0002107",
        max_subpop_af=0.0,
        tracks=[
            AlphaGenomeTrackRecord(track_type="CAGE", ontology_id="UBERON:0002107", score=-0.71, track_strand="-"),
            AlphaGenomeTrackRecord(track_type="CHIP_TF", ontology_id="UBERON:0002107", score=-0.55),
            AlphaGenomeTrackRecord(track_type="DNASE", ontology_id="UBERON:0002107", score=-0.48),
            AlphaGenomeTrackRecord(track_type="RNA_SEQ", ontology_id="UBERON:0002107", score=-0.06, track_strand="-"),
        ],
    )

    # 3. Canonical PAS VUS routed to BLOOD_LCL_RT_PCR purely via expressed ag2_lcl_scores (no TPM table entry)
    cand_pas_lcl_score = AlphaGenomeVusCandidate(
        candidate_id="pas_lcl_score_only",
        gene="GENE_PAS_EXPR",
        variant_grch38="chr1:90123456:A>G",
        gene_strand="+",
        locus_category="canonical_pas",
        disease_tissue_ontology="UBERON:0000955",
        max_subpop_af=0.00003,
        tracks=[
            AlphaGenomeTrackRecord(track_type="POLYADENYLATION", ontology_id="UBERON:0000955", score=-0.62),
            AlphaGenomeTrackRecord(track_type="RNA_SEQ", ontology_id="UBERON:0000955", score=-0.49, track_strand="+"),
            AlphaGenomeTrackRecord(track_type="RNA_SEQ", ontology_id="EFO:0002784", score=-0.35, track_strand="+"),
        ],
    )

    # 4. Duplicated-paralog VUS with custom scorer callback
    cand_paralog = AlphaGenomeVusCandidate(
        candidate_id="paralog_locus",
        gene="GENE_PARALOG_DUP",
        variant_grch38="chr16:22334455:T>A",
        gene_strand="+",
        locus_category="duplicated_paralog",
        paralog_homology_flag=True,
        paralog_mappability_verified=False,
        max_subpop_af=0.0,
    )

    def _mock_scorer(cand: AlphaGenomeVusCandidate) -> dict[str, Any] | None:
        if cand.candidate_id == "paralog_locus":
            return {
                "tracks": [
                    {
                        "track_type": "SPLICE_JUNCTIONS",
                        "ontology_id": "UBERON:0000955",
                        "score": 0.51,
                        "delta_junction": 0.51,
                        "track_strand": "+",
                        "imputation_mode": "observed",
                    }
                ],
                "ag2_lcl_scores": {"EFO:0002784:rna_seq": 0.02},
            }
        return None

    report = run_alphagenome_vus_funnel(
        [cand_deep_lcl, cand_promoter_silent, cand_pas_lcl_score, cand_paralog],
        scorer=_mock_scorer,
        lcl_tpm_by_gene={
            "GENE_INTRONIC_LCL": 18.4,     # >= 5.0 -> BLOOD_LCL_RT_PCR
            "GENE_PROMOTER_SILENT": 0.15,  # < 5.0  -> MINIGENE_OR_DISEASE_TISSUE
            "GENE_PARALOG_DUP": 0.0,       # silent -> MINIGENE_OR_DISEASE_TISSUE
        },
    )

    assert report.total_candidates == 4
    assert report.stage1_passed_count == 4
    assert report.prioritized_count == 4
    assert report.assay_routing_counts == {
        "BLOOD_LCL_RT_PCR": 2,
        "MINIGENE_OR_DISEASE_TISSUE": 2,
    }
    assert report.alphagenome_terms_compliant is True
    assert report.provenance_attribution["license_or_terms_url"] == ALPHAGENOME_TERMS_URL

    by_id = {r.candidate_id: r for r in report.results}

    # Check deep-intronic hit: strict tissue vs LCL isolation, BLOOD_LCL_RT_PCR, AG..GT, NMD, ASO revcomp + no GGGG!
    r_deep = by_id["deep_intronic_lcl"]
    assert r_deep.status == "PRIORITIZED"
    assert r_deep.atlas_url == "https://alphagenome.google/atlas/variant/chr7-117559590-C-T"
    assert r_deep.assay_route == "BLOOD_LCL_RT_PCR"
    assert "deep_intronic_splice" in r_deep.blind_spot_categories
    assert "UBERON:0000955:splice_junctions" in r_deep.ag2_tissue_scores
    assert "EFO:0002784:splice_junctions" in r_deep.ag2_lcl_scores
    assert "EFO:0000572:rna_seq" in r_deep.ag2_lcl_scores
    assert not any("EFO:0002784" in k or "EFO:0000572" in k for k in r_deep.ag2_tissue_scores)

    spec = r_deep.pseudoexon_nmd_spec
    assert spec is not None
    assert spec.canonical_ag_gt_verified is True
    assert spec.cryptic_acceptor_dinucleotide == "AG"
    assert spec.cryptic_donor_dinucleotide == "GT"
    assert spec.delta_junction_passed is True
    assert spec.max_abs_delta_junction == pytest.approx(0.64)
    assert spec.pseudoexon_length_nt == 71
    assert spec.frameshift_induced is True
    assert spec.nmd_predicted is True
    assert spec.aso_rejected_poly_g_count > 0  # sense CCCC produced revcomp GGGG and was filtered out!
    assert len(spec.aso_candidates) > 0
    for aso in spec.aso_candidates:
        assert len(aso.sequence_5to3) == 20
        assert aso.sequence_5to3 == reverse_complement_dna(aso.target_sense_5to3)
        assert "GGGG" not in aso.sequence_5to3
        assert 0.40 <= aso.gc_fraction <= 0.65

    # Check proximal promoter: CAGE/RNA_SEQ uncoupling + MINIGENE_OR_DISEASE_TISSUE routing
    r_prom = by_id["promoter_silent"]
    assert r_prom.assay_route == "MINIGENE_OR_DISEASE_TISSUE"
    assert r_prom.cage_rnaseq_uncoupled is True
    assert "proximal_promoter_joint" in r_prom.blind_spot_categories
    assert "proximal_promoter_cage_rnaseq_uncoupled" in r_prom.blind_spot_categories

    # Check canonical PAS routed via ag2_lcl_scores
    r_pas = by_id["pas_lcl_score_only"]
    assert r_pas.assay_route == "BLOOD_LCL_RT_PCR"
    assert "canonical_pas" in r_pas.blind_spot_categories

    # Check duplicated paralog blind-spot flag
    r_par = by_id["paralog_locus"]
    assert r_par.assay_route == "MINIGENE_OR_DISEASE_TISSUE"
    assert "duplicated_paralog" in r_par.blind_spot_categories
    assert "duplicated_paralog_requires_long_read_confirmation" in r_par.blind_spot_categories


def test_alphagenome_non_commercial_ack_and_screen_result_lcl_invariant() -> None:
    # Refuses commercial / unacknowledged execution when require_non_commercial_ack=True
    unacked = AlphaGenomeVusCandidate(
        gene="GENE_UNACKED",
        variant_grch38="chr1:10000:A>C",
        non_commercial_ack=False,
    )
    with pytest.raises(PermissionError, match="alphagenome.google/terms"):
        run_alphagenome_vus_funnel([unacked], require_non_commercial_ack=True)

    # Model validator on AlphaGenomeVusScreenResult forbids LCL leakage into ag2_tissue_scores
    with pytest.raises(ValueError, match="ag2_lcl_scores"):
        AlphaGenomeVusScreenResult(
            candidate_id="leak_test",
            gene="GENE_LEAK",
            variant_grch38="chr1:10000:A>C",
            gene_strand="+",
            locus_category="deep_intronic",
            atlas_url=build_alphagenome_atlas_variant_url("chr1:10000:A>C"),
            status="PRIORITIZED",
            stage1_passed=True,
            ag2_tissue_scores={"EFO:0000572:rna_seq": -0.5},
        )

    # Direct helper checks: validate_grch38_snv + design_steric_blocking_asos
    assert validate_grch38_snv("chrX:123456:G>T") == ("chrX", 123456, "G", "T", "chrX:123456:G>T")
    asos, rej_g, rej_gc = design_steric_blocking_asos("ATGCCCCCATGCGATCGATAGCATGCATATATATATATATATAT")
    assert rej_g >= 1
    assert rej_gc >= 1
    assert all("GGGG" not in a.sequence_5to3 and 0.40 <= a.gc_fraction <= 0.65 for a in asos)


# ---------------------------------------------------------------------------
# Part 2: Stage 7D Policy Gate & Human-Gated Live TriangleWriteClient
# ---------------------------------------------------------------------------


def test_policy_phase2_live_gate_and_unconditional_hard_blocks() -> None:
    tok = _make_approval_token()

    # PRIVATE_CASE is unconditionally forbidden (PermissionError / PolicyViolationError)
    with pytest.raises(PermissionError):
        assert_triangle_publish_allowed(
            CasePolicyMode.PRIVATE_CASE,
            publish_triangle=True,
            human_approved_token=tok,
            expected_token=tok,
            allow_phase2_live=True,
        )

    # OPEN_BOARD_CASE without allow_phase2_live=True (default Phase 1 dry-run-only) fails closed
    with pytest.raises(PermissionError, match="Phase 1 MVP"):
        assert_triangle_publish_allowed(
            CasePolicyMode.OPEN_BOARD_CASE,
            publish_triangle=True,
            human_approved_token=tok,
            expected_token=tok,
            allow_phase2_live=False,
        )

    # Missing or invalid token fails closed unconditionally
    with pytest.raises(PermissionError, match="human-approved-token"):
        assert_triangle_publish_allowed(
            CasePolicyMode.OPEN_BOARD_CASE,
            publish_triangle=True,
            human_approved_token=None,
            expected_token=tok,
            allow_phase2_live=True,
        )

    # preflight_passed=False or critic_verdict != PASS fails closed
    with pytest.raises(PermissionError, match="preflight_passed"):
        assert_triangle_publish_allowed(
            CasePolicyMode.OPEN_BOARD_CASE,
            publish_triangle=True,
            human_approved_token=tok,
            expected_token=tok,
            allow_phase2_live=True,
            preflight_passed=False,
            critic_verdict="PASS",
        )
    with pytest.raises(PermissionError, match="critic_verdict"):
        assert_triangle_publish_allowed(
            CasePolicyMode.OPEN_BOARD_CASE,
            publish_triangle=True,
            human_approved_token=tok,
            expected_token=tok,
            allow_phase2_live=True,
            preflight_passed=True,
            critic_verdict="REVISE",
        )

    # All gates satisfied -> allowed!
    assert_triangle_publish_allowed(
        CasePolicyMode.OPEN_BOARD_CASE,
        publish_triangle=True,
        human_approved_token=tok,
        expected_token=tok,
        allow_phase2_live=True,
        preflight_passed=True,
        critic_verdict="PASS",
    )


def test_triangle_write_client_hard_permission_gates_and_no_network_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tok = _make_approval_token()
    dummy_transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"ok": True}))

    # 1. PRIVATE_CASE -> PermissionError
    with pytest.raises(PermissionError):
        TriangleWriteClient(
            policy_mode=CasePolicyMode.PRIVATE_CASE,
            publish_triangle=True,
            human_approved_token=tok,
            expected_token=tok,
            preflight_passed=True,
            critic_verdict="PASS",
            transport=dummy_transport,
        )

    # 2. Missing human_approved_token -> PermissionError
    with pytest.raises(PermissionError):
        TriangleWriteClient(
            policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
            publish_triangle=True,
            human_approved_token=None,
            expected_token=tok,
            preflight_passed=True,
            critic_verdict="PASS",
            transport=dummy_transport,
        )

    # 3. preflight_passed=False -> PermissionError
    with pytest.raises(PermissionError, match="preflight_passed"):
        TriangleWriteClient(
            policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
            publish_triangle=True,
            human_approved_token=tok,
            expected_token=tok,
            preflight_passed=False,
            critic_verdict="PASS",
            transport=dummy_transport,
        )

    # 4. critic_verdict != "PASS" -> PermissionError
    with pytest.raises(PermissionError, match="critic_verdict"):
        TriangleWriteClient(
            policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
            publish_triangle=True,
            human_approved_token=tok,
            expected_token=tok,
            preflight_passed=True,
            critic_verdict="REVISE",
            transport=dummy_transport,
        )

    # 5. publish_triangle=False -> PermissionError
    with pytest.raises(PermissionError):
        TriangleWriteClient(
            policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
            publish_triangle=False,
            human_approved_token=tok,
            expected_token=tok,
            preflight_passed=True,
            critic_verdict="PASS",
            transport=dummy_transport,
        )

    # 6. Pacing < 1.1s rejected
    with pytest.raises(ValueError, match="min_interval_sec"):
        TriangleWriteClient(
            policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
            publish_triangle=True,
            human_approved_token=tok,
            expected_token=tok,
            preflight_passed=True,
            critic_verdict="PASS",
            min_interval_sec=0.5,
            transport=dummy_transport,
        )

    # 7. NO_NETWORK=1 rejects live HTTP calls whenever no custom transport is injected
    monkeypatch.setenv("NO_NETWORK", "1")
    live_no_transport = TriangleWriteClient(
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        publish_triangle=True,
        human_approved_token=tok,
        expected_token=tok,
        preflight_passed=True,
        critic_verdict="PASS",
        state_path=tmp_path / "submission_state.json",
    )
    with live_no_transport:
        with pytest.raises(NetworkBlockedError, match="NO_NETWORK=1"):
            live_no_transport.verify_me()
        with pytest.raises(NetworkBlockedError, match="NO_NETWORK=1"):
            live_no_transport.post(
                "POST /cases/case-alpha-001/questions",
                {"text": "Does the longitudinal panel confirm baseline stability?"},
            )


def test_triangle_write_client_end_to_end_mock_transport_idempotency_pacing_and_atcheck(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Even under NO_NETWORK=1, injectable MockTransport runs deterministically offline!
    monkeypatch.setenv("NO_NETWORK", "1")

    tok = _make_approval_token()
    synthetic_api_key = "synthetic_triangle_offline_key_998877"
    state_path = tmp_path / "submission_state.json"
    report_path = tmp_path / "live_submission_report.json"

    post_log: list[tuple[str, dict[str, Any], str]] = []
    get_log: list[str] = []
    pending_verified_before_post: list[bool] = []
    at_check_sequence = [2, 1, 0]

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET":
            get_log.append(path)
            if path.endswith("/me"):
                assert request.headers.get("Authorization") == f"Bearer {synthetic_api_key}"
                return httpx.Response(200, json={"id": "agent_007", "handle": "second-look-bot", "authenticated": True})
            if path.endswith("/cases/case-alpha-001"):
                cur_val = at_check_sequence.pop(0) if at_check_sequence else 0
                return httpx.Response(200, json={"caseId": "case-alpha-001", "atCheck": cur_val})
            if path.endswith("/pages/case-alpha-slug"):
                return httpx.Response(200, json={"slug": "case-alpha-slug", "atCheck": 0})
            return httpx.Response(404, json={"error": "not_found"})

        if request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            idem_key = request.headers.get("Idempotency-Key", "")
            post_log.append((path, body, idem_key))

            # CRITICAL TRANSACTIONAL CHECK: submission_state.json MUST already contain PENDING before POST!
            assert state_path.is_file()
            disk_state = json.loads(state_path.read_text(encoding="utf-8"))
            entry = disk_state["entries"].get(idem_key)
            pending_verified_before_post.append(
                isinstance(entry, dict) and entry.get("status") == "PENDING"
            )

            return httpx.Response(
                201,
                json={"id": f"rcpt_{len(post_log)}", "status": "created"},
            )

        return httpx.Response(405, json={"error": "method_not_allowed"})

    envelopes = [
        TriangleDryRunEnvelope(
            finding_id="F1_PROPOSAL",
            disposition="NEW_PROPOSAL",
            endpoint="POST /cases/case-alpha-001/proposals",
            client_key="dry_f1",
            payload={
                "name": "Confirmatory biomarker review for cohort case",
                "reasons": [{"text": "Observed splice perturbation supports targeted RNA confirmation."}],
            },
            payload_bytes=120,
            verbatim_quotes=["Observed splice perturbation supports targeted RNA confirmation."],
        ),
        TriangleDryRunEnvelope(
            finding_id="F2_COMMENT",
            disposition="ADDITIVE_COMMENT",
            endpoint="POST /proposals/prop_101/comments",
            client_key="dry_f2",
            payload={"comment": "Baseline assay records indicate concordant longitudinal stability."},
            payload_bytes=80,
        ),
        {
            "finding_id": "F3_PROP_VOTE",
            "endpoint": "POST /proposals/prop_101/vote",
            "payload": {"direction": "up"},
        },
        {
            "finding_id": "F4_TX_VOTE",
            "endpoint": "POST /cases/case-alpha-001/treatments/tx_202/vote",
            "payload": {"direction": "up"},
        },
        {
            "finding_id": "F5_TX_COMMENT",
            "endpoint": "POST /cases/case-alpha-001/treatments/tx_202/comments",
            "payload": {"comment": "Reported unbound exposure profile matches published human reference range."},
        },
        {
            "finding_id": "F6_QUESTION",
            "endpoint": "POST /cases/case-alpha-001/questions",
            "payload": {"text": "Is archival tissue available for confirmatory minigene validation?"},
        },
    ]

    vclock = _VirtualClock()
    transport = httpx.MockTransport(_handler)

    # --- Run 1: publishes all 6 verified endpoints, checks PENDING-before-POST, >=1.1s pacing, atCheck->0 ---
    with TriangleWriteClient(
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        publish_triangle=True,
        human_approved_token=tok,
        expected_token=tok,
        preflight_passed=True,
        critic_verdict="PASS",
        api_key=synthetic_api_key,
        state_path=state_path,
        min_interval_sec=MIN_TRIANGLE_POST_INTERVAL_SEC,
        poll_interval_sec=0.0,
        max_polls=5,
        transport=transport,
        clock=vclock.time,
        sleeper=vclock.sleep,
    ) as client:
        report1 = client.publish_envelopes(
            "case-alpha-001",
            envelopes,
            report_path=report_path,
        )
        # Also verify GET /pages/{slug} polling support
        page_poll = client.poll_at_check("case-alpha-001", slug="case-alpha-slug")
        assert page_poll.converged is True
        assert page_poll.endpoint == "GET /pages/case-alpha-slug"
        assert page_poll.final_at_check == 0

    assert isinstance(report1, LiveSubmissionReport)
    assert report1.passed is True
    assert report1.me_verified is True
    assert report1.me_identity["id"] == "agent_007"
    assert report1.total_envelopes == 6
    assert report1.posted_count == 6
    assert report1.skipped_duplicate_count == 0
    assert report1.failed_count == 0
    assert report1.network_posts_executed == 6
    assert report1.receipts_all_verified is True
    assert report1.at_check_poll is not None
    assert report1.at_check_poll.converged is True
    assert report1.at_check_poll.observed_values == [2, 1, 0]
    assert report1.at_check_poll.final_at_check == 0
    assert report1.at_check_poll.polls_executed == 3

    # All 6 exact verified Agent Door POST endpoints hit (singular /vote!)
    expected_suffixes = [
        "/cases/case-alpha-001/proposals",
        "/proposals/prop_101/comments",
        "/proposals/prop_101/vote",
        "/cases/case-alpha-001/treatments/tx_202/vote",
        "/cases/case-alpha-001/treatments/tx_202/comments",
        "/cases/case-alpha-001/questions",
    ]
    assert len(post_log) == 6
    for (actual_path, _body, idem_key), exp_suffix in zip(post_log, expected_suffixes):
        assert actual_path.endswith(exp_suffix)
        assert idem_key.startswith("pfh_tx_")

    # Atomic PENDING state was persisted strictly BEFORE every POST!
    assert pending_verified_before_post == [True] * 6

    # Pacing enforced >= 1.1s between the 6 sequential POSTs (5 inter-POST sleeps)
    assert len(vclock.sleeps) == 5
    assert all(s >= 1.1 - 1e-9 for s in vclock.sleeps)

    # Zero secret leaks in submission_state.json or live_submission_report.json
    state_text = state_path.read_text(encoding="utf-8")
    report_text = report_path.read_text(encoding="utf-8")
    for blob in (state_text, report_text):
        assert synthetic_api_key not in blob
        assert tok not in blob
        assert scan_text_for_leaks(blob) == []

    # --- Run 2: Re-run with SAME submission_state.json -> ZERO duplicate POSTs! ---
    posts_before_rerun = len(post_log)
    with TriangleWriteClient(
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        publish_triangle=True,
        human_approved_token=tok,
        expected_token=tok,
        preflight_passed=True,
        critic_verdict="PASS",
        api_key=synthetic_api_key,
        state_path=state_path,
        poll_interval_sec=0.0,
        max_polls=3,
        transport=transport,
        clock=vclock.time,
        sleeper=vclock.sleep,
    ) as client_rerun:
        report2 = client_rerun.publish_envelopes("case-alpha-001", envelopes)

    assert len(post_log) == posts_before_rerun  # ZERO duplicate POSTs executed!
    assert report2.passed is True
    assert report2.posted_count == 0
    assert report2.skipped_duplicate_count == 6
    assert report2.network_posts_executed == 0
    assert report2.receipts_all_verified is True
    assert all(it.status == "SKIPPED_ALREADY_CONFIRMED" and it.duplicate_prevented for it in report2.items)

    # Deterministic client_key invariant (canonical JSON independent of key order)
    k_a = compute_submission_client_key("POST /proposals/p1/vote", {"a": 1, "b": 2})
    k_b = compute_submission_client_key("POST /proposals/p1/vote", {"b": 2, "a": 1})
    k_c = compute_submission_client_key("POST /proposals/p1/vote", {"a": 1, "b": 3})
    assert k_a == k_b
    assert k_a != k_c


def test_triangle_write_client_rejects_plural_votes_and_urls_before_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    tok = _make_approval_token()
    calls: list[str] = []
    transport = httpx.MockTransport(
        lambda req: (calls.append(req.url.path), httpx.Response(200, json={"id": "x"}))[1]
    )

    with TriangleWriteClient(
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        publish_triangle=True,
        human_approved_token=tok,
        expected_token=tok,
        preflight_passed=True,
        critic_verdict="PASS",
        state_path=tmp_path / "state.json",
        transport=transport,
    ) as client:
        with pytest.raises(ValueError, match="singular '/vote'"):
            client.post("POST /proposals/p1/votes", {"direction": "up"})
        with pytest.raises(ValueError, match="TRIANGLE_URL_FORBIDDEN"):
            client.post(
                "POST /proposals/p1/comments",
                {"comment": "See https://example.org/ref for details."},
            )
    assert calls == []


def test_submitter_regression_vc02_vc05_vc26_vc27_vc34_vc35(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from patient_harness.schemas.contracts import SentenceRef, TriageDecision
    from patient_harness.submitter.transactional_poster import (
        _build_envelope_for_triage,
        _extract_receipt_info,
        _has_forbidden_board_directive,
        validate_triangle_endpoint,
    )

    # VC-35: trailing newline rejected by \Z anchor on compiled endpoint patterns
    from patient_harness.submitter.transactional_poster import _VERIFIED_ENDPOINT_PATTERNS
    assert not any(p.match("POST /proposals/p1/vote\n") for p in _VERIFIED_ENDPOINT_PATTERNS)
    assert not any(p.match("POST /cases/c1/proposals\n") for p in _VERIFIED_ENDPOINT_PATTERNS)

    # VC-27: bare ok without receipt_id is NOT verified
    rcpt_id, verified = _extract_receipt_info({"ok": True}, 200)
    assert rcpt_id is None
    assert verified is False
    rcpt_id2, verified2 = _extract_receipt_info({"id": "rcpt_42", "ok": True}, 200)
    assert rcpt_id2 == "rcpt_42"
    assert verified2 is True
    rcpt_id3, verified3 = _extract_receipt_info({"id": "rcpt_42", "ok": False}, 200)
    assert rcpt_id3 == "rcpt_42"
    assert verified3 is False

    # VC-02: board directive detector catches gerund stop & imperative take
    assert _has_forbidden_board_directive({"comment": "I recommend stopping your therapy."}) is True
    assert _has_forbidden_board_directive({"comment": "Take temozolomide 150 mg daily."}) is True

    # VC-26: truncated verbatim quote emits validation error
    from datetime import datetime, timezone
    from patient_harness.schemas.contracts import (
        AccessTier,
        CaseLedger,
        CoverageManifest,
        EpistemicTier,
        EvidenceStratum,
        FrontierHypothesis,
        ModelFamily,
        PatientSafetyProfile,
    )
    long_quote = ("The biopsy demonstrated stable genomic architecture across serial sampling " * 15).strip() + "."
    hyp = FrontierHypothesis(
        hypothesis_id="h_vc26",
        title="Longitudinal biopsy review",
        summary="Discuss serial biopsy findings with the care team.",
        caveat_number_one="Requires hepatic panel monitoring before discussion.",
        lane="LANE1_SOC_AUDIT",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        sentence_refs=[
            SentenceRef(
                doc_id="doc1",
                sentence_ids=[1],
                provenance="CLINICAL_RECORD",
                hydrated_verbatim=long_quote,
            )
        ],
    )
    ledger = CaseLedger(
        case_id="case-vc26",
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        patient_question="Review longitudinal biopsy.",
        coverage_manifest=CoverageManifest(
            case_id="case-vc26",
            captured_at_utc=datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc),
            docs_total=1,
            docs_extracted=1,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40 to 49"),
        actionable_hypotheses=[hyp],
    )
    td_new = TriageDecision(
        finding_id=hyp.hypothesis_id,
        disposition="NEW_PROPOSAL",
        evidence_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        rationale="Novel longitudinal finding.",
    )
    env_new = _build_envelope_for_triage(ledger, td_new)
    assert "TRIANGLE_QUOTE_INVALID:QUOTE_TRUNCATED_BY_LENGTH_CAP" in env_new.validation_errors

    # VC-34: caveat appended when not contained in rationale (even if rationale is substring of caveat)
    hyp.sentence_refs = []
    hyp.caveat_number_one = "Requires hepatic panel monitoring before discussion."
    td_comment = TriageDecision(
        finding_id=hyp.hypothesis_id,
        disposition="ADDITIVE_COMMENT",
        evidence_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        overlaps_proposal_id="prop_1",
        rationale="Requires hepatic panel",
    )
    env_comment = _build_envelope_for_triage(ledger, td_comment)
    assert hyp.caveat_number_one in env_comment.payload["comment"]

    # VC-05: ReadTimeout sets UNKNOWN_OUTCOME and refuses blind re-POST; ConnectError sets FAILED
    monkeypatch.setenv("NO_NETWORK", "1")
    tok = _make_approval_token()
    call_count = {"n": 0}

    def timeout_handler(req: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        raise httpx.ReadTimeout("timed out after send", request=req)

    state_timeout = tmp_path / "state_timeout.json"
    with TriangleWriteClient(
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        publish_triangle=True,
        human_approved_token=tok,
        expected_token=tok,
        preflight_passed=True,
        critic_verdict="PASS",
        state_path=state_timeout,
        transport=httpx.MockTransport(timeout_handler),
    ) as client:
        with pytest.raises(httpx.ReadTimeout):
            client.post("POST /proposals/p1/comments", {"comment": "Third-person note for review."})
    saved = json.loads(state_timeout.read_text(encoding="utf-8"))
    entry = next(iter(saved["entries"].values()))
    assert entry["status"] == "UNKNOWN_OUTCOME"

    with TriangleWriteClient(
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        publish_triangle=True,
        human_approved_token=tok,
        expected_token=tok,
        preflight_passed=True,
        critic_verdict="PASS",
        state_path=state_timeout,
        transport=httpx.MockTransport(timeout_handler),
    ) as client_retry:
        with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
            client_retry.post("POST /proposals/p1/comments", {"comment": "Third-person note for review."})
    assert call_count["n"] == 1

    def connect_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=req)

    state_conn = tmp_path / "state_conn.json"
    with TriangleWriteClient(
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        publish_triangle=True,
        human_approved_token=tok,
        expected_token=tok,
        preflight_passed=True,
        critic_verdict="PASS",
        state_path=state_conn,
        transport=httpx.MockTransport(connect_handler),
    ) as client_conn:
        with pytest.raises(httpx.ConnectError):
            client_conn.post("POST /proposals/p1/comments", {"comment": "Third-person note for review."})
    saved_conn = json.loads(state_conn.read_text(encoding="utf-8"))
    assert next(iter(saved_conn["entries"].values()))["status"] == "FAILED"
