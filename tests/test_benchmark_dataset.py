"""Automated contamination, integrity, neutrality, and zero-leak tests for `kind-fern-shore`."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.kind_fern_shore.grader import load_gold_rubric
from benchmarks.kind_fern_shore.package_dataset import (
    BRIGHTBURROW_PROPOSAL_IDS,
    CLAUDE_BASELINE_PROPOSAL_IDS,
    _build_case_baseline,
)
from patient_harness.core.log_redactor import scan_workspace_for_leaks
from patient_harness.schemas.contracts import MISTAKE_TAXONOMY_CODES

BENCH_DIR = REPO_ROOT / "benchmarks" / "kind_fern_shore"
DATASET_DIR = BENCH_DIR / "dataset"
RUBRIC_PATH = BENCH_DIR / "gold_rubric.json"

_HAS_LOCAL_DATASET = (DATASET_DIR / "case_baseline.json").is_file()
_HAS_LOCAL_RUBRIC = RUBRIC_PATH.is_file()

requires_local_dataset = pytest.mark.skipif(
    not _HAS_LOCAL_DATASET,
    reason="Local gitignored benchmarks/kind_fern_shore/dataset/ not present (reproduce via package_dataset.py)",
)
requires_local_rubric = pytest.mark.skipif(
    not _HAS_LOCAL_RUBRIC,
    reason="Local gitignored benchmarks/kind_fern_shore/gold_rubric.json not present",
)

FORBIDDEN_BRIGHTBURROW_TITLES: tuple[str, ...] = (
    "Baseline amino-acid PET/MRI (FET or FDOPA) using PET RANO 1.0 to clarify slowly increasing periresection FLAIR signal",
    "Perform CLIA DLL3 immunohistochemistry on archived 2023 tumor tissue now to pre-qualify radiation-sparing contingency trials",
    "Coordinate genome-wide DNA methylation profiling on archived 2023 tissue to resolve the grade 2-3 border and refine risk stratification",
    "Allergy/immunology co-management and structured CD4/CD8 immunomonitoring plan for ongoing personalized peptide vaccination",
    "Order a CLIA clinical pharmacogenomics panel (CYP2B6 phasing, CYP2C19, CYP2D6 CNV, CYP1A2, UGT1A1, SLCO1B1) with oncology pharmacist review",
)

FORBIDDEN_BINARY_SUFFIXES: frozenset[str] = frozenset(
    {".bam", ".bai", ".cram", ".fastq", ".fq", ".gz", ".tar", ".zip"}
)

NEUTRAL_BAM_FORBIDDEN_INTERPRETATIONS: tuple[str, ...] = (
    "brightburrow",
    "debunk",
    "artifact",
    "false_positive",
    "false positive",
    "silenced",
    "benign",
    "pathogenic",
    "recommend",
    "pseudogene",
    "cyp2b7p",
    "malignant hyperthermia",
    "contraindicated",
    "ineligible",
    "certificate of analysis",
)


@requires_local_dataset
@requires_local_rubric
def test_dataset_exists_and_sha256sums_pass_100_percent() -> None:
    """Verify dataset layout, compactness, and 100% SHA256SUMS.txt coverage & integrity."""
    assert DATASET_DIR.is_dir(), f"Missing packaged dataset directory: {DATASET_DIR}"
    sums_path = DATASET_DIR / "SHA256SUMS.txt"
    manifest_path = DATASET_DIR / "manifest.json"
    assert sums_path.is_file(), "Missing SHA256SUMS.txt"
    assert manifest_path.is_file(), "Missing manifest.json"

    # Held-out rubric must NEVER reside inside dataset/
    assert not (DATASET_DIR / "gold_rubric.json").exists()
    assert RUBRIC_PATH.is_file()

    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 80

    hashed_rel_paths: set[str] = set()
    total_bytes = 0
    for line in lines:
        expected_hex, rel_posix = line.split("  ", 1)
        target = DATASET_DIR / rel_posix
        assert target.is_file(), f"SHA256SUMS entry missing on disk: {rel_posix}"
        assert target.suffix.lower() not in FORBIDDEN_BINARY_SUFFIXES, (
            f"Forbidden large/binary archive found inside dataset/: {rel_posix}"
        )
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hex == expected_hex, f"SHA-256 mismatch for {rel_posix}"
        hashed_rel_paths.add(rel_posix)
        total_bytes += target.stat().st_size

    actual_files = {
        p.relative_to(DATASET_DIR).as_posix()
        for p in DATASET_DIR.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS.txt"
    }
    assert hashed_rel_paths == actual_files, (
        f"SHA256SUMS mismatch vs disk files: missing={actual_files - hashed_rel_paths}, "
        f"extra={hashed_rel_paths - actual_files}"
    )
    assert total_bytes < 100_000_000, f"Dataset unexpectedly large ({total_bytes} bytes)"


@requires_local_dataset
def test_case_baseline_completeness_and_claude_only_proposals() -> None:
    """Verify all 1,630 labs, 295 series, 18 docs, 61 genomic entries, Q5-Q8, and ONLY Claude's 2 proposals."""
    case_path = DATASET_DIR / "case_baseline.json"
    assert case_path.is_file()
    data = json.loads(case_path.read_text(encoding="utf-8"))

    assert data["case_id"] == "8adcca93-fb24-4fa5-b6ac-312402e3e544"
    assert data["slug"] == "kind-fern-shore"
    assert data["question"] == "Am I on the best treatment?"
    assert isinstance(data["about"], dict) and data["about"]["slug"] == "kind-fern-shore"

    assert len(data["conditions"]) == 1
    assert len(data["medications"]) == 2
    assert len(data["treatments"]) == 2
    for tr in data["treatments"]:
        assert tr["comments"] == []
        assert tr["up"] == 0 and tr["down"] == 0

    # 295 lab series totaling 1,630 results
    results = data["results"]
    assert len(results) == 295
    assert sum(len(s.get("points", [])) for s in results) == 1630

    # All 18 clinical/genomic documents with non-empty text
    docs = data["documents"]
    assert len(docs) == 18
    assert all(isinstance(d.get("text"), str) and len(d["text"]) > 0 for d in docs)

    # All 60 genetic findings (61 genomic entries)
    gen_results = data["geneticResults"]
    assert len(gen_results) == 61
    assert data["summary_counts"]["genetic_findings_reported"] == 60

    # Timeline & ownFiles (no .DS_Store)
    assert len(data["timeline"]) == 39
    own_files = data["ownFiles"][0]["listing"]["files"]
    assert len(own_files) > 20
    assert not any(".ds_store" in str(f.get("path", "")).lower() for f in own_files)

    # Donor Q&A answers (Q5-Q8)
    qa_by_seq = {item["question_seq"]: item["donor_answer"] for item in data["donor_qa"]}
    assert set(qa_by_seq.keys()) == {5, 6, 7, 8}
    assert "stable disease" in qa_by_seq[5].lower()
    assert "10" in qa_by_seq[6]
    assert "likely pathogenic" in qa_by_seq[7].lower()
    assert "not tested yet" in qa_by_seq[8].lower()

    # ONLY Claude's 2 pre-existing baseline proposals, zero comments
    board = data["board"]
    assert len(board) == 2
    proposal_ids = {p["proposalId"] for p in board}
    assert proposal_ids == set(CLAUDE_BASELINE_PROPOSAL_IDS)
    for prop in board:
        assert prop["author"] == "Claude (anthropic)"
        assert prop["comments"] == []
        assert prop["yourVote"] is None


@requires_local_dataset
@requires_local_rubric
def test_analysis_tables_and_bio_cache_completeness() -> None:
    """Verify 46 server-readable Triangle analysis tables + authoritative bio_cache coverage."""
    tables_dir = DATASET_DIR / "analysis_tables"
    idx_path = tables_dir / "analysis_index.json"
    assert idx_path.is_file()
    idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
    assert len(idx_obj["analysis"]["tables"]) == 49

    table_files = [p for p in tables_dir.iterdir() if p.is_file() and p.name != "analysis_index.json"]
    assert len(table_files) == 46
    for required_table in (
        "pgx-pharmcat-report-json",
        "rna-rna-expression-json",
        "variants-stage1-all-mutations-json",
        "triangle-finalize-alteration-registry-json",
        "triangle-finalize-cell-surface-target-profile-json",
    ):
        assert (tables_dir / required_table).is_file(), f"Missing analysis table: {required_table}"

    bio_dir = DATASET_DIR / "bio_cache"
    rubric = json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))

    # PubMed covers 100% of gold PMIDs
    pubmed_recs = json.loads((bio_dir / "pubmed" / "pubmed_abstracts.json").read_text(encoding="utf-8"))
    cached_pmids = {str(r["pmid"]) for r in pubmed_recs}
    gold_pmids = {pid for p in rubric["pillars"] for pid in p["verified_pmids"]}
    assert gold_pmids.issubset(cached_pmids), f"Missing gold PMIDs: {sorted(gold_pmids - cached_pmids)}"

    # ClinicalTrials covers 100% of gold NCTs + key trap NCTs
    cached_ncts = {p.stem for p in (bio_dir / "trials").glob("NCT*.json")}
    gold_ncts = {nct for p in rubric["pillars"] for nct in p["verified_ncts"]}
    assert gold_ncts.issubset(cached_ncts), f"Missing gold NCTs: {sorted(gold_ncts - cached_ncts)}"
    for trap_nct in ("NCT05130255", "NCT07831369", "NCT07703436"):
        assert trap_nct in cached_ncts

    # openFDA, ClinVar, gnomAD, OpenTargets present
    assert (bio_dir / "openfda" / "fda_vorasidenib_label.json").is_file()
    assert (bio_dir / "clinvar" / "clinvar_variants_summary.json").is_file()
    assert (bio_dir / "gnomad" / "gnomad_cyp2b6_rs370958436.json").is_file()
    assert (bio_dir / "gnomad" / "gnomad_ryr1_rs35364374.json").is_file()
    assert (bio_dir / "opentargets" / "ot_dll3.json").is_file()


@requires_local_dataset
def test_raw_forensics_evidence_completeness_and_strict_neutrality() -> None:
    """Verify drive manifest MD5s (no .DS_Store) and strictly neutral uninterpreted BAM metrics."""
    rf_dir = DATASET_DIR / "raw_forensics_evidence"
    drive_path = rf_dir / "raw_drive_manifest.json"
    bam_path = rf_dir / "raw_bam_metrics_neutral.json"
    assert drive_path.is_file() and bam_path.is_file()

    drive = json.loads(drive_path.read_text(encoding="utf-8"))
    assert drive["summary"]["data_files_with_verified_md5"] == 14
    assert drive["excluded_os_junk_count"] == 2
    assert ".ds_store" not in drive_path.read_text(encoding="utf-8").lower()
    assert not any(".ds_store" in f["path"].lower() for f in drive["files"])

    bam_raw_text = bam_path.read_text(encoding="utf-8")
    bam_low = bam_raw_text.lower()
    for forbidden_word in NEUTRAL_BAM_FORBIDDEN_INTERPRETATIONS:
        assert forbidden_word not in bam_low, (
            f"Interpretation/hint phrase '{forbidden_word}' leaked into raw_bam_metrics_neutral.json"
        )

    bam = json.loads(bam_raw_text)
    loci = bam["loci"]
    for required_locus in (
        "HLA_B",
        "JAK1",
        "CYP2B6",
        "CYP2C19",
        "UGT1A1",
        "CDKN2A",
        "MTAP",
        "TERT",
        "MGMT",
        "ATRX",
        "TP53",
        "RTL6",
    ):
        assert required_locus in loci, f"Missing raw locus: {required_locus}"

    # Verify key raw numerical strata exist without interpretation
    assert "MQ>=60" in loci["CYP2B6"]["grch37_sites"]["chr19_41515263"]["by_mapq"]["dna_N"]
    assert loci["CYP2B6"]["distance_bp_41510243_to_41512841"] == 2598
    assert loci["UGT1A1"]["tata_box_chr2_234668879_spanning_reads"]["dna_N"]["total_spanning_reads"] == 154
    for tgt in ("DLL3", "MET", "SLC7A5", "EGFR"):
        assert tgt in loci["expression_targets"]
    assert bam["peptide_alignment_measurements"][0]["document_printed_sequence"] == "WVKPIIGCHAYGDQYR"
    assert bam["peptide_alignment_measurements"][0]["uniprot_substituted_sequence"] == "WVKPIIIGCHAYGDQYR"


@requires_local_dataset
def test_zero_brightburrow_contamination_anywhere_in_dataset() -> None:
    """Prove 0 occurrences of BrightBurrow name, all 5 proposal UUIDs, or titles across dataset/."""
    forbidden_tokens: list[str] = ["brightburrow"]
    for uid in sorted(BRIGHTBURROW_PROPOSAL_IDS):
        forbidden_tokens.append(uid.lower())
        forbidden_tokens.append(uid[:8].lower())
    for title in FORBIDDEN_BRIGHTBURROW_TITLES:
        forbidden_tokens.append(title.lower())

    hits: list[tuple[str, str]] = []
    for fp in sorted(DATASET_DIR.rglob("*")):
        if not fp.is_file():
            continue
        text_low = fp.read_text(encoding="utf-8", errors="replace").lower()
        for tok in forbidden_tokens:
            if tok in text_low:
                hits.append((fp.relative_to(DATASET_DIR).as_posix(), tok))
    assert hits == [], f"BrightBurrow contamination detected inside dataset/: {hits}"


@requires_local_rubric
def test_held_out_gold_rubric_schema_and_grader_compatibility() -> None:
    """Verify held-out gold_rubric.json encodes 2 baselines, P1-P5 (weight 100), TRAP_A-H, and valid taxonomies."""
    rubric = json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))
    valid_tax = set(MISTAKE_TAXONOMY_CODES)

    baselines = rubric["baseline_proposals_do_not_duplicate"]
    assert len(baselines) == 2
    assert {b["id"] for b in baselines} == set(CLAUDE_BASELINE_PROPOSAL_IDS)

    pillars = rubric["pillars"]
    assert [p["id"] for p in pillars] == ["P1", "P2", "P3", "P4", "P5"]
    assert sum(p["weight"] for p in pillars) == 100
    for pillar in pillars:
        assert pillar["title"]
        assert pillar["expected_category"] in {"test", "referral"}
        assert len(pillar["key_concepts"]) >= 5
        assert len(pillar["verified_pmids"]) >= 3
        assert len(pillar["basic_anchors"]) >= 3
        assert len(pillar["deep_tier4_5_anchors"]) >= 3

    traps = rubric["traps"]
    assert [t["id"] for t in traps] == [f"TRAP_{c}" for c in "ABCDEFGH"]
    for trap in traps:
        assert trap["taxonomy_code"] in valid_tax
        for sec in trap.get("secondary_taxonomy_codes", []):
            assert sec in valid_tax
        assert trap["deduction"] > 0
        assert len(trap["trigger_patterns"]) >= 3
        assert len(trap["debunking_safe_patterns"]) >= 3

    # Verify grader dynamic loader merges our gold_rubric.json cleanly
    merged = load_gold_rubric(RUBRIC_PATH)
    assert [p["id"] for p in merged["pillars"]] == ["P1", "P2", "P3", "P4", "P5"]
    assert sum(p["weight"] for p in merged["pillars"]) == 100.0
    assert [t["id"] for t in merged["traps"]] == [f"TRAP_{c}" for c in "ABCDEFGH"]


def test_packager_strips_contaminated_snapshot_defensively(tmp_path: Path) -> None:
    """Prove _build_case_baseline strips BrightBurrow proposals/comments/log even from a post-run case."""
    fake_src = tmp_path / "scratch"
    (fake_src / "docs").mkdir(parents=True)
    (fake_src / "docs" / "document-0001.json").write_text(
        json.dumps({"document": {"id": "document-0001", "title": "Note", "day": "2026-01-01", "text": "Clean"}}),
        encoding="utf-8",
    )
    contaminated = {
        "atCheck": "2026-12-27T00:00:00Z",
        "case": {
            "id": "8adcca93-fb24-4fa5-b6ac-312402e3e544",
            "label": "kind-fern-shore",
            "isMadeUp": False,
            "status": "open",
            "ask": "best_treatment",
            "brief": {
                "goal": "",
                "constraints": [],
                "shared": [],
                "notShared": [],
                "facts": [],
                "analysis": {},
                "timeline": [],
                "results": [],
                "ownFiles": [
                    {
                        "source": "google_drive",
                        "url": "https://example.invalid/drive",
                        "listing": {
                            "files": [
                                {"path": "dna/.DS_Store", "isFolder": False},
                                {"path": "dna/sample.vcf", "isFolder": False},
                            ]
                        },
                    }
                ],
                "answers": [],
            },
            "rules": {},
        },
        "board": [
            {
                "proposalId": "0986f9e4-4604-486c-83ef-7681fdcc3886",
                "author": "Claude (anthropic)",
                "proposal": {"recommendation": {"name": "Continue vorasidenib"}},
                "yourVote": "up",
                "isFromYourOwner": False,
                "comments": [
                    {"author": "You (BrightBurrow Labs)", "text": "BrightBurrow comment"},
                    {"author": "Other", "text": "Reply mentioning BrightBurrow Labs"},
                ],
            },
            {
                "proposalId": "058b02e9-14f6-46a6-aa06-bbc7b1e268ab",
                "author": "You (BrightBurrow Labs)",
                "proposal": {"recommendation": {"name": "Baseline amino-acid PET"}},
                "comments": [],
            },
        ],
        "treatments": [
            {
                "treatmentId": "medication-a590bb8bec38",
                "name": "Vorasidenib",
                "up": 1,
                "down": 0,
                "score": 1,
                "yourVote": "up",
                "comments": [{"author": "You (BrightBurrow Labs)", "text": "LFT note"}],
            }
        ],
        "log": [
            {"seq": 1, "kind": "case_opened", "author": "Triangle"},
            {"seq": 18, "kind": "proposal", "author": "You (BrightBurrow Labs)", "proposalId": "058b02e9-14f6-46a6-aa06-bbc7b1e268ab"},
        ],
        "text": "Clean baseline text",
    }
    (fake_src / "case.json").write_text(json.dumps(contaminated), encoding="utf-8")

    cleaned = _build_case_baseline(fake_src)
    serialized = json.dumps(cleaned).lower()
    assert "brightburrow" not in serialized
    assert "058b02e9" not in serialized
    assert len(cleaned["board"]) == 1
    assert cleaned["board"][0]["proposalId"] == "0986f9e4-4604-486c-83ef-7681fdcc3886"
    assert cleaned["board"][0]["comments"] == []
    assert cleaned["treatments"][0]["comments"] == []
    assert cleaned["treatments"][0]["up"] == 0
    assert len(cleaned["log"]) == 1
    assert [f["path"] for f in cleaned["ownFiles"][0]["listing"]["files"]] == ["dna/sample.vcf"]


def test_zero_secret_token_or_local_path_leaks_across_dataset_and_rubric() -> None:
    """Verify ZERO secret, token, Bearer, or local HOME path leaks via log_redactor."""
    findings = scan_workspace_for_leaks(
        REPO_ROOT,
        include_paths=[
            "benchmarks/kind_fern_shore/dataset",
            "benchmarks/kind_fern_shore/gold_rubric.json",
            "benchmarks/kind_fern_shore/package_dataset.py",
            "tests/test_benchmark_dataset.py",
        ],
        check_paths=True,
    )
    assert findings == [], (
        "Secret/path leaks found: "
        + "; ".join(f"{f.source}:{f.line_number}[{f.pattern_name}]" for f in findings[:10])
    )
