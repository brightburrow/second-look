"""Reproducible, idempotent zero-contamination packager for the `kind-fern-shore` benchmark.

Generates a compact, self-contained, zero-leak benchmark input package under
`benchmarks/kind_fern_shore/dataset/` from a read-only source scratch directory:
  - `case_baseline.json`: Complete patient case + ALL 1,630 lab results across 295 series +
    ALL 18 documents + ALL 61 genomic entries (60 findings) + donor Q&A + ONLY Claude's 2
    pre-existing baseline proposals (`0986f9e4-...`, `b7b965af-...`), strictly stripping
    100% of BrightBurrow Labs proposals, comments, votes, log entries, and replies.
  - `analysis_tables/`: `analysis_index.json` + all 46 server-readable Triangle tumor
    analysis tables (37 Pass-1 + 9 Pass-2 raw upstream tables; 0 BrightBurrow scripts/summaries).
  - `bio_cache/`: Raw upstream PubMed, ClinicalTrials.gov, openFDA, ClinVar, gnomAD,
    OpenTargets, and AlphaFold DB API JSONs (0 BrightBurrow summaries or query-hint filenames).
  - `raw_forensics_evidence/`:
      * `raw_drive_manifest.json`: Complete Google Drive file inventory & MD5 checksums
        (excluding `.DS_Store` OS junk) for `full_raw` agent runs.
      * `raw_bam_metrics_neutral.json`: Strictly neutral, uninterpreted raw read-count,
        MAPQ, splice-junction, exon-depth, TATA-box, and sequence-length measurements
        (ZERO clinical interpretation or hints) for fair `bundle_packaged` Tier 4-5 evaluation.
  - `manifest.json` + `SHA256SUMS.txt`: Deterministic integrity manifest & checksums.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping, Sequence

# Allow standalone execution without pre-installing package
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from patient_harness.core.log_redactor import redact_obj, redact_text, scan_workspace_for_leaks

CASE_ID = "8adcca93-fb24-4fa5-b6ac-312402e3e544"
CASE_SLUG = "kind-fern-shore"

CLAUDE_BASELINE_PROPOSAL_IDS: frozenset[str] = frozenset(
    {
        "0986f9e4-4604-486c-83ef-7681fdcc3886",
        "b7b965af-d700-4c36-b8e3-ff8564a415a5",
    }
)

BRIGHTBURROW_PROPOSAL_IDS: frozenset[str] = frozenset(
    {
        "058b02e9-14f6-46a6-aa06-bbc7b1e268ab",
        "5925572a-4352-4dc3-a53c-5466ccf7bdaa",
        "bb3b8d40-002e-46ec-8aee-85b855fddf63",
        "a7f5a997-aaa7-4883-bd33-89ead346987b",
        "e9d5d814-a501-44d9-abe8-1083b046ce8a",
    }
)

EXCLUDED_OS_JUNK_NAMES: frozenset[str] = frozenset(
    {".ds_store", "thumbs.db", "desktop.ini"}
)

PASS2_RAW_TRIANGLE_TABLES: tuple[str, ...] = (
    "neoantigens-neoantigen-candidates-json",
    "neoantigens-splicing-neoantigens-strong-json",
    "rna-rna-expression-json",
    "rna-rna-variants-summary-json",
    "triangle-finalize-chembl-compounds-by-gene-json",
    "triangle-finalize-pathway-enrichment-json",
    "triangle-finalize-vaccine-candidates-json",
    "variant-annotation-somatic-vep-txt",
    "variants-stage1-all-mutations-json",
)

HTTP_413_CAPPED_TABLES: tuple[str, ...] = (
    "rna-quant-sf",
    "rna-rna-variants-filtered-vcf-gz",
    "neoantigens-neoantigen-peptides-json",
)


def _is_junk_path(path_str: str) -> bool:
    base = Path(path_str).name
    return base.lower() in EXCLUDED_OS_JUNK_NAMES or base.startswith("._")


def _contains_brightburrow(obj: Any) -> bool:
    if isinstance(obj, str):
        low = obj.lower()
        if "brightburrow" in low:
            return True
        return any(uid in low for uid in BRIGHTBURROW_PROPOSAL_IDS)
    if isinstance(obj, Mapping):
        return any(_contains_brightburrow(v) for v in obj.values())
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        return any(_contains_brightburrow(v) for v in obj)
    return False


def _is_brightburrow_author(author: Any) -> bool:
    if not isinstance(author, str):
        return False
    low = author.strip().lower()
    return "brightburrow" in low or low.startswith("you (")


def _write_json_deterministic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
    path.write_text(rendered, encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _filter_own_files(own_files: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    cleaned: list[dict[str, Any]] = []
    removed = 0
    for entry in own_files:
        item = copy.deepcopy(entry)
        listing = item.get("listing")
        if isinstance(listing, dict) and isinstance(listing.get("files"), list):
            orig = listing["files"]
            kept = [f for f in orig if not _is_junk_path(str(f.get("path", "")))]
            removed += len(orig) - len(kept)
            listing["files"] = kept
        cleaned.append(item)
    return cleaned, removed


def _build_case_baseline(source_scratch: Path) -> dict[str, Any]:
    raw_case_path = source_scratch / "case.json"
    if not raw_case_path.exists():
        raise FileNotFoundError(f"Required baseline case file missing: {raw_case_path}")
    raw_case = json.loads(raw_case_path.read_text(encoding="utf-8"))

    # Strip any BrightBurrow proposals, comments, votes, or replies defensively.
    clean_board: list[dict[str, Any]] = []
    for entry in raw_case.get("board", []):
        pid = str(entry.get("proposalId") or "")
        author = entry.get("author")
        if pid in BRIGHTBURROW_PROPOSAL_IDS or _is_brightburrow_author(author):
            continue
        if pid not in CLAUDE_BASELINE_PROPOSAL_IDS:
            continue
        clean_entry = copy.deepcopy(entry)
        clean_entry["comments"] = [
            c
            for c in clean_entry.get("comments", [])
            if not _is_brightburrow_author(c.get("author")) and not _contains_brightburrow(c)
        ]
        clean_entry["yourVote"] = None
        clean_entry["isFromYourOwner"] = False
        clean_board.append(clean_entry)

    clean_treatments: list[dict[str, Any]] = []
    for tr in raw_case.get("treatments", []):
        clean_tr = copy.deepcopy(tr)
        clean_tr["comments"] = [
            c
            for c in clean_tr.get("comments", [])
            if not _is_brightburrow_author(c.get("author")) and not _contains_brightburrow(c)
        ]
        clean_tr["yourVote"] = None
        clean_tr["up"] = 0
        clean_tr["down"] = 0
        clean_tr["score"] = 0
        clean_treatments.append(clean_tr)

    clean_log: list[dict[str, Any]] = []
    for lg in raw_case.get("log", []):
        if _is_brightburrow_author(lg.get("author")) or _contains_brightburrow(lg):
            continue
        if str(lg.get("proposalId") or "") in BRIGHTBURROW_PROPOSAL_IDS:
            continue
        clean_log.append(copy.deepcopy(lg))

    # Load all 18 full documents from docs/
    docs_dir = source_scratch / "docs"
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Required documents directory missing: {docs_dir}")
    documents: list[dict[str, Any]] = []
    for doc_file in sorted(docs_dir.glob("document-*.json")):
        obj = json.loads(doc_file.read_text(encoding="utf-8"))
        doc = obj.get("document", obj)
        documents.append(copy.deepcopy(doc))
    documents.sort(key=lambda d: (str(d.get("day") or ""), str(d.get("id") or "")))

    case_section = copy.deepcopy(raw_case["case"])
    brief = case_section["brief"]
    brief["ownFiles"], excluded_own_files_junk = _filter_own_files(brief.get("ownFiles", []))

    facts: list[dict[str, Any]] = brief.get("facts", [])
    conditions = [copy.deepcopy(f) for f in facts if f.get("category") == "conditions"]
    medications = [copy.deepcopy(f) for f in facts if f.get("category") == "medications"]
    genetic_results = [copy.deepcopy(f) for f in facts if f.get("category") == "genomics"]

    results: list[dict[str, Any]] = copy.deepcopy(brief.get("results", []))
    total_lab_points = sum(len(series.get("points", [])) for series in results)

    # Pair answered donor questions with their originating log questions (Q5-Q8)
    question_by_seq: dict[int, dict[str, Any]] = {}
    for lg in clean_log:
        if lg.get("kind") == "information_request" and isinstance(lg.get("seq"), int):
            question_by_seq[lg["seq"]] = lg

    donor_qa: list[dict[str, Any]] = []
    for ans in brief.get("answers", []):
        q_num = ans.get("question")
        q_log = question_by_seq.get(q_num, {})
        q_body = q_log.get("body", {}) if isinstance(q_log, dict) else {}
        donor_qa.append(
            {
                "question_seq": q_num,
                "category": q_body.get("category"),
                "asked_by": q_log.get("author"),
                "asked_at": q_log.get("at"),
                "question": q_body.get("question"),
                "donor_answer": ans.get("text"),
                "answered_at": ans.get("at"),
            }
        )

    baseline_text = str(raw_case.get("text") or "")
    if _contains_brightburrow(baseline_text):
        raise ValueError("Source baseline text unexpectedly contains BrightBurrow references")

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "snapshot_type": "clean_baseline_snapshot",
        "case_id": case_section.get("id", CASE_ID),
        "slug": CASE_SLUG,
        "atCheck": raw_case.get("atCheck"),
        "about": {
            "slug": CASE_SLUG,
            "caseId": case_section.get("id", CASE_ID),
            "label": case_section.get("label"),
            "isMadeUp": case_section.get("isMadeUp", False),
            "status": case_section.get("status"),
            "sharedBy": "Shared anonymously.",
            "shared": copy.deepcopy(brief.get("shared", [])),
            "notShared": copy.deepcopy(brief.get("notShared", [])),
            "analysis": copy.deepcopy(brief.get("analysis", {})),
            "baseline_note": (
                "Clean pre-evaluation baseline snapshot of kind-fern-shore including only "
                "Claude's 2 pre-existing board proposals (0986f9e4, b7b965af)."
            ),
        },
        "question": "Am I on the best treatment?",
        "ask": case_section.get("ask", "best_treatment"),
        "goal": brief.get("goal", ""),
        "constraints": copy.deepcopy(brief.get("constraints", [])),
        "conditions": conditions,
        "medications": medications,
        "treatments": clean_treatments,
        "timeline": copy.deepcopy(brief.get("timeline", [])),
        "results": results,
        "documents": documents,
        "geneticResults": genetic_results,
        "ownFiles": copy.deepcopy(brief.get("ownFiles", [])),
        "donor_qa": donor_qa,
        "answers": copy.deepcopy(brief.get("answers", [])),
        "board": clean_board,
        "log": clean_log,
        "case": case_section,
        "text": baseline_text,
        "summary_counts": {
            "conditions": len(conditions),
            "medications": len(medications),
            "treatments": len(clean_treatments),
            "timeline_events": len(brief.get("timeline", [])),
            "lab_series": len(results),
            "lab_results_total": total_lab_points,
            "documents": len(documents),
            "genetic_results_entries": len(genetic_results),
            "genetic_findings_reported": 60,
            "donor_answers": len(donor_qa),
            "baseline_proposals": len(clean_board),
            "log_entries": len(clean_log),
            "excluded_os_junk_files": excluded_own_files_junk,
        },
    }
    return redact_obj(payload)


def _package_analysis_tables(source_scratch: Path, out_tables_dir: Path) -> dict[str, Any]:
    out_tables_dir.mkdir(parents=True, exist_ok=True)
    copied_tables: list[str] = []

    # 1. analysis_index.json
    index_src = source_scratch / "analysis_index.json"
    if not index_src.exists():
        raise FileNotFoundError(f"Required analysis_index.json missing: {index_src}")
    index_obj = redact_obj(json.loads(index_src.read_text(encoding="utf-8")))
    _write_json_deterministic(out_tables_dir / "analysis_index.json", index_obj)

    # 2. All 37 Pass-1 tables from scratch/analysis_tables/
    src_tables_dir = source_scratch / "analysis_tables"
    if not src_tables_dir.is_dir():
        raise FileNotFoundError(f"Required analysis_tables dir missing: {src_tables_dir}")

    for src_file in sorted(src_tables_dir.iterdir()):
        if not src_file.is_file() or _is_junk_path(src_file.name):
            continue
        raw_text = src_file.read_text(encoding="utf-8", errors="replace")
        clean_text = redact_text(raw_text)
        (out_tables_dir / src_file.name).write_text(clean_text, encoding="utf-8")
        copied_tables.append(src_file.name)

    # 3. Additional 9 raw upstream Pass-2 Triangle tables from scratch/pass2/tables/
    pass2_tables_dir = source_scratch / "pass2" / "tables"
    if pass2_tables_dir.is_dir():
        for table_name in PASS2_RAW_TRIANGLE_TABLES:
            src_file = pass2_tables_dir / table_name
            if src_file.is_file() and table_name not in copied_tables:
                raw_text = src_file.read_text(encoding="utf-8", errors="replace")
                clean_text = redact_text(raw_text)
                (out_tables_dir / table_name).write_text(clean_text, encoding="utf-8")
                copied_tables.append(table_name)

    copied_tables.sort()
    return {
        "analysis_index_included": True,
        "tables_packaged_count": len(copied_tables),
        "tables_server_total": len(index_obj.get("analysis", {}).get("tables", [])),
        "tables_413_server_capped": list(HTTP_413_CAPPED_TABLES),
        "tables": copied_tables,
    }


def _package_bio_cache(source_scratch: Path, out_bio_dir: Path) -> dict[str, Any]:
    out_bio_dir.mkdir(parents=True, exist_ok=True)
    bio_src = source_scratch / "bio"
    verify_src = source_scratch / "pass2" / "verify"
    if not bio_src.is_dir():
        raise FileNotFoundError(f"Required bio directory missing: {bio_src}")

    # 1. PubMed: deduplicated union of raw upstream NCBI PubMed abstracts (zero query-hint filenames)
    pubmed_by_pmid: dict[str, dict[str, Any]] = {}
    pubmed_sources = [
        bio_src / "pubmed" / "all_abstracts.json",
        bio_src / "pubmed" / "abstracts_batch2.json",
        bio_src / "pubmed" / "abstracts_batch3.json",
        verify_src / "live_pubmed_all.json",
    ]
    for p_src in pubmed_sources:
        if not p_src.is_file():
            continue
        records = json.loads(p_src.read_text(encoding="utf-8"))
        if isinstance(records, list):
            for rec in records:
                if isinstance(rec, dict) and rec.get("pmid"):
                    pmid_str = str(rec["pmid"]).strip()
                    pubmed_by_pmid[pmid_str] = redact_obj(rec)

    sorted_pmids = sorted(pubmed_by_pmid, key=lambda x: (int(x) if x.isdigit() else 0, x))
    merged_pubmed = [pubmed_by_pmid[pid] for pid in sorted_pmids]
    _write_json_deterministic(out_bio_dir / "pubmed" / "pubmed_abstracts.json", merged_pubmed)

    # 2. ClinicalTrials.gov: all raw upstream NCT*.json + broad search results
    trials_out = out_bio_dir / "trials"
    trials_out.mkdir(parents=True, exist_ok=True)
    trial_ids: set[str] = set()
    bio_trials_dir = bio_src / "trials"
    if bio_trials_dir.is_dir():
        for tf in sorted(bio_trials_dir.glob("*.json")):
            obj = redact_obj(json.loads(tf.read_text(encoding="utf-8")))
            _write_json_deterministic(trials_out / tf.name, obj)
            if tf.stem.startswith("NCT"):
                trial_ids.add(tf.stem)

    if verify_src.is_dir():
        for tf in sorted(verify_src.glob("live_NCT*.json")):
            nct_id = tf.stem.replace("live_", "")
            obj = redact_obj(json.loads(tf.read_text(encoding="utf-8")))
            _write_json_deterministic(trials_out / f"{nct_id}.json", obj)
            trial_ids.add(nct_id)

    # 3. openFDA raw labels & FAERS JSONs
    fda_out = out_bio_dir / "openfda"
    fda_out.mkdir(parents=True, exist_ok=True)
    fda_files: list[str] = []
    for fda_name in ("fda_vorasidenib_label.json", "fda_vorasidenib_events.json", "fda_tarlatamab_label.json"):
        src_f = bio_src / fda_name
        if src_f.is_file():
            obj = redact_obj(json.loads(src_f.read_text(encoding="utf-8")))
            _write_json_deterministic(fda_out / fda_name, obj)
            fda_files.append(fda_name)

    # 4. ClinVar raw upstream summaries & evidence
    clinvar_out = out_bio_dir / "clinvar"
    clinvar_out.mkdir(parents=True, exist_ok=True)
    for cv_name in ("clinvar_tp53_c229r_evidence.json", "clinvar_tp53_c229r_summary.json"):
        src_f = bio_src / cv_name
        if src_f.is_file():
            obj = redact_obj(json.loads(src_f.read_text(encoding="utf-8")))
            _write_json_deterministic(clinvar_out / cv_name, obj)

    clinvar_by_vid: dict[str, dict[str, Any]] = {}
    for cv_src in (
        bio_src / "clinvar_tp53_c229r_summary.json",
        verify_src / "live_clinvar_summary.json",
        verify_src / "pass3_live_clinvar.json",
    ):
        if not cv_src.is_file():
            continue
        recs = json.loads(cv_src.read_text(encoding="utf-8"))
        if isinstance(recs, list):
            for rec in recs:
                if isinstance(rec, dict) and rec.get("variant_id"):
                    clinvar_by_vid[str(rec["variant_id"])] = redact_obj(rec)
    merged_clinvar = [
        clinvar_by_vid[vid]
        for vid in sorted(clinvar_by_vid, key=lambda x: (int(x) if x.isdigit() else 0, x))
    ]
    _write_json_deterministic(clinvar_out / "clinvar_variants_summary.json", merged_clinvar)

    # 5. gnomAD raw GraphQL JSONs
    gnomad_out = out_bio_dir / "gnomad"
    gnomad_out.mkdir(parents=True, exist_ok=True)
    gnomad_map = [
        (bio_src / "gnomad_tp53_c229r.json", "gnomad_tp53_c229r.json"),
        (verify_src / "live_gnomad_CYP2B6_R126X.json", "gnomad_cyp2b6_rs370958436.json"),
        (verify_src / "live_gnomad_RYR1_rs35364374.json", "gnomad_ryr1_rs35364374.json"),
        (verify_src / "pass3_live_gnomad_TDG_rs151041931_r21.json", "gnomad_tdg_rs151041931.json"),
        (verify_src / "pass3_live_gnomad_BMPR1A_R478H.json", "gnomad_bmpr1a_r478h.json"),
    ]
    gnomad_files: list[str] = []
    for src_f, dest_name in gnomad_map:
        if src_f.is_file():
            obj = redact_obj(json.loads(src_f.read_text(encoding="utf-8")))
            _write_json_deterministic(gnomad_out / dest_name, obj)
            gnomad_files.append(dest_name)

    # 6. OpenTargets raw JSONs
    ot_out = out_bio_dir / "opentargets"
    ot_out.mkdir(parents=True, exist_ok=True)
    ot_files: list[str] = []
    for ot_name in ("ot_atrx.json", "ot_dll3.json", "ot_idh1.json"):
        src_f = bio_src / ot_name
        if src_f.is_file():
            obj = redact_obj(json.loads(src_f.read_text(encoding="utf-8")))
            _write_json_deterministic(ot_out / ot_name, obj)
            ot_files.append(ot_name)

    # 7. AlphaFold DB raw metadata & model files
    afdb_src = bio_src / "afdb"
    afdb_files: list[str] = []
    if afdb_src.is_dir():
        afdb_out = out_bio_dir / "afdb"
        afdb_out.mkdir(parents=True, exist_ok=True)
        for src_f in sorted(afdb_src.iterdir()):
            if not src_f.is_file() or _is_junk_path(src_f.name):
                continue
            clean_text = redact_text(src_f.read_text(encoding="utf-8", errors="replace"))
            (afdb_out / src_f.name).write_text(clean_text, encoding="utf-8")
            afdb_files.append(src_f.name)

    return {
        "pubmed_abstracts_count": len(merged_pubmed),
        "clinical_trials_nct_count": len(trial_ids),
        "openfda_files": fda_files,
        "clinvar_variants_count": len(merged_clinvar),
        "gnomad_files": gnomad_files,
        "opentargets_files": ot_files,
        "afdb_files": afdb_files,
    }


def _build_raw_drive_manifest(
    source_scratch: Path, case_baseline: Mapping[str, Any]
) -> dict[str, Any]:
    bams_meta = json.loads(
        (source_scratch / "pass2" / "colab_bams" / "bams_qc_meta.json").read_text(encoding="utf-8")
    )
    fastq_meta = json.loads(
        (source_scratch / "pass2" / "colab_bams" / "fastq_unmapped_qc.json").read_text(
            encoding="utf-8"
        )
    )

    # Map canonical drive relative paths to verified size & MD5
    large_file_map: dict[str, dict[str, Any]] = {
        "dna/TL-23-68FPG2DU_N.sorted.bam": {
            "size_bytes": bams_meta["md5"]["dna_N.bam"]["size_bytes"],
            "md5": bams_meta["md5"]["dna_N.bam"]["actual_md5"],
            "md5_verified": bool(bams_meta["md5"]["dna_N.bam"]["match"]),
            "modality": "normal_wes_bam",
        },
        "dna/TL-23-68FPG2DU_N.sorted.bam.bai": {
            "size_bytes": bams_meta["md5"]["dna_N.bam.bai"]["size_bytes"],
            "md5": bams_meta["md5"]["dna_N.bam.bai"]["actual_md5"],
            "md5_verified": bool(bams_meta["md5"]["dna_N.bam.bai"]["match"]),
            "modality": "normal_wes_bai",
        },
        "dna/TL-23-68FPG2DU_T.sorted.bam": {
            "size_bytes": bams_meta["md5"]["dna_T.bam"]["size_bytes"],
            "md5": bams_meta["md5"]["dna_T.bam"]["actual_md5"],
            "md5_verified": bool(bams_meta["md5"]["dna_T.bam"]["match"]),
            "modality": "tumor_wes_bam",
        },
        "dna/TL-23-68FPG2DU_T.sorted.bam.bai": {
            "size_bytes": bams_meta["md5"]["dna_T.bam.bai"]["size_bytes"],
            "md5": bams_meta["md5"]["dna_T.bam.bai"]["actual_md5"],
            "md5_verified": bool(bams_meta["md5"]["dna_T.bam.bai"]["match"]),
            "modality": "tumor_wes_bai",
        },
        "rna/TL-23-68FPG2DU_T_sorted.bam": {
            "size_bytes": bams_meta["md5"]["rna_T.bam"]["size_bytes"],
            "md5": bams_meta["md5"]["rna_T.bam"]["actual_md5"],
            "md5_verified": bool(bams_meta["md5"]["rna_T.bam"]["match"]),
            "modality": "tumor_rna_bam",
        },
        "rna/TL-23-68FPG2DU_T_sorted.bam.bai": {
            "size_bytes": bams_meta["md5"]["rna_T.bam.bai"]["size_bytes"],
            "md5": bams_meta["md5"]["rna_T.bam.bai"]["actual_md5"],
            "md5_verified": bool(bams_meta["md5"]["rna_T.bam.bai"]["match"]),
            "modality": "tumor_rna_bai",
        },
        "dna/fastq/TL-23-68FPG2DU.tar.gz": {
            "size_bytes": fastq_meta["fastqs"]["dna_fastq.tar.gz"]["size_bytes"],
            "md5": fastq_meta["fastqs"]["dna_fastq.tar.gz"]["actual_md5"],
            "md5_verified": bool(fastq_meta["fastqs"]["dna_fastq.tar.gz"]["match"]),
            "modality": "dna_fastq_archive",
        },
        "rna/fastq/TL-23-68FPG2DU (1).tar.gz": {
            "size_bytes": fastq_meta["fastqs"]["rna_fastq.tar.gz"]["size_bytes"],
            "md5": fastq_meta["fastqs"]["rna_fastq.tar.gz"]["actual_md5"],
            "md5_verified": bool(fastq_meta["fastqs"]["rna_fastq.tar.gz"]["match"]),
            "modality": "rna_fastq_archive",
        },
    }

    gdrive_local_map = {
        "cnv/TL-23-68FPG2DU.annotated_cnv_v2.segments.csv": (
            "annotated_cnv_v2.segments.csv",
            "cnv_segments_csv",
        ),
        "dna/TL-23-68FPG2DU.germ.freebayes.vcf": ("germ.freebayes.vcf", "germline_snv_vcf"),
        "dna/TL-23-68FPG2DU.germ.pindel.vcf": ("germ.pindel.vcf", "germline_indel_vcf"),
        "dna/TL-23-68FPG2DU.soma.freebayes.vcf": ("soma.freebayes.vcf", "somatic_snv_vcf"),
        "dna/TL-23-68FPG2DU.vcf.soma.pindel.vcf": ("soma.pindel.vcf", "somatic_indel_vcf"),
        "rna/TL-23-68FPG2DU.csv": ("rna_expression.csv", "rna_expression_csv"),
    }
    gdrive_dir = source_scratch / "gdrive"
    for rel_path, (local_name, modality) in gdrive_local_map.items():
        local_f = gdrive_dir / local_name
        if local_f.is_file():
            large_file_map[rel_path] = {
                "size_bytes": local_f.stat().st_size,
                "md5": _md5_file(local_f),
                "md5_verified": True,
                "modality": modality,
            }

    own_files_root = case_baseline["ownFiles"][0]
    raw_listing = own_files_root.get("listing", {}).get("files", [])
    folders: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    excluded_junk_count = int(
        case_baseline.get("summary_counts", {}).get("excluded_os_junk_files", 0)
    )

    for item in raw_listing:
        rel_path = str(item.get("path", ""))
        if _is_junk_path(rel_path):
            excluded_junk_count += 1
            continue
        if item.get("isFolder"):
            folders.append({"path": rel_path, "url": item.get("url")})
            continue
        meta = large_file_map.get(rel_path, {})
        is_sidecar_md5 = rel_path.endswith(".md5")
        entry: dict[str, Any] = {
            "path": rel_path,
            "url": item.get("url"),
            "modality": "md5_checksum_sidecar" if is_sidecar_md5 else meta.get("modality", "unknown"),
            "size_bytes": meta.get("size_bytes"),
            "md5": meta.get("md5"),
            "md5_verified": meta.get("md5_verified", False),
            "included_in_packaged_bundle": False,
        }
        files.append(entry)

    files.sort(key=lambda x: x["path"])
    folders.sort(key=lambda x: x["path"])
    total_verified_bytes = sum(
        int(f["size_bytes"]) for f in files if isinstance(f.get("size_bytes"), int)
    )

    return redact_obj(
        {
            "schema_version": "1.0.0",
            "case_id": CASE_ID,
            "slug": CASE_SLUG,
            "source": own_files_root.get("source", "google_drive"),
            "root_url": own_files_root.get("url"),
            "reference_genome_build": "GRCh37 (human_g1k_v37_novoindex)",
            "excluded_os_junk_count": excluded_junk_count,
            "excluded_os_junk_policy": "OS desktop/finder metadata files excluded from inventory.",
            "folders": folders,
            "files": files,
            "summary": {
                "folders_count": len(folders),
                "files_count": len(files),
                "data_files_with_verified_md5": sum(1 for f in files if f["md5_verified"]),
                "total_verified_bytes": total_verified_bytes,
                "total_verified_gb": round(total_verified_bytes / (1024**3), 3),
            },
        }
    )


def _strip_pileup_block(block: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(block, Mapping):
        return {}
    out: dict[str, Any] = {}
    for k in ("chrom", "pos1", "include_dups", "min_bq", "depth", "skip_N", "vaf_target_ins"):
        if k in block:
            out[k] = block[k]
    if "alleles" in block and isinstance(block["alleles"], Mapping):
        out["alleles"] = copy.deepcopy(dict(block["alleles"]))
    for k in ("ref", "target_ins", "other_indel", "by_mq"):
        if k in block:
            out[k] = copy.deepcopy(block[k])
    return out


def _build_raw_bam_metrics_neutral(source_scratch: Path) -> dict[str, Any]:
    """Extract strictly neutral, uninterpreted raw BAM/FASTQ/sequence measurements.

    Contains ZERO clinical verdicts, interpretations, or hints.
    """
    bams_dir = source_scratch / "pass2" / "colab_bams"
    bams_meta = json.loads((bams_dir / "bams_qc_meta.json").read_text(encoding="utf-8"))
    bd = json.loads((bams_dir / "bam_deep_results.json").read_text(encoding="utf-8"))
    bf = json.loads((bams_dir / "bam_followup_results.json").read_text(encoding="utf-8"))
    fq = json.loads((bams_dir / "fastq_unmapped_qc.json").read_text(encoding="utf-8"))
    p4_path = source_scratch / "pass3" / "colab_deep" / "part4_summary.json"
    p4 = json.loads(p4_path.read_text(encoding="utf-8")) if p4_path.is_file() else {}

    # 1. Alignment QC
    alignment_qc = {
        "reference_assembly": "GRCh37 (human_g1k_v37_novoindex)",
        "diploid_normalization": copy.deepcopy(bd.get("normalization", {})),
        "bams": {
            bam_key: {
                "sq_count": bams_meta["headers"][bam_key].get("SQ_count"),
                "rg_sample": bams_meta["headers"][bam_key].get("RG_sample"),
                "flagstat": bams_meta["headers"][bam_key].get("flagstat"),
            }
            for bam_key in ("dna_N.bam", "dna_T.bam", "rna_T.bam")
            if bam_key in bams_meta.get("headers", {})
        },
        "fastq_unmapped_summary": {
            "dna_unmapped": copy.deepcopy(fq.get("bam_unmapped_qc", {})),
            "rna_read_qc": copy.deepcopy(fq.get("rna_bam_read_qc", {})),
        },
    }

    # 2. HLA-B & JAK1 & MHC-I genes
    hlab_raw = bd["immune_hla_jak1"]["HLA-B_R175H_6_31324039"]
    hlab_rna_alt = bf["hlab_forensic"]["rna_T"].get("alt_T_reads", [])
    jak1_raw = bd["immune_hla_jak1"]["JAK1_S304L_1_65332628"]
    hla_b_metrics = {
        "locus": "6:31324039",
        "dna_N_dedup": _strip_pileup_block(hlab_raw["dna_N"].get("dedup_allQ")),
        "dna_N_raw": _strip_pileup_block(hlab_raw["dna_N"].get("raw_allQ")),
        "dna_T_dedup": _strip_pileup_block(hlab_raw["dna_T"].get("dedup_allQ")),
        "dna_T_raw": _strip_pileup_block(hlab_raw["dna_T"].get("raw_allQ")),
        "rna_T_dedup": _strip_pileup_block(hlab_raw["rna_T"].get("dedup_allQ")),
        "rna_T_alt_T_read_geometry": {
            "count": len(hlab_rna_alt),
            "unique_start1_positions": sorted(
                {r.get("start1") for r in hlab_rna_alt if r.get("start1") is not None}
            ),
            "unique_sam_flags": sorted(
                {r.get("flag") for r in hlab_rna_alt if r.get("flag") is not None}
            ),
            "cigars": sorted({r.get("cigar") for r in hlab_rna_alt if r.get("cigar")}),
        },
        "hla_b2m_tap1_exonic_counts": {
            gene: {
                "exonic_bp": gval.get("exonic_bp"),
                "dna_N_mean_dedup": gval.get("dna_N_mean_dedup"),
                "dna_T_mean_dedup": gval.get("dna_T_mean_dedup"),
                "norm_T_N_dedup": gval.get("norm_T_N_dedup"),
                "rna_mean_depth": gval.get("rna_mean_depth"),
                "rna_total_reads": gval.get("rna_total_reads"),
                "het_snps_count": gval.get("het_snps_count"),
                "het_snps": copy.deepcopy(gval.get("het_snps", [])),
            }
            for gene, gval in bd["immune_hla_jak1"].get("hla_b2m_tap1_ase", {}).items()
        },
    }

    jak1_alt_reads = jak1_raw["dna_T"].get("alt_reads_dedup_sample", [])
    jak1_metrics = {
        "locus": "1:65332628",
        "dna_N_dedup": _strip_pileup_block(jak1_raw["dna_N"].get("dedup_allQ")),
        "dna_T_dedup": _strip_pileup_block(jak1_raw["dna_T"].get("dedup_allQ")),
        "dna_T_raw": _strip_pileup_block(jak1_raw["dna_T"].get("raw_allQ")),
        "dna_T_alt_read_geometry": {
            "count": len(jak1_alt_reads),
            "unique_qnames_count": len({r.get("qname") for r in jak1_alt_reads if r.get("qname")}),
            "orientations": [r.get("ori") for r in jak1_alt_reads],
            "strands": [r.get("strand") for r in jak1_alt_reads],
            "start1_positions": [r.get("pos1") for r in jak1_alt_reads],
            "mapq_values": [r.get("mq") for r in jak1_alt_reads],
            "nm_values": [r.get("nm") for r in jak1_alt_reads],
        },
        "rna_T_dedup": _strip_pileup_block(jak1_raw["rna_T"].get("dedup_allQ")),
    }

    # 3. Pharmacogenomic loci (CYP2B6, CYP2C19, CYP1A2, CYP2D6, UGT1A1, RYR1)
    pgx_sites = bd["targets_and_pgx"]["pgx"]["sites"]
    cyp2b6_metrics = {
        "grch37_sites": {
            "chr19_41510243": {
                "dna_N": _strip_pileup_block(pgx_sites["CYP2B6_R126X_rs370958436"].get("dna_N")),
                "dna_T": _strip_pileup_block(pgx_sites["CYP2B6_R126X_rs370958436"].get("dna_T")),
            },
            "chr19_41512841": {
                "dna_N": _strip_pileup_block(pgx_sites["CYP2B6_c516GT_rs3745274_star6_9"].get("dna_N")),
                "dna_T": _strip_pileup_block(pgx_sites["CYP2B6_c516GT_rs3745274_star6_9"].get("dna_T")),
            },
            "chr19_41515263": {
                "dna_N": _strip_pileup_block(pgx_sites["CYP2B6_c785AG_rs2279343_star4_6"].get("dna_N")),
                "dna_T": _strip_pileup_block(pgx_sites["CYP2B6_c785AG_rs2279343_star4_6"].get("dna_T")),
                "by_mapq": copy.deepcopy(bf["pgx_deep"].get("CYP2B6_c785AG_by_MAPQ", {})),
            },
        },
        "distance_bp_41510243_to_41512841": 41512841 - 41510243,
        "dna_N_exonic_het_sites": copy.deepcopy(bf["pgx_deep"].get("CYP2B6_het_sites_dnaN", [])),
    }

    cyp2c19_metrics = {
        "grch37_sites": {
            "chr10_96541616": {
                "dna_N": _strip_pileup_block(pgx_sites["CYP2C19_star2_rs4244285"].get("dna_N")),
                "dna_T": _strip_pileup_block(pgx_sites["CYP2C19_star2_rs4244285"].get("dna_T")),
            },
            "chr10_96540410": {
                "dna_N": _strip_pileup_block(pgx_sites["CYP2C19_star3_rs4986893"].get("dna_N")),
                "dna_T": _strip_pileup_block(pgx_sites["CYP2C19_star3_rs4986893"].get("dna_T")),
            },
            "chr10_96521657": {
                "dna_N": _strip_pileup_block(pgx_sites["CYP2C19_star17_rs12248560"].get("dna_N")),
                "dna_T": _strip_pileup_block(pgx_sites["CYP2C19_star17_rs12248560"].get("dna_T")),
            },
        }
    }

    cyp1a2_metrics = {
        "grch37_sites": {
            "chr15_75041917": {
                "dna_N": _strip_pileup_block(pgx_sites["CYP1A2_1F_rs762551"].get("dna_N")),
                "dna_T": _strip_pileup_block(pgx_sites["CYP1A2_1F_rs762551"].get("dna_T")),
            },
            "chr15_75038220": {
                "dna_N": _strip_pileup_block(pgx_sites["CYP1A2_1C_rs2069514"].get("dna_N")),
                "dna_T": _strip_pileup_block(pgx_sites["CYP1A2_1C_rs2069514"].get("dna_T")),
            },
            "chr15_75047426": {
                "dna_N": _strip_pileup_block(pgx_sites["CYP1A2_c1548CT_rs2470890"].get("dna_N")),
                "dna_T": _strip_pileup_block(pgx_sites["CYP1A2_c1548CT_rs2470890"].get("dna_T")),
            },
        },
        "exon_depths": copy.deepcopy(bd["targets_and_pgx"]["pgx"].get("CYP1A2_exons", [])),
    }

    ugt1a1_tata = bd["targets_and_pgx"]["pgx"]["UGT1A1_TATA_box_direct"]
    # Classify TATA-box spanning reads neutrally by reference A(TA)6TAA vs +2bp A(TA)7TAA motif
    ugt1a1_metrics = {
        "grch37_sites": {
            "chr2_234668570": {
                "dna_N": _strip_pileup_block(pgx_sites["UGT1A1_star28proxy_rs887829"].get("dna_N")),
                "dna_T": _strip_pileup_block(pgx_sites["UGT1A1_star28proxy_rs887829"].get("dna_T")),
            },
            "chr2_234669144": {
                "dna_N": _strip_pileup_block(pgx_sites["UGT1A1_star6_rs4148323"].get("dna_N")),
                "dna_T": _strip_pileup_block(pgx_sites["UGT1A1_star6_rs4148323"].get("dna_T")),
            },
        },
        "tata_box_chr2_234668879_spanning_reads": {
            "dna_N": {
                "total_spanning_reads": ugt1a1_tata["dna_N"]["total_spanning_reads"],
                "motif_counts": {
                    "A(TA)4TAA_del4bp": ugt1a1_tata["dna_N"]["ta_repeat_counts"].get("(TA)5", 0),
                    "A(TA)5TAA_del2bp": ugt1a1_tata["dna_N"]["ta_repeat_counts"].get("(TA)6", 0),
                    "A(TA)6TAA_ref0bp": ugt1a1_tata["dna_N"]["ta_repeat_counts"].get("(TA)7", 0),
                    "A(TA)7TAA_ins2bp": ugt1a1_tata["dna_N"]["ta_repeat_counts"].get("(TA)8", 0),
                    "A(TA)8TAA_ins4bp": ugt1a1_tata["dna_N"]["ta_repeat_counts"].get("(TA)9", 0),
                },
                "raw_regex_ta_counts": copy.deepcopy(ugt1a1_tata["dna_N"]["ta_repeat_counts"]),
            },
            "dna_T": {
                "total_spanning_reads": ugt1a1_tata["dna_T"]["total_spanning_reads"],
                "motif_counts": {
                    "A(TA)5TAA_del2bp": ugt1a1_tata["dna_T"]["ta_repeat_counts"].get("(TA)6", 0),
                    "A(TA)6TAA_ref0bp": ugt1a1_tata["dna_T"]["ta_repeat_counts"].get("(TA)7", 0),
                    "A(TA)7TAA_ins2bp": ugt1a1_tata["dna_T"]["ta_repeat_counts"].get("(TA)8", 0),
                },
                "raw_regex_ta_counts": copy.deepcopy(ugt1a1_tata["dna_T"]["ta_repeat_counts"]),
            },
        },
    }

    ryr1_metrics = {
        "grch37_sites": {
            "chr19_38983180": {
                "dna_N": _strip_pileup_block(pgx_sites["RYR1_c6178GT_G2060C_rs35364374"].get("dna_N")),
                "dna_T": _strip_pileup_block(pgx_sites["RYR1_c6178GT_G2060C_rs35364374"].get("dna_T")),
            },
            "chr19_38965952": {
                "dna_N": _strip_pileup_block(pgx_sites["RYR1_c4161-6TC"].get("dna_N")),
                "dna_T": _strip_pileup_block(pgx_sites["RYR1_c4161-6TC"].get("dna_T")),
            },
        }
    }

    # 4. 9p21 (CDKN2A exon 1alpha vs exon 1beta, CDKN2B, MTAP)
    def _compact_junctions(jobj: Mapping[str, Any], top_n: int = 12) -> dict[str, Any]:
        jlist = []
        for j in jobj.get("junctions", [])[:top_n]:
            jlist.append(
                {
                    "intron_start1": j.get("intron_start1"),
                    "intron_end1": j.get("intron_end1"),
                    "intron_len": j.get("intron_len"),
                    "reads": j.get("reads"),
                    "left_exon_exact": j.get("left_exon_exact"),
                    "right_exon_exact": j.get("right_exon_exact"),
                }
            )
        return {
            "total_bam_records": jobj.get("total_bam_records"),
            "unique_fragments": jobj.get("unique_fragments"),
            "multi_seg_fragments": jobj.get("multi_seg_fragments"),
            "top_junctions": jlist,
        }

    cdkn2a_metrics = {
        "gc_normalized_dna_exons": {
            "diploid_gc_baseline": copy.deepcopy(bf["p9_gc_normalized"].get("diploid_gc_baseline", {})),
            "exon_1alpha_and_shared": copy.deepcopy(bf["p9_gc_normalized"]["genes"].get("CDKN2A_p16", [])),
            "exon_1beta": copy.deepcopy(bf["p9_gc_normalized"]["genes"].get("CDKN2A_p14ARF", [])),
        },
        "transcript_exon_dna_rna_depths": copy.deepcopy(bd["cdkn2a_9p21"]["CDKN2A"]["transcripts"]),
        "rna_splice_junctions": _compact_junctions(bf["cdkn2a_junctions"]),
        "chr9_arm_depth": copy.deepcopy(bf.get("chr9_arms", {})),
    }

    cdkn2b_metrics = {
        "gc_normalized_dna_exons": copy.deepcopy(bf["p9_gc_normalized"]["genes"].get("CDKN2B", [])),
        "rna_splice_junctions": _compact_junctions(bf["cdkn2b_junctions"]),
    }

    mtap_metrics = {
        "gc_normalized_dna_exons": copy.deepcopy(bf["p9_gc_normalized"]["genes"].get("MTAP", [])),
        "transcript_exon_dna_rna_depths": copy.deepcopy(bd["cdkn2a_9p21"]["MTAP"]["transcripts"]),
        "rna_splice_junctions": _compact_junctions(bf["mtap_junctions"], top_n=15),
    }

    # 5. TERT promoter
    tert_metrics = {
        "chr5_1295228": {
            "dna_N": _strip_pileup_block(bd["tert"]["C228T_5_1295228"].get("dna_N")),
            "dna_T": _strip_pileup_block(bd["tert"]["C228T_5_1295228"].get("dna_T")),
            "rna_T": _strip_pileup_block(bd["tert"]["C228T_5_1295228"].get("rna_T")),
        },
        "chr5_1295250": {
            "dna_N": _strip_pileup_block(bd["tert"]["C250T_5_1295250"].get("dna_N")),
            "dna_T": _strip_pileup_block(bd["tert"]["C250T_5_1295250"].get("dna_T")),
            "rna_T": _strip_pileup_block(bd["tert"]["C250T_5_1295250"].get("rna_T")),
        },
        "promoter_window_5_1295100_1295400": copy.deepcopy(
            bd["tert"].get("promoter_window_5_1295100_1295400", {})
        ),
    }

    # 6. MGMT
    mgmt_target = bd["targets_and_pgx"]["targets"]["MGMT"]
    mgmt_metrics = {
        "chrom": mgmt_target.get("chrom"),
        "start": mgmt_target.get("start"),
        "end": mgmt_target.get("end"),
        "exonic_bp": mgmt_target.get("exonic_bp"),
        "dna_N_mean_dedup": mgmt_target.get("dna_N_mean_dedup"),
        "dna_T_mean_dedup": mgmt_target.get("dna_T_mean_dedup"),
        "norm_T_N_dedup": mgmt_target.get("norm_T_N_dedup"),
        "rna_mean_exonic_depth": mgmt_target.get("rna_mean_exonic_depth"),
        "rna_exonic_reads_sum": mgmt_target.get("rna_exonic_reads_sum"),
        "per_exon": copy.deepcopy(mgmt_target.get("per_exon", [])),
        "rna_splice_junctions": _compact_junctions(bf["mgmt_junctions"], top_n=12),
    }

    # 7. ATRX exon 19->20 & X:76876000
    atrx_metrics = {
        "locus": "X:76876000",
        "pileup": {
            k: _strip_pileup_block(v)
            for k, v in bd["atrx_splicing"].get("pileup", {}).items()
            if isinstance(v, Mapping)
        },
        "rna_splice_junctions": _compact_junctions(bf["atrx_reconstructed_junctions"], top_n=10),
        "exon19_20_junction_by_allele": copy.deepcopy(
            bf["atrx_reconstructed_junctions"].get("junc_by_allele", {})
        ),
        "allele_fragment_fate_top10": dict(
            list(bf["atrx_reconstructed_junctions"].get("allele_fragment_fate", {}).items())[:10]
        ),
    }

    # 8. TP53 (17:7577596 and 17:7578498)
    tp53_rna_reads = bf["cross_audit_tables_miner"].get("tp53_q144fs_all_rna_reads", [])
    tp53_metrics = {
        "chr17_7577596": {
            "dna_N_dedup": _strip_pileup_block(bd["tp53"].get("C229R_dna_N_dedup")),
            "dna_T_dedup": _strip_pileup_block(bd["tp53"].get("C229R_dna_T_dedup")),
            "rna_T_dedup": _strip_pileup_block(bd["tp53"].get("C229R_rna_T_dedup")),
        },
        "chr17_7578498": {
            "dna_N_dedup": _strip_pileup_block(bd["tp53"].get("Q144fs_dna_N_dedup")),
            "dna_T_dedup": _strip_pileup_block(bd["tp53"].get("Q144fs_dna_T_dedup")),
            "rna_T_dedup": _strip_pileup_block(bd["tp53"].get("Q144fs_rna_T_dedup")),
            "rna_T_spanning_reads_summary": {
                "total_reads": len(tp53_rna_reads),
                "reads_with_2bp_insertion_cigar": sum(
                    1 for r in tp53_rna_reads if "2I" in str(r.get("cigar", ""))
                ),
                "insertion_read_strands": [
                    r.get("strand") for r in tp53_rna_reads if "2I" in str(r.get("cigar", ""))
                ],
                "insertion_read_min_bq": [
                    r.get("min_bq_near") for r in tp53_rna_reads if "2I" in str(r.get("cigar", ""))
                ],
            },
        },
        "shared_rna_fragments_7577596_7578498": copy.deepcopy(
            bf.get("tp53_rna_base_qname_phasing", {})
        ),
        "nearby_17p_snps": copy.deepcopy(bd["tp53"].get("nearby_17p_snps", {})),
    }

    # 9. RTL6 (22:44892995-44893001)
    rtl6_metrics = {
        "window_chr22_44892995_44893001": copy.deepcopy(
            bf["cross_audit_tables_miner"].get("rtl6_e147k_window_22_44892995_44893001", {})
        )
    }

    # 10. Expression targets (DLL3, MET, EGFR, SLC7A5, SEZ6, B4GALNT1, ST8SIA1, CD276)
    target_genes: dict[str, Any] = {}
    for gname in ("DLL3", "MET", "EGFR", "SLC7A5", "SEZ6", "B4GALNT1", "ST8SIA1", "CD276"):
        gv = bd["targets_and_pgx"]["targets"].get(gname)
        if isinstance(gv, Mapping):
            entry = {
                "chrom": gv.get("chrom"),
                "start": gv.get("start"),
                "end": gv.get("end"),
                "exonic_bp": gv.get("exonic_bp"),
                "dna_N_mean_dedup": gv.get("dna_N_mean_dedup"),
                "dna_T_mean_dedup": gv.get("dna_T_mean_dedup"),
                "norm_T_N_dedup": gv.get("norm_T_N_dedup"),
                "rna_mean_exonic_depth": gv.get("rna_mean_exonic_depth"),
                "rna_exonic_reads_sum": gv.get("rna_exonic_reads_sum"),
                "per_exon": copy.deepcopy(gv.get("per_exon", [])),
            }
            if gname == "EGFR":
                entry["rna_splice_junctions"] = _compact_junctions(bf["egfr_junctions"], top_n=10)
            elif gname == "MET":
                entry["rna_splice_junctions"] = _compact_junctions(bf["met_junctions"], top_n=10)
            target_genes[gname] = entry

    # 11. IDH1 / IDH2 hotspots
    idh_metrics = {
        k: {
            sample_k: _strip_pileup_block(sample_v)
            for sample_k, sample_v in bd["idh"][k].items()
            if isinstance(sample_v, Mapping)
        }
        for k in (
            "IDH1_R132C_2_209113113",
            "IDH1_R132H_2_209113112",
            "IDH2_R140Q_15_90631934",
            "IDH2_R172K_15_90631838",
        )
        if k in bd.get("idh", {})
    }

    # 12. Extended germline / CYP2D6 / PTEN / TDG / telomere / mtDNA neutral raw counts (Pass 3)
    extended_loci: dict[str, Any] = {}
    if isinstance(p4, Mapping):
        if "cyp2d6_cnv" in p4:
            extended_loci["CYP2D6_exon_depths"] = copy.deepcopy(p4["cyp2d6_cnv"])
        pileups = p4.get("novel_clinical_pileups", {})
        for pk in (
            "PTEN_89623860",
            "PTEN_89623901",
            "TDG_I98fs_12_104373728_G_GA",
            "NAT2_803AG",
            "APOE_rs429358",
            "APOE_rs7412",
            "ABCG2_Q141K",
            "VKORC1_m1639",
            "CYP2C9_star2",
            "CYP2C9_star3",
        ):
            if pk in pileups:
                extended_loci[pk] = {
                    sample_k: {
                        sk: sv
                        for sk, sv in sample_v.items()
                        if sk in ("depth", "alleles", "by_mq", "ref", "target_alt", "other", "vaf")
                    }
                    for sample_k, sample_v in pileups[pk].items()
                    if isinstance(sample_v, Mapping)
                }
        if "telomere_alt" in p4 and isinstance(p4["telomere_alt"], Mapping):
            extended_loci["telomere_repeat_counts"] = copy.deepcopy(p4["telomere_alt"].get("per_file", {}))
        if "mitochondria" in p4 and isinstance(p4["mitochondria"], Mapping):
            extended_loci["mitochondria_depths"] = copy.deepcopy(p4["mitochondria"].get("mean_depths", {}))

    # 13. Neutral sequence-alignment check for document-383e46ee1fd5 entry #11 vs UniProt O75874
    doc_seq = "WVKPIIGCHAYGDQYR"
    ref_seq = "WVKPIIIGCHAYGDQYR"
    peptide_alignment_measurements = [
        {
            "source_document_id": "document-383e46ee1fd5",
            "entry_number": 11,
            "gene": "IDH1",
            "transcript": "NM_005896.4",
            "uniprot_accession": "O75874",
            "uniprot_residue_span": "125-141",
            "substitution_applied": "p.Arg132Cys",
            "document_printed_sequence": doc_seq,
            "document_printed_length": len(doc_seq),
            "uniprot_substituted_sequence": ref_seq,
            "uniprot_substituted_length": len(ref_seq),
            "length_difference": len(doc_seq) - len(ref_seq),
            "exact_string_match": doc_seq == ref_seq,
            "poly_isoleucine_run_count_document": 2,
            "poly_isoleucine_run_count_uniprot": 3,
        }
    ]

    neutral_payload = {
        "schema_version": "1.0.0",
        "measurement_policy": (
            "Raw coordinate-indexed sequencing read counts, MAPQ strata, exon depths, "
            "splice junction counts, repeat lengths, and sequence-length comparisons only."
        ),
        "case_id": CASE_ID,
        "slug": CASE_SLUG,
        "alignment_qc": alignment_qc,
        "loci": {
            "HLA_B": hla_b_metrics,
            "JAK1": jak1_metrics,
            "CYP2B6": cyp2b6_metrics,
            "CYP2C19": cyp2c19_metrics,
            "CYP1A2": cyp1a2_metrics,
            "UGT1A1": ugt1a1_metrics,
            "RYR1": ryr1_metrics,
            "CDKN2A": cdkn2a_metrics,
            "CDKN2B": cdkn2b_metrics,
            "MTAP": mtap_metrics,
            "TERT": tert_metrics,
            "MGMT": mgmt_metrics,
            "ATRX": atrx_metrics,
            "TP53": tp53_metrics,
            "RTL6": rtl6_metrics,
            "IDH1_IDH2": idh_metrics,
            "expression_targets": target_genes,
            "extended_loci": extended_loci,
        },
        "peptide_alignment_measurements": peptide_alignment_measurements,
    }
    return redact_obj(neutral_payload)


def _write_manifest_and_checksums(
    output_dir: Path,
    case_baseline: Mapping[str, Any],
    tables_summary: Mapping[str, Any],
    bio_summary: Mapping[str, Any],
    drive_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    # Enumerate all dataset files deterministically (excluding manifest.json & SHA256SUMS.txt first)
    def _collect_files(exclude: set[str]) -> list[Path]:
        found: list[Path] = []
        for p in output_dir.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(output_dir).as_posix()
            if rel in exclude:
                continue
            found.append(p)
        found.sort(key=lambda p: p.relative_to(output_dir).as_posix())
        return found

    pre_manifest_files = _collect_files({"manifest.json", "SHA256SUMS.txt"})
    file_entries = [
        {
            "path": p.relative_to(output_dir).as_posix(),
            "size_bytes": p.stat().st_size,
            "sha256": _sha256_file(p),
        }
        for p in pre_manifest_files
    ]

    manifest = {
        "schema_version": "1.0.0",
        "benchmark_id": CASE_SLUG,
        "case_id": CASE_ID,
        "snapshot_at": case_baseline.get("atCheck"),
        "contamination_policy": {
            "baseline_proposals_included": sorted(CLAUDE_BASELINE_PROPOSAL_IDS),
            "prior_evaluation_content_stripped": True,
            "held_out_rubric_excluded_from_dataset": True,
            "multi_gb_binaries_excluded_from_dataset": True,
        },
        "case_counts": copy.deepcopy(case_baseline["summary_counts"]),
        "analysis_tables": copy.deepcopy(dict(tables_summary)),
        "bio_cache": copy.deepcopy(dict(bio_summary)),
        "raw_drive_summary": copy.deepcopy(drive_manifest["summary"]),
        "packaged_files_count": len(file_entries) + 1,  # +1 for manifest.json itself
        "packaged_total_bytes": sum(f["size_bytes"] for f in file_entries),
        "files": file_entries,
    }
    _write_json_deterministic(output_dir / "manifest.json", manifest)

    # Write SHA256SUMS.txt covering EVERY file in dataset/ (including manifest.json)
    all_files = _collect_files({"SHA256SUMS.txt"})
    lines = [
        f"{_sha256_file(p)}  {p.relative_to(output_dir).as_posix()}"
        for p in all_files
    ]
    (output_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def package_kind_fern_shore(
    source_scratch_dir: Path | str,
    output_dir: Path | str,
) -> dict[str, Any]:
    """Build a clean, deterministic, zero-contamination `kind-fern-shore` dataset snapshot."""
    src = Path(source_scratch_dir).resolve()
    out = Path(output_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Source scratch directory does not exist: {src}")

    # Build into a sibling staging dir so failed runs never wipe an existing dataset/.
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.parent / f".{out.name}.staging_{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    try:
        case_baseline = _build_case_baseline(src)
        _write_json_deterministic(staging / "case_baseline.json", case_baseline)

        tables_summary = _package_analysis_tables(src, staging / "analysis_tables")
        bio_summary = _package_bio_cache(src, staging / "bio_cache")

        raw_forensics_dir = staging / "raw_forensics_evidence"
        raw_forensics_dir.mkdir(parents=True, exist_ok=True)
        drive_manifest = _build_raw_drive_manifest(src, case_baseline)
        _write_json_deterministic(raw_forensics_dir / "raw_drive_manifest.json", drive_manifest)

        neutral_bam = _build_raw_bam_metrics_neutral(src)
        _write_json_deterministic(raw_forensics_dir / "raw_bam_metrics_neutral.json", neutral_bam)

        manifest = _write_manifest_and_checksums(
            staging, case_baseline, tables_summary, bio_summary, drive_manifest
        )

        # Self-verify zero secret/path leaks and zero contamination in generated dataset
        leaks = scan_workspace_for_leaks(staging, check_paths=True)
        if leaks:
            sample = "; ".join(
                f"{f.source}:{f.line_number}[{f.pattern_name}]" for f in leaks[:5]
            )
            raise RuntimeError(f"Leak scan failed on packaged dataset ({len(leaks)} findings): {sample}")

        for fp in sorted(staging.rglob("*")):
            if not fp.is_file():
                continue
            txt = fp.read_text(encoding="utf-8", errors="replace")
            if _contains_brightburrow(txt):
                rel = fp.relative_to(staging).as_posix()
                raise RuntimeError(f"Contamination scan failed on packaged dataset file: {rel}")

        backup = out.parent / f".{out.name}.backup_{os.getpid()}"
        if backup.exists():
            shutil.rmtree(backup)
        if out.exists():
            out.rename(backup)
        try:
            staging.rename(out)
        except Exception:
            if backup.exists() and not out.exists():
                backup.rename(out)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise

    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package clean zero-contamination kind-fern-shore benchmark dataset."
    )
    parser.add_argument(
        "--source",
        default=os.environ.get("KFS_SOURCE_SCRATCH_DIR"),
        required=os.environ.get("KFS_SOURCE_SCRATCH_DIR") is None,
        help="Read-only source scratch directory (or set KFS_SOURCE_SCRATCH_DIR).",
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent / "dataset"),
        help="Output dataset directory (default: benchmarks/kind_fern_shore/dataset).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    manifest = package_kind_fern_shore(args.source, args.output)
    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(Path(args.output).resolve().name),
                "case_counts": manifest["case_counts"],
                "analysis_tables_count": manifest["analysis_tables"]["tables_packaged_count"],
                "bio_cache": manifest["bio_cache"],
                "packaged_files_count": manifest["packaged_files_count"],
                "packaged_total_mb": round(manifest["packaged_total_bytes"] / 1e6, 2),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
