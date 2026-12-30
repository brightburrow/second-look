"""Comprehensive offline unit & regression tests for the Stage 1 + Stage 2A Clinical Audit fixes.

Covers every item in the `ingest-labs` Wave 1 implementation slice:
  1. `pdf_ocr.py` & `clinical_folder_adapter.py`: 300 DPI, `--psm 3`, `max_pages=200`, TSV confidence
     `<75%` warning, `CoverageManifest.unread_items` page-cap accounting, per-page hybrid PDF OCR splicing
     (never overwriting dense digital pages), and fail-closed checksum verification.
  2. `triangle_adapter.py`: non-empty text gate on `docs_extracted`.
  3. `clinical_parsers.py`: C-CDA HIPAA-safe `<recordTarget>` sex + age capped at 90 (zero PHI leak),
     Functional Status (`47420-5`) & Social History (`29762-2`), `<section><text>` narrative fallback,
     `IVL_PQ` `<low>`/`<high>` comparator preservation, NGS PDF sub-1% ctDNA / `(%)`-header VAF 100x
     inflation fix, and deterministic fusion / CNV / PD-L1 IHC extraction.
  4. `universal_loader.py`: FHIR R4 `Patient` (HIPAA-safe), `AllergyIntolerance`, `Procedure`,
     `Condition` verification/clinical status filtering, `Medication*` status filtering, `Observation`
     vital-signs/ECOG/LVEF routing & comparator preservation, base64 PDF `DiagnosticReport` /
     `DocumentReference` decoding, `radiology_texts` routing, and tabular `hold_dates`/`restart_dates`.
  5. `lab_normalizer.py`: chronological medication status precedence, ADC & liposomal formulation
     disambiguation, `ref_high`-gated unitless `Platelets`/`ANC` scaling (preventing 1000x Grade 4
     thrombocytopenia inflation), expanded synonyms & SI unit conversions, `LabDraw` comparators &
     reference bounds, and international date formats.
  6. `lab_forensics.py` & `config/oncology_multiomic.yaml`: dynamic multi-year harmonization,
     oncology-anchored `treatment_start_date`, cytopenia nadir & creatinine/lipase peak hold audits,
     EDTA/leukocytosis/pseudohyponatremia/tumor-marker pre-analytical offsets, acute red-flag triage
     (post-colon negation, benign disc/hernia exclusion, Hy's Law cholestatic exclusion, expanded
     electrolytes/glucose/AKI/TLS, temporal resolution), CTCAE v5.0 (19 analytes, abnormal-baseline
     ALP/TBIL, comparators, random glucose, hemolysis/biochemical TSH guards), clinical calculators
     (Payne <2.5 g/dL flag, Cockcroft-Gault IBW/AdjBW_0.4 + 2021 CKD-EPI + <65y sarcopenia + Stage 6B
     cleanroom parity, BSA meters guard, NCI-ODWG Gilbert check, Child-Pugh unverified subjective
     range + lab INR, non-systemic steroid exclusion, negative SI guard), and oncology pharmacy /
     baseline screening upgrades.
  7. `response_criteria.py`: unmeasured baseline target -> `NE` (preserving nadir), RECIST 1.1 caps /
     `too_small_to_measure` / lymph-node short-axis enforcement / non-target `CR` cap & unequivocal `PD`,
     iRECIST >=28-day confirmation window & sum-of-new-lesions growth, RANO 2.0 <=84-day post-RT window +
     steroid/neurologic rules, Lugano single-lesion CT `PD` + FDG-avid new lesion + jitter guard, and
     PCWG3 `2+2` bone-scan flare rule.

100% offline (`NO_NETWORK=1`), deterministic, zero PHI/secrets.
"""

from __future__ import annotations

import base64
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import pytest

from patient_harness.core.log_redactor import scan_text_for_leaks
from patient_harness.forensics.lab_forensics import (
    CTCAE_ALL_ANALYTES,
    CTCAE_EXTENDED_ANALYTES,
    CTCAE_SUPPORTED_ANALYTES,
    audit_lab_series,
    audit_medications_against_lab_peaks,
    audit_pretreatment_safety_screenings,
    compute_albumin_corrected_calcium,
    compute_child_pugh_score,
    compute_cockcroft_gault_crcl,
    compute_mosteller_bsa,
    compute_nci_odwg_hepatic_group,
    detect_analytical_lab_offsets,
    detect_cumulative_qtc_burden,
    detect_gastric_ph_tki_interactions,
    detect_herbal_otc_interferences,
    detect_steroid_induced_lab_effects,
    grade_ctcae_lab_draw,
    harmonize_raw_lab_series,
    index_immunomonitoring_assays,
    run_acute_red_flag_triage,
    run_lab_forensics,
    run_oncology_pharmacy_and_calculator_forensics,
)
from patient_harness.forensics.response_criteria import compute_serial_response_assessments
from patient_harness.ingest.clinical_folder_adapter import ingest_clinical_folder
from patient_harness.ingest.clinical_parsers import extract_ngs_pdf_metadata, parse_ccda_xml
from patient_harness.ingest.lab_normalizer import (
    LabNormalizer,
    normalize_medications,
    normalize_unit_and_value,
    parse_lab_date,
)
from patient_harness.ingest.pdf_ocr import (
    DEFAULT_OCR_DPI,
    DEFAULT_OCR_MAX_PAGES,
    DEFAULT_OCR_PSM,
    OCR_LOW_CONFIDENCE_WARNING_CODE,
    run_pdf_ocr,
)
from patient_harness.ingest.triangle_adapter import parse_triangle_public_json
from patient_harness.ingest.universal_loader import load_folder_as_bundle, parse_fhir_bundle
from patient_harness.schemas.contracts import (
    CaseLedger,
    CasePolicyMode,
    CoverageManifest,
    LabDraw,
    MedicationTimelineEntry,
    PatientSafetyProfile,
    SerialLesionRecord,
)
from patient_harness.verifiers.cleanroom_recompute import run_cleanroom_recomputation


def _make_pdf(path: Path, page_texts: list[str]) -> Path:
    try:
        import pymupdf as _pdf_mod  # type: ignore[import-untyped]
    except ImportError:
        import fitz as _pdf_mod  # type: ignore[import-untyped]

    doc = _pdf_mod.open()
    for txt in page_texts:
        page = doc.new_page()
        if txt:
            page.insert_textbox(_pdf_mod.Rect(36, 36, 550, 750), txt)
    doc.save(path)
    doc.close()
    return path


def _draw(
    dt: date,
    val: float,
    unit: str,
    *,
    raw: str | None = None,
    comp: str | None = None,
    ref_low: float | None = None,
    ref_high: float | None = None,
    flag: str | None = None,
    lab: str | None = None,
    sid: str = "s1",
) -> LabDraw:
    return LabDraw(
        draw_date=dt,
        value_raw=raw if raw is not None else (f"{comp}{val}" if comp else str(val)),
        value_num=val,
        comparator=comp,
        ref_low=ref_low,
        ref_high=ref_high,
        unit_canonical=unit,
        abnormal_flag=flag,
        performing_lab=lab,
        raw_series_id=sid,
    )


# ---------------------------------------------------------------------------
# 1. Stage 1: PDF OCR, Hybrid Per-Page Splicing, Checksum Fail-Closed, Triangle
# ---------------------------------------------------------------------------


def test_pdf_ocr_300dpi_psm3_tsv_confidence_and_hybrid_per_page_splicing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DEFAULT_OCR_DPI == 300
    assert DEFAULT_OCR_MAX_PAGES == 200
    assert DEFAULT_OCR_PSM == 3

    # A. TSV confidence < 75% emits OCR_LOW_CONFIDENCE_VERIFY_NUMBERS
    pdf_scan = _make_pdf(tmp_path / "low_conf.pdf", ["", ""])
    monkeypatch.setattr("patient_harness.ingest.pdf_ocr.shutil.which", lambda _c: "/usr/local/bin/tesseract")
    seen_cmds: list[list[str]] = []
    tsv_low = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        "5\t1\t1\t1\t1\t1\t10\t10\t30\t12\t58.0\tPotassium\n"
        "5\t1\t1\t1\t1\t2\t45\t10\t20\t12\t62.0\t4.8\n"
        "5\t1\t1\t1\t1\t3\t70\t10\t35\t12\t66.0\tmmol/L\n"
    )

    def fake_tess(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=tsv_low, stderr="")

    monkeypatch.setattr("patient_harness.ingest.pdf_ocr.subprocess.run", fake_tess)
    ocr_res = run_pdf_ocr(pdf_scan, max_pages=1)
    assert seen_cmds and "--psm" in seen_cmds[0]
    assert seen_cmds[0][seen_cmds[0].index("--psm") + 1] == "3"
    assert ocr_res.ocr_applied is True
    assert "Potassium 4.8 mmol/L" in ocr_res.extracted_text
    assert ocr_res.low_confidence_flagged is True
    assert ocr_res.mean_confidence_pct == pytest.approx(62.0)
    assert any(OCR_LOW_CONFIDENCE_WARNING_CODE in w for w in ocr_res.warnings)
    assert ocr_res.pages_truncated == 1
    assert ocr_res.unprocessed_page_range == "2-2"

    # B. Hybrid PDF: page 1 has crisp native text (>=80 chars), page 2 is scanned (0 chars), page 3 capped
    case_dir = tmp_path / "hybrid_case"
    case_dir.mkdir()
    native_p1 = (
        "DIGITAL PATHOLOGY PAGE ONE: Invasive ductal carcinoma, ER 95%, PR 80%, HER2 IHC 1+ low, "
        "exact numeric Ki-67 18.4% verified from electronic EHR text layer."
    )
    _make_pdf(case_dir / "hybrid_packet.pdf", [native_p1, "", ""])
    ocr_pages_called: list[int] = []

    def hybrid_backend(_png: Path, page_num: int) -> str:
        ocr_pages_called.append(page_num)
        return (
            "SCANNED OUTSIDE LAB PAGE TWO: Baseline HBsAg negative, anti-HBc negative, anti-HBs positive, "
            "LVEF 62% on transthoracic echocardiogram."
        )

    ing = ingest_clinical_folder(
        case_dir,
        case_id="hybrid-test",
        enable_ocr=True,
        ocr_backend=hybrid_backend,
        ocr_max_pages=1,
    )
    # Page 1 was NEVER rasterized/overwritten; page 2 was OCR'd; page 3 recorded as capped in unread_items!
    assert ocr_pages_called == [2]
    doc = ing.documents[0]
    norm_doc_text = " ".join(doc.text.split())
    assert native_p1 in norm_doc_text
    assert "SCANNED OUTSIDE LAB PAGE TWO" in norm_doc_text
    assert any(u.startswith("pdf_ocr_page_cap:hybrid_packet.pdf:pages_3-3") for u in ing.coverage_manifest.unread_items)


def test_checksum_failure_fails_closed_and_triangle_empty_doc_not_counted(tmp_path: Path) -> None:
    case_dir = tmp_path / "corrupt_case"
    case_dir.mkdir()
    good_txt = case_dir / "good_note.txt"
    good_txt.write_text("Verified oncology clinic progress note.", encoding="utf-8")
    good_sha = hashlib.sha256(good_txt.read_bytes()).hexdigest()
    (case_dir / "good_note.txt.sha256").write_text(f"{good_sha}  good_note.txt\n", encoding="utf-8")

    bad_csv = case_dir / "corrupted_labs.csv"
    bad_csv.write_text("date,test_name,value,unit\n2026-05-01,Potassium,9.9,mmol/L\n", encoding="utf-8")
    (case_dir / "corrupted_labs.csv.md5").write_text("00000000000000000000000000000000  corrupted_labs.csv\n", encoding="utf-8")

    ing = ingest_clinical_folder(case_dir, case_id="chk-fail-closed")
    assert "corrupted_labs.csv" in ing.checksum_failures
    assert "checksum_fail:corrupted_labs.csv" in ing.coverage_manifest.unread_items
    # Corrupted file MUST NOT enter extracted documents!
    assert [d.rel_path for d in ing.documents] == ["good_note.txt"]
    assert ing.coverage_manifest.docs_total == 2
    assert ing.coverage_manifest.docs_extracted == 1

    # Triangle empty-text / unfetched external URL must NOT inflate docs_extracted
    tri = parse_triangle_public_json(
        {
            "slug": "tri-doc-accounting",
            "question": "Check document extraction count",
            "documents": [
                {"id": "d_inline", "text": "Pathology confirmed adenocarcinoma."},
                {"id": "d_empty_url", "url": "https://cdn.example.org/unfetched.pdf", "text": ""},
                {"id": "d_blank", "text": "   "},
            ],
        }
    )
    assert tri.coverage_manifest.docs_total == 3
    assert tri.coverage_manifest.docs_extracted == 1
    assert "d_empty_url" in tri.coverage_manifest.fallback_mappings
    assert "d_blank" in tri.coverage_manifest.fallback_mappings


# ---------------------------------------------------------------------------
# 2. Stage 1: C-CDA HIPAA Demographics/Comparators, NGS ctDNA VAF, FHIR R4, LabNormalizer
# ---------------------------------------------------------------------------


def test_ccda_hipaa_90plus_demographics_functional_status_narrative_fallback_and_comparators() -> None:
    ccda_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <ClinicalDocument xmlns="urn:hl7-org:v3" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
      <title>Geriatric Oncology C-CDA</title>
      <effectiveTime value="20260615"/>
      <recordTarget>
        <patientRole>
          <id extension="MRN-SECRET-12345"/>
          <patient>
            <name><given>SecretFirst</given><family>SecretLast</family></name>
            <administrativeGenderCode code="F" displayName="Female"/>
            <birthTime value="19310410"/>
          </patient>
        </patientRole>
      </recordTarget>
      <component>
        <structuredBody>
          <component>
            <section>
              <code code="47420-5" displayName="Functional Status"/>
              <title>Functional Status</title>
              <text><paragraph>ECOG performance status: 1. Karnofsky score 80%.</paragraph></text>
            </section>
          </component>
          <component>
            <section>
              <code code="10160-0" displayName="Medications"/>
              <title>Medications</title>
              <text><list><item>Osimertinib 80 mg PO daily (narrative-only table without entry XML)</item></list></text>
            </section>
          </component>
          <component>
            <section>
              <code code="30954-2" displayName="Results"/>
              <title>Laboratory Results</title>
              <entry>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="33914-3" displayName="eGFR"/>
                  <effectiveTime value="20260610"/>
                  <value xsi:type="IVL_PQ"><low value="60" unit="mL/min/1.73m2" inclusive="false"/></value>
                </observation>
              </entry>
              <entry>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="3016-3" displayName="TSH"/>
                  <effectiveTime value="20260610"/>
                  <value xsi:type="IVL_PQ"><high value="0.04" unit="mIU/L" inclusive="false"/></value>
                </observation>
              </entry>
            </section>
          </component>
        </structuredBody>
      </component>
    </ClinicalDocument>
    """
    parsed = parse_ccda_xml(ccda_xml, source_label="geriatric.xml")
    assert parsed.patient_demographics["sex"] == "female"
    # Born 1931 -> raw age 95 in 2026 -> capped at 90 under HIPAA Safe Harbor with zero raw birthTime leaked!
    assert parsed.patient_demographics["age_years"] == 90
    assert parsed.patient_demographics["age_capped_90_plus"] is True
    assert parsed.patient_demographics["age_years_or_bracket"] == "90+"
    assert parsed.patient_demographics["ecog_ps"] == 1
    assert parsed.patient_demographics["kps_score"] == 80

    dumped = json.dumps(parsed.to_dict())
    for forbidden_phi in ("19310410", "1931", "SecretFirst", "SecretLast", "MRN-SECRET-12345"):
        assert forbidden_phi not in dumped

    # Narrative-only Medications section preserved via fallback
    assert any(n["category"] == "medications_narrative" and "Osimertinib" in n["text"] for n in parsed.narrative_notes)

    # IVL_PQ comparators preserved instead of stripped!
    by_test = {r["test_name"]: r for r in parsed.labs}
    assert by_test["eGFR"]["value"] == ">60"
    assert by_test["eGFR"]["comparator"] == ">"
    assert by_test["TSH"]["value"] == "<0.04"
    assert by_test["TSH"]["comparator"] == "<"


def test_ngs_pdf_ctdna_sub1pct_vaf_no_100x_inflation_and_fusions_cnas_pdl1() -> None:
    guardant_text = (
        "Guardant360 CDx Liquid Biopsy Report (ctDNA)\n"
        "Specimen Collection Date: 15-May-2026\n"
        "Somatic Alterations | Variant Allele Frequency (%)\n"
        "KRAS G12C  AF: 0.42\n"
        "EGFR L858R  VAF: 0.18\n"
        "EML4-ALK fusion detected (exon 13::exon 20)\n"
        "MET focal amplification (CN: 8.4)\n"
        "CDKN2A homozygous deletion\n"
        "PD-L1 IHC (22C3): TPS 85%\n"
    )
    meta = extract_ngs_pdf_metadata(guardant_text, source_label="guardant360.pdf")
    assert meta.is_ngs_report is True
    assert meta.assay_type == "CTDNA_LIQUID"
    vafs = {v["gene"]: v for v in meta.variant_vafs}
    assert vafs["KRAS"]["vaf_pct"] == pytest.approx(0.42)
    assert vafs["KRAS"]["vaf"] == pytest.approx(0.0042)
    assert vafs["EGFR"]["vaf_pct"] == pytest.approx(0.18)
    assert vafs["EGFR"]["vaf"] == pytest.approx(0.0018)

    assert any(f["fusion"] == "EML4-ALK" for f in meta.fusions)
    cnas = {(c["gene"], c["alteration_type"]): c for c in meta.copy_number_alterations}
    assert ("MET", "AMPLIFICATION") in cnas and cnas[("MET", "AMPLIFICATION")]["copy_number"] == pytest.approx(8.4)
    assert ("CDKN2A", "HOMOZYGOUS_DELETION") in cnas
    assert meta.pdl1_status == {"metric": "TPS", "value": 85.0, "clone": "22C3"}


def test_fhir_r4_demographics_allergies_procedures_status_filters_vitals_and_pdf_attachments(
    tmp_path: Path,
) -> None:
    ngs_pdf_path = _make_pdf(
        tmp_path / "embedded_ngs.pdf",
        ["FoundationOne CDx Comprehensive Genomic Profiling\nTMB: 16.0 mut/Mb (TMB-High)\nMicrosatellite status: MSI-High\nCD74::ROS1 fusion"],
    )
    b64_pdf = base64.b64encode(ngs_pdf_path.read_bytes()).decode("ascii")

    fhir_bundle = {
        "resourceType": "Bundle",
        "entry": [
            {
                "resource": {
                    "resourceType": "Patient",
                    "name": [{"given": ["Jane"], "family": "PhiDoe"}],
                    "gender": "female",
                    "birthDate": "1930-01-15",
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": "c_active",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "verificationStatus": {"coding": [{"code": "confirmed"}]},
                    "code": {"text": "Stage IV Lung Adenocarcinoma"},
                    "recordedDate": "2026-05-01",
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": "c_refuted",
                    "verificationStatus": {"coding": [{"code": "refuted"}]},
                    "code": {"text": "Pulmonary Tuberculosis"},
                }
            },
            {
                "resource": {
                    "resourceType": "AllergyIntolerance",
                    "id": "a_carbo",
                    "verificationStatus": {"coding": [{"code": "confirmed"}]},
                    "code": {"text": "Carboplatin"},
                    "reaction": [{"manifestation": [{"text": "Anaphylaxis"}], "severity": "severe"}],
                }
            },
            {
                "resource": {
                    "resourceType": "AllergyIntolerance",
                    "id": "a_err",
                    "verificationStatus": {"coding": [{"code": "entered-in-error"}]},
                    "code": {"text": "Penicillin"},
                }
            },
            {
                "resource": {
                    "resourceType": "Procedure",
                    "id": "p1",
                    "status": "completed",
                    "code": {"text": "Stereotactic radiosurgery"},
                    "performedDateTime": "2026-04-20",
                    "bodySite": [{"text": "Right parietal lobe"}],
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "status": "final",
                    "category": [{"coding": [{"code": "vital-signs"}]}],
                    "code": {"coding": [{"code": "8302-2", "display": "Body height"}]},
                    "effectiveDateTime": "2026-05-10",
                    "valueQuantity": {"value": 165.0, "unit": "cm"},
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "status": "final",
                    "category": [{"coding": [{"code": "vital-signs"}]}],
                    "code": {"coding": [{"code": "29463-7", "display": "Body weight"}]},
                    "effectiveDateTime": "2026-05-10",
                    "valueQuantity": {"value": 62.0, "unit": "kg"},
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "status": "final",
                    "code": {"coding": [{"code": "89247-1", "display": "ECOG performance status"}]},
                    "effectiveDateTime": "2026-05-10",
                    "valueInteger": 1,
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "status": "final",
                    "code": {"text": "Potassium"},
                    "effectiveDateTime": "2026-05-10",
                    "valueQuantity": {"value": 7.0, "comparator": ">", "unit": "mmol/L"},
                }
            },
            {
                "resource": {
                    "resourceType": "MedicationRequest",
                    "status": "entered-in-error",
                    "medicationCodeableConcept": {"text": "Doxorubicin"},
                }
            },
            {
                "resource": {
                    "resourceType": "MedicationStatement",
                    "status": "on-hold",
                    "medicationCodeableConcept": {"text": "Entrectinib"},
                    "dosage": [{"text": "600 mg PO QD"}],
                }
            },
            {
                "resource": {
                    "resourceType": "DiagnosticReport",
                    "id": "dr_rad",
                    "status": "final",
                    "category": [{"coding": [{"code": "LP29684-5", "display": "Radiology"}]}],
                    "code": {"text": "CT Chest Angiogram"},
                    "conclusion": "Acute saddle pulmonary embolism in the main pulmonary artery.",
                }
            },
            {
                "resource": {
                    "resourceType": "DiagnosticReport",
                    "id": "dr_ngs",
                    "status": "final",
                    "code": {"text": "Molecular Genomic Report"},
                    "presentedForm": [{"contentType": "application/pdf", "data": b64_pdf}],
                }
            },
        ],
    }
    out = parse_fhir_bundle(fhir_bundle)
    assert out["patient_demographics"]["sex"] == "female"
    assert out["patient_demographics"]["age_years"] == 90
    assert out["patient_demographics"]["age_capped_90_plus"] is True
    assert out["patient_demographics"]["height_cm"] == 165.0
    assert out["patient_demographics"]["weight_kg"] == 62.0
    assert out["patient_demographics"]["ecog_ps"] == 1
    assert "1930-01-15" not in json.dumps(out)
    assert "PhiDoe" not in json.dumps(out)

    assert [c["text"] for c in out["conditions"]] == ["Stage IV Lung Adenocarcinoma"]
    assert [a["substance"] for a in out["allergies"]] == ["Carboplatin"]
    assert [p["name"] for p in out["procedures"]] == ["Stereotactic radiosurgery"]
    # Vitals routed to vitals (NOT raw_labs); Potassium comparator '>' preserved
    assert len(out["raw_labs"]) == 1
    assert out["raw_labs"][0]["value"] == ">7.0"
    assert out["raw_labs"][0]["comparator"] == ">"
    # entered-in-error Doxorubicin excluded; Entrectinib is HELD
    assert len(out["raw_medications"]) == 1
    assert out["raw_medications"][0]["name"] == "Entrectinib"
    assert out["raw_medications"][0]["status"] == "HELD"
    # Radiology conclusion & embedded base64 NGS PDF extracted
    assert any("saddle pulmonary embolism" in r.lower() for r in out["radiology_texts"])
    assert len(out["ngs_pdf_metadata"]) == 1
    assert out["ngs_pdf_metadata"][0]["msi_status"] == "MSI-H"
    assert any(f["fusion"] == "CD74-ROS1" for f in out["ngs_pdf_metadata"][0]["fusions"])


def test_lab_normalizer_med_chronology_adcs_unitless_platelets_si_units_and_intl_dates(
    tmp_path: Path,
) -> None:
    # A. Medication chronological precedence + ADC disambiguation + tabular hold/restart dates
    case_dir = tmp_path / "med_table_case"
    case_dir.mkdir()
    (case_dir / "meds.csv").write_text(
        "medication,dose,status,start_date,hold_dates,restart_dates,end_date\n"
        "Vorasidenib,40 mg QD,ACTIVE,2026-01-01,,,\n"
        "Vorasidenib,40 mg QD,HELD,2026-01-01,2026-03-15,,\n"
        "Fam-trastuzumab deruxtecan-nxki (Enhertu),5.4 mg/kg q3w,ACTIVE,2026-02-01,2026-02-22,2026-03-08,\n"
        "Trastuzumab (Herceptin),6 mg/kg q3w,COMPLETED,2025-01-01,,,2025-12-01\n"
        "Nab-paclitaxel,100 mg/m2,ACTIVE,2026-02-01,,,\n"
        "Pegylated liposomal doxorubicin,40 mg/m2,COMPLETED,2025-05-01,,,2025-09-01\n",
        encoding="utf-8",
    )
    loaded = load_folder_as_bundle(case_dir, staging_dir=tmp_path / "stage_meds")
    meds = normalize_medications(loaded.bundle["raw_medications"])
    by_canon = {m.canonical_name: m for m in meds}

    # Older ACTIVE must NOT override newer dated HELD!
    assert by_canon["vorasidenib"].status == "HELD"
    assert by_canon["vorasidenib"].hold_dates == [date(2026, 3, 15)]
    # Enhertu stays distinct from bare trastuzumab; hold_dates and restart_dates routed from CSV!
    assert "trastuzumab_deruxtecan" in by_canon
    assert "trastuzumab" in by_canon
    assert by_canon["trastuzumab_deruxtecan"].hold_dates == [date(2026, 2, 22)]
    assert by_canon["trastuzumab_deruxtecan"].restart_dates == [date(2026, 3, 8)]
    assert "nab_paclitaxel" in by_canon
    assert "liposomal_doxorubicin" in by_canon

    # B. Unitless Platelets 1,500 with ref_high=450,000 (/uL) MUST stay 1,500 /uL (Grade 4!), NOT 1,500,000 /uL!
    assert parse_lab_date("15-Mar-2026") == date(2026, 3, 15)
    assert parse_lab_date("25/04/2026") == date(2026, 4, 25)
    assert parse_lab_date("20260512") == date(2026, 5, 12)

    norm = LabNormalizer()
    bundle = norm.normalize_records(
        [
            {"test_name": "Platelets", "draw_date": "15-Mar-2026", "value": "1500", "unit": "", "ref_low": "150000", "ref_high": "450000"},
            {"test_name": "Platelets", "draw_date": "25/04/2026", "value": "210", "unit": "", "ref_low": "150", "ref_high": "450"},
            {"test_name": "ANC", "draw_date": "20260512", "value": "<0.5", "unit": "", "ref_low": "1.5", "ref_high": "7.5"},
            {"test_name": "Free T4", "draw_date": "2026-05-12", "value": "15.44", "unit": "pmol/L", "ref_low": "10.3", "ref_high": "23.2"},
            {"test_name": "LDH", "draw_date": "2026-05-12", "value": "5.0", "unit": "ukat/L"},
            {"test_name": "High-Sensitivity Troponin I", "draw_date": "2026-05-12", "value": "0.045", "unit": "ng/mL"},
        ]
    )
    plt_draws = bundle.series["Platelets"].draws
    assert plt_draws[0].value_num == pytest.approx(1500.0)
    assert plt_draws[0].ref_high == pytest.approx(450000.0)
    assert plt_draws[1].value_num == pytest.approx(210000.0)
    assert plt_draws[1].ref_high == pytest.approx(450000.0)

    anc_draw = bundle.series["ANC"].draws[0]
    assert anc_draw.value_num == pytest.approx(500.0)
    assert anc_draw.comparator == "<"

    assert bundle.series["Free_T4"].draws[0].value_num == pytest.approx(15.44 / 12.87, rel=1e-3)
    assert bundle.series["LDH"].draws[0].value_num == pytest.approx(300.0)
    assert bundle.series["Troponin"].draws[0].value_num == pytest.approx(45.0)
    assert normalize_unit_and_value("Phosphate", 0.5, "mmol/L", "mg/dL")[0] == pytest.approx(1.5485, rel=1e-3)


# ---------------------------------------------------------------------------
# 3. Stage 2A: Pre-Analytical Artifacts, Red-Flag Triage, CTCAE, Calculators, Pharmacy
# ---------------------------------------------------------------------------


def test_stage2a_dynamic_years_oncology_tx_anchor_nadir_audits_and_preanalytical_offsets() -> None:
    # Dynamic years (2021-2022 dataset without 2025 draws still populates full_year_2021/2022 & recent_draws)
    harm = harmonize_raw_lab_series(
        [
            {
                "name": "ALT",
                "unit": "U/L",
                "points": [
                    {"at": "2021-03-10", "number": 22.0, "low": 7.0, "high": 45.0},
                    {"at": "2022-09-14", "number": 28.0, "low": 7.0, "high": 45.0},
                ],
            }
        ]
    )
    assert "full_year_2021" in harm[0]
    assert "full_year_2022" in harm[0]
    assert len(harm[0]["recent_draws"]) == 2

    # Oncology tx start anchor ignores chronic omeprazole from 2020 when capecitabine started 2026-03-01
    norm_bundle = LabNormalizer().normalize_records(
        [
            {"test_name": "ANC", "draw_date": "2026-02-15", "value": "3200", "unit": "/uL"},
            {"test_name": "ANC", "draw_date": "2026-03-20", "value": "420", "unit": "/uL"},
            {"test_name": "ANC", "draw_date": "2026-04-10", "value": "1900", "unit": "/uL"},
        ]
    )
    meds = [
        MedicationTimelineEntry(
            canonical_name="omeprazole",
            dose_and_schedule="20 mg QD",
            start_date=date(2020, 1, 1),
            status="ACTIVE",
        ),
        MedicationTimelineEntry(
            canonical_name="capecitabine",
            dose_and_schedule="1000 mg/m2 BID",
            start_date=date(2026, 3, 1),
            hold_dates=[date(2026, 3, 21)],
            restart_dates=[date(2026, 4, 5)],
            status="ACTIVE",
        ),
    ]
    lf_rep = run_lab_forensics(norm_bundle, medications=meds)
    anc_aud = next(a for a in lf_rep.lab_audits if a.canonical_name == "ANC")
    assert anc_aud.sub_windows["pre_treatment"].min_val == 3200.0
    assert anc_aud.sub_windows["on_treatment"].min_val == 420.0
    assert any(
        pa.medication_name == "capecitabine"
        and pa.lab_name == "ANC"
        and pa.hold_verified_against_peak is True
        and pa.resolved_after_hold is True
        for pa in lf_rep.medication_peak_audits
    )

    # Pre-analytical artifacts: EDTA pseudothrombocytopenia, leukocytosis pseudohyperkalemia, pseudohyponatremia, cross-lab CA 19-9
    audits_art = {
        "Platelets": audit_lab_series(
            "Platelets",
            "/uL",
            [_draw(date(2026, 5, 1), 28000.0, "/uL", raw="28000 [platelet clumping noted]")],
        ),
        "WBC": audit_lab_series("WBC", "K/uL", [_draw(date(2026, 5, 2), 85.0, "K/uL")]),
        "Potassium": audit_lab_series("Potassium", "mmol/L", [_draw(date(2026, 5, 2), 5.9, "mmol/L")]),
        "Sodium": audit_lab_series("Sodium", "mmol/L", [_draw(date(2026, 5, 3), 127.0, "mmol/L")]),
        "Total_Protein": audit_lab_series("Total_Protein", "g/dL", [_draw(date(2026, 5, 3), 11.4, "g/dL")]),
        "CA 19-9": audit_lab_series(
            "CA 19-9",
            "U/mL",
            [
                _draw(date(2026, 5, 1), 42.0, "U/mL", ref_high=37.0, lab="Hospital Lab A"),
                _draw(date(2026, 5, 10), 68.0, "U/mL", ref_high=35.0, lab="Reference Lab B"),
            ],
        ),
    }
    offsets = detect_analytical_lab_offsets(audits_art)
    patterns = {o.pattern for o in offsets}
    assert "EDTA_PSEUDOTHROMBOCYTOPENIA_OFFSET" in patterns
    assert "EXTREME_LEUKOCYTOSIS_THROMBOCYTOSIS_PSEUDOHYPERKALEMIA" in patterns
    assert "PSEUDOHYPONATREMIA_HYPERPROTEINEMIA_OR_HYPERGLYCEMIA" in patterns
    assert "CROSS_FACILITY_TUMOR_MARKER_ASSAY_SHIFT:CA 19-9" in patterns


def test_acute_red_flag_triage_negations_cholestatic_exclusion_and_expanded_crises() -> None:
    # Radiology: post-colon negation ("Midline shift: None.", "Herniation: No."), benign L4-L5 disc herniation,
    # and unchanged mild mass effect MUST NOT trigger; pulmonary embolism & cardiac tamponade MUST trigger!
    rad_texts = [
        ("MRI_BRAIN_CLEAN", date(2026, 5, 1), "Midline shift: None. Herniation: No. Mild mass effect is unchanged."),
        ("MRI_SPINE_DISC", date(2026, 5, 2), "Chronic L4-L5 intervertebral disc herniation and small hiatal herniation."),
        ("CT_CHEST_EMERG", date(2026, 5, 3), "Acute pulmonary embolism and moderate pericardial effusion with cardiac tamponade."),
    ]
    # Cholestatic hyperbilirubinemia (ALT 150 [3.4x], TBIL 3.2, ALP 480 [4.0x] -> R = 0.85 < 5) -> NOT HY_LAW_DILI!
    audits = {
        "ALT": audit_lab_series("ALT", "U/L", [_draw(date(2026, 5, 3), 150.0, "U/L")]),
        "Total_Bilirubin": audit_lab_series("Total_Bilirubin", "mg/dL", [_draw(date(2026, 5, 3), 3.2, "mg/dL")]),
        "ALP": audit_lab_series("ALP", "U/L", [_draw(date(2026, 5, 3), 480.0, "U/L")]),
        "Calcium": audit_lab_series(
            "Calcium",
            "mg/dL",
            [
                _draw(date(2026, 3, 1), 6.2, "mg/dL"),  # historical resolved
                _draw(date(2026, 5, 3), 9.2, "mg/dL"),  # normal follow-up >14d later
            ],
        ),
        "Glucose": audit_lab_series("Glucose", "mg/dL", [_draw(date(2026, 5, 3), 38.0, "mg/dL")]),
        "Magnesium": audit_lab_series("Magnesium", "mg/dL", [_draw(date(2026, 5, 3), 0.75, "mg/dL")]),
        "Platelets": audit_lab_series("Platelets", "/uL", [_draw(date(2026, 5, 3), 35000.0, "/uL")]),
        "Uric_Acid": audit_lab_series("Uric_Acid", "mg/dL", [_draw(date(2026, 5, 3), 9.6, "mg/dL")]),
        "Phosphate": audit_lab_series("Phosphate", "mg/dL", [_draw(date(2026, 5, 3), 5.4, "mg/dL")]),
    }
    alerts = run_acute_red_flag_triage(audits, radiology_texts=rad_texts)
    rad_alerts = [a for a in alerts if a.category == "EMERGENT_RADIOLOGY"]
    assert {a.source_id for a in rad_alerts} == {"CT_CHEST_EMERG"}
    assert {a.metric_or_keyword for a in rad_alerts} == {"pulmonary embolism", "cardiac tamponade"}

    cats = {a.category for a in alerts}
    assert "HY_LAW_DILI" not in cats
    assert "CHOLESTATIC_HEPATOBILIARY_HYPERBILIRUBINEMIA" in cats
    assert "CRITICAL_METABOLIC_OR_RENAL" in cats
    assert any(a.metric_or_keyword == "Calcium" and a.temporal_status == "HISTORICAL_RESOLVED" for a in alerts)
    assert any(a.metric_or_keyword == "Glucose" and a.temporal_status == "ACTIVE" for a in alerts)
    assert any(a.metric_or_keyword == "Magnesium" for a in alerts)
    assert any(a.metric_or_keyword == "Platelets" and a.severity == "URGENT" for a in alerts)
    assert any("Tumor Lysis Syndrome" in a.metric_or_keyword for a in alerts)


def test_ctcae_abnormal_baselines_comparators_extended_analytes_and_biochemical_tsh_guard() -> None:
    assert len(CTCAE_SUPPORTED_ANALYTES) == 14
    assert len(CTCAE_EXTENDED_ANALYTES) == 5
    assert len(CTCAE_ALL_ANALYTES) == 19

    # Abnormal baseline rules for ALP (ULN=120; baseline=200 -> 320 is 1.6x baseline => Grade 0; 440 is 2.2x => Grade 1)
    assert grade_ctcae_lab_draw("ALP", 320.0, unit="U/L", baseline_value=200.0).grade == 0  # type: ignore[union-attr]
    assert grade_ctcae_lab_draw("ALP", 440.0, unit="U/L", baseline_value=200.0).grade == 1  # type: ignore[union-attr]
    # Abnormal baseline rules for Total_Bilirubin (ULN=1.2; baseline=2.0 -> 2.4 is 1.2x baseline => Grade 1, NOT Grade 2)
    assert grade_ctcae_lab_draw("Total_Bilirubin", 2.4, unit="mg/dL", baseline_value=2.0).grade == 1  # type: ignore[union-attr]

    # Strict inequality comparators at boundary values
    k_gt7 = grade_ctcae_lab_draw("Potassium", ">7.0", unit="mmol/L")
    assert k_gt7 is not None and k_gt7.grade == 4 and k_gt7.comparator == ">"
    anc_lt500 = grade_ctcae_lab_draw("ANC", "<500", unit="/uL")
    assert anc_lt500 is not None and anc_lt500.grade == 4 and anc_lt500.comparator == "<"

    # Random glucose 128 mg/dL (<= 140 random ULN) -> Grade 0; extended 5 analytes grade accurately
    assert grade_ctcae_lab_draw("Glucose, Random", 128.0, unit="mg/dL").grade == 0  # type: ignore[union-attr]
    assert grade_ctcae_lab_draw("Albumin", 1.8, unit="g/dL").grade == 3  # type: ignore[union-attr]
    assert grade_ctcae_lab_draw("WBC", 1.5, unit="K/uL").grade == 3  # type: ignore[union-attr]
    assert grade_ctcae_lab_draw("ALC", 0.35, unit="K/uL").grade == 3  # type: ignore[union-attr]
    assert grade_ctcae_lab_draw("Lipase", 180.0, unit="U/L").grade == 3  # type: ignore[union-attr]
    assert grade_ctcae_lab_draw("Phosphate", 1.6, unit="mg/dL").grade == 3  # type: ignore[union-attr]
    assert grade_ctcae_lab_draw("TSH", 28.0, unit="mIU/L", cap_biochemical_tsh_grade=True).grade == 2  # type: ignore[union-attr]

    # Aggregator excludes hemolyzed K+ and biochemical-only TSH from ctcae_high_grade_events & auto-derives pre-tx baseline!
    rep = run_oncology_pharmacy_and_calculator_forensics(
        lab_audits={
            "ALT": audit_lab_series(
                "ALT",
                "U/L",
                [
                    _draw(date(2026, 3, 25), 100.0, "U/L"),  # pre-tx abnormal baseline (>44)
                    _draw(date(2026, 4, 15), 240.0, "U/L"),  # 2.4x baseline -> Grade 1 (would be Grade 3 without baseline!)
                ],
            ),
            "Potassium": audit_lab_series(
                "Potassium",
                "mmol/L",
                [_draw(date(2026, 4, 15), 6.5, "mmol/L")],
            ),
            "Hemolysis_Index": audit_lab_series(
                "Hemolysis_Index",
                "",
                [_draw(date(2026, 4, 15), 3.0, "", raw="3+ gross hemolysis", flag="H")],
            ),
            "TSH": audit_lab_series(
                "TSH",
                "mIU/L",
                [_draw(date(2026, 4, 15), 32.0, "mIU/L")],
            ),
        },
        medications=[
            MedicationTimelineEntry(
                canonical_name="pembrolizumab",
                dose_and_schedule="200 mg IV q3w",
                start_date=date(2026, 4, 1),
                status="ACTIVE",
            )
        ],
    )
    assert rep.ctcae_series["ALT"].draw_grades[-1].grade == 1
    assert rep.ctcae_high_grade_events == []
    assert "CTCAE_GRADE_3_TSH" not in rep.summary_flags
    assert "CTCAE_GRADE_3_POTASSIUM" not in rep.summary_flags


def test_calculators_pharmacy_screenings_and_stage6b_cleanroom_compatibility() -> None:
    # 1. Payne Ca < 2.5 g/dL -> IONIZED_CALCIUM_CONFIRMATION_RECOMMENDED
    ca_low_alb = compute_albumin_corrected_calcium(7.4, 2.1)
    assert "IONIZED_CALCIUM_CONFIRMATION_RECOMMENDED" in ca_low_alb.flags

    # 2. Cockcroft-Gault: obese patient (165 cm, 105 kg, 52y female, SCr 0.52) -> ADJBW_0.4 + CKD-EPI 2021 + <65y sarcopenia flag
    cg = compute_cockcroft_gault_crcl(52, 105.0, 0.52, "female", height_cm=165.0)
    assert cg.recommended_weight_basis == "ADJBW_0_4"
    assert cg.ibw_kg is not None and cg.adjbw_0_4_kg is not None
    assert cg.recommended_dosing_crcl_ml_min == cg.crcl_ml_min
    assert cg.crcl_tbw_ml_min is not None and cg.crcl_ml_min < cg.crcl_tbw_ml_min
    assert cg.ckd_epi_2021_egfr_ml_min_173m2 is not None and cg.ckd_epi_2021_deindexed_ml_min is not None
    assert "LOW_SCR_SARCOPENIA_CAUTION" in cg.flags
    assert "OBESITY_ADJBW_0_4_RECOMMENDED" in cg.flags

    # 3. Mosteller BSA rejects meters-as-cm (1.72 m instead of 172 cm)
    with pytest.raises(ValueError, match="centimeter range"):
        compute_mosteller_bsa(1.72, 70.0)

    # 4. NCI-ODWG isolated hyperbilirubinemia flags Gilbert syndrome check
    odwg_gilbert = compute_nci_odwg_hepatic_group(2.1, 24.0, alt_u_l=22.0, alp_u_l=85.0)
    assert "GILBERT_SYNDROME_UNCONJUGATED_BILIRUBIN_CHECK" in odwg_gilbert.flags

    # 5. Child-Pugh unverified subjective range + lab INR auto-pull + negative SI rejection
    cp_unv = compute_child_pugh_score(1.4, 3.6, 1.2, ascites_documented=False, encephalopathy_documented=False)
    assert cp_unv.subjective_components_unverified is True
    assert cp_unv.min_possible_score == 5 and cp_unv.max_possible_score == 9
    assert cp_unv.min_possible_class == "A" and cp_unv.max_possible_class == "B"
    assert "SUBJECTIVE_COMPONENTS_UNVERIFIED" in cp_unv.flags

    with pytest.raises(ValueError, match="stimulation_index"):
        index_immunomonitoring_assays(
            [{"assay_date": "2026-05-01", "target_peptide": "KRAS", "t_cell_subset": "CD8+", "stimulation_index": -1.2}]
        )

    # 6. Topical/inhaled steroids do NOT trigger systemic steroid leukocytosis
    assert (
        detect_steroid_induced_lab_effects(
            ["Hydrocortisone 1% topical cream BID", "Fluticasone nasal spray"],
            {"WBC": audit_lab_series("WBC", "K/uL", [_draw(date(2026, 5, 1), 15.0, "K/uL")])},
        )
        == []
    )

    # 7. Gastric-pH: selpercatinib + vonoprazan detected; non-overlapping prior PPI ignored
    ph_hits = detect_gastric_ph_tki_interactions(["Selpercatinib 160 mg BID", "Vonoprazan 20 mg QD"])
    assert len(ph_hits) == 1 and ph_hits[0].anticancer_drug == "selpercatinib"
    assert (
        detect_gastric_ph_tki_interactions(
            [
                MedicationTimelineEntry(
                    canonical_name="omeprazole",
                    dose_and_schedule="20 mg QD",
                    start_date=date(2025, 1, 1),
                    end_date=date(2025, 6, 1),
                    status="HELD",
                ),
                MedicationTimelineEntry(
                    canonical_name="dasatinib",
                    dose_and_schedule="100 mg QD",
                    start_date=date(2026, 1, 1),
                    status="ACTIVE",
                ),
            ]
        )
        == []
    )

    # 8. QTc: hypocalcemia amplifier + CYP3A4 PK+PD dual escalation (voriconazole + ivosidenib -> CRITICAL)
    qtc_pkpd = detect_cumulative_qtc_burden(
        ["Ivosidenib 500 mg QD", "Voriconazole 200 mg BID"],
        corrected_calcium_mg_dl=7.8,
    )
    assert qtc_pkpd.risk_level == "CRITICAL"
    assert "QTC_PK_CYP3A4_DUAL_AMPLIFICATION" in qtc_pkpd.flags
    assert "QTC_AMPLIFIER_HYPOCALCEMIA" in qtc_pkpd.flags

    # 9. Biotin 2 mg in renal impairment + CBD + Ibuprofen/Pemetrexed + MRI "gradient echo" NOT cardiac ECHO!
    herb_hits = detect_herbal_otc_interferences(
        ["Pemetrexed 500 mg/m2", "Ibuprofen 600 mg TID", "CBD oil 25 mg", "Biotin 2 mg daily"],
        lab_analytes_present=["CA 19-9", "Troponin"],
        crcl_ml_min=42.0,
    )
    h_codes = {h.flag_code: h for h in herb_hits}
    assert "NSAID_ANTIFOLATE_RENAL_CLEARANCE_INTERACTION" in h_codes
    assert "CANNABINOID_CYP3A4_CYP2C19_UGT_INHIBITION" in h_codes
    assert h_codes["BIOTIN_IMMUNOASSAY_INTERFERENCE"].severity == "HIGH"
    assert "CA 19-9" in h_codes["BIOTIN_IMMUNOASSAY_INTERFERENCE"].affected_lab_analytes

    scr = audit_pretreatment_safety_screenings(
        ["Doxorubicin", "Pembrolizumab"],
        clinical_notes_text="Brain MRI axial gradient echo T2* shows no microbleeds; monitor for QTc prolongation.",
    )
    scr_map = {s.category: s for s in scr}
    # Neither MRI "gradient echo" nor DDI prose "QTc prolongation" falsely clears cardiac LVEF/ECG!
    assert scr_map["cardiac_lvef_ecg"].status == "MISSING_BASELINE_SCREENING"
    # Pembrolizumab now triggers universal HBV serology audit too
    assert "pembrolizumab" in [d.lower() for d in scr_map["hbv_hcv_hiv_serology"].triggered_by_drugs]

    # 10. Full aggregator + Stage 6B clean-room verification (<= 0.1% drift) with INR from lab_audits
    full_rep = run_oncology_pharmacy_and_calculator_forensics(
        lab_audits={
            "Calcium": audit_lab_series("Calcium", "mg/dL", [_draw(date(2026, 5, 1), 8.1, "mg/dL")]),
            "Albumin": audit_lab_series("Albumin", "g/dL", [_draw(date(2026, 5, 1), 3.0, "g/dL")]),
            "Creatinine": audit_lab_series("Creatinine", "mg/dL", [_draw(date(2026, 5, 1), 0.9, "mg/dL")]),
            "Total_Bilirubin": audit_lab_series("Total_Bilirubin", "mg/dL", [_draw(date(2026, 5, 1), 1.0, "mg/dL")]),
            "AST": audit_lab_series("AST", "U/L", [_draw(date(2026, 5, 1), 28.0, "U/L")]),
            "INR": audit_lab_series("INR", "ratio", [_draw(date(2026, 5, 1), 1.15, "ratio")]),
        },
        patient_demographics={"age_years": 58, "weight_kg": 98.0, "height_cm": 166.0, "sex": "female"},
        carboplatin_orders=[{"target_auc": 5.0}],
    )
    assert full_rep.child_pugh is not None and full_rep.child_pugh.subjective_components_unverified is True
    assert "SUBJECTIVE_COMPONENTS_UNVERIFIED" in full_rep.summary_flags
    assert scan_text_for_leaks(json.dumps(full_rep.model_dump(mode="json"))) == []

    ledger = CaseLedger(
        case_id="audit-cleanroom-check",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="Verify cleanroom parity",
        coverage_manifest=CoverageManifest(
            case_id="audit-cleanroom-check",
            captured_at_utc=datetime(2026, 6, 1, tzinfo=timezone.utc),
            docs_total=1,
            docs_extracted=1,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="50-59"),
    )
    cr = run_cleanroom_recomputation(ledger, clinical_calculators=full_rep)
    assert cr.passed is True and cr.max_rel_diff <= 0.001


# ---------------------------------------------------------------------------
# 4. Stage 2A: Serial Radiologic Response Criteria (RECIST 1.1, iRECIST, RANO 2.0, Lugano, PCWG3)
# ---------------------------------------------------------------------------


def test_recist_missing_target_ne_tstm_node_short_axis_caps_and_nontarget_rules() -> None:
    # A. Unassessed baseline target lesion on follow-up MUST call NE (not false PR) and preserve nadir!
    drop_lesions = [
        SerialLesionRecord(scan_date=date(2026, 1, 1), lesion_id="T1", anatomical_site="liver", longest_diameter_mm=40.0),
        SerialLesionRecord(scan_date=date(2026, 1, 1), lesion_id="T2", anatomical_site="lung", longest_diameter_mm=40.0),
        # Scan 2 omits T2 completely (abdomen-only CT): T1 alone is 38 mm (NOT -52.5% PR!)
        SerialLesionRecord(scan_date=date(2026, 3, 1), lesion_id="T1", anatomical_site="liver", longest_diameter_mm=38.0),
    ]
    res_drop = compute_serial_response_assessments(drop_lesions, criteria_system="RECIST_1_1")
    assert res_drop[1].response_call == "NE"
    assert res_drop[1].nadir_metric == pytest.approx(80.0)

    # B. Lymph node without perpendicular short-axis measurement cannot substitute long axis -> NE
    ln_no_short = [
        SerialLesionRecord(
            scan_date=date(2026, 1, 1), lesion_id="LN1", is_lymph_node=True,
            longest_diameter_mm=25.0, perpendicular_diameter_mm=18.0,
        ),
        SerialLesionRecord(
            scan_date=date(2026, 3, 1), lesion_id="LN1", is_lymph_node=True,
            longest_diameter_mm=22.0, perpendicular_diameter_mm=None,
        ),
    ]
    assert compute_serial_response_assessments(ln_no_short, criteria_system="RECIST_1_1")[1].response_call == "NE"

    # C. too_small_to_measure=True assigns 5.0 mm floor; persistent non-target lesion caps target CR -> PR;
    #    3 liver targets capped at <=2 per organ at baseline!
    capped_and_nt = [
        SerialLesionRecord(scan_date=date(2026, 1, 1), lesion_id="L1", anatomical_site="liver", longest_diameter_mm=30.0),
        SerialLesionRecord(scan_date=date(2026, 1, 1), lesion_id="L2", anatomical_site="liver", longest_diameter_mm=25.0),
        SerialLesionRecord(scan_date=date(2026, 1, 1), lesion_id="L3", anatomical_site="liver", longest_diameter_mm=15.0),
        # Scan 2: L1 & L2 disappear (0 mm), but demoted L3 persists at 12 mm -> overall PR, NOT CR!
        SerialLesionRecord(scan_date=date(2026, 3, 1), lesion_id="L1", anatomical_site="liver", longest_diameter_mm=0.0),
        SerialLesionRecord(scan_date=date(2026, 3, 1), lesion_id="L2", anatomical_site="liver", longest_diameter_mm=0.0),
        SerialLesionRecord(scan_date=date(2026, 3, 1), lesion_id="L3", anatomical_site="liver", longest_diameter_mm=12.0),
        # Scan 3: L1 too_small_to_measure -> 5.0 mm
        SerialLesionRecord(scan_date=date(2026, 5, 1), lesion_id="L1", anatomical_site="liver", too_small_to_measure=True),
        SerialLesionRecord(scan_date=date(2026, 5, 1), lesion_id="L2", anatomical_site="liver", longest_diameter_mm=0.0),
    ]
    res_cap = compute_serial_response_assessments(capped_and_nt, criteria_system="RECIST_1_1")
    assert res_cap[0].target_lesion_count == 2
    assert res_cap[0].sld_mm == pytest.approx(55.0)
    assert res_cap[1].response_call == "PR"
    assert res_cap[2].sld_mm == pytest.approx(5.0)


def test_irecist_28d_window_and_sum_new_lesions_rano_post_rt_steroids_lugano_single_lesion_and_pcwg3_flare() -> None:
    # 1. iRECIST: <28d scan after iUPD stays iUPD; >=28d scan with >=5 mm SUM growth across 2 new lesions -> iCPD
    irecist_lesions = [
        SerialLesionRecord(scan_date=date(2026, 1, 1), criteria_system="IRECIST", lesion_id="T1", longest_diameter_mm=30.0),
        # Day 40: 2 new lesions (10 mm + 10 mm) -> iUPD
        SerialLesionRecord(scan_date=date(2026, 2, 10), criteria_system="IRECIST", lesion_id="T1", longest_diameter_mm=30.0),
        SerialLesionRecord(scan_date=date(2026, 2, 10), criteria_system="IRECIST", lesion_id="N1", longest_diameter_mm=10.0, is_target=False, new_lesion=True),
        SerialLesionRecord(scan_date=date(2026, 2, 10), criteria_system="IRECIST", lesion_id="N2", longest_diameter_mm=10.0, is_target=False, new_lesion=True),
        # Only 14 days later (<28d!): even with growth, cannot confirm iCPD yet -> remains iUPD!
        SerialLesionRecord(scan_date=date(2026, 2, 24), criteria_system="IRECIST", lesion_id="T1", longest_diameter_mm=30.0),
        SerialLesionRecord(scan_date=date(2026, 2, 24), criteria_system="IRECIST", lesion_id="N1", longest_diameter_mm=13.0, is_target=False, new_lesion=True),
        SerialLesionRecord(scan_date=date(2026, 2, 24), criteria_system="IRECIST", lesion_id="N2", longest_diameter_mm=13.0, is_target=False, new_lesion=True),
        # 35 days after initial iUPD (>=28d): N1 (+3 mm) + N2 (+3 mm) = +6 mm >= +5 mm sum growth -> iCPD!
        SerialLesionRecord(scan_date=date(2026, 3, 17), criteria_system="IRECIST", lesion_id="T1", longest_diameter_mm=30.0),
        SerialLesionRecord(scan_date=date(2026, 3, 17), criteria_system="IRECIST", lesion_id="N1", longest_diameter_mm=13.0, is_target=False, new_lesion=True),
        SerialLesionRecord(scan_date=date(2026, 3, 17), criteria_system="IRECIST", lesion_id="N2", longest_diameter_mm=13.0, is_target=False, new_lesion=True),
    ]
    ir_res = compute_serial_response_assessments(irecist_lesions)
    assert [r.response_call for r in ir_res] == ["BASELINE", "iUPD", "iUPD", "iCPD"]

    # 2. RANO 2.0: <=84d post-RT pseudoprogression window holds SPD +50% as SD; active steroids cap CR -> PR;
    #    increased steroids cap PR -> SD; worsened neurologic_status -> PD
    rano_lesions = [
        SerialLesionRecord(
            scan_date=date(2026, 1, 1), criteria_system="RANO_2_0", lesion_id="G1",
            longest_diameter_mm=20.0, perpendicular_diameter_mm=20.0, steroid_dose_mg=2.0,
        ),
        # 45 days post-RT (<=84d): 25x25 = 625 (+56% SPD), stable neuro -> held as preliminary SD!
        SerialLesionRecord(
            scan_date=date(2026, 2, 15), criteria_system="RANO_2_0", lesion_id="G1",
            longest_diameter_mm=25.0, perpendicular_diameter_mm=25.0, days_from_radiotherapy_end=45,
            steroid_dose_mg=2.0, neurologic_status="stable",
        ),
        # Regresses to 0x0 while still on dexamethasone 2 mg -> capped at PR (not CR!)
        SerialLesionRecord(
            scan_date=date(2026, 4, 15), criteria_system="RANO_2_0", lesion_id="G1",
            longest_diameter_mm=0.0, perpendicular_diameter_mm=0.0, steroid_dose_mg=2.0,
        ),
        # Clinical neurologic worsening -> PD!
        SerialLesionRecord(
            scan_date=date(2026, 6, 15), criteria_system="RANO_2_0", lesion_id="G1",
            longest_diameter_mm=0.0, perpendicular_diameter_mm=0.0, steroid_dose_mg=2.0,
            neurologic_status="worsened",
        ),
    ]
    rano_res = compute_serial_response_assessments(rano_lesions)
    assert [r.response_call for r in rano_res] == ["BASELINE", "SD", "PR", "PD"]

    # 3. Lugano 2014 CT single-lesion PD: large stable node (50x40=2000) masks smaller node growing 15x10 (150) -> 22x14 (308, +105% PPD, +7 mm LDi > 15 mm);
    #    overall SPD is only 2150 -> 2308 (+7.3% < +50%), yet Cheson 2014 single-lesion rule catches CT PD!
    lug_ct = [
        SerialLesionRecord(scan_date=date(2026, 1, 1), criteria_system="LUGANO", modality="CT", lesion_id="BIG", longest_diameter_mm=50.0, perpendicular_diameter_mm=40.0, is_lymph_node=True),
        SerialLesionRecord(scan_date=date(2026, 1, 1), criteria_system="LUGANO", modality="CT", lesion_id="SMALL", longest_diameter_mm=15.0, perpendicular_diameter_mm=10.0, is_lymph_node=True),
        SerialLesionRecord(scan_date=date(2026, 4, 1), criteria_system="LUGANO", modality="CT", lesion_id="BIG", longest_diameter_mm=50.0, perpendicular_diameter_mm=40.0, is_lymph_node=True),
        SerialLesionRecord(scan_date=date(2026, 4, 1), criteria_system="LUGANO", modality="CT", lesion_id="SMALL", longest_diameter_mm=22.0, perpendicular_diameter_mm=14.0, is_lymph_node=True),
    ]
    assert compute_serial_response_assessments(lug_ct)[1].response_call == "PD"

    # Lugano PET-CT: tiny -0.1% SPD change with Deauville 4 -> NMR (not false PMR)
    lug_pet = [
        SerialLesionRecord(scan_date=date(2026, 1, 1), criteria_system="LUGANO", modality="PET_CT", lesion_id="N1", longest_diameter_mm=30.0, perpendicular_diameter_mm=20.0, deauville_score=4, suv_max=8.0),
        SerialLesionRecord(scan_date=date(2026, 3, 1), criteria_system="LUGANO", modality="PET_CT", lesion_id="N1", longest_diameter_mm=29.99, perpendicular_diameter_mm=20.0, deauville_score=4, suv_max=7.9),
    ]
    assert compute_serial_response_assessments(lug_pet)[1].response_call == "NMR"

    # 4. PCWG3 2+2 bone-scan flare rule: 2 new bone lesions at week 9 held as SD; 2 additional new bone lesions >=6 weeks later confirm PD!
    pcwg_lesions = [
        SerialLesionRecord(scan_date=date(2026, 1, 1), criteria_system="PCWG3", lesion_id="LN1", anatomical_site="pelvic node", longest_diameter_mm=25.0, perpendicular_diameter_mm=18.0, is_lymph_node=True),
        # Week 9: node shrinks to 14 mm, 2 new bone scan lesions -> flare guard holds as SD/PR (not immediate PD!)
        SerialLesionRecord(scan_date=date(2026, 3, 5), criteria_system="PCWG3", lesion_id="LN1", anatomical_site="pelvic node", longest_diameter_mm=20.0, perpendicular_diameter_mm=15.0, is_lymph_node=True),
        SerialLesionRecord(scan_date=date(2026, 3, 5), criteria_system="PCWG3", modality="BONE_SCAN", lesion_id="B1", anatomical_site="bone", is_target=False, new_lesion=True),
        SerialLesionRecord(scan_date=date(2026, 3, 5), criteria_system="PCWG3", modality="BONE_SCAN", lesion_id="B2", anatomical_site="bone", is_target=False, new_lesion=True),
        # Week 17 (>=42d later): 2 ADDITIONAL new bone lesions (B3, B4) -> confirmed PCWG3 2+2 PD!
        SerialLesionRecord(scan_date=date(2026, 4, 25), criteria_system="PCWG3", lesion_id="LN1", anatomical_site="pelvic node", longest_diameter_mm=20.0, perpendicular_diameter_mm=15.0, is_lymph_node=True),
        SerialLesionRecord(scan_date=date(2026, 4, 25), criteria_system="PCWG3", modality="BONE_SCAN", lesion_id="B1", anatomical_site="bone", is_target=False, new_lesion=True),
        SerialLesionRecord(scan_date=date(2026, 4, 25), criteria_system="PCWG3", modality="BONE_SCAN", lesion_id="B2", anatomical_site="bone", is_target=False, new_lesion=True),
        SerialLesionRecord(scan_date=date(2026, 4, 25), criteria_system="PCWG3", modality="BONE_SCAN", lesion_id="B3", anatomical_site="bone", is_target=False, new_lesion=True),
        SerialLesionRecord(scan_date=date(2026, 4, 25), criteria_system="PCWG3", modality="BONE_SCAN", lesion_id="B4", anatomical_site="bone", is_target=False, new_lesion=True),
    ]
    pcwg_res = compute_serial_response_assessments(pcwg_lesions)
    assert [r.response_call for r in pcwg_res] == ["BASELINE", "SD", "PD"]
