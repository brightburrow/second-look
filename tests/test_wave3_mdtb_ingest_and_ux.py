"""Comprehensive offline (NO_NETWORK=1) Wave 3B end-to-end MDTB integration test suite.

Covers all Wave 3B-Pipeline Integration requirements:
  1. Real-world multi-format folder ingest (C-CDA XML + DOCX + multi-tab XLSX +
     metadata-only DICOM headers + commercial-style NGS PDF) -> Stage 1 ingestion
     summary / `state/runtime_context.json` / `drafts/patient_fact_sheet.json` ->
     Stage 2A/2B MDTB `CaseLedger` population (12 optional `PatientSafetyProfile`
     fields without fabrication, `pathology_specimens`, `prior_radiation_courses`,
     `lesion_measurements`, deterministically computed `response_assessments`,
     `pan_tumor_biomarker_audit`, non-directive `workup_completeness_gaps`, and
     enriched `VerifiedVariant` VAF/CHIP/germline fields) -> 7-domain Stage 4 &
     Stage 6C wiring -> Stage 5B/6C/7 Master Swimmer Plot (`figures/swimmer_timeline.png`)
     tracking, visual audit staging, and Stage 7 sealed `SHA256SUMS.txt` -> zero PHI/leaks.
  2. Stage 6B clean-room response-criteria drift fail-closed rejection:
     - RECIST 1.1 `> 0.1%` SLD / `% change` drift injected via `offline_bundle`
     - RANO 2.0 categorical `response_call` mismatch preserved from prebuilt `CaseLedger`
  3. Stage 3A `VerifiedVariant` enrichment (`civic_assertion_ids`, `amp_asco_cap_tier`,
     `oncokb_level`, plus mandatory OncoKB attribution) via offline `httpx.MockTransport`.
  4. `resume=True` runtime context round-trip fidelity for all 15 Wave 3A fields +
     minimal legacy 5-domain fixture backwards compatibility (zero fabrication).
  5. Zero-leak static hygiene scan across all Wave 3B-Pipeline owned files.

100% offline (`NO_NETWORK=1`), zero new mandatory dependencies, zero live network/LLM calls.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import struct
from typing import Any
import zipfile

import httpx
import pytest

from patient_harness.bio_apis.live_fetcher import LiveBioEvidenceFetcher
from patient_harness.builders.render_deliverables import verify_sha256sums
from patient_harness.core.credentials import CredentialStore
from patient_harness.core.log_redactor import (
    clear_runtime_secrets,
    scan_text_for_leaks,
)
from patient_harness.ideation.divergent_engine import ALL_7_CLINICAL_COVERAGE_DOMAINS
from patient_harness.models.base import (
    ModelFamily,
    ModelRequest,
    ModelResponse,
    TokenUsage,
)
from patient_harness.models.router import ModelRouter
from patient_harness.pipeline import (
    _PipelineRuntimeContext,
    _checkpoint_runtime_context,
    _restore_runtime_context,
    _run_default_stage3a_grounding,
    run_pipeline,
)
from patient_harness.schemas.contracts import (
    ONCOKB_TERMS_URL,
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    ClinicalCoverageDomain,
    ClinicalFindingRecord,
    CoverageManifest,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    LabDraw,
    LabSeriesAudit,
    LabWindowStats,
    MedicationTimelineEntry,
    PatientSafetyProfile,
    RadiationCourseRecord,
    ResponseAssessmentRecord,
    SentenceRef,
    SerialLesionRecord,
    TriageDecision,
    VerifiedVariant,
)
from patient_harness.verifiers.blind_critic import REQUIRED_CRITIC_CHECKS
from patient_harness.verifiers.preflight_gate import (
    _DIRECTIVE_PATTERNS,
    _is_negated_or_safe_directive_context,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_YAML = REPO_ROOT / "config" / "models.yaml"
CASE_YAML = REPO_ROOT / "config" / "oncology_multiomic.yaml"


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("NO_NETWORK", "1")
    clear_runtime_secrets()
    yield
    clear_runtime_secrets()


# ---------------------------------------------------------------------------
# Offline synthetic fixture builders (stdlib + pymupdf only)
# ---------------------------------------------------------------------------


def _assert_non_directive(text: str) -> None:
    for rule_name, rx in _DIRECTIVE_PATTERNS:
        for match in rx.finditer(text):
            assert _is_negated_or_safe_directive_context(
                text, match.start(), match.end(), rule_name
            ), (
                f"Directive leak ({rule_name}) matched {match.group(0)!r} in: "
                f"{text[max(0, match.start() - 60) : match.end() + 60]!r}"
            )


def _write_pdf(path: Path, page_texts: list[str]) -> Path:
    try:
        import pymupdf as pdf_mod  # type: ignore[import-untyped]
    except ImportError:
        import fitz as pdf_mod  # type: ignore[import-untyped]

    doc = pdf_mod.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((36, 72), text, fontsize=9)
    doc.save(path)
    doc.close()
    return path


def _make_wave3_ccda_xml() -> str:
    """Realistic C-CDA XML with synthetic PHI in <recordTarget> + problems/meds/allergies/labs/vitals/notes."""
    return """<?xml version="1.0" encoding="UTF-8"?>
<ClinicalDocument xmlns="urn:hl7-org:v3" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <code code="34133-9" codeSystem="2.16.840.1.113883.6.1" displayName="Summarization of Episode Note"/>
  <title>MyChart Oncology Summary of Care</title>
  <effectiveTime value="20260615103000-0500"/>
  <recordTarget>
    <patientRole>
      <id root="2.16.840.1.113883.19.5" extension="MRN-SYNTH-998877"/>
      <addr><streetAddressLine>999 Private Street</streetAddressLine></addr>
      <telecom value="tel:+1-555-019-9999"/>
      <patient>
        <name><given>SyntheticPhiFirst</given><family>SyntheticPhiLast</family></name>
        <birthTime value="19640519"/>
      </patient>
    </patientRole>
  </recordTarget>
  <component>
    <structuredBody>
      <component>
        <section>
          <code code="11450-4" codeSystem="2.16.840.1.113883.6.1" displayName="Problem List"/>
          <title>Problems</title>
          <text><table><tr><td ID="prob_ref_1">Metastatic pancreatic ductal adenocarcinoma, stage IV</td></tr></table></text>
          <entry>
            <act classCode="ACT" moodCode="EVN">
              <statusCode code="active"/>
              <entryRelationship typeCode="SUBJ">
                <observation classCode="OBS" moodCode="EVN">
                  <code code="55607006" displayName="Problem"/>
                  <statusCode code="completed"/>
                  <effectiveTime><low value="20251102"/></effectiveTime>
                  <value xsi:type="CD" code="372142002" codeSystem="2.16.840.1.113883.6.96">
                    <originalText><reference value="#prob_ref_1"/></originalText>
                  </value>
                  <entryRelationship typeCode="REFR">
                    <observation classCode="OBS" moodCode="EVN">
                      <code code="33999-4" displayName="Status"/>
                      <value xsi:type="CD" displayName="Active"/>
                    </observation>
                  </entryRelationship>
                </observation>
              </entryRelationship>
            </act>
          </entry>
        </section>
      </component>

      <component>
        <section>
          <code code="10160-0" codeSystem="2.16.840.1.113883.6.1" displayName="History of Medication Use"/>
          <title>Medications</title>
          <text>
            <list>
              <item><content ID="med_ref_1">Olaparib 300 mg oral tablet</content></item>
              <item><content ID="med_sig_1">Take 300 mg by mouth twice daily</content></item>
              <item><content ID="med_ref_2">Rituximab 375 mg/m2 intravenous solution</content></item>
            </list>
          </text>
          <entry>
            <substanceAdministration classCode="SBADM" moodCode="EVN">
              <text><reference value="#med_sig_1"/></text>
              <statusCode code="active"/>
              <effectiveTime xsi:type="IVL_TS"><low value="20260110"/></effectiveTime>
              <routeCode code="C38288" displayName="PO"/>
              <doseQuantity value="300" unit="mg"/>
              <consumable>
                <manufacturedProduct>
                  <manufacturedMaterial>
                    <code code="1597582" codeSystem="2.16.840.1.113883.6.88">
                      <originalText><reference value="#med_ref_1"/></originalText>
                    </code>
                  </manufacturedMaterial>
                </manufacturedProduct>
              </consumable>
            </substanceAdministration>
          </entry>
          <entry>
            <substanceAdministration classCode="SBADM" moodCode="EVN">
              <statusCode code="active"/>
              <effectiveTime xsi:type="IVL_TS"><low value="20260301"/></effectiveTime>
              <routeCode code="C38276" displayName="IV"/>
              <doseQuantity value="375" unit="mg/m2"/>
              <consumable>
                <manufacturedProduct>
                  <manufacturedMaterial>
                    <code code="121191" codeSystem="2.16.840.1.113883.6.88">
                      <originalText><reference value="#med_ref_2"/></originalText>
                    </code>
                  </manufacturedMaterial>
                </manufacturedProduct>
              </consumable>
            </substanceAdministration>
          </entry>
          <entry>
            <substanceAdministration classCode="SBADM" moodCode="EVN" negationInd="true">
              <statusCode code="completed"/>
              <consumable>
                <manufacturedProduct>
                  <manufacturedMaterial>
                    <code displayName="Warfarin"/>
                  </manufacturedMaterial>
                </manufacturedProduct>
              </consumable>
            </substanceAdministration>
          </entry>
        </section>
      </component>

      <component>
        <section>
          <code code="48765-2" codeSystem="2.16.840.1.113883.6.1" displayName="Allergies and Adverse Reactions"/>
          <title>Allergies</title>
          <entry>
            <act classCode="ACT" moodCode="EVN">
              <entryRelationship typeCode="SUBJ">
                <observation classCode="OBS" moodCode="EVN">
                  <statusCode code="active"/>
                  <effectiveTime><low value="20240201"/></effectiveTime>
                  <participant typeCode="CSM">
                    <participantRole classCode="MANU">
                      <playingEntity classCode="MMAT">
                        <code code="7980" displayName="Penicillin G"/>
                      </playingEntity>
                    </participantRole>
                  </participant>
                  <entryRelationship typeCode="MFST">
                    <observation classCode="OBS" moodCode="EVN">
                      <value xsi:type="CD" displayName="Anaphylaxis"/>
                    </observation>
                  </entryRelationship>
                </observation>
              </entryRelationship>
            </act>
          </entry>
          <entry>
            <act classCode="ACT" moodCode="EVN">
              <entryRelationship typeCode="SUBJ">
                <observation classCode="OBS" moodCode="EVN" negationInd="true">
                  <statusCode code="completed"/>
                  <participant typeCode="CSM">
                    <participantRole classCode="MANU">
                      <playingEntity classCode="MMAT">
                        <code displayName="Latex"/>
                      </playingEntity>
                    </participantRole>
                  </participant>
                </observation>
              </entryRelationship>
            </act>
          </entry>
        </section>
      </component>

      <component>
        <section>
          <code code="30954-2" codeSystem="2.16.840.1.113883.6.1" displayName="Relevant Diagnostic Tests/Laboratory Data"/>
          <title>Results</title>
          <entry>
            <organizer classCode="BATTERY" moodCode="EVN">
              <effectiveTime value="20260610081500-0500"/>
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="1742-6" codeSystem="2.16.840.1.113883.6.1" displayName="ALT (SGPT)"/>
                  <effectiveTime value="20260610"/>
                  <value xsi:type="PQ" value="148" unit="U/L"/>
                  <interpretationCode code="H" displayName="High"/>
                  <referenceRange><observationRange><value xsi:type="IVL_PQ"><low value="7" unit="U/L"/><high value="40" unit="U/L"/></value></observationRange></referenceRange>
                </observation>
              </component>
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="1920-8" codeSystem="2.16.840.1.113883.6.1" displayName="AST (SGOT)"/>
                  <effectiveTime value="20260610"/>
                  <value xsi:type="PQ" value="62" unit="U/L"/>
                  <interpretationCode code="H" displayName="High"/>
                  <referenceRange><observationRange><value xsi:type="IVL_PQ"><low value="10" unit="U/L"/><high value="40" unit="U/L"/></value></observationRange></referenceRange>
                </observation>
              </component>
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="2160-0" codeSystem="2.16.840.1.113883.6.1" displayName="Creatinine, Serum"/>
                  <effectiveTime value="20260610"/>
                  <value xsi:type="PQ" value="1.15" unit="mg/dL"/>
                  <interpretationCode code="N" displayName="Normal"/>
                  <referenceRange><observationRange><text>0.60 - 1.20 mg/dL</text></observationRange></referenceRange>
                </observation>
              </component>
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="718-7" displayName="Hemoglobin"/>
                  <effectiveTime value="20260610"/>
                  <value xsi:type="PQ" value="9.4" unit="g/dL"/>
                  <interpretationCode code="L" displayName="Low"/>
                  <referenceRange><observationRange><value xsi:type="IVL_PQ"><low value="11.5"/><high value="15.5"/></value></observationRange></referenceRange>
                </observation>
              </component>
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="1975-2" displayName="Total Bilirubin"/>
                  <effectiveTime value="20260610"/>
                  <value xsi:type="PQ" value="1.8" unit="mg/dL"/>
                  <interpretationCode code="H" displayName="High"/>
                  <referenceRange><observationRange><value xsi:type="IVL_PQ"><low value="0.2"/><high value="1.2"/></value></observationRange></referenceRange>
                </observation>
              </component>
            </organizer>
          </entry>
        </section>
      </component>

      <component>
        <section>
          <code code="47519-4" codeSystem="2.16.840.1.113883.6.1" displayName="History of Procedures"/>
          <title>Procedures</title>
          <entry>
            <procedure classCode="PROC" moodCode="EVN">
              <code code="80146002" displayName="Core needle biopsy of liver"/>
              <statusCode code="completed"/>
              <effectiveTime value="20251105"/>
              <targetSiteCode displayName="Right hepatic lobe"/>
            </procedure>
          </entry>
        </section>
      </component>

      <component>
        <section>
          <code code="8716-3" codeSystem="2.16.840.1.113883.6.1" displayName="Vital Signs"/>
          <title>Vital Signs</title>
          <entry>
            <organizer classCode="CLUSTER" moodCode="EVN">
              <effectiveTime value="20260612"/>
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="8302-2" displayName="Body height"/>
                  <value xsi:type="PQ" value="68" unit="[in_i]"/>
                </observation>
              </component>
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="29463-7" displayName="Body weight"/>
                  <value xsi:type="PQ" value="165" unit="[lb_av]"/>
                </observation>
              </component>
            </organizer>
          </entry>
        </section>
      </component>

      <component>
        <section>
          <code code="11506-3" codeSystem="2.16.840.1.113883.6.1" displayName="Progress Note"/>
          <title>Oncology Progress Note</title>
          <text>
            <paragraph>Patient tolerating maintenance therapy with mild fatigue; ECOG PS 1 documented on clinic exam.</paragraph>
            <paragraph>Plan for oncology review of liver panel trend and serial restaging scans.</paragraph>
          </text>
        </section>
      </component>
    </structuredBody>
  </component>
</ClinicalDocument>
"""


def _write_docx(path: Path, paragraphs: list[str]) -> Path:
    body_xml = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body_xml}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types/>')
        zf.writestr("word/document.xml", doc_xml)
    return path


def _write_multitab_xlsx(path: Path) -> Path:
    workbook_xml = """<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Lab_Trends" sheetId="1" r:id="rId1"/>
    <sheet name="Medications" sheetId="2" r:id="rId2"/>
  </sheets>
</workbook>"""
    rels_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
</Relationships>"""
    shared_strings_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="10" uniqueCount="10">
  <si><t>date</t></si>
  <si><t>test_name</t></si>
  <si><t>value</t></si>
  <si><t>unit</t></si>
  <si><t>flag</t></si>
  <si><t>Platelets</t></si>
  <si><t>K/uL</t></si>
  <si><t>medication</t></si>
  <si><t>dose</t></si>
  <si><t>status</t></si>
</sst>"""
    sheet1_xml = """<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1">
      <c r="A1" t="s"><v>0</v></c>
      <c r="B1" t="s"><v>1</v></c>
      <c r="C1" t="s"><v>2</v></c>
      <c r="D1" t="s"><v>3</v></c>
      <c r="E1" t="s"><v>4</v></c>
    </row>
    <row r="2">
      <c r="A2" t="inlineStr"><is><t>2026-05-01</t></is></c>
      <c r="B2" t="s"><v>5</v></c>
      <c r="C2"><v>142</v></c>
      <c r="D2" t="s"><v>6</v></c>
    </row>
  </sheetData>
</worksheet>"""
    sheet2_xml = """<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1">
      <c r="A1" t="s"><v>7</v></c>
      <c r="B1" t="s"><v>8</v></c>
      <c r="C1" t="s"><v>9</v></c>
    </row>
    <row r="2">
      <c r="A2" t="inlineStr"><is><t>Pembrolizumab</t></is></c>
      <c r="B2" t="inlineStr"><is><t>200 mg IV q3w</t></is></c>
      <c r="C2" t="inlineStr"><is><t>ACTIVE</t></is></c>
    </row>
  </sheetData>
</worksheet>"""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/sharedStrings.xml", shared_strings_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1_xml)
        zf.writestr("xl/worksheets/sheet2.xml", sheet2_xml)
    return path


def _dcm_elem_explicit(group: int, element: int, vr: str, val: bytes) -> bytes:
    if len(val) % 2 == 1:
        pad = b"\x00" if vr in {"UI", "OB", "OW", "UN"} else b" "
        val = val + pad
    if vr in {"OB", "OD", "OF", "OL", "OV", "OW", "SQ", "SV", "UC", "UN", "UR", "UT", "UV"}:
        return struct.pack("<HH", group, element) + vr.encode("ascii") + b"\x00\x00" + struct.pack("<I", len(val)) + val
    return struct.pack("<HH", group, element) + vr.encode("ascii") + struct.pack("<H", len(val)) + val


def _build_synthetic_dicom_bytes(
    *,
    study_date: str,
    slice_thickness: str,
    contrast_agent: str | None,
    study_desc: str,
    series_desc: str,
) -> bytes:
    preamble = b"\x00" * 128 + b"DICM"
    meta_body = _dcm_elem_explicit(0x0002, 0x0001, "OB", b"\x00\x01")
    meta_body += _dcm_elem_explicit(0x0002, 0x0010, "UI", b"1.2.840.10008.1.2.1")
    meta_hdr = _dcm_elem_explicit(0x0002, 0x0000, "UL", struct.pack("<I", len(meta_body))) + meta_body

    ds = bytearray()
    ds.extend(_dcm_elem_explicit(0x0008, 0x0020, "DA", study_date.encode("utf-8")))
    ds.extend(_dcm_elem_explicit(0x0008, 0x0060, "CS", b"CT"))
    ds.extend(_dcm_elem_explicit(0x0008, 0x1030, "LO", study_desc.encode("utf-8")))
    ds.extend(_dcm_elem_explicit(0x0008, 0x103E, "LO", series_desc.encode("utf-8")))
    # Group 0010 PHI must NEVER be extracted or stored anywhere
    ds.extend(_dcm_elem_explicit(0x0010, 0x0010, "PN", b"DICOM^PHI^SECRET"))
    ds.extend(_dcm_elem_explicit(0x0010, 0x0020, "LO", b"MRN-DCM-777888"))
    if contrast_agent is not None:
        ds.extend(_dcm_elem_explicit(0x0018, 0x0010, "LO", contrast_agent.encode("utf-8")))
    ds.extend(_dcm_elem_explicit(0x0018, 0x0015, "CS", b"ABDOMEN"))
    ds.extend(_dcm_elem_explicit(0x0018, 0x0050, "DS", slice_thickness.encode("utf-8")))
    ds.extend(_dcm_elem_explicit(0x7FE0, 0x0010, "OW", b"PIXEL_DO_NOT_TOUCH" * 4))
    return preamble + meta_hdr + bytes(ds)


def _build_wave3_multiformat_folder(base_dir: Path) -> Path:
    folder = base_dir / "cedar-ridge-mdtb-case"
    folder.mkdir(parents=True, exist_ok=True)
    # 1. C-CDA XML
    (folder / "epic_mychart_ccd.xml").write_text(_make_wave3_ccda_xml(), encoding="utf-8")
    # 2. Word .docx consult note
    _write_docx(
        folder / "oncology_consult.docx",
        [
            "Academic Oncology Second Opinion Consultation Summary.",
            "Functional status: Karnofsky Performance Status KPS 80; baseline LVEF 62% on echocardiogram.",
            "Prior palliative thoracic spine radiotherapy completed without acute myelopathy.",
        ],
    )
    # 3. Multi-tab .xlsx tracker
    _write_multitab_xlsx(folder / "clinic_tracker.xlsx")
    # 4. Two DICOM metadata-only files with slice thickness (1.5mm vs 5.0mm) & contrast protocol mismatch
    dicom_dir = folder / "imaging_dicoms"
    dicom_dir.mkdir(exist_ok=True)
    (dicom_dir / "scan_baseline_20260115.dcm").write_bytes(
        _build_synthetic_dicom_bytes(
            study_date="20260115",
            slice_thickness="1.5",
            contrast_agent="Omnipaque 350",
            study_desc="CT ABDOMEN WITH CONTRAST",
            series_desc="AXIAL THIN 1.5MM",
        )
    )
    (dicom_dir / "scan_followup_20260420.dcm").write_bytes(
        _build_synthetic_dicom_bytes(
            study_date="20260420",
            slice_thickness="5.0",
            contrast_agent=None,
            study_desc="CT ABDOMEN WITHOUT CONTRAST",
            series_desc="AXIAL THICK 5MM NON-CONTRAST",
        )
    )
    # 5. Commercial-style NGS PDF (DNA-only, bone metastasis biopsy, HCl acid decalcification, 14% purity, TMB 12.5, MSS)
    _write_pdf(
        folder / "foundationone_cdx_report.pdf",
        [
            "FoundationOne CDx Comprehensive Genomic Profiling Report (DNA-only solid tumor panel)\n"
            "Specimen ID: F1-BONE-2025-01 | Specimen Site: Thoracic vertebral bone metastasis biopsy\n"
            "Collection Date: 2025-11-20 | Fixation: FFPE with HCl acid decalcification\n"
            "Tumor Purity: 14% (low cellularity warning) | Assay Type: Tissue DNA-only (no RNA fusion sequencing)\n"
            "Biomarker Findings:\n"
            "Tumor Mutational Burden (TMB): 12.5 Muts/Mb (TMB-High)\n"
            "Microsatellite status: MS-Stable (MSS)\n"
            "Genomic Findings:\n"
            "BRAF V600E (c.1799T>A) — VAF 36%\n"
        ],
    )
    # 6. Patient question
    (folder / "question.txt").write_text(
        "What biomarker gaps, serial scan caveats, and trial or treatment options should I review with my oncology team?",
        encoding="utf-8",
    )
    return folder


class _Wave3RecordingAdapter:
    """Offline mock adapter recording Stage 4 prompts and Stage 6C staged files/fact sheets."""

    def __init__(
        self,
        *,
        stage4_response: dict[str, Any],
        stage6c_response: dict[str, Any],
        adapter_name: str = "agy_cli",
    ) -> None:
        self.adapter_name = adapter_name
        self.supported_families = (ModelFamily.GEMINI, ModelFamily.CLAUDE, ModelFamily.KIMI, ModelFamily.OPENAI)
        self._stage4_response = stage4_response
        self._stage6c_response = stage6c_response
        self.requests: list[ModelRequest] = []
        self.stage4_prompts: list[str] = []
        self.stage6c_staged_rel_paths: list[list[str]] = []
        self.stage6c_fact_sheets: list[dict[str, Any]] = []

    def invoke(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        stage_low = (request.stage or "").lower()
        if "stage6c" in stage_low or "critic" in stage_low:
            rel_paths: list[str] = []
            for p in request.scoped_ro_files:
                pp = Path(p)
                if pp.parent.name == "figures":
                    rel_paths.append(f"figures/{pp.name}")
                else:
                    rel_paths.append(pp.name)
                if pp.name == "patient_fact_sheet.json" and pp.is_file():
                    self.stage6c_fact_sheets.append(json.loads(pp.read_text(encoding="utf-8")))
            self.stage6c_staged_rel_paths.append(rel_paths)
            payload = self._stage6c_response
        else:
            self.stage4_prompts.append(f"{request.system_prompt or ''}\n{request.prompt}")
            payload = self._stage4_response

        return ModelResponse(
            text=json.dumps(payload),
            structured_output=payload,
            model_family=ModelFamily.GEMINI,
            model_slug=request.model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=TokenUsage(input_tokens=300, output_tokens=150, total_tokens=450, num_turns=1),
        )


def _pass_7check_critic_payload() -> dict[str, Any]:
    return {
        "verdict": "PASS",
        "checklist_scores": {chk: "PASS" for chk in REQUIRED_CRITIC_CHECKS},
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "visual_audit_notes": "Verified Master Swimmer Plot and clinical brief PDF cleanly rendered.",
        "defects": [],
        "coverage_gaps": [],
        "summary": "All 7 NCI-CCC clinical verification checks passed cleanly.",
    }


def _stage4_7domain_payload(doc_id: str) -> dict[str, Any]:
    return {
        "proposals": [
            {
                "entity_name": "mdtb_biomarker_and_response_review",
                "title": "Review biomarker testing completeness and serial imaging comparability with oncology team",
                "summary": (
                    "Discuss serial imaging comparability across scan protocols, RNA fusion testing for tissue gaps, "
                    "and multidisciplinary review of prior thoracic spine radiotherapy and supportive care."
                ),
                "stance": "stay_the_course",
                "coverage_domain": ClinicalCoverageDomain.DOMAIN4_BIOMARKER_TRIAL_READINESS.value,
                "proposal_action_type": "stay_the_course",
                "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "caveat_number_one": "Discuss diagnostic confirmation and organ-function monitoring with the treating oncologist.",
                "sentence_refs": [{"doc_id": doc_id, "sentence_ids": [1]}],
            }
        ],
        "artifact_and_trap_veto_list": [],
        "ruled_out": [],
        "domain_coverage": {
            ClinicalCoverageDomain.DOMAIN1_IMAGING_RESPONSE.value: "Serial RECIST 1.1 response trajectory and DICOM slice/contrast mismatch flagged for radiology review.",
            ClinicalCoverageDomain.DOMAIN2_PATHOLOGY_CLASSIFIER.value: "Acid-decalcified low-purity bone specimen caveats highlighted for pathology confirmation.",
            ClinicalCoverageDomain.DOMAIN3_ACTIVE_TREATMENT_SAFETY.value: "Active systemic therapies, hepatic profile, and baseline LVEF reviewed.",
            ClinicalCoverageDomain.DOMAIN4_BIOMARKER_TRIAL_READINESS.value: {
                "status": "PROPOSAL_EMITTED",
                "proposal_ids": ["p1"],
            },
            ClinicalCoverageDomain.DOMAIN5_GERMLINE_PGX_MED_SAFETY.value: "Tumor-only truncating BRCA2 germline referral discussion and HBV screening gap noted.",
            ClinicalCoverageDomain.DOMAIN6_LOCOREGIONAL_STAGING_MDTB.value: "Prior palliative thoracic spine RT course documented for re-irradiation safety review.",
            ClinicalCoverageDomain.DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE.value: "ECOG 1 / KPS 80 functional status and fatigue supportive care noted.",
        },
        "stay_the_course_rationale": "Coordinate multidisciplinary tumor board review of imaging comparability, RNA fusion gap, and supportive care.",
    }


def _make_router_with_adapter(adapter: _Wave3RecordingAdapter) -> ModelRouter:
    return ModelRouter.from_yaml(
        MODELS_YAML,
        adapters={
            "agy_cli": adapter,
            "kimi_code_cli": adapter,
            "anthropic_direct": adapter,
            "gemini_direct": adapter,
            "openai_direct": adapter,
        },
    )


def _sample_recist_lesions() -> list[dict[str, Any]]:
    """3-scan RECIST 1.1 trajectory: Baseline SLD=50mm -> PR SLD=30mm (-40.0%) -> PD SLD=40mm (+33.33% vs nadir)."""
    return [
        {
            "scan_date": "2026-01-15",
            "modality": "CT",
            "lesion_id": "TL-1",
            "anatomical_site": "Liver segment VI",
            "is_target": True,
            "longest_diameter_mm": 30.0,
            "criteria_system": "RECIST_1_1",
        },
        {
            "scan_date": "2026-01-15",
            "modality": "CT",
            "lesion_id": "TL-2",
            "anatomical_site": "Lung right lower lobe",
            "is_target": True,
            "longest_diameter_mm": 20.0,
            "criteria_system": "RECIST_1_1",
        },
        {
            "scan_date": "2026-03-15",
            "modality": "CT",
            "lesion_id": "TL-1",
            "anatomical_site": "Liver segment VI",
            "is_target": True,
            "longest_diameter_mm": 18.0,
            "criteria_system": "RECIST_1_1",
        },
        {
            "scan_date": "2026-03-15",
            "modality": "CT",
            "lesion_id": "TL-2",
            "anatomical_site": "Lung right lower lobe",
            "is_target": True,
            "longest_diameter_mm": 12.0,
            "criteria_system": "RECIST_1_1",
        },
        {
            "scan_date": "2026-06-10",
            "modality": "CT",
            "lesion_id": "TL-1",
            "anatomical_site": "Liver segment VI",
            "is_target": True,
            "longest_diameter_mm": 24.0,
            "criteria_system": "RECIST_1_1",
        },
        {
            "scan_date": "2026-06-10",
            "modality": "CT",
            "lesion_id": "TL-2",
            "anatomical_site": "Lung right lower lobe",
            "is_target": True,
            "longest_diameter_mm": 16.0,
            "criteria_system": "RECIST_1_1",
        },
    ]


# ---------------------------------------------------------------------------
# 1. Full Real-World Multi-Format Folder -> Stages 0..7 Sealed E2E Test
# ---------------------------------------------------------------------------


def test_wave3_end_to_end_multiformat_folder_to_sealed_deliverables(tmp_path: Path) -> None:
    """Full offline Wave 3 pipeline run: C-CDA/DOCX/XLSX/DICOM/NGS-PDF -> Stage 2A/2B MDTB -> 7-domain Stage 4/6C -> Swimmer Plot -> Stage 7 seal."""
    folder = _build_wave3_multiformat_folder(tmp_path / "inputs")
    runs_dir = tmp_path / "runs"

    bundle: dict[str, Any] = {
        "enable_live_ideation": True,
        "patient_demographics": {
            "age_years": 62,
            "sex": "female",
            "fertility_preservation_relevant": False,
            "family_cancer_history_summary": "Mother diagnosed with breast cancer at age 58.",
        },
        "prior_radiation_courses": [
            {
                "course_id": "RT-1",
                "target_site": "Thoracic spine T8-T10",
                "intent": "PALLIATIVE",
                "modality": "SBRT",
                "total_dose_gy": 30.0,
                "fractions": 10,
                "dose_per_fraction_gy": 3.0,
                "start_date": "2025-12-01",
                "end_date": "2025-12-12",
                "prior_oar_constraints_notes": "Spinal cord max dose respected",
            }
        ],
        "lesion_measurements": _sample_recist_lesions(),
        "variants": [
            {
                "gene": "BRAF",
                "hgvs_c": "c.1799T>A",
                "hgvs_p": "p.Val600Glu",
                "grch38_coord": "chr7:140753336:A>T",
                "ref_base_verified": True,
                "origin": "somatic",
                "caller_filter": "PASS",
                "vaf_tumor": 0.36,
                "vaf": 0.36,
                "assay_type": "tumor_only",
                "source_type": "tissue",
            },
            {
                "gene": "BRCA2",
                "hgvs_c": "c.5946delT",
                "hgvs_p": "p.Ser1982Argfs*22",
                "grch38_coord": "chr13:32340300:GT>G",
                "ref_base_verified": True,
                "origin": "somatic",
                "caller_filter": "PASS",
                "consequence": "frameshift_variant",
                "vaf_tumor": 0.48,
                "vaf": 0.48,
                "assay_type": "tumor_only",
                "source_type": "tissue",
            },
            {
                "gene": "DNMT3A",
                "hgvs_c": "c.2645G>A",
                "hgvs_p": "p.Arg882His",
                "grch38_coord": "chr2:25234373:C>T",
                "ref_base_verified": True,
                "origin": "somatic",
                "caller_filter": "PASS",
                "vaf_tumor": 0.04,
                "vaf": 0.04,
                "assay_type": "ctdna",
                "source_type": "ctDNA_liquid",
            },
        ],
    }

    bundle_path = tmp_path / "mdtb_offline_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

    # First resolve a deterministic doc_id from the folder's DOCX note ("oncology_consult_docx")
    adapter = _Wave3RecordingAdapter(
        stage4_response=_stage4_7domain_payload(doc_id="oncology_consult_docx"),
        stage6c_response=_pass_7check_critic_payload(),
    )
    router = _make_router_with_adapter(adapter)

    res = run_pipeline(
        CASE_YAML,
        models_config_path=MODELS_YAML,
        runs_dir=runs_dir,
        case_id_override="cedar-ridge-mdtb-case",
        policy_mode_override=CasePolicyMode.PRIVATE_CASE,
        input_source=folder,
        offline_bundle_path=bundle_path,
        router=router,
        single_model=True,
        live_bio_pull=False,
    )

    assert res.status == "COMPLETED", f"Pipeline failed: {res.error_message}"
    assert res.preflight_passed is True
    assert res.cleanroom_max_rel_diff is not None and res.cleanroom_max_rel_diff <= 0.001
    assert res.blind_critic_verdict == "PASS"
    assert res.final_dir is not None

    run_dir = Path(res.run_dir)
    draft_dir = Path(res.draft_dir)
    final_dir = Path(res.final_dir)

    # 1. Stage 1 Wave 3A counts & metadata across ingestion_summary, runtime_context.json, patient_fact_sheet.json
    ing = res.ingestion_summary
    assert ing["ccda_files_parsed"] == 1
    assert ing["docx_files_parsed"] == 1
    assert ing["xlsx_files_parsed"] == 1
    assert ing["dicom_headers_parsed"] == 2
    assert ing["ngs_pdf_metadata_extracted"] >= 1
    assert len(ing["imaging_timeline"]) == 2
    assert len(ing["imaging_comparability_hints"]) >= 2
    assert len(ing["ngs_pdf_metadata"]) >= 1
    assert ing["vitals_summary"]["height_cm"] == pytest.approx(172.72, abs=0.2)
    assert ing["vitals_summary"]["weight_kg"] == pytest.approx(74.84, abs=0.2)

    runtime_ctx_json = json.loads((run_dir / "state" / "runtime_context.json").read_text(encoding="utf-8"))
    for key in (
        "ccda_files_parsed",
        "docx_files_parsed",
        "xlsx_files_parsed",
        "dicom_headers_parsed",
        "ngs_pdf_metadata_extracted",
        "imaging_timeline",
        "imaging_comparability_hints",
        "ngs_pdf_metadata",
        "vitals_summary",
    ):
        assert key in runtime_ctx_json
    assert runtime_ctx_json["dicom_headers_parsed"] == 2
    assert len(runtime_ctx_json["imaging_comparability_hints"]) >= 2

    fact_sheet = json.loads((draft_dir / "patient_fact_sheet.json").read_text(encoding="utf-8"))
    assert fact_sheet["coverage_domains"] == list(ALL_7_CLINICAL_COVERAGE_DOMAINS)
    assert fact_sheet["ccda_files_parsed"] == 1
    assert fact_sheet["docx_files_parsed"] == 1
    assert fact_sheet["xlsx_files_parsed"] == 1
    assert fact_sheet["dicom_headers_parsed"] == 2
    assert fact_sheet["ngs_pdf_metadata_extracted"] >= 1
    assert len(fact_sheet["imaging_comparability_hints"]) >= 2
    assert len(fact_sheet["workup_completeness_gaps"]) >= 1
    assert len(fact_sheet["pan_tumor_biomarker_audit"]) >= 1
    assert len(fact_sheet["response_assessments"]) == 3
    assert len(fact_sheet["prior_radiation_courses"]) == 1
    assert len(fact_sheet["pathology_specimens"]) >= 1

    # 2. Stage 2A/2B CaseLedger MDTB Population (zero fabrication!)
    ledger = CaseLedger.model_validate_json((draft_dir / "case_ledger.json").read_text(encoding="utf-8"))
    psp = ledger.patient_safety_profile
    assert psp.sex == "female"
    assert psp.ecog_ps == 1
    assert psp.kps_score == 80
    assert psp.weight_kg == pytest.approx(74.84, abs=0.2)
    assert psp.height_cm == pytest.approx(172.72, abs=0.2)
    assert psp.bsa_m2 is not None and 1.7 <= psp.bsa_m2 <= 2.1
    assert psp.cockcroft_gault_crcl_ml_min is not None and 40.0 <= psp.cockcroft_gault_crcl_ml_min <= 90.0
    assert psp.nci_odwg_hepatic_group == "MILD"
    assert psp.baseline_lvef_pct == pytest.approx(62.0, abs=0.01)
    assert psp.hbv_serology_status is None  # NEVER fabricated when absent!
    assert psp.fertility_preservation_relevant is False
    assert psp.family_cancer_history_summary == "Mother diagnosed with breast cancer at age 58."
    assert any("penicillin" in a.lower() for a in psp.documented_allergies_hypersensitivities)
    assert not any("latex" in a.lower() for a in psp.documented_allergies_hypersensitivities)

    # Pathology specimens, prior RT, serial lesions, deterministic response assessments
    assert len(ledger.pathology_specimens) >= 1
    assert any(
        sp.decalcification_method and "acid" in sp.decalcification_method.lower()
        for sp in ledger.pathology_specimens
    )
    assert any(sp.tumor_purity_pct == pytest.approx(14.0, abs=0.1) for sp in ledger.pathology_specimens)
    assert len(ledger.prior_radiation_courses) == 1
    assert ledger.prior_radiation_courses[0].total_dose_gy == 30.0
    assert len(ledger.lesion_measurements) == 6
    assert [ra.response_call for ra in ledger.response_assessments] == ["BASELINE", "PR", "PD"]
    assert ledger.response_assessments[1].sld_mm == pytest.approx(30.0, abs=0.01)
    assert ledger.response_assessments[1].pct_change_from_baseline == pytest.approx(-40.0, abs=0.01)
    assert ledger.response_assessments[2].pct_change_from_nadir == pytest.approx(33.33, abs=0.05)

    # Pan-tumor biomarker audit
    bm_by_key = {(b.biomarker_id or b.biomarker).upper(): b for b in ledger.pan_tumor_biomarker_audit}
    assert bm_by_key["TMB_H"].status == "TESTED_POSITIVE"
    assert bm_by_key["MSI_H_DMMR"].status == "TESTED_NEGATIVE"
    assert bm_by_key["NTRK_FUSIONS"].status in {"NOT_TESTED", "INADEQUATE_ASSAY"}
    assert bm_by_key["BRAF_V600E"].status == "TESTED_POSITIVE"

    # Workup completeness gaps (HBV screening for rituximab + DICOM comparability + tissue/fusion gaps) & strictly non-directive
    assert len(ledger.workup_completeness_gaps) >= 3
    gap_ids = {g.gap_id for g in ledger.workup_completeness_gaps}
    gap_text_all = " ".join(
        f"{g.title} {g.rationale} {g.suggested_discussion_prompt}" for g in ledger.workup_completeness_gaps
    )
    assert any("hbv" in gid.lower() or "hepatitis" in g.title.lower() for gid, g in zip(gap_ids, ledger.workup_completeness_gaps))
    assert any("comparability" in gid.lower() or "dicom" in gid.lower() for gid in gap_ids)
    assert any("preanalytic" in gid.lower() or "decalcif" in g.title.lower() or "ntrk" in gid.lower() for gid, g in zip(gap_ids, ledger.workup_completeness_gaps))
    _assert_non_directive(gap_text_all)

    # VerifiedVariant enrichment (VAF, CHIP flag on DNMT3A ctDNA, germline confirmation on BRCA2 truncating tumor-only)
    vars_by_gene = {v.gene.upper(): v for v in ledger.verified_variants}
    assert vars_by_gene["BRAF"].vaf_tumor == pytest.approx(0.36, abs=0.001)
    assert vars_by_gene["BRCA2"].germline_confirmation_indicated is True
    assert vars_by_gene["DNMT3A"].suspected_chip is True

    # 3. 7-Domain Stage 4 & Stage 6C Wiring
    s4_telemetry = json.loads((run_dir / "state" / "stage4_ideation_telemetry.json").read_text(encoding="utf-8"))
    assert s4_telemetry["coverage_domains_expected"] == list(ALL_7_CLINICAL_COVERAGE_DOMAINS)
    assert adapter.stage4_prompts, "Expected Stage 4 adapter invocation"
    s4_joined = "\n".join(adapter.stage4_prompts)
    for slice_key in (
        "workup_completeness_gaps",
        "pan_tumor_biomarker_audit",
        "response_assessments",
        "prior_radiation_courses",
        "pathology_specimens",
        "imaging_comparability_hints",
    ):
        assert slice_key in s4_joined, f"Stage 4 prompt missing Wave 3 slice {slice_key!r}"

    # 4. Stage 5B / 6C / 7 Master Swimmer Plot Wiring & Sealing
    assert "figures" in res.artifacts
    assert any(p.endswith("swimmer_timeline.png") for p in res.artifacts["figures"])
    assert "swimmer_timeline" in res.artifacts["figure_map"]
    swimmer_draft = draft_dir / "figures" / "swimmer_timeline.png"
    swimmer_final = final_dir / "figures" / "swimmer_timeline.png"
    assert swimmer_draft.is_file() and swimmer_draft.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert swimmer_final.is_file() and swimmer_final.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    assert adapter.stage6c_staged_rel_paths, "Expected Stage 6C blind critic invocation"
    assert "swimmer_timeline.png" in adapter.stage6c_staged_rel_paths[-1]
    s6c_json = json.loads((run_dir / "state" / "stage6c_blind_critic_cycle_1.json").read_text(encoding="utf-8"))
    assert "swimmer_timeline.png" in s6c_json["staged_files"]
    assert adapter.stage6c_fact_sheets
    assert adapter.stage6c_fact_sheets[-1]["coverage_domains"] == list(ALL_7_CLINICAL_COVERAGE_DOMAINS)

    sha_text = (final_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
    assert "figures/swimmer_timeline.png" in sha_text
    assert verify_sha256sums(final_dir) == (True, [])

    # Channel A & C integration sanity check
    ch_a = (final_dir / "channel_a_clinical_brief.md").read_text(encoding="utf-8")
    ch_c = (final_dir / "channel_c_patient_guide.md").read_text(encoding="utf-8")
    assert "figures/swimmer_timeline.png" in ch_a
    assert "Tumor Board" in ch_a
    assert "DICOM" in ch_c or "imaging" in ch_c.lower()

    # 5. Zero PHI & Zero Leak Verification across ALL generated text/JSON outputs
    forbidden_phi = (
        "SyntheticPhiFirst",
        "SyntheticPhiLast",
        "MRN-SYNTH-998877",
        "999 Private Street",
        "DICOM^PHI^SECRET",
        "MRN-DCM-777888",
        "PIXEL_DO_NOT_TOUCH",
    )
    for out_file in run_dir.rglob("*"):
        if out_file.is_file() and out_file.suffix.lower() in {".md", ".json", ".txt", ".jsonl", ".bib"}:
            content = out_file.read_text(encoding="utf-8", errors="ignore")
            for phi_tok in forbidden_phi:
                assert phi_tok not in content, f"PHI/pixel leak {phi_tok!r} found in {out_file}"
            leaks = scan_text_for_leaks(content, check_paths=True)
            assert leaks == [], f"Leak(s) {leaks} found in {out_file}"


# ---------------------------------------------------------------------------
# 2. Stage 6B Clean-Room Response-Criteria Drift Rejection (Fail-Closed!)
# ---------------------------------------------------------------------------


def _build_minimal_drift_ledger(
    *,
    lesions: list[SerialLesionRecord],
    assessments: list[ResponseAssessmentRecord],
) -> tuple[CaseLedger, dict[str, dict[int, str]]]:
    s_note = "Serial restaging imaging documented for oncology multidisciplinary review."
    ref = SentenceRef(
        doc_id="clinic_note_1",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim=s_note,
    )
    alt_draws = [
        LabDraw(
            draw_date=date(2026, 2, 10),
            value_raw="28",
            value_num=28.0,
            unit_canonical="U/L",
            raw_series_id="ALT",
            performing_lab="LabCentral",
        ),
    ]
    alt_audit = LabSeriesAudit(
        canonical_name="ALT",
        unit_canonical="U/L",
        merged_series_count=1,
        all_draws=alt_draws,
        by_year={
            "2026": LabWindowStats(
                min_val=28.0,
                max_val=28.0,
                count=1,
                all_normal=True,
                dates=[date(2026, 2, 10)],
            )
        },
        all_time=LabWindowStats(
            min_val=28.0,
            max_val=28.0,
            count=1,
            all_normal=True,
            dates=[date(2026, 2, 10)],
        ),
    )
    hyp = FrontierHypothesis(
        hypothesis_id="H1_DRIFT_TEST",
        lane="LANE1_SOC_AUDIT",
        title="Review serial restaging imaging measurements with oncology team",
        summary="Discuss serial tumor measurement concordance and surveillance plan with the oncology team.",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        caveat_number_one="Confirm radiology measurements against primary DICOM images.",
        sentence_refs=[ref],
    )
    ledger = CaseLedger(
        case_id="drift-reject-case",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="Are serial imaging measurements and response classifications concordant?",
        coverage_manifest=CoverageManifest(
            case_id="drift-reject-case",
            captured_at_utc=datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc),
            docs_total=1,
            docs_extracted=1,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="62"),
        imaging_and_pathology_findings=[
            ClinicalFindingRecord(
                finding_id="CF1",
                category="IMAGING",
                summary=s_note,
                sentence_refs=[ref],
            )
        ],
        medications=[
            MedicationTimelineEntry(
                canonical_name="Olaparib",
                dose_and_schedule="300 mg PO BID",
                status="ACTIVE",
                start_date=date(2026, 1, 10),
                source_note="Maintenance therapy",
            )
        ],
        lab_audits=[alt_audit],
        lesion_measurements=lesions,
        response_assessments=assessments,
        actionable_hypotheses=[hyp],
        triage_decisions=[
            TriageDecision(
                finding_id="H1_DRIFT_TEST",
                evidence_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
                disposition="ARCHIVE_ONLY",
                rationale="Grounded discussion item.",
            )
        ],
    )
    return ledger, {"clinic_note_1": {1: s_note}}


def test_wave3_stage6b_cleanroom_rejects_recist_sld_drift_fail_closed(tmp_path: Path) -> None:
    """Injecting > 0.1% RECIST 1.1 SLD / % change drift into bundle response_assessments MUST fail closed in Stage 6B."""
    lesions = [SerialLesionRecord.model_validate(x) for x in _sample_recist_lesions()[:4]]
    # Baseline SLD = 50.0, Followup true SLD = 30.0 (-40.0%, PR). Tamper followup to 33.0 (-34.0%, +10% rel error!).
    tampered_assessments = [
        ResponseAssessmentRecord(
            scan_date=date(2026, 1, 15),
            criteria_system="RECIST_1_1",
            sld_mm=50.0,
            baseline_metric=50.0,
            nadir_metric=50.0,
            pct_change_from_baseline=0.0,
            pct_change_from_nadir=0.0,
            response_call="BASELINE",
        ),
        ResponseAssessmentRecord(
            scan_date=date(2026, 3, 15),
            criteria_system="RECIST_1_1",
            sld_mm=33.0,  # True is 30.0 -> 10% drift!
            baseline_metric=50.0,
            nadir_metric=33.0,
            pct_change_from_baseline=-34.0,  # True is -40.0%
            pct_change_from_nadir=0.0,
            response_call="PR",
        ),
    ]
    ledger, source_sentences = _build_minimal_drift_ledger(lesions=lesions, assessments=tampered_assessments)
    adapter = _Wave3RecordingAdapter(
        stage4_response=_stage4_7domain_payload(doc_id="clinic_note_1"),
        stage6c_response=_pass_7check_critic_payload(),
    )
    router = _make_router_with_adapter(adapter)

    bundle_path = tmp_path / "recist_drift_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "case_ledger": ledger.model_dump(mode="json"),
                "source_sentences": source_sentences,
                "response_assessments": [ra.model_dump(mode="json") for ra in tampered_assessments],
            }
        ),
        encoding="utf-8",
    )

    res = run_pipeline(
        CASE_YAML,
        models_config_path=MODELS_YAML,
        runs_dir=tmp_path / "runs",
        case_id_override="recist-drift-case",
        policy_mode_override=CasePolicyMode.PRIVATE_CASE,
        offline_bundle_path=bundle_path,
        router=router,
        single_model=True,
        live_bio_pull=False,
    )

    assert res.status != "COMPLETED"
    assert res.preflight_passed is False
    assert res.final_dir is None
    assert not (Path(res.run_dir) / "final").exists()
    assert res.stages_summary["stage6b_cleanroom"] == "FAILED"
    assert res.cleanroom_max_rel_diff is not None and res.cleanroom_max_rel_diff > 0.001

    cr_json = json.loads((Path(res.run_dir) / "state" / "stage6b_cleanroom_cycle_1.json").read_text(encoding="utf-8"))
    assert cr_json["passed"] is False
    assert any(fc["category"] == "response_criteria" for fc in cr_json["failed_checks"])

    mistakes_text = Path(res.mistakes_ledger_path).read_text(encoding="utf-8")
    assert "NUMERIC_DRIFT" in mistakes_text
    assert "STAGE6B_CLEANROOM" in mistakes_text


def test_wave3_stage6b_cleanroom_rejects_rano_response_call_mismatch_fail_closed(tmp_path: Path) -> None:
    """Preserved prebuilt CaseLedger RANO 2.0 response_call mismatch ('PR' vs true 'PD') MUST fail closed in Stage 6B."""
    rano_lesions = [
        SerialLesionRecord(
            scan_date=date(2026, 1, 15),
            modality="MRI",
            lesion_id="CNS-1",
            anatomical_site="Right frontal lobe",
            is_target=True,
            longest_diameter_mm=20.0,
            perpendicular_diameter_mm=15.0,  # SPD = 300.0 mm^2
            criteria_system="RANO_2_0",
        ),
        SerialLesionRecord(
            scan_date=date(2026, 3, 15),
            modality="MRI",
            lesion_id="CNS-1",
            anatomical_site="Right frontal lobe",
            is_target=True,
            longest_diameter_mm=25.0,
            perpendicular_diameter_mm=16.2,  # SPD = 405.0 mm^2 -> +35.0% => PD!
            criteria_system="RANO_2_0",
        ),
    ]
    tampered_rano_assessments = [
        ResponseAssessmentRecord(
            scan_date=date(2026, 1, 15),
            criteria_system="RANO_2_0",
            spd_mm2=300.0,
            baseline_metric=300.0,
            nadir_metric=300.0,
            pct_change_from_baseline=0.0,
            pct_change_from_nadir=0.0,
            response_call="BASELINE",
        ),
        ResponseAssessmentRecord(
            scan_date=date(2026, 3, 15),
            criteria_system="RANO_2_0",
            spd_mm2=405.0,
            baseline_metric=300.0,
            nadir_metric=300.0,
            pct_change_from_baseline=35.0,
            pct_change_from_nadir=35.0,
            response_call="PR",  # WRONG categorical call! True RANO 2.0 call is PD (+35% >= +25%)
        ),
    ]
    ledger, source_sentences = _build_minimal_drift_ledger(
        lesions=rano_lesions,
        assessments=tampered_rano_assessments,
    )
    adapter = _Wave3RecordingAdapter(
        stage4_response=_stage4_7domain_payload(doc_id="clinic_note_1"),
        stage6c_response=_pass_7check_critic_payload(),
    )
    router = _make_router_with_adapter(adapter)

    bundle_path = tmp_path / "rano_mismatch_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "case_ledger": ledger.model_dump(mode="json"),
                "source_sentences": source_sentences,
            }
        ),
        encoding="utf-8",
    )

    res = run_pipeline(
        CASE_YAML,
        models_config_path=MODELS_YAML,
        runs_dir=tmp_path / "runs",
        case_id_override="rano-call-mismatch-case",
        policy_mode_override=CasePolicyMode.PRIVATE_CASE,
        offline_bundle_path=bundle_path,
        router=router,
        single_model=True,
        live_bio_pull=False,
    )

    assert res.status != "COMPLETED"
    assert res.preflight_passed is False
    assert res.final_dir is None
    assert res.stages_summary["stage6b_cleanroom"] == "FAILED"
    cr_json = json.loads((Path(res.run_dir) / "state" / "stage6b_cleanroom_cycle_1.json").read_text(encoding="utf-8"))
    assert cr_json["passed"] is False
    assert any(
        fc["category"] == "response_criteria" and fc["metric"] == "response_call"
        for fc in cr_json["failed_checks"]
    )


# ---------------------------------------------------------------------------
# 3. Stage 3A VerifiedVariant Enrichment (CIViC Assertions + OncoKB Level)
# ---------------------------------------------------------------------------


def test_wave3_stage3a_verified_variant_civic_and_oncokb_enrichment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline Stage 3A grounding enriches VerifiedVariant with civic_assertion_ids, amp_asco_cap_tier, and oncokb_level."""
    monkeypatch.delenv("NO_NETWORK", raising=False)
    synthetic_oncokb_token = "okb-" + "wave3test" + "9988776655443322"

    def handler(req: httpx.Request) -> httpx.Response:
        host = req.url.host.lower()
        if host == "civicdb.org":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "evidenceItems": {"totalCount": 0, "nodes": []},
                        "assertions": {
                            "totalCount": 1,
                            "nodes": [
                                {
                                    "id": 7,
                                    "name": "AID7",
                                    "status": "ACCEPTED",
                                    "assertionType": "PREDICTIVE",
                                    "assertionDirection": "SUPPORTS",
                                    "significance": "SENSITIVITYRESPONSE",
                                    "ampLevel": "TIER_I_LEVEL_A",
                                    "summary": "BRAF V600E predictive sensitivity assertion.",
                                    "molecularProfile": {"id": 12, "name": "BRAF V600E"},
                                    "disease": {"id": 206, "name": "Melanoma", "doid": "1909"},
                                    "therapies": [{"id": 1, "name": "Dabrafenib"}],
                                }
                            ],
                        },
                    }
                },
            )
        if host == "www.oncokb.org":
            return httpx.Response(
                200,
                json={
                    "query": {"hugoSymbol": "BRAF", "alteration": "V600E"},
                    "geneExist": True,
                    "variantExist": True,
                    "oncogenic": "Oncogenic",
                    "highestSensitiveLevel": "LEVEL_1",
                    "treatments": [
                        {
                            "drugs": [{"drugName": "Dabrafenib"}, {"drugName": "Trametinib"}],
                            "level": "LEVEL_1",
                            "pmids": ["25399551"],
                        }
                    ],
                },
            )
        return httpx.Response(200, json={})

    vault_path = tmp_path / "vault" / "credentials.env"
    vault_path.parent.mkdir(parents=True, exist_ok=True)
    vault_path.write_text(f"ONCOKB_API_KEY={synthetic_oncokb_token}\n", encoding="utf-8")
    os.chmod(vault_path, 0o600)
    store = CredentialStore(
        project_env_path=tmp_path / "project.env",
        vault_path=vault_path,
        home_env_path=tmp_path / "home.env",
        environ={},
    )
    fetcher = LiveBioEvidenceFetcher(
        cache_dir=tmp_path / "bio_cache",
        credential_store=store,
        transport=httpx.MockTransport(handler),
    )

    ledger = CaseLedger(
        case_id="stage3a-enrich-case",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="What targeted evidence applies to BRAF V600E?",
        coverage_manifest=CoverageManifest(
            case_id="stage3a-enrich-case",
            captured_at_utc=datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc),
            docs_total=1,
            docs_extracted=1,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="62"),
        verified_variants=[
            VerifiedVariant(
                gene="BRAF",
                hgvs_c="c.1799T>A",
                hgvs_p="p.Val600Glu",
                grch38_coord="chr7:140753336:A>T",
                ref_base_verified=True,
                origin="somatic",
                caller_filter="PASS",
                verdict="VERIFIED_ACTIONABLE",
                evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
            )
        ],
    )
    ctx = _PipelineRuntimeContext(live_bio_pull=True, live_fetcher=fetcher)
    enriched = _run_default_stage3a_grounding(
        ledger,
        {"tumor_type": "Melanoma"},
        ctx,
    )

    v = enriched.verified_variants[0]
    assert "AID7" in v.civic_assertion_ids
    assert v.amp_asco_cap_tier == "TIER_I_LEVEL_A"
    assert v.oncokb_level == "LEVEL_1"
    assert enriched.oncokb_enabled is True
    assert any(p.license_or_terms_url == ONCOKB_TERMS_URL for p in enriched.provenance_attributions)


# ---------------------------------------------------------------------------
# 4. Checkpoint Round-Trip + Minimal Legacy 5-Domain Backwards Compatibility
# ---------------------------------------------------------------------------


def test_wave3_runtime_context_checkpoint_roundtrip_and_legacy_backwards_compat(tmp_path: Path) -> None:
    """Verify all 15 Wave 3A runtime context fields round-trip cleanly and minimal legacy 5-domain runs stay unfabricated."""
    # Part A: Checkpoint round-trip of all 15 Wave 3A ctx fields
    ckpt_dir = tmp_path / "ckpt_run"
    (ckpt_dir / "state").mkdir(parents=True, exist_ok=True)
    ctx_orig = _PipelineRuntimeContext(
        ccda_files_parsed=2,
        docx_files_parsed=3,
        xlsx_files_parsed=1,
        dicom_headers_parsed=4,
        ngs_pdf_metadata_extracted=2,
        ccda_problems_loaded=5,
        ccda_allergies_loaded=2,
        ccda_procedures_loaded=1,
        ccda_vitals_loaded=3,
        imaging_timeline=[{"study_date": "2026-01-15", "modality": "CT", "slice_thickness_mm": 1.5}],
        imaging_comparability_hints=["Slice thickness mismatch: 1.5 mm vs 5.0 mm"],
        ngs_pdf_metadata=[{"vendor": "FoundationOne CDx", "tumor_purity_pct": 14.0}],
        vitals_summary={"height_cm": 172.7, "weight_kg": 74.8},
        ingested_allergies=[{"substance": "Penicillin G", "negated": False}],
        ingested_procedures=[{"name": "Liver biopsy", "date": "2025-11-05"}],
    )
    _checkpoint_runtime_context(ckpt_dir, ctx_orig)
    ctx_restored = _PipelineRuntimeContext()
    _restore_runtime_context(ckpt_dir, ctx_restored)
    for field_name in (
        "ccda_files_parsed",
        "docx_files_parsed",
        "xlsx_files_parsed",
        "dicom_headers_parsed",
        "ngs_pdf_metadata_extracted",
        "ccda_problems_loaded",
        "ccda_allergies_loaded",
        "ccda_procedures_loaded",
        "ccda_vitals_loaded",
        "imaging_timeline",
        "imaging_comparability_hints",
        "ngs_pdf_metadata",
        "vitals_summary",
        "ingested_allergies",
        "ingested_procedures",
    ):
        assert getattr(ctx_restored, field_name) == getattr(ctx_orig, field_name)

    # Part B: Minimal legacy 5-domain fixture (no optional Wave 3 data -> zero fabrication!)
    legacy_folder = tmp_path / "legacy_input"
    legacy_folder.mkdir(parents=True, exist_ok=True)
    (legacy_folder / "clinic_note.md").write_text(
        "# Clinic Summary\nRoutine follow-up visit documented with stable course.\n",
        encoding="utf-8",
    )
    (legacy_folder / "question.txt").write_text(
        "What routine follow-up questions should I ask my doctor?",
        encoding="utf-8",
    )

    legacy_stage4 = {
        "proposals": [
            {
                "entity_name": "routine_followup",
                "title": "Review routine follow-up cadence with care team",
                "summary": "Routine follow-up visit documented with stable course; discuss surveillance cadence.",
                "stance": "stay_the_course",
                "coverage_domain": "DOMAIN3_ACTIVE_TREATMENT_SAFETY",
                "proposal_action_type": "stay_the_course",
                "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "caveat_number_one": "Discuss surveillance cadence with the treating clinician.",
                "sentence_refs": [{"doc_id": "clinic_note_md", "sentence_ids": [1]}],
            }
        ],
        "artifact_and_trap_veto_list": [],
        "ruled_out": [],
        "domain_coverage": {
            "DOMAIN1_IMAGING_RESPONSE": "No acute imaging discordance documented.",
            "DOMAIN2_PATHOLOGY_CLASSIFIER": "No pathology discordance documented.",
            "DOMAIN3_ACTIVE_TREATMENT_SAFETY": {"status": "PROPOSAL_EMITTED", "proposal_ids": ["p1"]},
            "DOMAIN4_BIOMARKER_TRIAL_READINESS": "No missing biomarker discrepancy documented.",
            "DOMAIN5_GERMLINE_PGX_MED_SAFETY": "No acute safety discrepancy documented.",
        },
        "stay_the_course_rationale": "Stable baseline clinical note without acute red flags.",
    }
    adapter = _Wave3RecordingAdapter(
        stage4_response=legacy_stage4,
        stage6c_response=_pass_7check_critic_payload(),
    )
    router = _make_router_with_adapter(adapter)

    legacy_bundle_path = tmp_path / "legacy_bundle.json"
    legacy_bundle_path.write_text(json.dumps({"enable_live_ideation": True}), encoding="utf-8")

    res = run_pipeline(
        CASE_YAML,
        models_config_path=MODELS_YAML,
        runs_dir=tmp_path / "legacy_runs",
        case_id_override="legacy-minimal-case",
        policy_mode_override=CasePolicyMode.PRIVATE_CASE,
        input_source=legacy_folder,
        offline_bundle_path=legacy_bundle_path,
        router=router,
        single_model=True,
        live_bio_pull=False,
    )

    assert res.status == "COMPLETED", f"Legacy pipeline failed: {res.error_message}"
    assert res.preflight_passed is True
    assert res.blind_critic_verdict == "PASS"
    assert adapter.stage4_prompts, "Expected 5-domain legacy Stage 4 ideation to execute"

    ledger = CaseLedger.model_validate_json((Path(res.draft_dir) / "case_ledger.json").read_text(encoding="utf-8"))
    psp = ledger.patient_safety_profile
    for opt_field in (
        "sex",
        "ecog_ps",
        "kps_score",
        "weight_kg",
        "height_cm",
        "bsa_m2",
        "cockcroft_gault_crcl_ml_min",
        "nci_odwg_hepatic_group",
        "baseline_lvef_pct",
        "hbv_serology_status",
        "fertility_preservation_relevant",
        "family_cancer_history_summary",
    ):
        assert getattr(psp, opt_field) is None, f"Fabricated legacy field {opt_field}={getattr(psp, opt_field)!r}"
    assert ledger.pan_tumor_biomarker_audit == []
    assert ledger.workup_completeness_gaps == []
    assert res.ingestion_summary["ccda_files_parsed"] == 0
    assert res.ingestion_summary["dicom_headers_parsed"] == 0
    assert res.ingestion_summary["imaging_comparability_hints"] == []


# ---------------------------------------------------------------------------
# 5. Zero-Leak Static Hygiene Scan across Wave 3B-Pipeline Owned Files
# ---------------------------------------------------------------------------


def test_wave3_pipeline_owned_files_zero_leaks() -> None:
    owned_files = [
        REPO_ROOT / "src" / "patient_harness" / "pipeline.py",
        REPO_ROOT / "tests" / "test_debug_pipeline_verifiers_fixes.py",
        REPO_ROOT / "tests" / "test_wave3_mdtb_ingest_and_ux.py",
    ]
    for path in owned_files:
        assert path.is_file(), f"Missing owned file: {path}"
        leaks = scan_text_for_leaks(path.read_text(encoding="utf-8"), check_paths=True)
        assert leaks == [], f"Leak(s) {leaks} detected in {path.name}"
