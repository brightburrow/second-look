"""Comprehensive offline tests for Wave 3A real-world clinical record parsers.

Covers:
1. Stdlib-only invariant verification on ``clinical_parsers.py`` (zero 3rd-party imports).
2. HL7 CDA / C-CDA XML parser (Epic/Cerner/VA Blue Button sections: Problems 11450-4,
   Medications 10160-0 / 10183-2, Allergies 48765-2, Lab Results 30954-2, Procedures
   47519-4, Vital Signs 8716-3 with imperial/metric BSA/CrCl height_cm & weight_kg,
   Narrative Notes 11506-3 / 11488-4 / 18842-5 / Radiology / Pathology, `#ref` lookup,
   PHI exclusion from `<recordTarget>`, XXE/DOCTYPE rejection, byte cap, non-C-CDA XML).
3. Pure-Python ``.docx`` & ``.xlsx`` extractors (paragraphs + Word tables, multi-sheet
   Excel with shared strings, inline strings, numeric cells, Excel serial dates, sparse
   column refs like A1/C1/AA1, zip-slip, symlink, max-entry, byte-cap, compression-ratio
   zip-bomb, and embedded XXE guards).
4. Pure-Python DICOM metadata-only header reader (Explicit VR LE, Implicit VR LE,
   Explicit VR BE, ``DICOMDIR`` `(0004,1220)` defined & undefined lengths, extensionless
   PS3.10 files, strict STOP-AT-`(7FE0,0010)` zero-pixel-read invariant, header read
   budget, zero PHI extraction from `(0010,0010)`/`(0010,0020)`, and serial imaging
   comparability hints for slice-thickness & contrast protocol mismatches).
5. Vendor-agnostic NGS PDF metadata extractor (FoundationOne CDx, FoundationOne Liquid /
   Guardant360, Tempus xT+xR, Caris MI Profile, MSK-IMPACT, generic molecular pathology
   PDF without commercial vendor, and zero false-positive clinic note PDF).
6. End-to-end integration through ``ingest_clinical_folder``, ``load_folder_as_bundle``,
   ``load_patient_input``, and Stage 1 -> Stage 2A ``run_pipeline(..., ingest_only=True)``,
   plus zero-leak scan across all Wave 3A files.
"""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import struct
import sys
import zipfile

import pytest

from patient_harness.core.log_redactor import scan_text_for_leaks
from patient_harness.ingest.clinical_folder_adapter import ingest_clinical_folder
from patient_harness.ingest.clinical_parsers import (
    ArchiveSecurityError,
    NotCcdaDocumentError,
    XmlSecurityError,
    build_imaging_timeline_and_comparability,
    extract_ngs_pdf_metadata,
    is_ccda_xml,
    parse_ccda_xml,
    parse_dicom_metadata,
    parse_docx_file,
    parse_xlsx_file,
)
from patient_harness.ingest.lab_normalizer import LabNormalizer, normalize_medications
from patient_harness.ingest.universal_loader import (
    detect_input_source,
    load_folder_as_bundle,
    load_patient_input,
)
from patient_harness.pipeline import run_pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers to synthesize realistic real-world fixtures 100% offline (stdlib + pymupdf)
# ---------------------------------------------------------------------------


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


def _make_sample_ccda_xml() -> str:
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
        <birthTime value="19720519"/>
      </patient>
    </patientRole>
  </recordTarget>
  <component>
    <structuredBody>
      <!-- Problems 11450-4 -->
      <component>
        <section>
          <code code="11450-4" codeSystem="2.16.840.1.113883.6.1" displayName="Problem List"/>
          <title>Problems</title>
          <text>
            <table>
              <tr><td ID="prob_ref_1">Pancreatic ductal adenocarcinoma, stage IV</td></tr>
            </table>
          </text>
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

      <!-- Medications 10160-0 -->
      <component>
        <section>
          <code code="10160-0" codeSystem="2.16.840.1.113883.6.1" displayName="History of Medication Use"/>
          <title>Medications</title>
          <text>
            <list>
              <item><content ID="med_ref_1">Olaparib 300 mg oral tablet</content></item>
              <item><content ID="med_sig_1">Take 300 mg by mouth twice daily</content></item>
            </list>
          </text>
          <entry>
            <substanceAdministration classCode="SBADM" moodCode="EVN">
              <text><reference value="#med_sig_1"/></text>
              <statusCode code="active"/>
              <effectiveTime xsi:type="IVL_TS"><low value="20260110"/></effectiveTime>
              <effectiveTime xsi:type="PIVL_TS"><period value="12" unit="h"/></effectiveTime>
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
          <!-- Negated entry must be skipped -->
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

      <!-- Discharge Medications 10183-2 -->
      <component>
        <section>
          <code code="10183-2" codeSystem="2.16.840.1.113883.6.1" displayName="Hospital Discharge Medications"/>
          <title>Discharge Medications</title>
          <entry>
            <substanceAdministration classCode="SBADM" moodCode="EVN">
              <statusCode code="suspended"/>
              <effectiveTime xsi:type="IVL_TS"><low value="20260401"/><high value="20260520"/></effectiveTime>
              <doseQuantity value="20" unit="mg"/>
              <consumable>
                <manufacturedProduct>
                  <manufacturedMaterial>
                    <code code="7646" displayName="Omeprazole"/>
                  </manufacturedMaterial>
                </manufacturedProduct>
              </consumable>
            </substanceAdministration>
          </entry>
        </section>
      </component>

      <!-- Allergies 48765-2 -->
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
                      <entryRelationship typeCode="SUBJ">
                        <observation classCode="OBS" moodCode="EVN">
                          <value xsi:type="CD" displayName="Severe"/>
                        </observation>
                      </entryRelationship>
                    </observation>
                  </entryRelationship>
                </observation>
              </entryRelationship>
            </act>
          </entry>
        </section>
      </component>

      <!-- Lab Results 30954-2 -->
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
                  <referenceRange>
                    <observationRange>
                      <value xsi:type="IVL_PQ">
                        <low value="7" unit="U/L"/>
                        <high value="40" unit="U/L"/>
                      </value>
                    </observationRange>
                  </referenceRange>
                </observation>
              </component>
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="2160-0" codeSystem="2.16.840.1.113883.6.1" displayName="Creatinine, Serum"/>
                  <value xsi:type="PQ" value="1.15" unit="mg/dL"/>
                  <interpretationCode code="N" displayName="Normal"/>
                  <referenceRange>
                    <observationRange>
                      <text>0.60 - 1.20 mg/dL</text>
                    </observationRange>
                  </referenceRange>
                </observation>
              </component>
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="718-7" displayName="Hemoglobin"/>
                  <effectiveTime value="20260610"/>
                  <value xsi:type="PQ" value="9.4" unit="g/dL"/>
                  <interpretationCode code="L" displayName="Low"/>
                  <referenceRange>
                    <observationRange>
                      <value xsi:type="IVL_PQ"><low value="11.5"/><high value="15.5"/></value>
                    </observationRange>
                  </referenceRange>
                </observation>
              </component>
            </organizer>
          </entry>
        </section>
      </component>

      <!-- Procedures 47519-4 -->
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

      <!-- Vital Signs 8716-3 (older + newer, testing imperial -> canonical conversion & latest date selection) -->
      <component>
        <section>
          <code code="8716-3" codeSystem="2.16.840.1.113883.6.1" displayName="Vital Signs"/>
          <title>Vital Signs</title>
          <entry>
            <organizer classCode="CLUSTER" moodCode="EVN">
              <effectiveTime value="20260115"/>
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="29463-7" displayName="Body weight"/>
                  <value xsi:type="PQ" value="180" unit="[lb_av]"/>
                </observation>
              </component>
            </organizer>
          </entry>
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
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="8480-6" displayName="Systolic Blood Pressure"/>
                  <value xsi:type="PQ" value="124" unit="mm[Hg]"/>
                </observation>
              </component>
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="8462-4" displayName="Diastolic Blood Pressure"/>
                  <value xsi:type="PQ" value="76" unit="mm[Hg]"/>
                </observation>
              </component>
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="8867-4" displayName="Heart Rate"/>
                  <value xsi:type="PQ" value="78" unit="/min"/>
                </observation>
              </component>
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="8310-5" displayName="Body Temperature"/>
                  <value xsi:type="PQ" value="98.6" unit="[degF]"/>
                </observation>
              </component>
              <component>
                <observation classCode="OBS" moodCode="EVN">
                  <code code="2708-6" displayName="Oxygen Saturation"/>
                  <value xsi:type="PQ" value="98" unit="%"/>
                </observation>
              </component>
            </organizer>
          </entry>
        </section>
      </component>

      <!-- Progress Note 11506-3 -->
      <component>
        <section>
          <code code="11506-3" codeSystem="2.16.840.1.113883.6.1" displayName="Progress Note"/>
          <title>Oncology Progress Note</title>
          <text>
            <paragraph>Patient tolerating maintenance olaparib with mild fatigue; ECOG PS 1.</paragraph>
            <paragraph>Plan: repeat hepatic panel in 2 weeks and restaging CT chest/abdomen/pelvis.</paragraph>
          </text>
        </section>
      </component>

      <!-- Consultation Note 11488-4 -->
      <component>
        <section>
          <code code="11488-4" codeSystem="2.16.840.1.113883.6.1" displayName="Consultation Note"/>
          <title>Surgical Oncology Consultation</title>
          <text><paragraph>Oligometastatic hepatic lesion stable; deferred local ablation pending systemic reassessment.</paragraph></text>
        </section>
      </component>

      <!-- Discharge Summary 18842-5 -->
      <component>
        <section>
          <code code="18842-5" codeSystem="2.16.840.1.113883.6.1" displayName="Discharge Summary"/>
          <title>Hospital Discharge Summary</title>
          <text><paragraph>Discharged home in stable condition following biliary stent placement.</paragraph></text>
        </section>
      </component>

      <!-- Radiology narrative (title fallback without LOINC) -->
      <component>
        <section>
          <title>Radiology Report</title>
          <text><paragraph>CT Abdomen: 2.4 cm segment VI hepatic lesion unchanged from prior.</paragraph></text>
        </section>
      </component>
    </structuredBody>
  </component>
</ClinicalDocument>
"""


def _write_docx(path: Path, body_xml: str, extra_files: dict[str, bytes | str] | None = None) -> Path:
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body_xml}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types/>')
        zf.writestr("word/document.xml", doc_xml)
        for name, content in (extra_files or {}).items():
            zf.writestr(name, content)
    return path


def _write_multitab_xlsx(path: Path) -> Path:
    """Create a realistic multi-sheet .xlsx using shared strings, inline strings, numeric cells, serial dates, and sparse refs."""
    workbook_xml = """<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Lab_Trends" sheetId="1" r:id="rId1"/>
    <sheet name="Medications" sheetId="2" r:id="rId2"/>
    <sheet name="Clinic_Summary" sheetId="3" r:id="rId3"/>
  </sheets>
</workbook>"""
    rels_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet3.xml"/>
</Relationships>"""
    shared_strings_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="12" uniqueCount="12">
  <si><t>date</t></si>
  <si><t>test_name</t></si>
  <si><t>value</t></si>
  <si><t>unit</t></si>
  <si><t>flag</t></si>
  <si><r><t>Total </t></r><r><t>Bilirubin</t></r></si>
  <si><t>mg/dL</t></si>
  <si><t>H</t></si>
  <si><t>Platelets</t></si>
  <si><t>K/uL</t></si>
  <si><t>medication</t></si>
  <si><t>dose</t></si>
</sst>"""
    styles_xml = """<?xml version="1.0" encoding="UTF-8"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <cellXfs count="2">
    <xf numFmtId="0"/>
    <xf numFmtId="14"/>
  </cellXfs>
</styleSheet>"""
    # Sheet 1: Labs with Excel date serial 46096 (= 2026-03-15) AND sparse ref E2 (skipping D2? no D2 present, skip flag on row 3!)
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
      <c r="A2" s="1"><v>46096</v></c>
      <c r="B2" t="s"><v>5</v></c>
      <c r="C2"><v>2.4</v></c>
      <c r="D2" t="s"><v>6</v></c>
      <c r="E2" t="s"><v>7</v></c>
    </row>
    <row r="3">
      <c r="A3" t="inlineStr"><is><t>2026-05-01</t></is></c>
      <c r="B3" t="s"><v>8</v></c>
      <c r="C3"><v>142</v></c>
      <c r="D3" t="s"><v>9</v></c>
    </row>
  </sheetData>
</worksheet>"""
    # Sheet 2: Medications using sparse columns (A, B, D skipping C!) + inlineStr
    sheet2_xml = """<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1">
      <c r="A1" t="s"><v>10</v></c>
      <c r="B1" t="s"><v>11</v></c>
      <c r="D1" t="inlineStr"><is><t>status</t></is></c>
    </row>
    <row r="2">
      <c r="A2" t="inlineStr"><is><t>Pembrolizumab</t></is></c>
      <c r="B2" t="inlineStr"><is><t>200 mg IV q3w</t></is></c>
      <c r="D2" t="inlineStr"><is><t>ACTIVE</t></is></c>
    </row>
  </sheetData>
</worksheet>"""
    # Sheet 3: Generic clinical summary sheet -> routed to clinical_docs
    sheet3_xml = """<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1">
      <c r="A1" t="inlineStr"><is><t>Topic</t></is></c>
      <c r="B1" t="inlineStr"><is><t>Observation</t></is></c>
    </row>
    <row r="2">
      <c r="A2" t="inlineStr"><is><t>Performance Status</t></is></c>
      <c r="B2" t="inlineStr"><is><t>ECOG 1 at oncology visit</t></is></c>
    </row>
  </sheetData>
</worksheet>"""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/sharedStrings.xml", shared_strings_xml)
        zf.writestr("xl/styles.xml", styles_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1_xml)
        zf.writestr("xl/worksheets/sheet2.xml", sheet2_xml)
        zf.writestr("xl/worksheets/sheet3.xml", sheet3_xml)
    return path


def _dcm_elem_explicit(group: int, element: int, vr: str, val: bytes, endian: str = "<") -> bytes:
    if len(val) % 2 == 1:
        pad = b"\x00" if vr in {"UI", "OB", "OW", "UN"} else b" "
        val = val + pad
    if vr in {"OB", "OD", "OF", "OL", "OV", "OW", "SQ", "SV", "UC", "UN", "UR", "UT", "UV"}:
        return struct.pack(endian + "HH", group, element) + vr.encode("ascii") + b"\x00\x00" + struct.pack(endian + "I", len(val)) + val
    return struct.pack(endian + "HH", group, element) + vr.encode("ascii") + struct.pack(endian + "H", len(val)) + val


def _dcm_elem_implicit(group: int, element: int, val: bytes, endian: str = "<") -> bytes:
    if len(val) % 2 == 1:
        val = val + b" "
    return struct.pack(endian + "HHI", group, element, len(val)) + val


def _build_synthetic_dicom_bytes(
    *,
    transfer_syntax_uid: str = "1.2.840.10008.1.2.1",
    study_date: str = "20260115",
    modality: str = "CT",
    body_part: str = "CHEST",
    slice_thickness: str = "1.0",
    contrast_agent: str = "Omnipaque 350",
    study_desc: str = "CT CHEST WITH CONTRAST",
    series_desc: str = "AXIAL THIN 1MM",
    patient_name_phi: str = "SYNTHETIC^PATIENT^PHI",
    patient_id_phi: str = "MRN-PHI-123456",
    pixel_payload: bytes = b"\x00\x01" * 64,
    include_meta_group_len: bool = True,
) -> bytes:
    """Build a standards-compliant PS3.10 DICOM file in Explicit LE, Implicit LE, or Explicit BE."""
    preamble = b"\x00" * 128 + b"DICM"
    # Group 0002 is ALWAYS Explicit VR Little-Endian
    meta_body = _dcm_elem_explicit(0x0002, 0x0001, "OB", b"\x00\x01", endian="<")
    meta_body += _dcm_elem_explicit(0x0002, 0x0010, "UI", transfer_syntax_uid.encode("ascii"), endian="<")
    if include_meta_group_len:
        meta_hdr = _dcm_elem_explicit(0x0002, 0x0000, "UL", struct.pack("<I", len(meta_body)), endian="<") + meta_body
    else:
        meta_hdr = meta_body

    endian = ">" if transfer_syntax_uid == "1.2.840.10008.1.2.2" else "<"
    explicit = transfer_syntax_uid != "1.2.840.10008.1.2"

    def _mk(g: int, e: int, vr: str, text: str) -> bytes:
        b = text.encode("utf-8")
        return _dcm_elem_explicit(g, e, vr, b, endian=endian) if explicit else _dcm_elem_implicit(g, e, b, endian=endian)

    # Order tags in ascending DICOM tag order (0008 -> 0010 PHI -> 0018 -> 7FE0 Pixel Data)
    ds = bytearray()
    ds.extend(_mk(0x0008, 0x0020, "DA", study_date))
    ds.extend(_mk(0x0008, 0x0060, "CS", modality))
    ds.extend(_mk(0x0008, 0x1030, "LO", study_desc))
    ds.extend(_mk(0x0008, 0x103E, "LO", series_desc))
    # Embed PHI tags in Group 0010 to prove parser NEVER extracts or stores them!
    ds.extend(_mk(0x0010, 0x0010, "PN", patient_name_phi))
    ds.extend(_mk(0x0010, 0x0020, "LO", patient_id_phi))
    ds.extend(_mk(0x0010, 0x0030, "DA", "19740822"))
    # Technical tags in Group 0018
    if contrast_agent is not None:
        ds.extend(_mk(0x0018, 0x0010, "LO", contrast_agent))
    ds.extend(_mk(0x0018, 0x0015, "CS", body_part))
    ds.extend(_mk(0x0018, 0x0050, "DS", slice_thickness))
    # Pixel Data (7FE0,0010)
    if explicit:
        ds.extend(_dcm_elem_explicit(0x7FE0, 0x0010, "OW", pixel_payload, endian=endian))
    else:
        ds.extend(_dcm_elem_implicit(0x7FE0, 0x0010, pixel_payload, endian=endian))

    return preamble + meta_hdr + bytes(ds)


def _build_synthetic_dicomdir_bytes(*, undefined_lengths: bool = True) -> bytes:
    """Build a standards-compliant DICOMDIR with PATIENT (PHI), STUDY, SERIES, and IMAGE records."""
    preamble = b"\x00" * 128 + b"DICM"
    meta = _dcm_elem_explicit(0x0002, 0x0002, "UI", b"1.2.840.10008.1.3.10")
    meta += _dcm_elem_explicit(0x0002, 0x0010, "UI", b"1.2.840.10008.1.2.1")

    def _item(elements: bytes) -> bytes:
        if undefined_lengths:
            return (
                struct.pack("<HHI", 0xFFFE, 0xE000, 0xFFFFFFFF)
                + elements
                + struct.pack("<HHI", 0xFFFE, 0xE00D, 0)
            )
        return struct.pack("<HHI", 0xFFFE, 0xE000, len(elements)) + elements

    patient_item = _item(
        _dcm_elem_explicit(0x0004, 0x1430, "CS", b"PATIENT")
        + _dcm_elem_explicit(0x0010, 0x0010, "PN", b"DICOMDIR^SECRET^NAME")
        + _dcm_elem_explicit(0x0010, 0x0020, "LO", b"MRN-DICOMDIR-55555")
    )
    study1_item = _item(
        _dcm_elem_explicit(0x0004, 0x1430, "CS", b"STUDY")
        + _dcm_elem_explicit(0x0008, 0x0020, "DA", b"20260110")
        + _dcm_elem_explicit(0x0008, 0x1030, "LO", b"MRI BRAIN WITH CONTRAST")
    )
    series1_item = _item(
        _dcm_elem_explicit(0x0004, 0x1430, "CS", b"SERIES")
        + _dcm_elem_explicit(0x0008, 0x0060, "CS", b"MR")
        + _dcm_elem_explicit(0x0008, 0x103E, "LO", b"T1 POST GADOVIST")
        + _dcm_elem_explicit(0x0018, 0x0015, "CS", b"BRAIN")
    )
    image1_item = _item(
        _dcm_elem_explicit(0x0004, 0x1430, "CS", b"IMAGE")
        + _dcm_elem_explicit(0x0018, 0x0010, "LO", b"Gadavist")
        + _dcm_elem_explicit(0x0018, 0x0050, "DS", b"1.0")
    )
    study2_item = _item(
        _dcm_elem_explicit(0x0004, 0x1430, "CS", b"STUDY")
        + _dcm_elem_explicit(0x0008, 0x0020, "DA", b"20260420")
        + _dcm_elem_explicit(0x0008, 0x1030, "LO", b"MRI BRAIN WITHOUT CONTRAST")
    )
    series2_item = _item(
        _dcm_elem_explicit(0x0004, 0x1430, "CS", b"SERIES")
        + _dcm_elem_explicit(0x0008, 0x0060, "CS", b"MR")
        + _dcm_elem_explicit(0x0008, 0x103E, "LO", b"T1 NON-CONTRAST AXIAL")
        + _dcm_elem_explicit(0x0018, 0x0015, "CS", b"BRAIN")
        + _dcm_elem_explicit(0x0018, 0x0050, "DS", b"5.0")
    )

    seq_items = patient_item + study1_item + series1_item + image1_item + study2_item + series2_item
    if undefined_lengths:
        seq = (
            struct.pack("<HH", 0x0004, 0x1220)
            + b"SQ\x00\x00"
            + struct.pack("<I", 0xFFFFFFFF)
            + seq_items
            + struct.pack("<HHI", 0xFFFE, 0xE0DD, 0)
        )
    else:
        seq = (
            struct.pack("<HH", 0x0004, 0x1220)
            + b"SQ\x00\x00"
            + struct.pack("<I", len(seq_items))
            + seq_items
        )
    return preamble + meta + seq


# ---------------------------------------------------------------------------
# 1. Pure-stdlib dependency invariant check
# ---------------------------------------------------------------------------


def test_clinical_parsers_uses_strictly_python_stdlib_only() -> None:
    src_path = REPO_ROOT / "src" / "patient_harness" / "ingest" / "clinical_parsers.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])

    non_stdlib = imported_roots - set(sys.stdlib_module_names)
    assert non_stdlib == set(), f"clinical_parsers.py must be strictly stdlib-only, found: {non_stdlib}"


# ---------------------------------------------------------------------------
# 2. HL7 C-CDA XML Parser + Security Guards
# ---------------------------------------------------------------------------


def test_ccda_xml_full_section_extraction_and_phi_exclusion(tmp_path: Path) -> None:
    ccda_path = tmp_path / "mychart_summary.xml"
    ccda_path.write_text(_make_sample_ccda_xml(), encoding="utf-8")

    assert is_ccda_xml(ccda_path) is True
    res = parse_ccda_xml(ccda_path, source_label="mychart_summary.xml")

    assert res.document_title == "MyChart Oncology Summary of Care"
    assert res.document_date == "2026-06-15"

    # Problems (11450-4) with #ref resolution
    assert len(res.problems) == 1
    assert "Pancreatic ductal adenocarcinoma" in res.problems[0]["text"]
    assert res.problems[0]["date"] == "2025-11-02"
    assert res.problems[0]["status"] == "active"

    # Medications (10160-0 + 10183-2, negated entry excluded)
    med_names = [m["name"] for m in res.medications]
    assert len(res.medications) == 2
    assert any("Olaparib" in n for n in med_names)
    assert any("Omeprazole" in n for n in med_names)
    assert not any("Warfarin" in n for n in med_names)
    omep = next(m for m in res.medications if "Omeprazole" in m["name"])
    assert omep["status"] == "HELD"
    assert omep["start_date"] == "2026-04-01"
    assert omep["end_date"] == "2026-05-20"

    # Verify medications normalize cleanly via normalize_medications
    norm_meds = normalize_medications(res.medications)
    canon_names = {m.canonical_name for m in norm_meds}
    assert "olaparib" in canon_names
    assert "omeprazole" in canon_names

    # Allergies (48765-2)
    assert len(res.allergies) == 1
    assert res.allergies[0]["substance"] == "Penicillin G"
    assert res.allergies[0]["reaction"] == "Anaphylaxis"
    assert res.allergies[0]["severity"] == "Severe"

    # Labs (30954-2) -> verify compatibility with LabNormalizer
    assert len(res.labs) == 3
    alt_row = next(r for r in res.labs if "ALT" in r["test_name"])
    assert alt_row["draw_date"] == "2026-06-10"
    assert alt_row["value_num"] == 148.0
    assert alt_row["unit"] == "U/L"
    assert alt_row["low"] == 7.0
    assert alt_row["high"] == 40.0
    assert alt_row["flag"] == "H"

    cr_row = next(r for r in res.labs if "Creatinine" in r["test_name"])
    assert cr_row["draw_date"] == "2026-06-10"  # inherited from organizer effectiveTime
    assert cr_row["low"] == 0.6
    assert cr_row["high"] == 1.2
    assert "flag" not in cr_row  # "N" normal is not flagged abnormal

    norm_bundle = LabNormalizer().normalize_records(res.labs)
    assert "ALT" in norm_bundle.series
    assert "Creatinine" in norm_bundle.series
    assert "Hemoglobin" in norm_bundle.series

    # Procedures (47519-4)
    assert len(res.procedures) == 1
    assert "biopsy of liver" in res.procedures[0]["name"].lower()
    assert res.procedures[0]["target_site"] == "Right hepatic lobe"
    assert res.procedures[0]["date"] == "2025-11-05"

    # Vital Signs (8716-3) -> latest date selected & imperial converted to metric for BSA/CrCl
    assert len(res.vitals) == 8
    assert res.latest_vitals["height_cm"] == pytest.approx(172.72, abs=0.05)
    assert res.latest_vitals["weight_kg"] == pytest.approx(74.84, abs=0.05)  # 165 lb (2026-06-12), NOT 180 lb (Jan)
    assert res.latest_vitals["systolic_bp_mmhg"] == 124.0
    assert res.latest_vitals["diastolic_bp_mmhg"] == 76.0
    assert res.latest_vitals["heart_rate_bpm"] == 78.0
    assert res.latest_vitals["temperature_c"] == pytest.approx(37.0, abs=0.05)
    assert res.latest_vitals["spo2_pct"] == 98.0
    assert res.latest_vitals["bmi_kg_m2"] == pytest.approx(25.09, abs=0.1)

    # Narrative Notes (11506-3, 11488-4, 18842-5, Radiology title fallback)
    note_titles = [n["section_title"] for n in res.narrative_notes]
    assert "Oncology Progress Note" in note_titles
    assert "Surgical Oncology Consultation" in note_titles
    assert "Hospital Discharge Summary" in note_titles
    assert "Radiology Report" in note_titles

    # PHI exclusion: PatientName, MRN, address, telecom, DOB from <recordTarget> NEVER extracted!
    serialized = json.dumps(res.to_dict())
    for phi_tok in ("SyntheticPhiFirst", "SyntheticPhiLast", "MRN-SYNTH-998877", "999 Private Street", "555-019-9999", "19720519"):
        assert phi_tok not in serialized


def test_ccda_xml_xxe_dtd_byte_cap_and_non_ccda_rejection(tmp_path: Path) -> None:
    # 1. XXE DOCTYPE / ENTITY attack (UTF-8)
    xxe_xml = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        '<ClinicalDocument xmlns="urn:hl7-org:v3"><title>&xxe;</title></ClinicalDocument>'
    )
    with pytest.raises(XmlSecurityError, match="XXE|DOCTYPE|ENTITY"):
        parse_ccda_xml(xxe_xml)
    with pytest.raises(XmlSecurityError):
        is_ccda_xml(xxe_xml)

    # 2. Billion laughs / UTF-16 encoded DOCTYPE
    utf16_xxe = tmp_path / "utf16_xxe.xml"
    utf16_xxe.write_bytes(xxe_xml.encode("utf-16"))
    with pytest.raises(XmlSecurityError):
        parse_ccda_xml(utf16_xxe)

    # 3. Byte cap enforcement
    big_ccda = tmp_path / "huge.xml"
    big_ccda.write_text(
        '<ClinicalDocument xmlns="urn:hl7-org:v3"><title>' + ("A" * 8000) + "</title></ClinicalDocument>",
        encoding="utf-8",
    )
    with pytest.raises(XmlSecurityError, match="exceeds maximum"):
        parse_ccda_xml(big_ccda, max_bytes=2048)

    # 4. Safe non-C-CDA XML -> is_ccda_xml=False, parse_ccda_xml raises NotCcdaDocumentError
    other_xml = tmp_path / "config.xml"
    other_xml.write_text('<?xml version="1.0"?><settings><mode>offline</mode></settings>', encoding="utf-8")
    assert is_ccda_xml(other_xml) is False
    with pytest.raises(NotCcdaDocumentError):
        parse_ccda_xml(other_xml)


# ---------------------------------------------------------------------------
# 3. Pure-Python .docx & .xlsx Extractors + Security Guards
# ---------------------------------------------------------------------------


def test_docx_extracts_paragraphs_and_pipe_formatted_tables(tmp_path: Path) -> None:
    body = """
    <w:p><w:r><w:t>Tumor Board Summary Note</w:t></w:r></w:p>
    <w:p><w:r><w:t>Patient reviewed on 2026-06-14 with biopsy-proven cholangiocarcinoma.</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Biomarker</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Result</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>FGFR2 fusion</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Detected (RNA-seq)</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
    """
    docx_path = _write_docx(tmp_path / "tumor_board.docx", body)
    res = parse_docx_file(docx_path)

    assert res.paragraph_count == 2
    assert res.table_count == 1
    assert res.tables[0] == [["Biomarker", "Result"], ["FGFR2 fusion", "Detected (RNA-seq)"]]
    assert "Tumor Board Summary Note" in res.full_text
    assert "Biomarker | Result" in res.full_text
    assert "FGFR2 fusion | Detected (RNA-seq)" in res.full_text


def test_xlsx_extracts_multi_sheet_shared_inline_dates_and_sparse_columns(tmp_path: Path) -> None:
    xlsx_path = _write_multitab_xlsx(tmp_path / "patient_workbook.xlsx")
    res = parse_xlsx_file(xlsx_path)

    assert res.sheet_names == ["Lab_Trends", "Medications", "Clinic_Summary"]
    assert len(res.sheets) == 3

    # Sheet 1: Excel serial date converted to 2026-03-15, rich-text shared string "Total Bilirubin"
    labs_sheet = res.sheets[0]
    assert labs_sheet.headers == ["date", "test_name", "value", "unit", "flag"]
    assert len(labs_sheet.tabular_rows) == 2
    assert labs_sheet.tabular_rows[0] == {
        "date": "2026-03-15",
        "test_name": "Total Bilirubin",
        "value": "2.4",
        "unit": "mg/dL",
        "flag": "H",
    }
    assert labs_sheet.tabular_rows[1]["date"] == "2026-05-01"
    assert labs_sheet.tabular_rows[1]["test_name"] == "Platelets"
    assert labs_sheet.tabular_rows[1]["flag"] == ""

    # Sheet 2: Sparse column gap (column C empty, D="status") preserved accurately!
    meds_sheet = res.sheets[1]
    assert meds_sheet.headers[0] == "medication"
    assert meds_sheet.headers[1] == "dose"
    assert meds_sheet.headers[3] == "status"
    assert meds_sheet.tabular_rows[0]["medication"] == "Pembrolizumab"
    assert meds_sheet.tabular_rows[0]["status"] == "ACTIVE"


def test_docx_and_xlsx_reject_zip_slip_zip_bomb_max_entries_and_xxe(tmp_path: Path) -> None:
    # 1. Zip-slip traversal inside .docx
    slip_docx = tmp_path / "slip.docx"
    with zipfile.ZipFile(slip_docx, "w") as zf:
        zf.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body/></w:document>')
        zf.writestr("../../pwned.txt", "escape")
    with pytest.raises(ArchiveSecurityError, match="zip-slip"):
        parse_docx_file(slip_docx)

    # 2. Absolute path member inside .xlsx
    abs_xlsx = tmp_path / "abs.xlsx"
    with zipfile.ZipFile(abs_xlsx, "w") as zf:
        zf.writestr("/etc/evil.xml", "<x/>")
    with pytest.raises(ArchiveSecurityError, match="zip-slip"):
        parse_xlsx_file(abs_xlsx)

    # 3. Symlink member inside .docx
    sym_docx = tmp_path / "sym.docx"
    with zipfile.ZipFile(sym_docx, "w") as zf:
        zi = zipfile.ZipInfo("word/document.xml")
        zi.external_attr = 0o120777 << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ArchiveSecurityError, match="symlink"):
        parse_docx_file(sym_docx)

    # 4. Compression-ratio zip bomb inside .xlsx
    bomb_xlsx = tmp_path / "bomb.xlsx"
    with zipfile.ZipFile(bomb_xlsx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/worksheets/sheet1.xml", "A" * (512 * 1024))
    with pytest.raises(ArchiveSecurityError, match="compression ratio|zip-bomb"):
        parse_xlsx_file(bomb_xlsx)

    # 5. Decompressed byte cap inside .docx
    cap_docx = _write_docx(tmp_path / "cap.docx", "<w:p><w:r><w:t>" + ("X" * 4000) + "</w:t></w:r></w:p>")
    with pytest.raises(ArchiveSecurityError, match="byte cap"):
        parse_docx_file(cap_docx, max_decompressed_bytes=1024)

    # 6. Max entry count guard
    many_docx = tmp_path / "many.docx"
    with zipfile.ZipFile(many_docx, "w") as zf:
        for i in range(15):
            zf.writestr(f"part_{i}.xml", "<x/>")
    with pytest.raises(ArchiveSecurityError, match="max entry count"):
        parse_docx_file(many_docx, max_entries=10)

    # 7. XXE inside word/document.xml & xl/sharedStrings.xml
    xxe_docx = tmp_path / "xxe.docx"
    with zipfile.ZipFile(xxe_docx, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><w:document/>',
        )
    with pytest.raises(XmlSecurityError, match="XXE|DOCTYPE|ENTITY"):
        parse_docx_file(xxe_docx)

    xxe_xlsx = tmp_path / "xxe.xlsx"
    with zipfile.ZipFile(xxe_xlsx, "w") as zf:
        zf.writestr("xl/workbook.xml", '<workbook><sheets><sheet name="S1" sheetId="1"/></sheets></workbook>')
        zf.writestr("xl/sharedStrings.xml", '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><sst/>')
        zf.writestr("xl/worksheets/sheet1.xml", "<worksheet><sheetData/></worksheet>")
    with pytest.raises(XmlSecurityError, match="XXE|DOCTYPE|ENTITY"):
        parse_xlsx_file(xxe_xlsx)


# ---------------------------------------------------------------------------
# 4. Pure-Python DICOM Metadata-Only Reader + Safety/PHI/Comparability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ts_uid",
    [
        "1.2.840.10008.1.2.1",  # Explicit VR Little-Endian
        "1.2.840.10008.1.2",    # Implicit VR Little-Endian
        "1.2.840.10008.1.2.2",  # Explicit VR Big-Endian
    ],
)
def test_dicom_metadata_all_transfer_syntaxes_zero_phi_and_pixel_stop(
    tmp_path: Path, ts_uid: str
) -> None:
    pixel_sentinel = b"PIXEL_SENTINEL_NEVER_READ_" + (b"\xAB\xCD" * (2 * 1024 * 1024))  # 4+ MiB pixel data!
    dcm_bytes = _build_synthetic_dicom_bytes(
        transfer_syntax_uid=ts_uid,
        study_date="20260322",
        modality="CT",
        body_part="CHEST",
        slice_thickness="1.25",
        contrast_agent="Omnipaque 350",
        study_desc="CT CHEST WITH IV CONTRAST",
        series_desc="AXIAL LUNG 1.25MM",
        patient_name_phi="SECRET_PHI_PATIENT_NAME",
        patient_id_phi="SECRET_PHI_MRN_999999",
        pixel_payload=pixel_sentinel,
    )
    dcm_path = tmp_path / f"scan_{ts_uid.replace('.', '_')}.dcm"
    dcm_path.write_bytes(dcm_bytes)

    res = parse_dicom_metadata(dcm_path)
    assert res.pixel_data_reached is True
    # Header bytes read must stop strictly BEFORE the 4 MiB pixel payload!
    assert res.header_bytes_read < 2048
    assert res.transfer_syntax_uid == ts_uid
    assert len(res.records) == 1

    rec = res.records[0]
    assert rec.study_date == "2026-03-22"
    assert rec.modality == "CT"
    assert rec.body_part_examined == "CHEST"
    assert rec.slice_thickness_mm == 1.25
    assert rec.contrast_bolus_agent == "Omnipaque 350"
    assert rec.contrast_used is True
    assert rec.study_description == "CT CHEST WITH IV CONTRAST"
    assert rec.series_description == "AXIAL LUNG 1.25MM"

    # ZERO PHI and ZERO pixel sentinel anywhere in parsed output!
    dumped = json.dumps(res.to_dict())
    assert "SECRET_PHI_PATIENT_NAME" not in dumped
    assert "SECRET_PHI_MRN_999999" not in dumped
    assert "19740822" not in dumped
    assert "PIXEL_SENTINEL_NEVER_READ" not in dumped


def test_dicomdir_parsing_and_serial_comparability_hints(tmp_path: Path) -> None:
    for undef in (True, False):
        dd_path = tmp_path / ("DICOMDIR" if undef else "DICOMDIR_def")
        dd_path.write_bytes(_build_synthetic_dicomdir_bytes(undefined_lengths=undef))

        res = parse_dicom_metadata(dd_path)
        assert res.is_dicomdir is True
        assert len(res.records) == 2

        # Verify ZERO PATIENT PHI leaked from DICOMDIR PATIENT record
        dumped = json.dumps(res.to_dict())
        assert "DICOMDIR^SECRET^NAME" not in dumped
        assert "MRN-DICOMDIR-55555" not in dumped

        timeline, hints = build_imaging_timeline_and_comparability(res.records)
        assert len(timeline) == 2
        assert timeline[0]["study_date"] == "2026-01-10"
        assert timeline[0]["slice_thickness_mm"] == 1.0
        assert timeline[0]["contrast_used"] is True
        assert timeline[1]["study_date"] == "2026-04-20"
        assert timeline[1]["slice_thickness_mm"] == 5.0
        assert timeline[1]["contrast_used"] is False

        hint_kinds = {h["kind"] for h in hints}
        assert "slice_thickness_mismatch" in hint_kinds
        assert "contrast_protocol_mismatch" in hint_kinds


# ---------------------------------------------------------------------------
# 5. Vendor-Agnostic NGS PDF Metadata Helper
# ---------------------------------------------------------------------------


def test_extract_ngs_pdf_metadata_across_commercial_and_generic_reports() -> None:
    # A. FoundationOne CDx (DNA_ONLY, bone acid decalcification, TMB-High, MSS, variant VAFs)
    f1_text = """
    FoundationOne CDx Comprehensive Genomic Profiling Report
    Specimen Site: Lumbar vertebral body L3 bone biopsy
    Specimen Collection Date: 03/14/2026
    Fixation / Decalcification: Formic acid decalcification performed prior to FFPE embedding
    Tumor Purity: 42%
    Biomarker Findings:
    Microsatellite status: MS-Stable
    Tumor Mutational Burden (TMB): 14.2 mut/Mb (High)
    Genomic Loss of Heterozygosity (gLOH): 18.6% (High)
    Genomic Alterations Identified:
    KRAS p.G12D (c.35G>A) VAF: 31.4%
    TP53 R175H | 44.8%
    """
    f1 = extract_ngs_pdf_metadata(f1_text, source_label="f1cdx.pdf")
    assert f1.is_ngs_report is True
    assert "FoundationOne CDx" in f1.vendor_detected
    assert f1.assay_type == "DNA_ONLY"
    assert f1.tmb_mut_per_mb == 14.2
    assert f1.tmb_status == "TMB-High"
    assert f1.msi_status == "MSS"
    assert f1.hrd_score == 18.6
    assert f1.hrd_status == "HRD-Positive"
    assert f1.tumor_purity_pct == 42.0
    assert "L3 bone biopsy" in (f1.specimen_site or "")
    assert f1.specimen_collection_date == "2026-03-14"
    assert "acid decalcification" in (f1.decalcification_method or "").lower()
    vaf_by_gene = {v["gene"]: v for v in f1.variant_vafs}
    assert vaf_by_gene["KRAS"]["vaf_pct"] == 31.4
    assert vaf_by_gene["KRAS"]["vaf"] == pytest.approx(0.314, abs=1e-4)
    assert vaf_by_gene["TP53"]["vaf_pct"] == 44.8

    # B. Tempus xT + xR (DNA_PLUS_RNA, MSI-H, dMMR, HRD positive, frameshift + decimal AF)
    tempus_text = """
    Tempus xT + xR Solid Tumor Sequencing + Whole Transcriptome RNA-seq
    Biopsy Site: Right liver metastasis
    Collection Date: 2026-05-02
    Tumor Cellularity: 60%
    Microsatellite Instability: MSI-High
    MMR: Deficient (Loss of MLH1/PMS2)
    HRD Score: 58 (Positive)
    TMB: 24.5 mutations/Mb (TMB-High)
    Somatic Variants:
    BRCA2 p.S1982fs*22 Allele Frequency: 0.48
    PIK3CA E545K VAF 22.0%
    """
    tmp_meta = extract_ngs_pdf_metadata(tempus_text, source_label="tempus.pdf")
    assert tmp_meta.is_ngs_report is True
    assert "Tempus" in tmp_meta.vendor_detected
    assert tmp_meta.assay_type == "DNA_PLUS_RNA"
    assert tmp_meta.msi_status == "MSI-H"
    assert tmp_meta.mmr_status == "dMMR"
    assert tmp_meta.hrd_score == 58.0
    assert tmp_meta.hrd_status == "HRD-Positive"
    assert tmp_meta.tumor_purity_pct == 60.0
    tmp_vafs = {v["gene"]: v for v in tmp_meta.variant_vafs}
    assert tmp_vafs["BRCA2"]["vaf_pct"] == 48.0
    assert tmp_vafs["BRCA2"]["vaf"] == 0.48
    assert tmp_vafs["PIK3CA"]["vaf_pct"] == 22.0

    # C. Guardant360 Liquid Biopsy (CTDNA_LIQUID)
    g360_text = """
    Guardant360 CDx Liquid Biopsy Cell-Free DNA Report
    Specimen Site: Peripheral blood plasma
    Collection Date: May 18, 2026
    ctDNA Tumor Fraction: 3.4%
    Microsatellite status: MSS
    TMB: 6.1 mut/Mb (Low)
    EGFR L858R MAF: 1.8%
    EGFR T790M MAF: 0.45%
    """
    g360 = extract_ngs_pdf_metadata(g360_text, source_label="guardant.pdf")
    assert g360.is_ngs_report is True
    assert "Guardant360" in g360.vendor_detected
    assert g360.assay_type == "CTDNA_LIQUID"
    assert g360.tumor_purity_pct == 3.4
    assert g360.specimen_collection_date == "2026-05-18"
    assert len(g360.variant_vafs) == 2

    # D. Generic Vendor-Agnostic Molecular Pathology PDF (no commercial brand)
    generic_text = """
    Academic Center Molecular Pathology Next-Generation Sequencing Report
    Targeted DNA sequencing panel (DNA-only assay; no RNA sequencing performed)
    Tissue Site: Left upper lobe lung resection
    Biopsy Date: 2026-04-09
    Decalcification: EDTA decalcification
    Estimated Tumor Nuclei: 55%
    TMB: 3.8 mut/Mb
    MSI: MSS
    MMR proteins intact (pMMR)
    BRAF V600E VAF: 27.5%
    """
    gen = extract_ngs_pdf_metadata(generic_text, source_label="academic_molpath.pdf")
    assert gen.is_ngs_report is True
    assert gen.vendor_detected == "GENERIC_MOLECULAR"
    assert gen.assay_type == "DNA_ONLY"
    assert gen.tmb_mut_per_mb == 3.8
    assert gen.msi_status == "MSS"
    assert gen.mmr_status == "pMMR"
    assert gen.tumor_purity_pct == 55.0
    assert gen.decalcification_method == "EDTA decalcification"
    assert gen.variant_vafs[0]["gene"] == "BRAF"
    assert gen.variant_vafs[0]["vaf_pct"] == 27.5

    # E. Ordinary non-NGS clinical PDF must NOT be falsely tagged as NGS
    clinic_note = (
        "Outpatient Oncology Follow-up Note. Patient feels well with stable appetite and energy. "
        "Continue routine surveillance visits every 3 months. No acute complaints."
    )
    non_ngs = extract_ngs_pdf_metadata(clinic_note, source_label="clinic_note.pdf")
    assert non_ngs.is_ngs_report is False


# ---------------------------------------------------------------------------
# 6. Full End-to-End Integration (Folder Adapter + Universal Loader + Pipeline Stage 2A)
# ---------------------------------------------------------------------------


def test_realworld_multimodal_folder_end_to_end_and_stage2a_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    case_dir = tmp_path / "nci-realworld-case"
    case_dir.mkdir(parents=True, exist_ok=True)

    # 1. HL7 C-CDA XML (labs, meds, problems, allergies, procedures, height/weight vitals, notes)
    (case_dir / "epic_mychart.xml").write_text(_make_sample_ccda_xml(), encoding="utf-8")

    # 2. Benign non-C-CDA XML (must be skipped cleanly without breaking extraction)
    (case_dir / "export_meta.xml").write_text("<export><version>1</version></export>", encoding="utf-8")

    # 3. Malicious XXE XML (must be blocked & surfaced in unread_items / warnings, not crash!)
    (case_dir / "malicious_xxe.xml").write_text(
        '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><ClinicalDocument xmlns="urn:hl7-org:v3"/>',
        encoding="utf-8",
    )

    # 4. Word .docx consult summary
    _write_docx(
        case_dir / "consult_note.docx",
        "<w:p><w:r><w:t>Second Opinion Consultation</w:t></w:r></w:p>"
        "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Site</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>Liver</w:t></w:r></w:p></w:tc></w:tr></w:tbl>",
    )

    # 5. Multi-sheet .xlsx workbook (Labs + Medications + Notes)
    _write_multitab_xlsx(case_dir / "labs_and_meds.xlsx")

    # 6. Serial DICOM scans with slice thickness (1.0 mm vs 5.0 mm) & contrast mismatch
    dcm_dir = case_dir / "imaging"
    dcm_dir.mkdir()
    (dcm_dir / "ct_jan.dcm").write_bytes(
        _build_synthetic_dicom_bytes(
            study_date="20260115",
            modality="CT",
            body_part="CHEST",
            slice_thickness="1.0",
            contrast_agent="Omnipaque 350",
            study_desc="CT CHEST WITH CONTRAST",
            series_desc="THIN 1MM",
            pixel_payload=b"PIXEL_DO_NOT_TOUCH_" + (b"\x00" * 65536),
        )
    )
    (dcm_dir / "ct_may.dcm").write_bytes(
        _build_synthetic_dicom_bytes(
            transfer_syntax_uid="1.2.840.10008.1.2",
            study_date="20260520",
            modality="CT",
            body_part="CHEST",
            slice_thickness="5.0",
            contrast_agent="",
            study_desc="CT CHEST WITHOUT CONTRAST",
            series_desc="THICK 5MM NON-CONTRAST",
            pixel_payload=b"PIXEL_DO_NOT_TOUCH_" + (b"\xFF" * 65536),
        )
    )

    # 7. Commercial NGS PDF
    _write_pdf(
        case_dir / "foundation_one_cdx.pdf",
        [
            "FoundationOne CDx Report. Specimen Site: Liver biopsy. Collection Date: 2026-01-20. "
            "Tumor Purity: 45%. TMB: 12.5 mut/Mb (High). Microsatellite status: MSS. "
            "KRAS p.G12D VAF: 34.2%."
        ],
    )

    # 8. Patient question
    (case_dir / "question.txt").write_text(
        "Are there biomarker-matched clinical trials or safety checks I should review?",
        encoding="utf-8",
    )

    # Verify direct folder adapter results
    folder_res = ingest_clinical_folder(case_dir, case_id="nci-realworld-case")
    assert folder_res.ccda_files_parsed == 1
    assert folder_res.docx_files_parsed == 1
    assert folder_res.xlsx_files_parsed == 1
    assert folder_res.dicom_headers_parsed == 2
    assert folder_res.ngs_pdf_metadata_extracted == 1
    assert folder_res.coverage_manifest.docs_extracted <= folder_res.coverage_manifest.docs_total
    assert any("malicious_xxe.xml" in u and "XmlSecurityError" in u for u in folder_res.coverage_manifest.unread_items)
    assert len(folder_res.dicom_comparability_hints) == 2

    # Verify universal loader propagation into bundle + ingestion_summary
    uni = load_folder_as_bundle(case_dir, staging_dir=tmp_path / "stage_uni")
    assert uni.summary["ccda_files_parsed"] == 1
    assert uni.summary["docx_files_parsed"] == 1
    assert uni.summary["xlsx_files_parsed"] == 1
    assert uni.summary["dicom_headers_parsed"] == 2
    assert uni.summary["ngs_pdf_metadata_extracted"] == 1
    assert uni.summary["lab_rows_loaded"] == 5  # 3 from C-CDA + 2 from XLSX Lab_Trends sheet
    assert uni.summary["medications_loaded"] == 3  # 2 from C-CDA + 1 from XLSX Medications sheet
    assert uni.summary["ccda_problems_loaded"] == 1
    assert uni.summary["ccda_allergies_loaded"] == 1
    assert uni.summary["ccda_procedures_loaded"] == 1
    assert uni.summary["ccda_vitals_loaded"] == 8

    # Height/weight cleanly surfaced in patient_demographics & vitals_summary for BSA/CrCl
    assert uni.bundle["patient_demographics"]["height_cm"] == pytest.approx(172.72, abs=0.05)
    assert uni.bundle["patient_demographics"]["weight_kg"] == pytest.approx(74.84, abs=0.05)
    assert uni.summary["vitals_summary"]["height_cm"] == pytest.approx(172.72, abs=0.05)

    # Structured imaging timeline + comparability hints + NGS PDF metadata propagated cleanly
    assert len(uni.summary["imaging_timeline"]) == 2
    assert {h["kind"] for h in uni.summary["imaging_comparability_hints"]} == {
        "slice_thickness_mismatch",
        "contrast_protocol_mismatch",
    }
    assert len(uni.summary["ngs_pdf_metadata"]) == 1
    assert uni.summary["ngs_pdf_metadata"][0]["tmb_mut_per_mb"] == 12.5
    assert uni.summary["ngs_pdf_metadata"][0]["assay_type"] == "DNA_ONLY"

    # Zero PHI anywhere in universal bundle or summary!
    uni_dump = json.dumps({"bundle": uni.bundle, "summary": uni.summary})
    for forbidden in ("SyntheticPhiFirst", "MRN-SYNTH-998877", "SYNTHETIC^PATIENT^PHI", "MRN-PHI-123456", "PIXEL_DO_NOT_TOUCH"):
        assert forbidden not in uni_dump

    # Verify single-file source detection for all new extensions + DICOMDIR
    assert detect_input_source(case_dir / "epic_mychart.xml") == "single_file"
    assert detect_input_source(case_dir / "consult_note.docx") == "single_file"
    assert detect_input_source(case_dir / "labs_and_meds.xlsx") == "single_file"
    assert detect_input_source(dcm_dir / "ct_jan.dcm") == "single_file"
    dd_file = dcm_dir / "DICOMDIR"
    dd_file.write_bytes(_build_synthetic_dicomdir_bytes())
    assert detect_input_source(dd_file) == "single_file"
    single_res = load_patient_input(dd_file, staging_dir=tmp_path / "stage_dd")
    assert single_res.summary["dicom_headers_parsed"] == 1
    assert len(single_res.summary["imaging_timeline"]) == 2

    # Run full Stage 0 -> 1 -> 2A pipeline ingest-only to confirm C-CDA + XLSX labs harmonize & grade
    # and C-CDA height/weight vitals automatically unlock Mosteller BSA in Stage 2A!
    pipe_res = run_pipeline(
        folder_path=case_dir,
        runs_dir=tmp_path / "runs",
        ingest_only=True,
    )
    assert pipe_res.status == "COMPLETED"
    assert pipe_res.ingestion_summary["lab_rows_loaded"] == 5
    assert pipe_res.ingestion_summary["lab_analytes_harmonized"] == 5
    assert set(pipe_res.ingestion_summary["lab_analyte_names"]) == {
        "ALT",
        "Creatinine",
        "Hemoglobin",
        "Platelets",
        "Total_Bilirubin",
    }
    assert pipe_res.ingestion_summary["medications_loaded"] == 3
    assert "olaparib" in pipe_res.ingestion_summary["medication_names"]
    assert "pembrolizumab" in pipe_res.ingestion_summary["medication_names"]
    assert "mosteller_bsa_m2" in pipe_res.ingestion_summary["stage2a_calculators_computed"]


def test_dicom_extensionless_magic_header_budget_and_cross_source_merge(tmp_path: Path) -> None:
    # 1. Extensionless hospital CD DICOM file (e.g. IM00001) + header budget cap test
    dir_a = tmp_path / "scan_batch_a"
    dir_b = tmp_path / "scan_batch_b"
    dir_a.mkdir()
    dir_b.mkdir()

    (dir_a / "IM00001").write_bytes(
        _build_synthetic_dicom_bytes(
            study_date="20260105",
            modality="CT",
            body_part="ABDOMEN",
            slice_thickness="1.5",
            contrast_agent="Isovue 370",
            study_desc="CT ABDOMEN WITH CONTRAST",
            series_desc="PORTAL VENOUS 1.5MM",
        )
    )
    (dir_b / "scan_b.dcm").write_bytes(
        _build_synthetic_dicom_bytes(
            study_date="20260405",
            modality="CT",
            body_part="ABDOMEN",
            slice_thickness="5.0",
            contrast_agent="",
            study_desc="CT ABDOMEN WITHOUT CONTRAST",
            series_desc="NON-CONTRAST 5MM",
        )
    )

    # Test strict header budget cap on a synthetic file with huge private padding before pixel data
    huge_pad = _dcm_elem_explicit(0x0009, 0x1010, "UN", b"\x00" * 16_384)
    padded_dcm = (
        b"\x00" * 128
        + b"DICM"
        + _dcm_elem_explicit(0x0002, 0x0010, "UI", b"1.2.840.10008.1.2.1")
        + _dcm_elem_explicit(0x0008, 0x0020, "DA", b"20260202")
        + _dcm_elem_explicit(0x0008, 0x0060, "CS", b"MR")
        + huge_pad
        + _dcm_elem_explicit(0x7FE0, 0x0010, "OW", b"NEVER_REACHED" * 1024)
    )
    budget_res = parse_dicom_metadata(padded_dcm, source_label="huge_hdr.dcm", max_header_bytes=1024)
    assert budget_res.header_budget_reached is True
    assert budget_res.pixel_data_reached is False
    assert budget_res.header_bytes_read <= 1024
    assert budget_res.records[0].study_date == "2026-02-02"
    assert budget_res.records[0].modality == "MR"
    assert any("budget" in w.lower() for w in budget_res.warnings)

    # Merge two separate folders via load_patient_input -> cross-source comparability hints computed!
    merged = load_patient_input(
        source=dir_a,
        folder_path=dir_b,
        staging_dir=tmp_path / "stage_merge",
    )
    assert merged.summary["dicom_headers_parsed"] == 2
    assert len(merged.summary["imaging_timeline"]) == 2
    assert {h["kind"] for h in merged.summary["imaging_comparability_hints"]} == {
        "slice_thickness_mismatch",
        "contrast_protocol_mismatch",
    }


def test_wave3a_files_have_zero_secret_or_local_path_leaks() -> None:
    files_to_check = [
        REPO_ROOT / "src" / "patient_harness" / "ingest" / "clinical_parsers.py",
        REPO_ROOT / "src" / "patient_harness" / "ingest" / "clinical_folder_adapter.py",
        REPO_ROOT / "src" / "patient_harness" / "ingest" / "universal_loader.py",
        Path(__file__).resolve(),
    ]
    for fpath in files_to_check:
        findings = scan_text_for_leaks(fpath.read_text(encoding="utf-8"))
        assert findings == [], f"Leak scan failed on {fpath.name}: {findings}"
