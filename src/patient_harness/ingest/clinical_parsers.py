"""Stdlib-only real-world clinical record parsers for Stage 1 ingestion.

Provides 4 deterministic, security-hardened parsers implemented using strictly
Python standard library modules (zero external dependencies):

1. **HL7 CDA / C-CDA XML** (``parse_ccda_xml``, ``is_ccda_xml``):
   Extracts Problems (``11450-4``), Medications (``10160-0``, ``10183-2``),
   Allergies (``48765-2``), Lab Results (``30954-2``), Procedures (``47519-4``),
   Vital Signs (``8716-3`` with canonical ``height_cm`` / ``weight_kg`` for
   BSA/CrCl), and Narrative Notes (Progress ``11506-3``, Consult ``11488-4``,
   Discharge ``18842-5``, Radiology/Pathology) from Epic MyChart, Cerner, and
   VA Blue Button XML exports. Rejects XML DOCTYPE/ENTITY (XXE) and enforces
   strict byte caps.

2. **Pure-Python OOXML ``.docx`` & ``.xlsx``** (``parse_docx_file``, ``parse_xlsx_file``):
   Extracts Word paragraphs & pipe-formatted tables from ``word/document.xml``
   and Excel multi-sheet tabular data (shared strings, inline strings, numeric
   cells, Excel date serials, sparse column refs) with zip-slip, symlink,
   max-entry, decompressed byte-cap, compression-ratio zip-bomb, and XXE guards.

3. **Pure-Python DICOM Metadata-Only Header Reader** (``parse_dicom_metadata``,
   ``build_imaging_timeline_and_comparability``):
   Supports Explicit VR Little-Endian, Implicit VR Little-Endian, Explicit VR
   Big-Endian, and ``DICOMDIR`` Directory Record Sequence ``(0004,1220)``.
   Stops IMMEDIATELY at Pixel Data group ``0x7FE0`` (NEVER reads/decodes pixel
   data), enforces a bounded header read budget (512 KiB default), extracts
   ONLY non-PHI technical tags (never PatientName ``0010,0010`` or PatientID
   ``0010,0020``), and flags serial slice-thickness / contrast comparability
   mismatches.

4. **Vendor-Agnostic NGS PDF Metadata Extractor** (``extract_ngs_pdf_metadata``):
   Deterministically parses extracted text from commercial CGP or generic
   molecular pathology PDFs (FoundationOne, Tempus, Caris, Guardant360,
   MSK-IMPACT, generic molecular reports) to extract vendor, assay type, TMB,
   MSI/MMR, HRD, tumor purity, specimen site/date/decalcification, and
   variant VAFs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
import hashlib
import io
import math
from pathlib import Path
import posixpath
import re
import struct
from typing import Any, BinaryIO, Literal, Mapping, Optional, Sequence
import xml.etree.ElementTree as ET
import zipfile

# ---------------------------------------------------------------------------
# Security limits & constants
# ---------------------------------------------------------------------------

MAX_XML_BYTES_DEFAULT: int = 25 * 1024 * 1024  # 25 MiB
MAX_OOXML_DECOMPRESSED_BYTES_DEFAULT: int = 50 * 1024 * 1024  # 50 MiB total
MAX_OOXML_ENTRY_BYTES_DEFAULT: int = 20 * 1024 * 1024  # 20 MiB single part
MAX_OOXML_ENTRIES_DEFAULT: int = 2048
MAX_ZIP_COMPRESSION_RATIO_DEFAULT: float = 100.0
ZIP_BOMB_RATIO_MIN_BYTES_DEFAULT: int = 64 * 1024  # 64 KiB
MAX_DICOM_HEADER_BYTES_DEFAULT: int = 512 * 1024  # 512 KiB

_XXE_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_DRIVE_LETTER_RE = re.compile(r"^[A-Za-z]:")
_CELL_REF_RE = re.compile(r"^([A-Za-z]+)(\d+)$")

_HL7_CDA_NS = "urn:hl7-org:v3"


class ClinicalParserSecurityError(ValueError):
    """Raised when an input document violates security invariants (XXE, zip-slip, zip-bomb)."""


class XmlSecurityError(ClinicalParserSecurityError):
    """Raised when an XML document contains forbidden DOCTYPE/ENTITY (XXE) or exceeds byte caps."""


class ArchiveSecurityError(ClinicalParserSecurityError):
    """Raised when an OOXML ZIP archive violates zip-slip, entry count, size, or zip-bomb caps."""


class NotCcdaDocumentError(ValueError):
    """Raised when a well-formed, safe XML document is not an HL7 CDA/C-CDA ClinicalDocument."""


# ---------------------------------------------------------------------------
# Shared XML & OOXML Security Helpers
# ---------------------------------------------------------------------------


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _tag_namespace(tag: str) -> str:
    if tag.startswith("{") and "}" in tag:
        return tag[1 : tag.index("}")]
    return ""


def _decode_xml_bytes(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return raw.decode("utf-32", errors="replace")
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", errors="replace")
    # Detect BOM-less UTF-16LE/BE XML declarations like "<\x00?\x00x\x00m\x00l"
    head = raw[:64]
    if b"\x00<\x00" in head or head.startswith(b"<\x00"):
        encoding = "utf-16-be" if head.startswith(b"\x00<") else "utf-16-le"
        return raw.decode(encoding, errors="replace")
    return raw.decode("utf-8", errors="replace")


def _safe_parse_xml_bytes(
    raw: bytes,
    *,
    max_bytes: int = MAX_XML_BYTES_DEFAULT,
    label: str = "xml",
) -> ET.Element:
    """Parse XML bytes after enforcing byte cap and rejecting DOCTYPE/ENTITY (XXE)."""
    if len(raw) > max_bytes:
        raise XmlSecurityError(
            f"XML document {label!r} exceeds maximum allowed size ({len(raw)} > {max_bytes} bytes)."
        )
    text = _decode_xml_bytes(raw)
    if "\x00" in text:
        raise XmlSecurityError(f"XML document {label!r} contains null bytes (rejected).")
    if _XXE_DECL_RE.search(text):
        raise XmlSecurityError(
            f"XML document {label!r} contains forbidden DOCTYPE/ENTITY declaration (XXE guard)."
        )
    try:
        return ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed XML in {label!r}: {exc}") from exc


def _read_bounded_file_bytes(path: Path, max_bytes: int, *, label: str) -> bytes:
    with path.open("rb") as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise XmlSecurityError(
            f"File {label!r} exceeds maximum allowed size ({max_bytes} bytes)."
        )
    return data


def _validate_zip_member_name(raw_name: str, *, archive_label: str) -> str:
    if "\x00" in raw_name:
        raise ArchiveSecurityError(
            f"Archive {archive_label!r} contains member with null byte: {raw_name!r}"
        )
    normalized = raw_name.replace("\\", "/")
    if normalized.startswith("/") or _DRIVE_LETTER_RE.match(normalized):
        raise ArchiveSecurityError(
            f"Archive {archive_label!r} member uses absolute/drive path (zip-slip blocked): {raw_name!r}"
        )
    parts = [p for p in normalized.split("/") if p not in {"", "."}]
    if any(part == ".." for part in parts):
        raise ArchiveSecurityError(
            f"Archive {archive_label!r} member attempts path traversal (zip-slip blocked): {raw_name!r}"
        )
    return "/".join(parts)


class _SafeOoxmlZip:
    """Context-managed OOXML ZIP reader enforcing zip-slip, entry count, byte-cap, and zip-bomb guards."""

    def __init__(
        self,
        path: Path | str,
        *,
        max_entries: int = MAX_OOXML_ENTRIES_DEFAULT,
        max_decompressed_bytes: int = MAX_OOXML_DECOMPRESSED_BYTES_DEFAULT,
        max_entry_bytes: int = MAX_OOXML_ENTRY_BYTES_DEFAULT,
        max_compression_ratio: float = MAX_ZIP_COMPRESSION_RATIO_DEFAULT,
        ratio_check_min_bytes: int = ZIP_BOMB_RATIO_MIN_BYTES_DEFAULT,
    ) -> None:
        self.path = Path(path)
        self.label = self.path.name
        self.max_entries = int(max_entries)
        self.max_decompressed_bytes = int(max_decompressed_bytes)
        self.max_entry_bytes = int(max_entry_bytes)
        self.max_compression_ratio = float(max_compression_ratio)
        self.ratio_check_min_bytes = int(ratio_check_min_bytes)
        self._zf: Optional[zipfile.ZipFile] = None
        self._members: dict[str, zipfile.ZipInfo] = {}
        self._total_read_bytes = 0

    def __enter__(self) -> "_SafeOoxmlZip":
        try:
            self._zf = zipfile.ZipFile(self.path, "r")
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Invalid ZIP/OOXML archive {self.label!r}: {exc}") from exc
        try:
            infos = self._zf.infolist()
            if len(infos) > self.max_entries:
                raise ArchiveSecurityError(
                    f"Archive {self.label!r} exceeds max entry count ({len(infos)} > {self.max_entries})."
                )
            declared_total = 0
            for info in infos:
                clean_name = _validate_zip_member_name(info.filename, archive_label=self.label)
                unix_mode = (info.external_attr >> 16) & 0o170000
                if unix_mode == 0o120000:
                    raise ArchiveSecurityError(
                        f"Archive {self.label!r} contains symlink member (blocked): {info.filename!r}"
                    )
                if info.is_dir() or not clean_name:
                    continue
                if info.file_size < 0 or info.file_size > self.max_entry_bytes:
                    raise ArchiveSecurityError(
                        f"Archive {self.label!r} member {clean_name!r} exceeds per-entry decompressed byte cap "
                        f"({info.file_size} > {self.max_entry_bytes})."
                    )
                declared_total += int(info.file_size)
                if declared_total > self.max_decompressed_bytes:
                    raise ArchiveSecurityError(
                        f"Archive {self.label!r} exceeds cumulative decompressed byte cap "
                        f"({declared_total} > {self.max_decompressed_bytes})."
                    )
                if info.file_size >= self.ratio_check_min_bytes:
                    if info.compress_size <= 0:
                        raise ArchiveSecurityError(
                            f"Archive {self.label!r} member {clean_name!r} has suspicious zero compressed size "
                            f"(zip-bomb blocked)."
                        )
                    ratio = info.file_size / float(info.compress_size)
                    if ratio > self.max_compression_ratio:
                        raise ArchiveSecurityError(
                            f"Archive {self.label!r} member {clean_name!r} exceeds max compression ratio "
                            f"({ratio:.1f}x > {self.max_compression_ratio:.1f}x; zip-bomb blocked)."
                        )
                self._members[clean_name] = info
        except Exception:
            self._zf.close()
            self._zf = None
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    def member_names(self) -> list[str]:
        return sorted(self._members.keys())

    def has_member(self, name: str) -> bool:
        return name.lstrip("/") in self._members

    def read_member(self, name: str) -> bytes:
        assert self._zf is not None
        key = name.lstrip("/")
        info = self._members.get(key)
        if info is None:
            raise KeyError(f"Archive {self.label!r} missing member {name!r}")
        chunks: list[bytes] = []
        member_read = 0
        compress_denom = max(int(info.compress_size), 1)
        with self._zf.open(info, "r") as fh:
            while True:
                chunk = fh.read(65_536)
                if not chunk:
                    break
                member_read += len(chunk)
                self._total_read_bytes += len(chunk)
                if member_read > self.max_entry_bytes:
                    raise ArchiveSecurityError(
                        f"Archive {self.label!r} member {key!r} exceeded per-entry decompressed byte cap "
                        f"({self.max_entry_bytes} bytes) while streaming."
                    )
                if self._total_read_bytes > self.max_decompressed_bytes:
                    raise ArchiveSecurityError(
                        f"Archive {self.label!r} exceeded cumulative decompressed byte cap "
                        f"({self.max_decompressed_bytes} bytes) while streaming."
                    )
                if member_read >= self.ratio_check_min_bytes:
                    if info.compress_size <= 0 and info.compress_type != zipfile.ZIP_STORED:
                        raise ArchiveSecurityError(
                            f"Archive {self.label!r} member {key!r} flagged as zip-bomb while streaming."
                        )
                    if info.compress_type != zipfile.ZIP_STORED:
                        ratio = member_read / float(compress_denom)
                        if ratio > self.max_compression_ratio:
                            raise ArchiveSecurityError(
                                f"Archive {self.label!r} member {key!r} exceeded compression ratio while streaming "
                                f"({ratio:.1f}x > {self.max_compression_ratio:.1f}x; zip-bomb blocked)."
                            )
                chunks.append(chunk)
        return b"".join(chunks)

    def read_xml(self, name: str) -> ET.Element:
        raw = self.read_member(name)
        return _safe_parse_xml_bytes(
            raw,
            max_bytes=self.max_entry_bytes,
            label=f"{self.label}:{name}",
        )


def _try_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    s = str(val).strip()
    if not s:
        return None
    try:
        fv = float(s.replace(",", ""))
        return fv if math.isfinite(fv) else None
    except ValueError:
        return None


def _parse_hl7_timestamp(raw: Optional[str]) -> Optional[str]:
    """Convert an HL7 TS value (e.g. ``20260315143000-0500`` or ``20260315``) into ``YYYY-MM-DD``."""
    if not raw:
        return None
    cleaned = re.sub(r"[^0-9]", "", raw.strip().split("-", 1)[0].split("+", 1)[0])
    if len(cleaned) >= 8:
        yyyy, mm, dd = cleaned[:4], cleaned[4:6], cleaned[6:8]
        try:
            d = date(int(yyyy), int(mm), int(dd))
            return d.isoformat()
        except ValueError:
            return None
    if len(cleaned) == 6:
        yyyy, mm = cleaned[:4], cleaned[4:6]
        try:
            d = date(int(yyyy), int(mm), 1)
            return d.isoformat()
        except ValueError:
            return None
    # Fallback for already-formatted ISO dates
    iso_m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", raw.strip())
    if iso_m:
        try:
            return date(int(iso_m.group(1)), int(iso_m.group(2)), int(iso_m.group(3))).isoformat()
        except ValueError:
            return None
    return None


def _normalize_text_date(raw: Optional[str]) -> Optional[str]:
    """Normalize common clinical date formats (ISO, US MM/DD/YYYY, Mon DD YYYY) to YYYY-MM-DD."""
    if not raw:
        return None
    s = re.sub(r"\s+", " ", raw.strip())
    if not s:
        return None
    # Strip trailing time portion if present
    s_date = re.sub(r"[T ]\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?(?:Z|[+-]\d{2}:?\d{2})?$", "", s, flags=re.IGNORECASE).strip()
    for fmt in (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%m/%d/%Y",
        "%m-%d-%Y",
        "%m/%d/%y",
        "%d-%b-%Y",
        "%d %b %Y",
        "%b %d, %Y",
        "%b %d %Y",
        "%B %d, %Y",
        "%B %d %Y",
        "%Y%m%d",
    ):
        try:
            return datetime.strptime(s_date, fmt).date().isoformat()
        except ValueError:
            continue
    return _parse_hl7_timestamp(s_date)


# ---------------------------------------------------------------------------
# 1. HL7 CDA / C-CDA XML Parser
# ---------------------------------------------------------------------------

CCDA_SECTION_LOINC_MAP: dict[str, str] = {
    # Problems / Diagnoses
    "11450-4": "problems",
    # Medications
    "10160-0": "medications",
    "10183-2": "medications",
    "29549-3": "medications",
    # Allergies / Adverse Reactions
    "48765-2": "allergies",
    # Lab Results
    "30954-2": "labs",
    # Procedures
    "47519-4": "procedures",
    # Vital Signs
    "8716-3": "vitals",
    # Functional Status & Social History
    "47420-5": "functional_status",
    "29762-2": "social_history",
    # Narrative Clinical Notes
    "11506-3": "narrative_progress",
    "11488-4": "narrative_consult",
    "18842-5": "narrative_discharge",
    "34117-2": "narrative_hp",
    "51847-2": "narrative_assessment",
    "51848-0": "narrative_assessment",
    "18776-5": "narrative_plan",
    "18748-4": "narrative_radiology",
    "18726-0": "narrative_radiology",
    "11526-1": "narrative_pathology",
    "22034-3": "narrative_pathology",
    "11504-8": "narrative_operative",
    "29299-5": "narrative_reason",
    "46240-8": "narrative_encounters",
}

_PROBLEM_WRAPPER_SNOMED: frozenset[str] = frozenset(
    {"55607006", "404684003", "282291009", "64572001", "418799008", "409586006", "ASSERTION"}
)

_VITAL_LOINC_MAP: dict[str, str] = {
    "8302-2": "height",
    "8306-3": "height",
    "3137-7": "height",
    "29463-7": "weight",
    "3141-9": "weight",
    "3142-7": "weight",
    "39156-5": "bmi",
    "8480-6": "systolic_bp",
    "8462-4": "diastolic_bp",
    "8867-4": "heart_rate",
    "8310-5": "temperature",
    "2708-6": "spo2",
    "59408-5": "spo2",
    "9279-1": "respiratory_rate",
}


@dataclass
class CcdaParseResult:
    """Structured output extracted from an HL7 CDA / C-CDA clinical document."""

    source_label: str
    document_title: str = ""
    document_date: Optional[str] = None
    document_type_code: Optional[str] = None
    sections_found: list[str] = field(default_factory=list)
    problems: list[dict[str, Any]] = field(default_factory=list)
    medications: list[dict[str, Any]] = field(default_factory=list)
    allergies: list[dict[str, Any]] = field(default_factory=list)
    labs: list[dict[str, Any]] = field(default_factory=list)
    procedures: list[dict[str, Any]] = field(default_factory=list)
    vitals: list[dict[str, Any]] = field(default_factory=list)
    latest_vitals: dict[str, Any] = field(default_factory=dict)
    patient_demographics: dict[str, Any] = field(default_factory=dict)
    narrative_notes: list[dict[str, Any]] = field(default_factory=list)
    rendered_text: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _find_child(elem: ET.Element, name: str) -> Optional[ET.Element]:
    for child in elem:
        if _local_name(child.tag) == name:
            return child
    return None


def _find_children(elem: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in elem if _local_name(child.tag) == name]


def _iter_desc(elem: ET.Element, name: str) -> list[ET.Element]:
    return [node for node in elem.iter() if _local_name(node.tag) == name]


def _flatten_elem_text(elem: Optional[ET.Element]) -> str:
    if elem is None:
        return ""
    return " ".join("".join(elem.itertext()).split()).strip()


def _build_id_reference_map(root: ET.Element) -> dict[str, str]:
    """Index XML ``ID``/``id`` attributes inside narrative blocks for ``#ref`` resolution."""
    id_map: dict[str, str] = {}
    for node in root.iter():
        ref_id = node.attrib.get("ID") or node.attrib.get("id")
        if ref_id:
            txt = _flatten_elem_text(node)
            if txt:
                id_map[ref_id.strip()] = txt
    return id_map


def _resolve_text_ref(elem: Optional[ET.Element], id_map: Mapping[str, str]) -> str:
    if elem is None:
        return ""
    for ref in _iter_desc(elem, "reference"):
        val = (ref.attrib.get("value") or "").strip()
        if val.startswith("#"):
            target = id_map.get(val[1:])
            if target:
                return target
    return _flatten_elem_text(elem)


def _extract_code_display(
    code_elem: Optional[ET.Element],
    id_map: Mapping[str, str],
) -> tuple[str, Optional[str], Optional[str]]:
    """Return ``(display_text, code, code_system)`` from an HL7 CD/CE element."""
    if code_elem is None:
        return "", None, None
    code = (code_elem.attrib.get("code") or "").strip() or None
    code_sys = (code_elem.attrib.get("codeSystem") or "").strip() or None
    disp = (code_elem.attrib.get("displayName") or "").strip()
    if not disp:
        orig = _find_child(code_elem, "originalText")
        if orig is not None:
            disp = _resolve_text_ref(orig, id_map)
    if not disp:
        for tr in _find_children(code_elem, "translation"):
            tr_disp = (tr.attrib.get("displayName") or "").strip()
            if tr_disp:
                disp = tr_disp
                if not code and tr.attrib.get("code"):
                    code = tr.attrib["code"].strip()
                break
    if not disp and code:
        disp = code
    return disp, code, code_sys


def _extract_effective_dates(elem: ET.Element) -> tuple[Optional[str], Optional[str]]:
    """Return ``(start_or_point_date, end_date)`` from child ``<effectiveTime>`` elements."""
    start_dt: Optional[str] = None
    end_dt: Optional[str] = None
    for et in _find_children(elem, "effectiveTime"):
        # Skip frequency-only PIVL_TS / EIVL_TS elements for point/interval dates
        xsi_type = ""
        for k, v in et.attrib.items():
            if _local_name(k) == "type":
                xsi_type = v
                break
        if "PIVL" in xsi_type or "EIVL" in xsi_type:
            continue
        direct = _parse_hl7_timestamp(et.attrib.get("value"))
        if direct and start_dt is None:
            start_dt = direct
        low_el = _find_child(et, "low")
        high_el = _find_child(et, "high")
        if low_el is not None:
            low_dt = _parse_hl7_timestamp(low_el.attrib.get("value"))
            if low_dt and start_dt is None:
                start_dt = low_dt
        if high_el is not None:
            high_dt = _parse_hl7_timestamp(high_el.attrib.get("value"))
            if high_dt and end_dt is None:
                end_dt = high_dt
    return start_dt, end_dt


def _render_cda_narrative_text(text_elem: Optional[ET.Element]) -> str:
    """Render a C-CDA ``<text>`` narrative block cleanly preserving tables and lists."""
    if text_elem is None:
        return ""
    lines: list[str] = []

    def _walk(node: ET.Element) -> None:
        lname = _local_name(node.tag)
        if lname == "table":
            for tr in _iter_desc(node, "tr"):
                cells = [
                    _flatten_elem_text(c)
                    for c in tr
                    if _local_name(c.tag) in {"th", "td"}
                ]
                if any(cells):
                    lines.append(" | ".join(cells))
            return
        if lname == "list":
            for item in _find_children(node, "item"):
                itxt = _flatten_elem_text(item)
                if itxt:
                    lines.append(f"- {itxt}")
            return
        if lname in {"paragraph", "caption"}:
            ptxt = _flatten_elem_text(node)
            if ptxt:
                lines.append(ptxt)
            return
        if len(node) == 0:
            ntxt = _flatten_elem_text(node)
            if ntxt:
                lines.append(ntxt)
            return
        if node.text and node.text.strip():
            lines.append(" ".join(node.text.split()))
        for child in node:
            _walk(child)
            if child.tail and child.tail.strip():
                lines.append(" ".join(child.tail.split()))

    _walk(text_elem)
    if not lines:
        fallback = _flatten_elem_text(text_elem)
        return fallback
    # Deduplicate consecutive identical blank/short lines
    cleaned = [ln.strip() for ln in lines if ln.strip()]
    return "\n".join(cleaned)


def _classify_ccda_section(code: Optional[str], title: str) -> Optional[str]:
    if code and code in CCDA_SECTION_LOINC_MAP:
        return CCDA_SECTION_LOINC_MAP[code]
    t = title.strip().lower()
    if not t:
        return None
    if any(k in t for k in ("problem", "diagnos", "active condition")):
        return "problems"
    if any(k in t for k in ("medication", "prescription", "drug list", "discharge med", "home med")):
        return "medications"
    if any(k in t for k in ("allerg", "adverse reaction", "intoleran")):
        return "allergies"
    if any(k in t for k in ("result", "laboratory", "lab data", "labs")):
        return "labs"
    if any(k in t for k in ("procedure", "surger", "intervention")):
        return "procedures"
    if "vital" in t:
        return "vitals"
    if "functional status" in t or "performance status" in t:
        return "functional_status"
    if "social history" in t:
        return "social_history"
    if "progress" in t:
        return "narrative_progress"
    if "consult" in t:
        return "narrative_consult"
    if "discharge" in t:
        return "narrative_discharge"
    if any(k in t for k in ("radiolog", "imaging", "diagnostic imaging")):
        return "narrative_radiology"
    if "patholog" in t:
        return "narrative_pathology"
    if any(k in t for k in ("assessment", "plan", "history", "clinical note", "operative", "encounter")):
        return "narrative_note"
    return None


def _is_negated(elem: ET.Element) -> bool:
    return (elem.attrib.get("negationInd") or "").strip().lower() == "true"


def _map_ccda_med_status(raw_status: str) -> str:
    low = raw_status.strip().lower()
    if low in {"active", "new", "in-progress"}:
        return "ACTIVE"
    if low in {"suspended", "held", "on-hold"}:
        return "HELD"
    if low in {"completed", "aborted", "cancelled", "stopped", "discontinued"}:
        return "COMPLETED"
    return "ACTIVE"


def _normalize_vital_kind(loinc: Optional[str], display: str) -> Optional[str]:
    if loinc and loinc in _VITAL_LOINC_MAP:
        return _VITAL_LOINC_MAP[loinc]
    low = display.strip().lower()
    if not low:
        return None
    if "height" in low or "stature" in low:
        return "height"
    if "weight" in low:
        return "weight"
    if "bmi" in low or "body mass index" in low:
        return "bmi"
    if "systolic" in low:
        return "systolic_bp"
    if "diastolic" in low:
        return "diastolic_bp"
    if "heart rate" in low or "pulse" in low:
        return "heart_rate"
    if "temp" in low:
        return "temperature"
    if "spo2" in low or "oxygen saturation" in low or "o2 sat" in low:
        return "spo2"
    if "respirat" in low:
        return "respiratory_rate"
    return None


def _convert_vital_canonical(kind: str, val: float, unit: str) -> tuple[Optional[str], Optional[float]]:
    u = unit.strip().lower().replace("[", "").replace("]", "")
    if kind == "height":
        if u in {"cm", "centimeter", "centimeters"}:
            return "height_cm", round(val, 2)
        if u in {"m", "meter", "meters"}:
            return "height_cm", round(val * 100.0, 2)
        if u in {"in", "in_i", "in_us", "inch", "inches"}:
            return "height_cm", round(val * 2.54, 2)
        if u in {"ft", "ft_i", "feet"}:
            return "height_cm", round(val * 30.48, 2)
        # Heuristic if unit missing: > 100 likely cm, 40-90 likely inches
        if 100.0 <= val <= 250.0:
            return "height_cm", round(val, 2)
        return None, None
    if kind == "weight":
        if u in {"kg", "kilogram", "kilograms"}:
            return "weight_kg", round(val, 2)
        if u in {"g", "gram", "grams"}:
            return "weight_kg", round(val / 1000.0, 2)
        if u in {"lb", "lbs", "lb_av", "pound", "pounds"}:
            return "weight_kg", round(val * 0.45359237, 2)
        if u in {"oz", "oz_av"}:
            return "weight_kg", round(val * 0.0283495231, 2)
        return None, None
    if kind == "bmi":
        return "bmi_kg_m2", round(val, 2)
    if kind == "systolic_bp":
        return "systolic_bp_mmhg", round(val, 1)
    if kind == "diastolic_bp":
        return "diastolic_bp_mmhg", round(val, 1)
    if kind == "heart_rate":
        return "heart_rate_bpm", round(val, 1)
    if kind == "temperature":
        if "f" in u:
            return "temperature_c", round((val - 32.0) * 5.0 / 9.0, 2)
        return "temperature_c", round(val, 2)
    if kind == "spo2":
        return "spo2_pct", round(val, 1)
    if kind == "respiratory_rate":
        return "respiratory_rate_bpm", round(val, 1)
    return None, None


def _parse_reference_range(obs: ET.Element) -> tuple[Optional[float], Optional[float], Optional[str]]:
    ref_low: Optional[float] = None
    ref_high: Optional[float] = None
    ref_text: Optional[str] = None
    for rr in _find_children(obs, "referenceRange"):
        obs_range = _find_child(rr, "observationRange")
        if obs_range is None:
            continue
        val_el = _find_child(obs_range, "value")
        if val_el is not None:
            low_el = _find_child(val_el, "low")
            high_el = _find_child(val_el, "high")
            if low_el is not None:
                ref_low = _try_float(low_el.attrib.get("value"))
            if high_el is not None:
                ref_high = _try_float(high_el.attrib.get("value"))
        txt_el = _find_child(obs_range, "text")
        if txt_el is not None:
            t = _flatten_elem_text(txt_el)
            if t:
                ref_text = t
                if ref_low is None and ref_high is None:
                    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:-|to|–)\s*(-?\d+(?:\.\d+)?)", t, re.IGNORECASE)
                    if m:
                        ref_low = _try_float(m.group(1))
                        ref_high = _try_float(m.group(2))
        if ref_low is not None or ref_high is not None or ref_text:
            break
    return ref_low, ref_high, ref_text


_LEADING_COMPARATOR_RE = re.compile(r"^\s*([<>]=?|≤|≥)\s*(-?\d+(?:\.\d+)?)\s*$")


def _normalize_comparator_token(raw_comp: str) -> str:
    c = raw_comp.strip()
    if c == "≤":
        return "<="
    if c == "≥":
        return ">="
    return c


def _extract_ccda_observation_value(
    obs: ET.Element,
    id_map: Mapping[str, str],
) -> tuple[str, Optional[float], str, Optional[str]]:
    val_el = _find_child(obs, "value")
    if val_el is None:
        return "", None, "", None
    if "value" in val_el.attrib:
        raw_v = val_el.attrib["value"].strip()
        unit = (val_el.attrib.get("unit") or "").strip()
        if unit == "1":
            unit = ""
        cm = _LEADING_COMPARATOR_RE.match(raw_v)
        if cm:
            comp = _normalize_comparator_token(cm.group(1))
            return f"{comp}{cm.group(2)}", _try_float(cm.group(2)), unit, comp
        return raw_v, _try_float(raw_v), unit, None
    if val_el.attrib.get("displayName"):
        return val_el.attrib["displayName"].strip(), None, "", None
    low_el = _find_child(val_el, "low")
    high_el = _find_child(val_el, "high")
    if low_el is not None or high_el is not None:
        lo = (low_el.attrib.get("value") if low_el is not None else "") or ""
        hi = (high_el.attrib.get("value") if high_el is not None else "") or ""
        lo = lo.strip()
        hi = hi.strip()
        unit = (
            (low_el.attrib.get("unit") if low_el is not None else None)
            or (high_el.attrib.get("unit") if high_el is not None else None)
            or ""
        ).strip()
        if unit == "1":
            unit = ""
        if lo and not hi:
            inc_attr = (low_el.attrib.get("inclusive") if low_el is not None else None)
            comp = ">=" if (inc_attr is not None and inc_attr.strip().lower() == "true") else ">"
            return f"{comp}{lo}", _try_float(lo), unit, comp
        if hi and not lo:
            inc_attr = (high_el.attrib.get("inclusive") if high_el is not None else None)
            comp = "<=" if (inc_attr is not None and inc_attr.strip().lower() == "true") else "<"
            return f"{comp}{hi}", _try_float(hi), unit, comp
        if lo and hi:
            return f"{lo}-{hi}", None, unit, None
        return "", None, unit, None
    txt = _resolve_text_ref(val_el, id_map)
    cm = _LEADING_COMPARATOR_RE.match(txt)
    if cm:
        comp = _normalize_comparator_token(cm.group(1))
        return f"{comp}{cm.group(2)}", _try_float(cm.group(2)), "", comp
    return txt, _try_float(txt), "", None


def _extract_hipaa_safe_ccda_demographics(
    root: ET.Element,
    doc_date_iso: Optional[str],
) -> dict[str, Any]:
    """Extract ONLY HIPAA Safe Harbor compliant sex and capped integer age (<= 90) from <recordTarget>.

    NEVER extracts or stores PatientName, MRN/id, full birthTime/DOB string, address, or telecom.
    """
    demo: dict[str, Any] = {}
    rec_target = _find_child(root, "recordTarget")
    if rec_target is None:
        return demo
    pat_role = _find_child(rec_target, "patientRole")
    if pat_role is None:
        return demo
    patient = _find_child(pat_role, "patient")
    if patient is None:
        return demo

    gender_el = _find_child(patient, "administrativeGenderCode")
    if gender_el is not None:
        gcode = (gender_el.attrib.get("code") or "").strip().upper()
        gdisp = (gender_el.attrib.get("displayName") or "").strip().lower()
        if gcode in {"F", "FEMALE"} or gdisp == "female":
            demo["sex"] = "female"
        elif gcode in {"M", "MALE"} or gdisp == "male":
            demo["sex"] = "male"
        elif gcode in {"UN", "O", "OTHER"} or gdisp in {"other", "undifferentiated"}:
            demo["sex"] = "other"

    birth_el = _find_child(patient, "birthTime")
    if birth_el is not None:
        raw_bt = re.sub(r"[^0-9]", "", (birth_el.attrib.get("value") or "").strip())
        if len(raw_bt) >= 4:
            try:
                byear = int(raw_bt[:4])
                bmonth = int(raw_bt[4:6]) if len(raw_bt) >= 6 else 1
                bday = int(raw_bt[6:8]) if len(raw_bt) >= 8 else 1
                if not (1 <= bmonth <= 12):
                    bmonth = 1
                if not (1 <= bday <= 31):
                    bday = 1
                ref_dt = date.today()
                if doc_date_iso:
                    try:
                        ref_dt = date.fromisoformat(doc_date_iso[:10])
                    except ValueError:
                        pass
                raw_age = ref_dt.year - byear
                if len(raw_bt) >= 6 and (ref_dt.month, ref_dt.day) < (bmonth, bday):
                    raw_age -= 1
                if 0 <= raw_age <= 125:
                    if raw_age >= 90:
                        demo["age_years"] = 90
                        demo["age_capped_90_plus"] = True
                        demo["age_years_or_bracket"] = "90+"
                    else:
                        demo["age_years"] = raw_age
                        demo["age_years_or_bracket"] = str(raw_age)
            except ValueError:
                pass
    return demo


def _extract_performance_status_from_text(text: str, target_demo: dict[str, Any]) -> None:
    if not text:
        return
    if "ecog_ps" not in target_demo:
        m_ecog = re.search(
            r"\bECOG(?:\s+performance\s+status|\s+PS|\s+score)?\s*(?:is|of|[:=\-])?\s*([0-5])\b",
            text,
            re.IGNORECASE,
        )
        if m_ecog:
            target_demo["ecog_ps"] = int(m_ecog.group(1))
    if "kps_score" not in target_demo:
        m_kps = re.search(
            r"\b(?:KPS|Karnofsky(?:\s+performance)?(?:\s+(?:status|score))?)\s*(?:is|of|[:=\-])?\s*(100|[1-9]0)(?!\d)\s*%?",
            text,
            re.IGNORECASE,
        )
        if m_kps:
            target_demo["kps_score"] = int(m_kps.group(1))


def _is_ccda_root(root: ET.Element) -> bool:
    if _local_name(root.tag) != "ClinicalDocument":
        return False
    ns = _tag_namespace(root.tag)
    if ns and ns != _HL7_CDA_NS:
        return False
    return True


def is_ccda_xml(
    source: Path | str | bytes,
    *,
    max_bytes: int = MAX_XML_BYTES_DEFAULT,
) -> bool:
    """Return True if ``source`` is a safe HL7 CDA / C-CDA ``<ClinicalDocument>`` XML.

    Raises ``XmlSecurityError`` if the XML contains forbidden DOCTYPE/ENTITY (XXE)
    declarations or exceeds ``max_bytes``.
    """
    if isinstance(source, bytes):
        raw = source
        label = "xml_bytes"
    elif isinstance(source, Path):
        label = source.name
        raw = _read_bounded_file_bytes(source, max_bytes, label=label)
    elif isinstance(source, str):
        if source.lstrip().startswith("<"):
            raw = source.encode("utf-8")
            label = "xml_str"
        else:
            p = Path(source)
            label = p.name
            raw = _read_bounded_file_bytes(p, max_bytes, label=label)
    else:
        raise TypeError(f"Unsupported XML source type: {type(source).__name__}")

    try:
        root = _safe_parse_xml_bytes(raw, max_bytes=max_bytes, label=label)
    except XmlSecurityError:
        raise
    except ValueError:
        return False
    return _is_ccda_root(root)


def parse_ccda_xml(
    source: Path | str | bytes,
    *,
    source_label: str = "",
    max_bytes: int = MAX_XML_BYTES_DEFAULT,
) -> CcdaParseResult:
    """Parse an HL7 CDA / C-CDA clinical XML document using strictly Python stdlib.

    Enforces XXE/DTD rejection and ``max_bytes`` cap. Never extracts patient
    identifying PHI (PatientName, MRN/ID, DOB, address, telecom) from
    ``<recordTarget>``.
    """
    if isinstance(source, bytes):
        raw = source
        label = source_label or "ccda.xml"
    elif isinstance(source, Path):
        label = source_label or source.name
        raw = _read_bounded_file_bytes(source, max_bytes, label=label)
    elif isinstance(source, str):
        if source.lstrip().startswith("<"):
            raw = source.encode("utf-8")
            label = source_label or "ccda.xml"
        else:
            p = Path(source)
            label = source_label or p.name
            raw = _read_bounded_file_bytes(p, max_bytes, label=label)
    else:
        raise TypeError(f"Unsupported XML source type: {type(source).__name__}")

    root = _safe_parse_xml_bytes(raw, max_bytes=max_bytes, label=label)
    if not _is_ccda_root(root):
        raise NotCcdaDocumentError(
            f"XML document {label!r} is not an HL7 CDA/C-CDA ClinicalDocument (root={root.tag!r})."
        )

    body_scope = _find_child(root, "component")
    id_map = _build_id_reference_map(body_scope if body_scope is not None else root)
    doc_title = _flatten_elem_text(_find_child(root, "title"))
    doc_date, _ = _extract_effective_dates(root)
    _, doc_type_code, _ = _extract_code_display(_find_child(root, "code"), id_map)

    result = CcdaParseResult(
        source_label=label,
        document_title=doc_title or "HL7 C-CDA Clinical Document",
        document_date=doc_date,
        document_type_code=doc_type_code,
        patient_demographics=_extract_hipaa_safe_ccda_demographics(root, doc_date),
    )

    # Handle rare <nonXMLBody> plain text C-CDA
    comp_el = _find_child(root, "component")
    if comp_el is not None:
        non_xml = _find_child(comp_el, "nonXMLBody")
        if non_xml is not None:
            txt_el = _find_child(non_xml, "text")
            if txt_el is not None:
                mtype = (txt_el.attrib.get("mediaType") or "text/plain").lower()
                if mtype.startswith("text/") and (txt_el.attrib.get("representation") or "").upper() != "B64":
                    body_txt = _flatten_elem_text(txt_el)
                    if body_txt:
                        result.narrative_notes.append(
                            {
                                "section_code": doc_type_code or "",
                                "section_title": result.document_title,
                                "category": "narrative_note",
                                "text": body_txt,
                            }
                        )

    sections = _iter_desc(root, "section")
    seen_problems: set[tuple[str, str]] = set()
    seen_meds: set[tuple[str, str, str]] = set()
    seen_allergies: set[tuple[str, str]] = set()
    seen_labs: set[tuple[str, str, str, str]] = set()
    seen_procs: set[tuple[str, str]] = set()

    for sec in sections:
        sec_code_el = _find_child(sec, "code")
        sec_disp, sec_code, _ = _extract_code_display(sec_code_el, id_map)
        sec_title = _flatten_elem_text(_find_child(sec, "title")) or sec_disp or (sec_code or "Section")
        sec_kind = _classify_ccda_section(sec_code, sec_title)
        if sec_kind is None:
            continue

        sec_tag = f"{sec_code}:{sec_title}" if sec_code else sec_title
        if sec_tag not in result.sections_found:
            result.sections_found.append(sec_tag)

        sec_text_el = _find_child(sec, "text")
        sec_narrative = _render_cda_narrative_text(sec_text_el)
        entries = _find_children(sec, "entry")

        # --- Problems / Diagnoses (11450-4) ---
        if sec_kind == "problems":
            for entry in entries:
                observations = _iter_desc(entry, "observation")
                for obs in observations:
                    if _is_negated(obs):
                        continue
                    obs_code_el = _find_child(obs, "code")
                    _, obs_code, _ = _extract_code_display(obs_code_el, id_map)
                    # Skip nested status observations (LOINC 33999-4)
                    if obs_code == "33999-4":
                        continue
                    val_el = _find_child(obs, "value")
                    prob_name, prob_code, prob_sys = _extract_code_display(val_el, id_map)
                    if not prob_name:
                        cand_disp, cand_code, cand_sys = _extract_code_display(obs_code_el, id_map)
                        if cand_code not in _PROBLEM_WRAPPER_SNOMED:
                            prob_name, prob_code, prob_sys = cand_disp, cand_code, cand_sys
                    if not prob_name or prob_code in _PROBLEM_WRAPPER_SNOMED:
                        continue

                    status_el = _find_child(obs, "statusCode")
                    status = (status_el.attrib.get("code") if status_el is not None else "") or "active"
                    # Check nested Problem Status observation (33999-4)
                    for rel in _find_children(obs, "entryRelationship"):
                        rel_obs = _find_child(rel, "observation")
                        if rel_obs is not None:
                            _, rcode, _ = _extract_code_display(_find_child(rel_obs, "code"), id_map)
                            if rcode == "33999-4":
                                rval, _, _ = _extract_code_display(_find_child(rel_obs, "value"), id_map)
                                if rval:
                                    status = rval.lower()
                    onset, resolved = _extract_effective_dates(obs)
                    dedupe_key = (prob_name.lower(), onset or "")
                    if dedupe_key in seen_problems:
                        continue
                    seen_problems.add(dedupe_key)
                    result.problems.append(
                        {
                            "id": f"ccda_prob_{len(result.problems) + 1}",
                            "text": prob_name,
                            "code": prob_code,
                            "code_system": prob_sys,
                            "status": status.lower(),
                            "date": onset,
                            "resolved_date": resolved,
                        }
                    )
            if not result.problems and sec_narrative:
                result.narrative_notes.append(
                    {
                        "section_code": sec_code or "11450-4",
                        "section_title": sec_title,
                        "category": "problems_narrative",
                        "text": sec_narrative,
                    }
                )

        # --- Medications (10160-0, 10183-2) ---
        elif sec_kind == "medications":
            before_meds = len(result.medications)
            for entry in entries:
                for sub_admin in _iter_desc(entry, "substanceAdministration"):
                    if _is_negated(sub_admin):
                        continue
                    med_name = ""
                    rxnorm_code: Optional[str] = None
                    consumable = _find_child(sub_admin, "consumable")
                    if consumable is not None:
                        for mat in _iter_desc(consumable, "manufacturedMaterial"):
                            code_el = _find_child(mat, "code")
                            med_name, rxnorm_code, _ = _extract_code_display(code_el, id_map)
                            if not med_name:
                                name_el = _find_child(mat, "name")
                                med_name = _flatten_elem_text(name_el)
                            if med_name:
                                break
                    if not med_name:
                        med_name = _resolve_text_ref(_find_child(sub_admin, "text"), id_map)
                    if not med_name or med_name.lower() in {"no known medications", "none", "unknown"}:
                        continue

                    dose_parts: list[str] = []
                    dq = _find_child(sub_admin, "doseQuantity")
                    if dq is not None and dq.attrib.get("value"):
                        dv = dq.attrib["value"].strip()
                        du = (dq.attrib.get("unit") or "").strip()
                        dose_parts.append(f"{dv} {du}".strip())
                    route_el = _find_child(sub_admin, "routeCode")
                    route_disp, _, _ = _extract_code_display(route_el, id_map)
                    if route_disp:
                        dose_parts.append(route_disp)
                    # Extract periodic frequency if present (PIVL_TS)
                    for et in _find_children(sub_admin, "effectiveTime"):
                        period = _find_child(et, "period")
                        if period is not None and period.attrib.get("value"):
                            pv = period.attrib["value"].strip()
                            pu = (period.attrib.get("unit") or "").strip()
                            dose_parts.append(f"q{pv}{pu}" if pu else f"every {pv}")

                    start_dt, end_dt = _extract_effective_dates(sub_admin)
                    status_el = _find_child(sub_admin, "statusCode")
                    mapped_status = _map_ccda_med_status(
                        (status_el.attrib.get("code") if status_el is not None else "") or "active"
                    )
                    note_txt = _resolve_text_ref(_find_child(sub_admin, "text"), id_map)
                    dose_str = " ".join(p for p in dose_parts if p).strip()
                    if not dose_str and note_txt and note_txt.lower() != med_name.lower():
                        dose_str = note_txt

                    med_key = (med_name.lower(), dose_str.lower(), start_dt or "")
                    if med_key in seen_meds:
                        continue
                    seen_meds.add(med_key)
                    med_rec: dict[str, Any] = {
                        "name": med_name,
                        "status": mapped_status,
                        "source": label,
                    }
                    if dose_str:
                        med_rec["dose"] = dose_str
                    if route_disp:
                        med_rec["route"] = route_disp
                    if start_dt:
                        med_rec["start_date"] = start_dt
                    if end_dt:
                        med_rec["end_date"] = end_dt
                    if rxnorm_code:
                        med_rec["rxnorm_code"] = rxnorm_code
                    if note_txt and note_txt.lower() != med_name.lower():
                        med_rec["notes"] = note_txt
                    result.medications.append(med_rec)
            if len(result.medications) == before_meds and sec_narrative:
                result.narrative_notes.append(
                    {
                        "section_code": sec_code or "10160-0",
                        "section_title": sec_title,
                        "category": "medications_narrative",
                        "text": sec_narrative,
                    }
                )

        # --- Allergies / Adverse Reactions (48765-2) ---
        elif sec_kind == "allergies":
            before_allergies = len(result.allergies)
            for entry in entries:
                # Focus on allergy intolerance observations (avoid double-counting nested reaction/severity obs)
                top_acts = _find_children(entry, "act")
                obs_candidates: list[ET.Element] = []
                if top_acts:
                    for act in top_acts:
                        for er in _find_children(act, "entryRelationship"):
                            sub_obs = _find_child(er, "observation")
                            if sub_obs is not None:
                                obs_candidates.append(sub_obs)
                else:
                    obs_candidates.extend(_find_children(entry, "observation"))

                for obs in obs_candidates:
                    negated = _is_negated(obs)
                    substance = ""
                    substance_code: Optional[str] = None
                    for part in _find_children(obs, "participant"):
                        for pe in _iter_desc(part, "playingEntity"):
                            c_el = _find_child(pe, "code")
                            substance, substance_code, _ = _extract_code_display(c_el, id_map)
                            if not substance:
                                substance = _flatten_elem_text(_find_child(pe, "name"))
                            if substance:
                                break
                        if substance:
                            break
                    if not substance:
                        val_disp, substance_code, _ = _extract_code_display(_find_child(obs, "value"), id_map)
                        if negated and not substance:
                            substance = val_disp or "No Known Allergies"
                        else:
                            substance = val_disp

                    reaction = ""
                    severity = ""
                    for rel in _find_children(obs, "entryRelationship"):
                        tcode = (rel.attrib.get("typeCode") or "").upper()
                        rel_obs = _find_child(rel, "observation")
                        if rel_obs is None:
                            continue
                        rdisp, _, _ = _extract_code_display(_find_child(rel_obs, "value"), id_map)
                        if tcode == "MFST" and rdisp and not reaction:
                            reaction = rdisp
                        elif tcode == "SUBJ" and rdisp and not severity:
                            severity = rdisp
                        # Severity can also be nested under Reaction observation
                        for sub_rel in _find_children(rel_obs, "entryRelationship"):
                            if (sub_rel.attrib.get("typeCode") or "").upper() == "SUBJ":
                                s_obs = _find_child(sub_rel, "observation")
                                if s_obs is not None:
                                    sdisp, _, _ = _extract_code_display(_find_child(s_obs, "value"), id_map)
                                    if sdisp and not severity:
                                        severity = sdisp

                    if not substance:
                        continue
                    onset, _ = _extract_effective_dates(obs)
                    status_el = _find_child(obs, "statusCode")
                    status = ((status_el.attrib.get("code") if status_el is not None else "") or "active").lower()
                    akey = (substance.lower(), reaction.lower())
                    if akey in seen_allergies:
                        continue
                    seen_allergies.add(akey)
                    summary_parts = [substance]
                    if reaction:
                        summary_parts.append(f"reaction: {reaction}")
                    if severity:
                        summary_parts.append(f"severity: {severity}")
                    if negated:
                        summary_parts.append("(negated / no known allergy)")
                    result.allergies.append(
                        {
                            "substance": substance,
                            "code": substance_code,
                            "reaction": reaction or None,
                            "severity": severity or None,
                            "status": status,
                            "onset_date": onset,
                            "negated": negated,
                            "text": "; ".join(summary_parts),
                        }
                    )
            if len(result.allergies) == before_allergies and sec_narrative:
                result.narrative_notes.append(
                    {
                        "section_code": sec_code or "48765-2",
                        "section_title": sec_title,
                        "category": "allergies_narrative",
                        "text": sec_narrative,
                    }
                )

        # --- Lab Results (30954-2) ---
        elif sec_kind == "labs":
            before_labs = len(result.labs)
            for entry in entries:
                organizers = _find_children(entry, "organizer")
                obs_pairs: list[tuple[ET.Element, Optional[str]]] = []
                if organizers:
                    for org in organizers:
                        org_dt, _ = _extract_effective_dates(org)
                        for comp in _find_children(org, "component"):
                            sub_obs = _find_child(comp, "observation")
                            if sub_obs is not None:
                                obs_pairs.append((sub_obs, org_dt))
                else:
                    for sub_obs in _find_children(entry, "observation"):
                        obs_pairs.append((sub_obs, None))

                for obs, parent_dt in obs_pairs:
                    if _is_negated(obs):
                        continue
                    analyte, loinc_code, _ = _extract_code_display(_find_child(obs, "code"), id_map)
                    if not analyte:
                        continue
                    val_str, val_num, unit, comparator = _extract_ccda_observation_value(obs, id_map)
                    if not val_str:
                        continue
                    obs_dt, _ = _extract_effective_dates(obs)
                    draw_date = obs_dt or parent_dt or doc_date
                    if not draw_date:
                        result.warnings.append(
                            f"C-CDA lab result {analyte!r} in {label} missing observation date; skipped from dated lab_rows."
                        )
                        continue
                    ref_low, ref_high, ref_text = _parse_reference_range(obs)
                    interp_el = _find_child(obs, "interpretationCode")
                    interp_code = (interp_el.attrib.get("code") if interp_el is not None else "") or ""
                    interp_code = interp_code.strip().upper()
                    flag: Optional[str] = None
                    if interp_code and interp_code not in {"N", "NORMAL"}:
                        flag = interp_code

                    lkey = (analyte.lower(), draw_date, val_str, unit.lower())
                    if lkey in seen_labs:
                        continue
                    seen_labs.add(lkey)
                    lab_rec: dict[str, Any] = {
                        "test_name": analyte,
                        "draw_date": draw_date,
                        "value": val_str,
                        "unit": unit,
                        "raw_series_id": f"{label}:{analyte}",
                    }
                    if val_num is not None:
                        lab_rec["value_num"] = val_num
                    if comparator:
                        lab_rec["comparator"] = comparator
                    if ref_low is not None:
                        lab_rec["low"] = ref_low
                    if ref_high is not None:
                        lab_rec["high"] = ref_high
                    if ref_text:
                        lab_rec["reference_range"] = ref_text
                    if flag:
                        lab_rec["flag"] = flag
                    if loinc_code:
                        lab_rec["loinc_code"] = loinc_code
                    result.labs.append(lab_rec)
            if len(result.labs) == before_labs and sec_narrative:
                result.narrative_notes.append(
                    {
                        "section_code": sec_code or "30954-2",
                        "section_title": sec_title,
                        "category": "labs_narrative",
                        "text": sec_narrative,
                    }
                )

        # --- Procedures (47519-4) ---
        elif sec_kind == "procedures":
            before_procs = len(result.procedures)
            for entry in entries:
                proc_nodes: list[ET.Element] = []
                for tag_name in ("procedure", "act", "observation"):
                    proc_nodes.extend(_find_children(entry, tag_name))
                for pnode in proc_nodes:
                    if _is_negated(pnode):
                        continue
                    pname, pcode, psys = _extract_code_display(_find_child(pnode, "code"), id_map)
                    if not pname:
                        pname = _resolve_text_ref(_find_child(pnode, "text"), id_map)
                    if not pname:
                        continue
                    pdate, _ = _extract_effective_dates(pnode)
                    site_disp, _, _ = _extract_code_display(_find_child(pnode, "targetSiteCode"), id_map)
                    status_el = _find_child(pnode, "statusCode")
                    status = ((status_el.attrib.get("code") if status_el is not None else "") or "completed").lower()
                    pkey = (pname.lower(), pdate or "")
                    if pkey in seen_procs:
                        continue
                    seen_procs.add(pkey)
                    result.procedures.append(
                        {
                            "name": pname,
                            "code": pcode,
                            "code_system": psys,
                            "date": pdate,
                            "target_site": site_disp or None,
                            "status": status,
                        }
                    )
            if len(result.procedures) == before_procs and sec_narrative:
                result.narrative_notes.append(
                    {
                        "section_code": sec_code or "47519-4",
                        "section_title": sec_title,
                        "category": "procedures_narrative",
                        "text": sec_narrative,
                    }
                )

        # --- Vital Signs (8716-3) ---
        elif sec_kind == "vitals":
            before_vitals = len(result.vitals)
            for entry in entries:
                organizers = _find_children(entry, "organizer")
                vital_pairs: list[tuple[ET.Element, Optional[str]]] = []
                if organizers:
                    for org in organizers:
                        org_dt, _ = _extract_effective_dates(org)
                        for comp in _find_children(org, "component"):
                            sub_obs = _find_child(comp, "observation")
                            if sub_obs is not None:
                                vital_pairs.append((sub_obs, org_dt))
                else:
                    for sub_obs in _find_children(entry, "observation"):
                        vital_pairs.append((sub_obs, None))

                for obs, parent_dt in vital_pairs:
                    if _is_negated(obs):
                        continue
                    vdisp, vloinc, _ = _extract_code_display(_find_child(obs, "code"), id_map)
                    vstr, vnum, vunit, _ = _extract_ccda_observation_value(obs, id_map)
                    if not vdisp or not vstr:
                        continue
                    obs_dt, _ = _extract_effective_dates(obs)
                    vdate = obs_dt or parent_dt or doc_date
                    vkind = _normalize_vital_kind(vloinc, vdisp)
                    canon_key: Optional[str] = None
                    canon_val: Optional[float] = None
                    if vkind is not None and vnum is not None:
                        canon_key, canon_val = _convert_vital_canonical(vkind, vnum, vunit)
                    vrec: dict[str, Any] = {
                        "name": vdisp,
                        "kind": vkind or "other",
                        "loinc_code": vloinc,
                        "date": vdate,
                        "value": vnum if vnum is not None else vstr,
                        "unit": vunit,
                    }
                    if canon_key and canon_val is not None:
                        vrec["canonical_key"] = canon_key
                        vrec["canonical_value"] = canon_val
                    result.vitals.append(vrec)
            if len(result.vitals) == before_vitals and sec_narrative:
                result.narrative_notes.append(
                    {
                        "section_code": sec_code or "8716-3",
                        "section_title": sec_title,
                        "category": "vitals_narrative",
                        "text": sec_narrative,
                    }
                )

        # --- Functional Status (47420-5) & Social History (29762-2) ---
        elif sec_kind in {"functional_status", "social_history"}:
            entry_lines: list[str] = []
            for entry in entries:
                for obs in _iter_desc(entry, "observation"):
                    if _is_negated(obs):
                        continue
                    odisp, oloinc, _ = _extract_code_display(_find_child(obs, "code"), id_map)
                    ostr, onum, ounit, _ = _extract_ccda_observation_value(obs, id_map)
                    if not ostr:
                        ostr, _, _ = _extract_code_display(_find_child(obs, "value"), id_map)
                    if odisp or ostr:
                        combined_line = f"{odisp}: {ostr} {ounit}".strip(" :")
                        entry_lines.append(combined_line)
                        if sec_kind == "functional_status":
                            if oloinc == "89247-1" and onum is not None and 0 <= int(onum) <= 5:
                                result.patient_demographics["ecog_ps"] = int(onum)
                            elif oloinc == "89243-0" and onum is not None and 0 <= int(onum) <= 100:
                                result.patient_demographics["kps_score"] = int(onum)
                            else:
                                _extract_performance_status_from_text(combined_line, result.patient_demographics)
            body_text = sec_narrative or "\n".join(dict.fromkeys(entry_lines))
            if sec_kind == "functional_status" and body_text:
                _extract_performance_status_from_text(body_text, result.patient_demographics)
            if body_text:
                result.narrative_notes.append(
                    {
                        "section_code": sec_code or ("47420-5" if sec_kind == "functional_status" else "29762-2"),
                        "section_title": sec_title,
                        "category": sec_kind,
                        "text": body_text,
                    }
                )

        # --- Narrative Notes (Progress 11506-3, Consult 11488-4, Discharge 18842-5, Rad/Path) ---
        elif sec_kind.startswith("narrative_"):
            if sec_narrative:
                _extract_performance_status_from_text(sec_narrative, result.patient_demographics)
                result.narrative_notes.append(
                    {
                        "section_code": sec_code or "",
                        "section_title": sec_title,
                        "category": sec_kind,
                        "text": sec_narrative,
                    }
                )

    # Compute latest canonical vitals (especially height_cm and weight_kg for BSA / CrCl!)
    latest_dates: dict[str, str] = {}
    for v in result.vitals:
        ckey = v.get("canonical_key")
        cval = v.get("canonical_value")
        if not ckey or cval is None:
            continue
        vdt = str(v.get("date") or "")
        if ckey not in result.latest_vitals or vdt >= latest_dates.get(ckey, ""):
            result.latest_vitals[ckey] = cval
            latest_dates[ckey] = vdt
    # Derive BMI if height_cm and weight_kg exist and BMI was absent
    if (
        "bmi_kg_m2" not in result.latest_vitals
        and isinstance(result.latest_vitals.get("height_cm"), (int, float))
        and isinstance(result.latest_vitals.get("weight_kg"), (int, float))
        and result.latest_vitals["height_cm"] > 0
    ):
        h_m = result.latest_vitals["height_cm"] / 100.0
        result.latest_vitals["bmi_kg_m2"] = round(result.latest_vitals["weight_kg"] / (h_m * h_m), 2)

    # Render clean combined clinical text (zero PHI!)
    rendered_parts: list[str] = [f"# {result.document_title}"]
    if result.document_date:
        rendered_parts.append(f"Document Date: {result.document_date}")
    if result.problems:
        rendered_parts.append(
            "## Problems / Diagnoses\n"
            + "\n".join(
                f"- {p['text']} ({p.get('status', 'active')})"
                + (f" [onset: {p['date']}]" if p.get("date") else "")
                for p in result.problems
            )
        )
    if result.allergies:
        rendered_parts.append(
            "## Allergies / Adverse Reactions\n"
            + "\n".join(f"- {a['text']}" for a in result.allergies)
        )
    if result.medications:
        rendered_parts.append(
            "## Medications\n"
            + "\n".join(
                f"- {m['name']}"
                + (f" — {m['dose']}" if m.get("dose") else "")
                + f" [{m.get('status', 'ACTIVE')}]"
                for m in result.medications
            )
        )
    if result.procedures:
        rendered_parts.append(
            "## Procedures\n"
            + "\n".join(
                f"- {p['name']}"
                + (f" ({p['target_site']})" if p.get("target_site") else "")
                + (f" [{p['date']}]" if p.get("date") else "")
                for p in result.procedures
            )
        )
    if result.latest_vitals:
        v_summary = ", ".join(f"{k}={v}" for k, v in sorted(result.latest_vitals.items()))
        rendered_parts.append(f"## Latest Vital Signs\n{v_summary}")
    for note in result.narrative_notes:
        rendered_parts.append(f"## {note['section_title']}\n{note['text']}")
    result.rendered_text = "\n\n".join(part for part in rendered_parts if part.strip())
    return result


# ---------------------------------------------------------------------------
# 2. Pure-Python .docx & .xlsx Extractors
# ---------------------------------------------------------------------------


@dataclass
class DocxParseResult:
    """Structured extraction output from a Word ``.docx`` file."""

    source_path: str
    paragraphs: list[str] = field(default_factory=list)
    tables: list[list[list[str]]] = field(default_factory=list)
    full_text: str = ""
    paragraph_count: int = 0
    table_count: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_docx_paragraph_text(p_elem: ET.Element) -> str:
    parts: list[str] = []
    for node in p_elem.iter():
        lname = _local_name(node.tag)
        if lname == "t" and node.text:
            parts.append(node.text)
        elif lname == "tab":
            parts.append("\t")
        elif lname in {"br", "cr"}:
            parts.append("\n")
    raw = "".join(parts)
    # Collapse spaces around runs while preserving explicit tabs/newlines
    lines = [" ".join(ln.split()) if "\t" not in ln else ln.strip() for ln in raw.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def _extract_docx_table(tbl_elem: ET.Element) -> list[list[str]]:
    rows: list[list[str]] = []
    for tr in _find_children(tbl_elem, "tr"):
        row_cells: list[str] = []
        for tc in _find_children(tr, "tc"):
            cell_parts: list[str] = []
            for child in tc:
                lname = _local_name(child.tag)
                if lname == "p":
                    ptxt = _extract_docx_paragraph_text(child)
                    if ptxt:
                        cell_parts.append(ptxt)
                elif lname == "tbl":
                    nested = _extract_docx_table(child)
                    for nrow in nested:
                        if any(nrow):
                            cell_parts.append(" | ".join(nrow))
            row_cells.append(" ".join(cell_parts).strip())
        if any(row_cells):
            rows.append(row_cells)
    return rows


def parse_docx_file(
    docx_path: Path | str,
    *,
    max_entries: int = MAX_OOXML_ENTRIES_DEFAULT,
    max_decompressed_bytes: int = MAX_OOXML_DECOMPRESSED_BYTES_DEFAULT,
    max_entry_bytes: int = MAX_OOXML_ENTRY_BYTES_DEFAULT,
    max_compression_ratio: float = MAX_ZIP_COMPRESSION_RATIO_DEFAULT,
    ratio_check_min_bytes: int = ZIP_BOMB_RATIO_MIN_BYTES_DEFAULT,
) -> DocxParseResult:
    """Extract paragraphs and tables from a ``.docx`` file using strictly Python stdlib."""
    path = Path(docx_path)
    if not path.is_file():
        raise FileNotFoundError(f"DOCX file not found: {path}")

    paragraphs: list[str] = []
    tables: list[list[list[str]]] = []
    ordered_blocks: list[str] = []
    warnings: list[str] = []

    with _SafeOoxmlZip(
        path,
        max_entries=max_entries,
        max_decompressed_bytes=max_decompressed_bytes,
        max_entry_bytes=max_entry_bytes,
        max_compression_ratio=max_compression_ratio,
        ratio_check_min_bytes=ratio_check_min_bytes,
    ) as ooxml:
        if not ooxml.has_member("word/document.xml"):
            raise ValueError(f"DOCX archive {path.name!r} is missing required word/document.xml.")
        doc_root = ooxml.read_xml("word/document.xml")
        body = _find_child(doc_root, "body")
        container = body if body is not None else doc_root

        for child in container:
            lname = _local_name(child.tag)
            if lname == "p":
                ptxt = _extract_docx_paragraph_text(child)
                if ptxt:
                    paragraphs.append(ptxt)
                    ordered_blocks.append(ptxt)
            elif lname == "tbl":
                tbl_rows = _extract_docx_table(child)
                if tbl_rows:
                    tables.append(tbl_rows)
                    rendered_tbl = "\n".join(" | ".join(r) for r in tbl_rows)
                    ordered_blocks.append(rendered_tbl)
            elif lname == "sdt":
                # Structured Document Tag (content control) wrapping paragraphs/tables
                sdt_content = _find_child(child, "sdtContent")
                if sdt_content is not None:
                    for sub in sdt_content:
                        slname = _local_name(sub.tag)
                        if slname == "p":
                            ptxt = _extract_docx_paragraph_text(sub)
                            if ptxt:
                                paragraphs.append(ptxt)
                                ordered_blocks.append(ptxt)
                        elif slname == "tbl":
                            tbl_rows = _extract_docx_table(sub)
                            if tbl_rows:
                                tables.append(tbl_rows)
                                ordered_blocks.append("\n".join(" | ".join(r) for r in tbl_rows))

        # Optionally append header/footer/footnote text if non-empty
        for extra_member in ooxml.member_names():
            if re.fullmatch(r"word/(?:header\d+|footer\d+|footnotes)\.xml", extra_member):
                try:
                    extra_root = ooxml.read_xml(extra_member)
                    extra_lines = [
                        txt
                        for p in _iter_desc(extra_root, "p")
                        if (txt := _extract_docx_paragraph_text(p))
                    ]
                    if extra_lines:
                        ordered_blocks.append("\n".join(extra_lines))
                except ClinicalParserSecurityError:
                    raise
                except Exception as exc:
                    warnings.append(f"Skipped optional DOCX part {extra_member}: {exc}")

    return DocxParseResult(
        source_path=path.name,
        paragraphs=paragraphs,
        tables=tables,
        full_text="\n\n".join(ordered_blocks).strip(),
        paragraph_count=len(paragraphs),
        table_count=len(tables),
        warnings=warnings,
    )


@dataclass
class XlsxSheetData:
    """Extracted tabular representation of a single Excel worksheet."""

    name: str
    rows: list[list[str]] = field(default_factory=list)
    headers: list[str] = field(default_factory=list)
    tabular_rows: list[dict[str, str]] = field(default_factory=list)
    rendered_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class XlsxParseResult:
    """Structured extraction output from an Excel ``.xlsx`` workbook."""

    source_path: str
    sheet_names: list[str] = field(default_factory=list)
    sheets: list[XlsxSheetData] = field(default_factory=list)
    full_text: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters.upper():
        if "A" <= ch <= "Z":
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(idx - 1, 0)


def _is_excel_date_numfmt(fmt_code: str) -> bool:
    cleaned = re.sub(r'"[^"]*"', "", fmt_code)
    cleaned = re.sub(r"\[[^\]]*\]", "", cleaned).lower()
    return any(tok in cleaned for tok in ("yy", "mm", "dd")) and not any(
        tok in cleaned for tok in ("0.0", "#,#", "e+")
    )


def _parse_xlsx_date_style_indices(ooxml: _SafeOoxmlZip) -> set[int]:
    """Identify cell style indices ``s`` formatted as Excel dates."""
    date_style_indices: set[int] = set()
    if not ooxml.has_member("xl/styles.xml"):
        return date_style_indices
    try:
        styles_root = ooxml.read_xml("xl/styles.xml")
    except ClinicalParserSecurityError:
        raise
    except Exception:
        return date_style_indices

    builtin_date_ids = set(range(14, 23)) | {45, 46, 47}
    custom_date_ids: set[int] = set()
    num_fmts = _find_child(styles_root, "numFmts")
    if num_fmts is not None:
        for nf in _find_children(num_fmts, "numFmt"):
            try:
                nf_id = int(nf.attrib.get("numFmtId", "-1"))
            except ValueError:
                continue
            code = nf.attrib.get("formatCode", "")
            if _is_excel_date_numfmt(code):
                custom_date_ids.add(nf_id)

    all_date_ids = builtin_date_ids | custom_date_ids
    cell_xfs = _find_child(styles_root, "cellXfs")
    if cell_xfs is not None:
        for idx, xf in enumerate(_find_children(cell_xfs, "xf")):
            try:
                nf_id = int(xf.attrib.get("numFmtId", "0"))
            except ValueError:
                continue
            if nf_id in all_date_ids:
                date_style_indices.add(idx)
    return date_style_indices


def _excel_serial_to_iso_date(serial: float, *, date_1904: bool = False) -> Optional[str]:
    if not (1.0 <= serial <= 2_958_465.0):
        return None
    epoch = date(1904, 1, 1) if date_1904 else date(1899, 12, 30)
    try:
        return (epoch + timedelta(days=int(math.floor(serial)))).isoformat()
    except OverflowError:
        return None


def _resolve_xlsx_sheet_targets(ooxml: _SafeOoxmlZip) -> tuple[list[tuple[str, str]], bool]:
    """Return ``([(sheet_name, member_path), ...], date_1904)`` from ``workbook.xml`` + rels."""
    date_1904 = False
    rel_map: dict[str, str] = {}
    if ooxml.has_member("xl/_rels/workbook.xml.rels"):
        rels_root = ooxml.read_xml("xl/_rels/workbook.xml.rels")
        for rel in _iter_desc(rels_root, "Relationship"):
            rid = (rel.attrib.get("Id") or "").strip()
            target = (rel.attrib.get("Target") or "").strip().replace("\\", "/")
            if rid and target:
                if target.startswith("/"):
                    resolved = target.lstrip("/")
                else:
                    resolved = posixpath.normpath(posixpath.join("xl", target))
                if not resolved.startswith("..") and ooxml.has_member(resolved):
                    rel_map[rid] = resolved

    sheets_order: list[tuple[str, str]] = []
    if ooxml.has_member("xl/workbook.xml"):
        wb_root = ooxml.read_xml("xl/workbook.xml")
        wb_pr = _find_child(wb_root, "workbookPr")
        if wb_pr is not None:
            date_1904 = (wb_pr.attrib.get("date1904") or "").strip().lower() in {"1", "true"}
        sheets_el = _find_child(wb_root, "sheets")
        if sheets_el is not None:
            for idx, sh in enumerate(_find_children(sheets_el, "sheet"), start=1):
                name = (sh.attrib.get("name") or f"Sheet{idx}").strip()
                rid = ""
                for k, v in sh.attrib.items():
                    if _local_name(k) == "id":
                        rid = v.strip()
                        break
                target_path = rel_map.get(rid)
                if not target_path:
                    cand = f"xl/worksheets/sheet{idx}.xml"
                    if ooxml.has_member(cand):
                        target_path = cand
                if target_path:
                    sheets_order.append((name, target_path))

    if not sheets_order:
        # Fallback: naturally sort xl/worksheets/sheet*.xml
        ws_members = [
            m
            for m in ooxml.member_names()
            if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", m, re.IGNORECASE)
        ]
        ws_members.sort(key=lambda m: int(re.search(r"(\d+)\.xml$", m).group(1)))  # type: ignore[union-attr]
        for idx, member in enumerate(ws_members, start=1):
            sheets_order.append((f"Sheet{idx}", member))

    return sheets_order, date_1904


def parse_xlsx_file(
    xlsx_path: Path | str,
    *,
    max_entries: int = MAX_OOXML_ENTRIES_DEFAULT,
    max_decompressed_bytes: int = MAX_OOXML_DECOMPRESSED_BYTES_DEFAULT,
    max_entry_bytes: int = MAX_OOXML_ENTRY_BYTES_DEFAULT,
    max_compression_ratio: float = MAX_ZIP_COMPRESSION_RATIO_DEFAULT,
    ratio_check_min_bytes: int = ZIP_BOMB_RATIO_MIN_BYTES_DEFAULT,
) -> XlsxParseResult:
    """Extract sheets and tabular rows from an ``.xlsx`` file using strictly Python stdlib."""
    path = Path(xlsx_path)
    if not path.is_file():
        raise FileNotFoundError(f"XLSX file not found: {path}")

    sheets_out: list[XlsxSheetData] = []
    warnings: list[str] = []
    full_text_blocks: list[str] = []

    with _SafeOoxmlZip(
        path,
        max_entries=max_entries,
        max_decompressed_bytes=max_decompressed_bytes,
        max_entry_bytes=max_entry_bytes,
        max_compression_ratio=max_compression_ratio,
        ratio_check_min_bytes=ratio_check_min_bytes,
    ) as ooxml:
        # 1. Shared strings table (optional)
        shared_strings: list[str] = []
        if ooxml.has_member("xl/sharedStrings.xml"):
            sst_root = ooxml.read_xml("xl/sharedStrings.xml")
            for si in _find_children(sst_root, "si"):
                t_parts = [node.text or "" for node in si.iter() if _local_name(node.tag) == "t"]
                shared_strings.append("".join(t_parts))

        # 2. Styles (for Excel date serial decoding)
        date_styles = _parse_xlsx_date_style_indices(ooxml)

        # 3. Sheet discovery
        sheet_targets, date_1904 = _resolve_xlsx_sheet_targets(ooxml)
        if not sheet_targets:
            raise ValueError(f"XLSX archive {path.name!r} contains no readable worksheets.")

        # 4. Parse each worksheet
        for sheet_name, member_path in sheet_targets:
            ws_root = ooxml.read_xml(member_path)
            sheet_data_el = _find_child(ws_root, "sheetData")
            if sheet_data_el is None:
                sheets_out.append(XlsxSheetData(name=sheet_name))
                continue

            raw_rows: list[list[str]] = []
            max_cols = 0

            for row_el in _find_children(sheet_data_el, "row"):
                row_cells: dict[int, str] = {}
                next_col = 0
                for c_el in _find_children(row_el, "c"):
                    ref = (c_el.attrib.get("r") or "").strip()
                    m = _CELL_REF_RE.match(ref) if ref else None
                    if m:
                        col_idx = _col_letters_to_index(m.group(1))
                    else:
                        col_idx = next_col
                    next_col = col_idx + 1

                    ctype = (c_el.attrib.get("t") or "").strip()
                    style_raw = c_el.attrib.get("s")
                    style_idx: Optional[int] = None
                    if style_raw is not None:
                        try:
                            style_idx = int(style_raw)
                        except ValueError:
                            style_idx = None

                    val_str = ""
                    if ctype == "s":
                        v_el = _find_child(c_el, "v")
                        if v_el is not None and v_el.text is not None:
                            try:
                                s_idx = int(v_el.text.strip())
                                if 0 <= s_idx < len(shared_strings):
                                    val_str = shared_strings[s_idx]
                            except ValueError:
                                val_str = v_el.text.strip()
                    elif ctype == "inlineStr":
                        is_el = _find_child(c_el, "is")
                        if is_el is not None:
                            val_str = "".join(
                                node.text or ""
                                for node in is_el.iter()
                                if _local_name(node.tag) == "t"
                            )
                    elif ctype == "b":
                        v_el = _find_child(c_el, "v")
                        if v_el is not None and v_el.text is not None:
                            val_str = "TRUE" if v_el.text.strip() == "1" else "FALSE"
                    else:
                        v_el = _find_child(c_el, "v")
                        if v_el is not None and v_el.text is not None:
                            raw_v = v_el.text.strip()
                            if ctype in {"", "n"} and style_idx in date_styles:
                                fval = _try_float(raw_v)
                                if fval is not None:
                                    iso = _excel_serial_to_iso_date(fval, date_1904=date_1904)
                                    val_str = iso if iso is not None else raw_v
                                else:
                                    val_str = raw_v
                            else:
                                val_str = raw_v

                    val_str = val_str.strip()
                    if val_str != "":
                        row_cells[col_idx] = val_str

                if not row_cells:
                    continue
                row_width = max(row_cells.keys()) + 1
                max_cols = max(max_cols, row_width)
                dense = [row_cells.get(i, "") for i in range(row_width)]
                raw_rows.append(dense)

            # Pad rows uniformly and trim trailing empty columns
            padded_rows = [r + [""] * (max_cols - len(r)) for r in raw_rows]
            headers: list[str] = []
            tabular_rows: list[dict[str, str]] = []
            if padded_rows:
                # Choose header row: first row with >=2 non-empty cells (or row 0 if single-column)
                header_idx = 0
                for idx_r, r in enumerate(padded_rows[:5]):
                    if sum(1 for cell in r if cell.strip()) >= 2:
                        header_idx = idx_r
                        break
                raw_hdr = padded_rows[header_idx]
                used_hdrs: dict[str, int] = {}
                for c_idx, h in enumerate(raw_hdr):
                    clean_h = h.strip() or f"col_{c_idx + 1}"
                    if clean_h in used_hdrs:
                        used_hdrs[clean_h] += 1
                        clean_h = f"{clean_h}_{used_hdrs[clean_h]}"
                    else:
                        used_hdrs[clean_h] = 1
                    headers.append(clean_h)
                for data_row in padded_rows[header_idx + 1 :]:
                    if not any(cell.strip() for cell in data_row):
                        continue
                    tabular_rows.append(
                        {headers[i]: data_row[i] for i in range(min(len(headers), len(data_row)))}
                    )

            rendered = "\n".join(" | ".join(r) for r in padded_rows).strip()
            if rendered:
                full_text_blocks.append(f"## Sheet: {sheet_name}\n{rendered}")
            sheets_out.append(
                XlsxSheetData(
                    name=sheet_name,
                    rows=padded_rows,
                    headers=headers,
                    tabular_rows=tabular_rows,
                    rendered_text=rendered,
                )
            )

    return XlsxParseResult(
        source_path=path.name,
        sheet_names=[s.name for s in sheets_out],
        sheets=sheets_out,
        full_text="\n\n".join(full_text_blocks).strip(),
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 3. Pure-Python DICOM Metadata-Only Header Reader (.dcm & DICOMDIR)
# ---------------------------------------------------------------------------

_DICOM_LONG_VRS: frozenset[str] = frozenset(
    {"OB", "OD", "OF", "OL", "OV", "OW", "SQ", "SV", "UC", "UN", "UR", "UT", "UV"}
)
_DICOM_KNOWN_SQ_TAGS: frozenset[tuple[int, int]] = frozenset({(0x0004, 0x1220)})

# Strict non-PHI technical allowlist ONLY. Group 0x0010 (PatientName, PatientID, etc.) is NEVER decoded or stored!
_DICOM_ALLOWED_TEXT_TAGS: dict[tuple[int, int], str] = {
    (0x0002, 0x0010): "transfer_syntax_uid",
    (0x0004, 0x1430): "directory_record_type",
    (0x0008, 0x0020): "study_date",
    (0x0008, 0x0060): "modality",
    (0x0018, 0x0015): "body_part_examined",
    (0x0018, 0x0050): "slice_thickness",
    (0x0018, 0x0010): "contrast_bolus_agent",
    (0x0008, 0x1030): "study_description",
    (0x0008, 0x103E): "series_description",
}

_BODY_PART_CANONICAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("BRAIN", re.compile(r"\b(?:brain|head|crani\w*|intracranial|neuro|sella|pituitary)\b", re.IGNORECASE)),
    ("CHEST", re.compile(r"\b(?:chest|thorax|thoracic|lung|pulmonary|mediastin\w*)\b", re.IGNORECASE)),
    ("ABDOMEN", re.compile(r"\b(?:abdomen|abdominal|liver|hepatic|pancrea\w*|renal|kidney|spleen|abd)\b", re.IGNORECASE)),
    ("PELVIS", re.compile(r"\b(?:pelvis|pelvic|prostat\w*|uter\w*|ovar\w*|bladder|rect\w*)\b", re.IGNORECASE)),
    ("SPINE", re.compile(r"\b(?:spine|spinal|cervical|lumbar|thoracolumbar|sacr\w*|vertebr\w*)\b", re.IGNORECASE)),
    ("NECK", re.compile(r"\b(?:neck|thyroid|laryn\w*|pharyn\w*)\b", re.IGNORECASE)),
    ("BREAST", re.compile(r"\b(?:breast|mammo\w*)\b", re.IGNORECASE)),
    ("WHOLE_BODY", re.compile(r"\b(?:whole\s*body|skull\s*base\s*to\s*mid[- ]?thigh|pet/?ct)\b", re.IGNORECASE)),
)
_NO_CONTRAST_RE = re.compile(
    r"\b(?:w/o\s*contrast|without\s*(?:iv\s*)?contrast|non[- ]?contrast|no\s*contrast|unenhanced|plain)\b",
    re.IGNORECASE,
)
_WITH_CONTRAST_RE = re.compile(
    r"(?:\b(?:w/\s*contrast|with\s*(?:iv\s*)?contrast|post[- ]?contrast|contrast[- ]?enhanced|gadolinium|omnipaque|isovue|gadavist|dotarem|prohance|visipaque|optiray|ultravist)\b|\+c\b)",
    re.IGNORECASE,
)


@dataclass
class DicomMetadataRecord:
    """Strictly non-PHI technical imaging metadata from a ``.dcm`` file or ``DICOMDIR`` record."""

    source_file: str
    study_date: Optional[str] = None
    modality: Optional[str] = None
    body_part_examined: Optional[str] = None
    slice_thickness_mm: Optional[float] = None
    contrast_bolus_agent: Optional[str] = None
    contrast_used: Optional[bool] = None
    study_description: Optional[str] = None
    series_description: Optional[str] = None
    transfer_syntax_uid: Optional[str] = None
    is_dicomdir_entry: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DicomParseResult:
    """Output of pure-Python metadata-only DICOM header parsing."""

    source_file: str
    is_dicomdir: bool = False
    transfer_syntax_uid: Optional[str] = None
    header_bytes_read: int = 0
    header_sha256: str = ""
    pixel_data_reached: bool = False
    header_budget_reached: bool = False
    records: list[DicomMetadataRecord] = field(default_factory=list)
    rendered_text: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _BoundedDicomReader:
    """Streaming reader enforcing a hard header byte budget so pixel payloads are never read."""

    def __init__(self, stream: BinaryIO, max_bytes: int, chunk_size: int = 8192) -> None:
        self._stream = stream
        self._max_bytes = max(0, int(max_bytes))
        self._chunk_size = max(1024, int(chunk_size))
        self._buf = bytearray()
        self.pos = 0
        self.eof = False
        self.budget_reached = False

    @property
    def bytes_read(self) -> int:
        return len(self._buf)

    def header_bytes_slice(self, end_offset: Optional[int] = None) -> bytes:
        if end_offset is None:
            return bytes(self._buf)
        return bytes(self._buf[: max(0, min(end_offset, len(self._buf)))])

    def ensure(self, n: int) -> bool:
        needed = self.pos + n
        if needed <= len(self._buf):
            return True
        if needed > self._max_bytes:
            self.budget_reached = True
            return False
        while len(self._buf) < needed and not self.eof:
            remaining_budget = self._max_bytes - len(self._buf)
            if remaining_budget <= 0:
                self.budget_reached = True
                return False
            to_read = min(max(self._chunk_size, needed - len(self._buf)), remaining_budget)
            chunk = self._stream.read(to_read)
            if not chunk:
                self.eof = True
                break
            self._buf.extend(chunk)
        return len(self._buf) >= needed

    def read_bytes(self, n: int) -> Optional[bytes]:
        if not self.ensure(n):
            return None
        start = self.pos
        self.pos += n
        return bytes(self._buf[start : self.pos])

    def skip(self, n: int) -> bool:
        if n <= 0:
            return True
        if not self.ensure(n):
            return False
        self.pos += n
        return True


def _decode_dicom_text(raw: bytes) -> str:
    return raw.rstrip(b"\x00 ").decode("utf-8", errors="replace").strip()


def _infer_contrast_used(
    contrast_agent: Optional[str],
    study_desc: Optional[str],
    series_desc: Optional[str],
) -> Optional[bool]:
    agent = (contrast_agent or "").strip()
    if agent:
        low = agent.lower()
        if low in {"none", "no", "no contrast", "without contrast", "n/a", "nil"}:
            return False
        return True
    combined = f"{study_desc or ''} {series_desc or ''}".strip()
    if not combined:
        return None
    if re.search(
        r"\b(?:w/\s*(?:and|&)\s*w/o\s*contrast|with\s+and\s+without\s+(?:iv\s+)?contrast|pre[- ]?(?:and|&|/)\s*post[- ]?contrast)\b",
        combined,
        re.IGNORECASE,
    ):
        return True
    if _NO_CONTRAST_RE.search(combined):
        return False
    if _WITH_CONTRAST_RE.search(combined):
        return True
    return None


def _normalize_body_part(
    body_part: Optional[str],
    study_desc: Optional[str],
    series_desc: Optional[str],
) -> Optional[str]:
    if body_part and body_part.strip():
        bp = body_part.strip().upper()
        for canon, pat in _BODY_PART_CANONICAL_PATTERNS:
            if pat.search(bp):
                return canon
        return bp
    combined = f"{study_desc or ''} {series_desc or ''}".strip()
    if not combined:
        return None
    for canon, pat in _BODY_PART_CANONICAL_PATTERNS:
        if pat.search(combined):
            return canon
    return None


def _record_from_tag_map(
    tags: Mapping[str, str],
    *,
    source_file: str,
    transfer_syntax_uid: Optional[str],
    is_dicomdir_entry: bool = False,
) -> DicomMetadataRecord:
    raw_date = tags.get("study_date")
    norm_date = _parse_hl7_timestamp(raw_date) if raw_date else None
    raw_thick = tags.get("slice_thickness")
    thick_val: Optional[float] = None
    if raw_thick:
        # DICOM DS can be multi-valued separated by '\'
        thick_val = _try_float(raw_thick.split("\\", 1)[0])
        if thick_val is not None and thick_val <= 0.0:
            thick_val = None
    agent = tags.get("contrast_bolus_agent") or None
    study_desc = tags.get("study_description") or None
    series_desc = tags.get("series_description") or None
    modality = (tags.get("modality") or "").strip().upper() or None
    body_part = (tags.get("body_part_examined") or "").strip().upper() or None
    contrast_used = _infer_contrast_used(agent, study_desc, series_desc)

    return DicomMetadataRecord(
        source_file=source_file,
        study_date=norm_date,
        modality=modality,
        body_part_examined=body_part,
        slice_thickness_mm=round(thick_val, 3) if thick_val is not None else None,
        contrast_bolus_agent=agent,
        contrast_used=contrast_used,
        study_description=study_desc,
        series_description=series_desc,
        transfer_syntax_uid=transfer_syntax_uid,
        is_dicomdir_entry=is_dicomdir_entry,
    )


def _transfer_syntax_encoding(ts_uid: Optional[str]) -> tuple[str, bool]:
    """Return ``(struct_endian, is_explicit_vr)`` for a TransferSyntaxUID."""
    uid = (ts_uid or "").strip()
    if uid == "1.2.840.10008.1.2":
        return "<", False  # Implicit VR Little-Endian
    if uid == "1.2.840.10008.1.2.2":
        return ">", True  # Explicit VR Big-Endian
    # Default and compressed pixel-data transfer syntaxes (1.2.840.10008.1.2.1, .4.*, .5)
    # all encode dataset metadata before (7FE0,0010) in Explicit VR Little-Endian.
    return "<", True


def _read_dicom_element_header(
    reader: _BoundedDicomReader,
    *,
    endian: str,
    explicit_vr: bool,
) -> Optional[tuple[int, int, str, int]]:
    """Read ``(group, element, vr, length)``; stops cleanly on EOF, budget, or group 0x7FE0."""
    tag_bytes = reader.read_bytes(4)
    if tag_bytes is None:
        return None
    group, element = struct.unpack(endian + "HH", tag_bytes)

    # CRITICAL SAFETY INVARIANT: NEVER read past or into Pixel Data group 0x7FE0!
    if group == 0x7FE0:
        return group, element, "PX", 0

    # Delimitation tags (FFFE,E000 / FFFE,E00D / FFFE,E0DD) never carry VR bytes
    if group == 0xFFFE:
        len_bytes = reader.read_bytes(4)
        if len_bytes is None:
            return None
        (length,) = struct.unpack(endian + "I", len_bytes)
        return group, element, "DL", length

    if explicit_vr:
        vr_bytes = reader.read_bytes(2)
        if vr_bytes is None:
            return None
        vr = vr_bytes.decode("ascii", errors="replace")
        if vr in _DICOM_LONG_VRS:
            if not reader.skip(2):
                return None
            len_bytes = reader.read_bytes(4)
            if len_bytes is None:
                return None
            (length,) = struct.unpack(endian + "I", len_bytes)
        else:
            len_bytes = reader.read_bytes(2)
            if len_bytes is None:
                return None
            (length,) = struct.unpack(endian + "H", len_bytes)
        return group, element, vr, length

    # Implicit VR
    len_bytes = reader.read_bytes(4)
    if len_bytes is None:
        return None
    (length,) = struct.unpack(endian + "I", len_bytes)
    vr = "SQ" if (group, element) in _DICOM_KNOWN_SQ_TAGS or length == 0xFFFFFFFF else "UN"
    return group, element, vr, length


def _skip_undefined_sequence(
    reader: _BoundedDicomReader,
    *,
    endian: str,
    explicit_vr: bool,
    depth: int = 0,
) -> bool:
    """Safely skip an undefined-length DICOM SQ until ``(FFFE,E0DD)`` without reading pixel data."""
    if depth > 16:
        return False
    while True:
        hdr = _read_dicom_element_header(reader, endian=endian, explicit_vr=explicit_vr)
        if hdr is None:
            return False
        group, element, vr, length = hdr
        if group == 0x7FE0:
            return False
        if group == 0xFFFE and element == 0xE0DD:
            return True
        if group == 0xFFFE and element == 0xE000:
            if length == 0xFFFFFFFF:
                # Skip undefined-length item until (FFFE,E00D)
                while True:
                    ihdr = _read_dicom_element_header(reader, endian=endian, explicit_vr=explicit_vr)
                    if ihdr is None:
                        return False
                    ig, ie, ivr, ilen = ihdr
                    if ig == 0x7FE0:
                        return False
                    if ig == 0xFFFE and ie == 0xE00D:
                        break
                    if ivr == "SQ" and ilen == 0xFFFFFFFF:
                        if not _skip_undefined_sequence(
                            reader, endian=endian, explicit_vr=explicit_vr, depth=depth + 1
                        ):
                            return False
                    elif ilen == 0xFFFFFFFF:
                        return False
                    else:
                        if not reader.skip(ilen):
                            return False
            else:
                if not reader.skip(length):
                    return False
        elif vr == "SQ" and length == 0xFFFFFFFF:
            if not _skip_undefined_sequence(
                reader, endian=endian, explicit_vr=explicit_vr, depth=depth + 1
            ):
                return False
        elif length == 0xFFFFFFFF:
            return False
        else:
            if not reader.skip(length):
                return False


def _parse_dicomdir_sequence(
    reader: _BoundedDicomReader,
    seq_length: int,
    *,
    endian: str,
    explicit_vr: bool,
    source_file: str,
    transfer_syntax_uid: Optional[str],
) -> list[DicomMetadataRecord]:
    """Parse ``DICOMDIR`` Directory Record Sequence ``(0004,1220)`` skipping all PHI tags."""
    seq_end = None if seq_length == 0xFFFFFFFF else (reader.pos + seq_length)
    raw_items: list[dict[str, str]] = []

    while True:
        if seq_end is not None and reader.pos >= seq_end:
            break
        hdr = _read_dicom_element_header(reader, endian=endian, explicit_vr=explicit_vr)
        if hdr is None:
            break
        group, element, _, item_len = hdr
        if group == 0x7FE0:
            break
        if group == 0xFFFE and element == 0xE0DD:
            break
        if not (group == 0xFFFE and element == 0xE000):
            if item_len == 0xFFFFFFFF:
                break
            if not reader.skip(item_len):
                break
            continue

        item_end = None if item_len == 0xFFFFFFFF else (reader.pos + item_len)
        item_tags: dict[str, str] = {}
        while True:
            if item_end is not None and reader.pos >= item_end:
                break
            ehdr = _read_dicom_element_header(reader, endian=endian, explicit_vr=explicit_vr)
            if ehdr is None:
                break
            eg, ee, evr, elen = ehdr
            if eg == 0x7FE0:
                break
            if eg == 0xFFFE and ee == 0xE00D:
                break
            if evr == "SQ" and elen == 0xFFFFFFFF:
                if not _skip_undefined_sequence(reader, endian=endian, explicit_vr=explicit_vr, depth=1):
                    break
                continue
            if elen == 0xFFFFFFFF:
                break
            # STRICT PHI EXCLUSION: Never decode group 0x0010 (PatientName/PatientID/DOB/etc.)
            if eg != 0x0010 and (eg, ee) in _DICOM_ALLOWED_TEXT_TAGS:
                val_bytes = reader.read_bytes(elen)
                if val_bytes is None:
                    break
                decoded = _decode_dicom_text(val_bytes)
                if decoded:
                    item_tags[_DICOM_ALLOWED_TEXT_TAGS[(eg, ee)]] = decoded
            else:
                if not reader.skip(elen):
                    break
        if item_tags:
            raw_items.append(item_tags)

    # Assemble STUDY -> SERIES -> IMAGE hierarchy cleanly (ignoring PATIENT PHI records)
    records: list[DicomMetadataRecord] = []
    cur_study: dict[str, str] = {}
    cur_study_has_series = False
    last_series_idx: Optional[int] = None

    def _flush_orphan_study() -> None:
        if cur_study and not cur_study_has_series:
            if cur_study.get("study_date") or cur_study.get("study_description"):
                records.append(
                    _record_from_tag_map(
                        cur_study,
                        source_file=source_file,
                        transfer_syntax_uid=transfer_syntax_uid,
                        is_dicomdir_entry=True,
                    )
                )

    for item in raw_items:
        rec_type = (item.get("directory_record_type") or "").strip().upper()
        if rec_type == "PATIENT":
            # Explicitly ignore PATIENT records (contain PHI)
            continue
        if rec_type == "STUDY":
            _flush_orphan_study()
            cur_study = {
                k: v for k, v in item.items() if k != "directory_record_type"
            }
            cur_study_has_series = False
            last_series_idx = None
        elif rec_type == "SERIES":
            merged = dict(cur_study)
            for k, v in item.items():
                if k != "directory_record_type" and v:
                    merged[k] = v
            records.append(
                _record_from_tag_map(
                    merged,
                    source_file=source_file,
                    transfer_syntax_uid=transfer_syntax_uid,
                    is_dicomdir_entry=True,
                )
            )
            cur_study_has_series = True
            last_series_idx = len(records) - 1
        elif rec_type == "IMAGE":
            # Backfill slice thickness / contrast onto the parent SERIES record if absent
            if last_series_idx is not None:
                parent = records[last_series_idx]
                if parent.slice_thickness_mm is None and item.get("slice_thickness"):
                    thick = _try_float(item["slice_thickness"].split("\\", 1)[0])
                    if thick is not None and thick > 0:
                        parent.slice_thickness_mm = round(thick, 3)
                if parent.contrast_bolus_agent is None and item.get("contrast_bolus_agent"):
                    parent.contrast_bolus_agent = item["contrast_bolus_agent"]
                    parent.contrast_used = _infer_contrast_used(
                        parent.contrast_bolus_agent,
                        parent.study_description,
                        parent.series_description,
                    )
                if parent.body_part_examined is None and item.get("body_part_examined"):
                    parent.body_part_examined = item["body_part_examined"].upper()
        else:
            # Generic record with useful technical tags
            if any(k in item for k in ("study_date", "modality", "study_description", "series_description")):
                records.append(
                    _record_from_tag_map(
                        item,
                        source_file=source_file,
                        transfer_syntax_uid=transfer_syntax_uid,
                        is_dicomdir_entry=True,
                    )
                )

    _flush_orphan_study()
    return records


def is_dicom_magic(path: Path) -> bool:
    """Fast 132-byte probe returning True iff ``path`` has PS3.10 ``DICM`` magic at offset 128."""
    try:
        with path.open("rb") as fh:
            head = fh.read(132)
        return len(head) >= 132 and head[128:132] == b"DICM"
    except OSError:
        return False


def parse_dicom_metadata(
    source: Path | str | bytes,
    *,
    source_label: str = "",
    max_header_bytes: int = MAX_DICOM_HEADER_BYTES_DEFAULT,
) -> DicomParseResult:
    """Parse strictly non-PHI technical metadata from a ``.dcm`` or ``DICOMDIR`` file.

    - Supports Explicit VR Little-Endian, Implicit VR Little-Endian, Explicit VR Big-Endian,
      and ``DICOMDIR`` Directory Record Sequence ``(0004,1220)``.
    - Stops IMMEDIATELY upon encountering Pixel Data group ``0x7FE0`` (NEVER reads pixel bytes).
    - Enforces ``max_header_bytes`` (default 512 KiB) read cap.
    - NEVER extracts or stores group ``0x0010`` PHI tags (PatientName, PatientID, DOB, etc.).
    """
    if isinstance(source, bytes):
        label = source_label or "dicom.dcm"
        stream_ctx: Any = io.BytesIO(source)
        close_stream = True
    else:
        p = Path(source)
        if not p.is_file():
            raise FileNotFoundError(f"DICOM file not found: {p}")
        label = source_label or p.name
        stream_ctx = p.open("rb")
        close_stream = True

    try:
        reader = _BoundedDicomReader(stream_ctx, max_bytes=max_header_bytes)
        has_part10_magic = False
        if reader.ensure(132) and reader.header_bytes_slice(132)[128:132] == b"DICM":
            has_part10_magic = True
            reader.pos = 132
        else:
            # Allow raw legacy dataset without Part 10 preamble ONLY if offset 0 looks like group 0x0008
            if not reader.ensure(8):
                raise ValueError(f"File {label!r} is too small to be a valid DICOM file.")
            head8 = reader.header_bytes_slice(8)
            g_le, e_le = struct.unpack("<HH", head8[:4])
            g_be, e_be = struct.unpack(">HH", head8[:4])
            if g_le == 0x0008 and e_le <= 0x1100:
                reader.pos = 0
            elif g_be == 0x0008 and e_be <= 0x1100:
                reader.pos = 0
            else:
                raise ValueError(f"File {label!r} is not a valid DICOM file (missing DICM magic).")

        in_meta_header = has_part10_magic
        transfer_syntax_uid: Optional[str] = None
        dataset_endian = "<"
        dataset_explicit_vr = True
        if not has_part10_magic:
            head8 = reader.header_bytes_slice(8)
            vr_cand = head8[4:6]
            if all(65 <= b <= 90 for b in vr_cand):
                dataset_explicit_vr = True
                dataset_endian = ">" if struct.unpack(">H", head8[:2])[0] == 0x0008 else "<"
            else:
                dataset_explicit_vr = False
                dataset_endian = "<"

        tags: dict[str, str] = {}
        dicomdir_records: list[DicomMetadataRecord] = []
        pixel_data_reached = False
        pixel_data_offset: Optional[int] = None
        meta_end_pos: Optional[int] = None
        warnings: list[str] = []

        while True:
            tag_start = reader.pos
            # Detect transition out of Group 0002 File Meta Information
            if in_meta_header:
                if meta_end_pos is not None and reader.pos >= meta_end_pos:
                    in_meta_header = False
                    dataset_endian, dataset_explicit_vr = _transfer_syntax_encoding(transfer_syntax_uid)
                    if transfer_syntax_uid == "1.2.840.10008.1.2.1.99":
                        warnings.append(
                            f"Deflated Explicit VR DICOM dataset in {label} not inflated; meta header only."
                        )
                        break
                else:
                    if not reader.ensure(4):
                        break
                    peek_group = struct.unpack("<H", reader._buf[reader.pos : reader.pos + 2])[0]
                    if peek_group != 0x0002:
                        in_meta_header = False
                        dataset_endian, dataset_explicit_vr = _transfer_syntax_encoding(transfer_syntax_uid)
                        if transfer_syntax_uid == "1.2.840.10008.1.2.1.99":
                            warnings.append(
                                f"Deflated Explicit VR DICOM dataset in {label} not inflated; meta header only."
                            )
                            break

            cur_endian = "<" if in_meta_header else dataset_endian
            cur_explicit = True if in_meta_header else dataset_explicit_vr

            hdr = _read_dicom_element_header(
                reader, endian=cur_endian, explicit_vr=cur_explicit
            )
            if hdr is None:
                break
            group, element, vr, length = hdr

            # Track FileMetaInformationGroupLength (0002,0000) when present
            if in_meta_header and (group, element) == (0x0002, 0x0000) and length == 4:
                val_bytes = reader.read_bytes(4)
                if val_bytes is None:
                    break
                (meta_len,) = struct.unpack("<I", val_bytes)
                if 0 < meta_len <= max_header_bytes:
                    meta_end_pos = reader.pos + meta_len
                continue

            # CRITICAL SAFETY INVARIANT: STOP IMMEDIATELY at Pixel Data group 0x7FE0!
            if group == 0x7FE0:
                pixel_data_reached = True
                pixel_data_offset = tag_start
                break

            # DICOMDIR Directory Record Sequence (0004,1220)
            if (group, element) == (0x0004, 0x1220):
                dicomdir_records.extend(
                    _parse_dicomdir_sequence(
                        reader,
                        length,
                        endian=cur_endian,
                        explicit_vr=cur_explicit,
                        source_file=label,
                        transfer_syntax_uid=transfer_syntax_uid,
                    )
                )
                continue

            if vr == "SQ":
                if length == 0xFFFFFFFF:
                    if not _skip_undefined_sequence(
                        reader, endian=cur_endian, explicit_vr=cur_explicit, depth=0
                    ):
                        break
                else:
                    if not reader.skip(length):
                        break
                continue

            if length == 0xFFFFFFFF:
                # Non-SQ undefined length (e.g., encapsulated fragments); stop cleanly
                break

            # STRICT PHI EXCLUSION: Never decode group 0x0010 (PatientName/PatientID/etc.)
            if group != 0x0010 and (group, element) in _DICOM_ALLOWED_TEXT_TAGS:
                val_bytes = reader.read_bytes(length)
                if val_bytes is None:
                    break
                decoded = _decode_dicom_text(val_bytes)
                field_name = _DICOM_ALLOWED_TEXT_TAGS[(group, element)]
                if field_name == "transfer_syntax_uid":
                    transfer_syntax_uid = decoded
                elif decoded:
                    tags[field_name] = decoded
            else:
                if not reader.skip(length):
                    break

        is_dicomdir = bool(dicomdir_records) or Path(label).name.upper() == "DICOMDIR"
        if dicomdir_records:
            records = dicomdir_records
        else:
            records = [
                _record_from_tag_map(
                    tags,
                    source_file=label,
                    transfer_syntax_uid=transfer_syntax_uid,
                    is_dicomdir_entry=False,
                )
            ]

        if reader.budget_reached and not pixel_data_reached:
            warnings.append(
                f"DICOM header read budget ({max_header_bytes} bytes) reached in {label}; parsed metadata preserved."
            )

        safe_header_slice = reader.header_bytes_slice(
            pixel_data_offset if pixel_data_offset is not None else reader.pos
        )
        header_sha = hashlib.sha256(safe_header_slice).hexdigest()

        rendered_lines: list[str] = [f"DICOM Technical Metadata ({label}):"]
        for rec in records:
            parts: list[str] = []
            if rec.study_date:
                parts.append(rec.study_date)
            if rec.modality:
                parts.append(rec.modality)
            bp = _normalize_body_part(rec.body_part_examined, rec.study_description, rec.series_description)
            if bp:
                parts.append(bp)
            if rec.slice_thickness_mm is not None:
                parts.append(f"slice={rec.slice_thickness_mm:g}mm")
            if rec.contrast_used is True:
                c_lbl = f"contrast={rec.contrast_bolus_agent}" if rec.contrast_bolus_agent else "contrast=YES"
                parts.append(c_lbl)
            elif rec.contrast_used is False:
                parts.append("contrast=NONE")
            if rec.study_description:
                parts.append(f"study={rec.study_description}")
            if rec.series_description:
                parts.append(f"series={rec.series_description}")
            if parts:
                rendered_lines.append("- " + " | ".join(parts))

        return DicomParseResult(
            source_file=label,
            is_dicomdir=is_dicomdir,
            transfer_syntax_uid=transfer_syntax_uid,
            header_bytes_read=len(safe_header_slice),
            header_sha256=header_sha,
            pixel_data_reached=pixel_data_reached,
            header_budget_reached=reader.budget_reached,
            records=records,
            rendered_text="\n".join(rendered_lines),
            warnings=warnings,
        )
    finally:
        if close_stream:
            stream_ctx.close()


def build_imaging_timeline_and_comparability(
    records: Sequence[DicomMetadataRecord | Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a deduplicated chronological imaging timeline + technical comparability hints.

    Flags:
    - ``slice_thickness_mismatch`` when serial scans of the same modality & body part
      differ significantly in slice thickness (e.g. ``1.0 mm`` vs ``5.0 mm``).
    - ``contrast_protocol_mismatch`` when serial scans of the same modality & body part
      mix contrast-enhanced and non-contrast acquisitions.
    """
    normalized: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()

    for raw in records:
        item = raw.to_dict() if isinstance(raw, DicomMetadataRecord) else dict(raw)
        study_date = item.get("study_date")
        modality = (str(item.get("modality") or "").strip().upper()) or None
        body_part_raw = (str(item.get("body_part_examined") or "").strip().upper()) or None
        study_desc = (str(item.get("study_description") or "").strip()) or None
        series_desc = (str(item.get("series_description") or "").strip()) or None
        body_part_norm = _normalize_body_part(body_part_raw, study_desc, series_desc)
        slice_mm = _try_float(item.get("slice_thickness_mm"))
        contrast_agent = (str(item.get("contrast_bolus_agent") or "").strip()) or None
        contrast_used = item.get("contrast_used")
        if contrast_used is None:
            contrast_used = _infer_contrast_used(contrast_agent, study_desc, series_desc)

        if not any((study_date, modality, body_part_norm, study_desc, series_desc, slice_mm)):
            continue

        dedupe_key = (
            study_date or "",
            modality or "",
            body_part_norm or "",
            round(slice_mm, 3) if slice_mm is not None else None,
            contrast_used,
            contrast_agent or "",
            study_desc or "",
            series_desc or "",
        )
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)

        normalized.append(
            {
                "source_file": str(item.get("source_file") or ""),
                "study_date": study_date,
                "modality": modality,
                "body_part_examined": body_part_raw or body_part_norm,
                "body_part_normalized": body_part_norm,
                "slice_thickness_mm": round(slice_mm, 3) if slice_mm is not None else None,
                "contrast_bolus_agent": contrast_agent,
                "contrast_used": contrast_used,
                "study_description": study_desc,
                "series_description": series_desc,
            }
        )

    normalized.sort(
        key=lambda r: (
            r.get("study_date") or "9999-99-99",
            r.get("modality") or "",
            r.get("body_part_normalized") or "",
            r.get("series_description") or "",
        )
    )

    # Group by (modality, body_part_normalized) for serial comparability analysis
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in normalized:
        mod = entry.get("modality") or "UNKNOWN"
        bp = entry.get("body_part_normalized") or "UNSPECIFIED"
        if bp == "UNSPECIFIED":
            continue
        grouped.setdefault((mod, bp), []).append(entry)

    hints: list[dict[str, Any]] = []
    for (mod, bp), entries in sorted(grouped.items()):
        if len(entries) < 2:
            continue

        # 1. Slice thickness comparison across serial scans
        thick_entries = [e for e in entries if e.get("slice_thickness_mm") is not None]
        if len(thick_entries) >= 2:
            vals = sorted({float(e["slice_thickness_mm"]) for e in thick_entries})
            if len(vals) >= 2:
                lo, hi = vals[0], vals[-1]
                if (hi - lo) >= 1.5 or (lo > 0 and (hi / lo) >= 1.5):
                    dates = sorted({str(e["study_date"]) for e in thick_entries if e.get("study_date")})
                    vals_fmt = " vs ".join(f"{v:g} mm" for v in (lo, hi))
                    hints.append(
                        {
                            "kind": "slice_thickness_mismatch",
                            "modality": mod,
                            "body_part": bp,
                            "values_mm": vals,
                            "dates": dates,
                            "message": (
                                f"Serial {mod} {bp} scans differ in slice thickness ({vals_fmt}); "
                                "apparent lesion measurement or small-nodule detectability shifts may reflect "
                                "partial-volume acquisition differences rather than true biological change."
                            ),
                        }
                    )

        # 2. Contrast vs non-contrast comparison across serial scans
        contrast_entries = [e for e in entries if e.get("contrast_used") is not None]
        contrast_states = {bool(e["contrast_used"]) for e in contrast_entries}
        if True in contrast_states and False in contrast_states:
            dates = sorted({str(e["study_date"]) for e in contrast_entries if e.get("study_date")})
            hints.append(
                {
                    "kind": "contrast_protocol_mismatch",
                    "modality": mod,
                    "body_part": bp,
                    "contrast_states": ["contrast", "non_contrast"],
                    "dates": dates,
                    "message": (
                        f"Serial {mod} {bp} scans mix contrast-enhanced and non-contrast protocols; "
                        "lesion conspicuity and enhancement comparisons across timepoints are not directly comparable."
                    ),
                }
            )

    return normalized, hints


# ---------------------------------------------------------------------------
# 4. Vendor-Agnostic NGS PDF Metadata Helper
# ---------------------------------------------------------------------------

_NGS_VENDOR_PATTERNS: tuple[tuple[str, Optional[str], re.Pattern[str]], ...] = (
    ("Foundation Medicine (FoundationOne Liquid CDx)", "CTDNA_LIQUID", re.compile(r"\bFoundationOne\s*Liquid(?:\s*CDx)?\b", re.IGNORECASE)),
    ("Foundation Medicine (FoundationOne Heme)", "DNA_PLUS_RNA", re.compile(r"\bFoundationOne\s*Heme\b", re.IGNORECASE)),
    ("Foundation Medicine (FoundationOne CDx)", "DNA_ONLY", re.compile(r"\bFoundationOne\s*CDx\b|\bFoundation\s*Medicine\b", re.IGNORECASE)),
    ("Tempus (xF)", "CTDNA_LIQUID", re.compile(r"\bTempus\s*\|\s*xF\b|\bTempus\s+xF\+?\b", re.IGNORECASE)),
    ("Tempus (xT + xR)", "DNA_PLUS_RNA", re.compile(r"\bTempus\s+xT\b.{0,80}\bxR\b|\bTempus\s+xR\b.{0,80}\bxT\b", re.IGNORECASE | re.DOTALL)),
    ("Tempus (xR)", "DNA_PLUS_RNA", re.compile(r"\bTempus\s*\|\s*xR\b|\bTempus\s+xR\b", re.IGNORECASE)),
    ("Tempus (xT)", None, re.compile(r"\bTempus\s*\|\s*xT\b|\bTempus\s+xT\b|\bTempus\s+Labs\b", re.IGNORECASE)),
    ("Caris Life Sciences (Caris Assure)", "CTDNA_LIQUID", re.compile(r"\bCaris\s+Assure\b", re.IGNORECASE)),
    ("Caris Life Sciences (MI Profile)", "DNA_PLUS_RNA", re.compile(r"\bCaris\s+(?:MI\s*Profile|Life\s*Sciences|Molecular\s*Intelligence)\b", re.IGNORECASE)),
    ("Guardant Health (Guardant360 TissueNext)", "DNA_ONLY", re.compile(r"\bGuardant360\s+TissueNext\b", re.IGNORECASE)),
    ("Guardant Health (Guardant360)", "CTDNA_LIQUID", re.compile(r"\bGuardant360(?:\s*CDx)?\b|\bGuardant\s*OMNI\b|\bGuardant\s+Health\b", re.IGNORECASE)),
    ("MSKCC (MSK-IMPACT)", "DNA_ONLY", re.compile(r"\bMSK[- ]?IMPACT\b", re.IGNORECASE)),
    ("Natera (Signatera)", "CTDNA_LIQUID", re.compile(r"\bSignatera\b|\bNatera\b", re.IGNORECASE)),
    ("Illumina (TSO500)", None, re.compile(r"\bTruSight\s*Oncology\s*500\b|\bTSO\s*500\b", re.IGNORECASE)),
    ("BostonGene", "DNA_PLUS_RNA", re.compile(r"\bBostonGene\b", re.IGNORECASE)),
    ("NeoGenomics", None, re.compile(r"\bNeoGenomics\b", re.IGNORECASE)),
)

_NON_GENE_TOKENS: frozenset[str] = frozenset(
    {
        "TMB", "MSI", "MMR", "HRD", "GIS", "LOH", "GLOH", "DNA", "RNA", "VAF", "MAF", "AF",
        "NGS", "CGP", "WES", "WTS", "PCR", "IHC", "FISH", "FFPE", "EDTA", "HCL", "FDA",
        "DATE", "SITE", "TEST", "NOTE", "PAGE", "GENE", "SCORE", "STAGE", "GRADE", "LEVEL",
        "TUMOR", "PURITY", "STATUS", "SAMPLE", "BIOPSY", "TISSUE", "PLASMA", "BLOOD", "CELL",
        "PANEL", "ASSAY", "REPORT", "RESULT", "CLINICAL", "VARIANT", "MUTATION", "FUSION",
        "HIGH", "LOW", "NONE", "STABLE", "INTACT", "LOSS", "GAIN", "COPY", "NUMBER", "POSITIVE",
        "NEGATIVE", "UNKNOWN", "CANNOT", "EQUIVOCAL", "PERCENT", "FRACTION", "CONTENT", "NUCLEI",
        "CDX", "LIQUID", "SOLID", "PROFILE", "IMPACT", "TEMPUS", "CARIS", "GUARDANT", "FOUNDATION",
        "EXON", "INTRON", "SPLICE", "WILD", "TYPE", "REF", "ALT", "CHR", "POS", "PASS",
    }
)

_VARIANT_VAF_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Case-sensitive gene symbol + HGVS/protein/exon variant + VAF/MAF/AF or % column
    re.compile(
        r"\b([A-Z][A-Z0-9-]{1,11})\s+"
        r"((?:p\.[A-Za-z0-9_*?]+|c\.[0-9_+*-]+[A-Za-z0-9_>*]+|[A-Z]\d{1,4}[A-Z*]|"
        r"[A-Z]\d{1,4}(?:_[A-Z]?\d{1,4})?(?:del|ins|dup|fs\*?\d*)|(?i:exon\s*\d+\s*(?:del\w*|ins\w*|skip\w*))))"
        r"(?=\s|[,;|)\]]|$)"
        r"[^\n]{0,90}?"
        r"(?:\b(?i:VAF|MAF|AF|Allele\s*Freq(?:uency)?|Variant\s*Allele\s*Freq(?:uency)?)\s*[:=\s]?\s*(\d{1,3}(?:\.\d+)?)\s*(%)?|"
        r"[|(\[,;\s—-]\s*(\d{1,2}(?:\.\d+)?|100(?:\.0+)?)\s*%)"
    ),
)


_NON_FUSION_HYPHEN_PREFIXES: frozenset[str] = frozenset(
    {
        "PD", "MSI", "MS", "MMR", "TMB", "HRD", "MSK", "HLA", "CA", "CT", "PET",
        "MRI", "NON", "HIGH", "LOW", "FULL", "NEXT", "CELL", "REAL", "SUB", "PRE",
        "POST", "ANTI", "CO", "EX", "IN", "DE", "RE", "BI", "TRI", "PAN", "ALL",
        "KI", "B", "T", "NK", "X", "IL", "IFN", "TNF", "TGF", "IGF", "COVID", "SARS",
    }
)

_CANONICAL_SINGLE_FUSION_GENES: frozenset[str] = frozenset(
    {
        "ALK", "ROS1", "RET", "NTRK1", "NTRK2", "NTRK3", "FGFR1", "FGFR2", "FGFR3",
        "NRG1", "BRAF", "MET", "EGFR", "PDGFRA", "PDGFRB", "ABL1", "ERG", "EWSR1",
        "NUTM1", "TFE3", "PRKACA", "PIK3CA", "RAF1", "MYB", "MAML2",
    }
)


@dataclass
class NgsPdfMetadata:
    """Deterministic metadata extracted from a commercial or generic molecular NGS PDF."""

    source_label: str = ""
    is_ngs_report: bool = False
    vendor_detected: str = "UNKNOWN"
    assay_type: Literal["DNA_ONLY", "DNA_PLUS_RNA", "CTDNA_LIQUID", "UNKNOWN"] = "UNKNOWN"
    tmb_mut_per_mb: Optional[float] = None
    tmb_status: Optional[str] = None
    msi_status: Literal["MSI-H", "MSS", "MSI-L", "UNKNOWN"] = "UNKNOWN"
    mmr_status: Optional[str] = None
    hrd_score: Optional[float] = None
    hrd_status: Optional[str] = None
    tumor_purity_pct: Optional[float] = None
    specimen_site: Optional[str] = None
    specimen_collection_date: Optional[str] = None
    decalcification_method: Optional[str] = None
    variant_vafs: list[dict[str, Any]] = field(default_factory=list)
    fusions: list[dict[str, Any]] = field(default_factory=list)
    copy_number_alterations: list[dict[str, Any]] = field(default_factory=list)
    pdl1_status: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_ngs_pdf_metadata(
    text: str,
    *,
    source_label: str = "",
) -> NgsPdfMetadata:
    """Deterministically extract vendor-agnostic CGP / molecular pathology metadata from PDF text."""
    meta = NgsPdfMetadata(source_label=source_label)
    if not text or not text.strip():
        return meta

    # 1. Vendor detection
    vendor_assay_hint: Optional[str] = None
    for vendor_name, assay_hint, pat in _NGS_VENDOR_PATTERNS:
        if pat.search(text):
            meta.vendor_detected = vendor_name
            vendor_assay_hint = assay_hint
            break

    # 2. Assay type classification (CTDNA_LIQUID > DNA_PLUS_RNA > DNA_ONLY > UNKNOWN)
    is_liquid = bool(
        re.search(
            r"\b(?:ctDNA|cfDNA|cell[- ]?free\s+DNA|circulating\s+tumor\s+DNA|liquid\s+biopsy|"
            r"plasma[- ]?based\s+(?:NGS|genomic|sequencing)|FoundationOne\s*Liquid|Guardant360(?!\s*TissueNext)|"
            r"Tempus\s+xF|Caris\s+Assure|Signatera)\b",
            text,
            re.IGNORECASE,
        )
    )
    has_rna = bool(
        re.search(
            r"\b(?:RNA[- ]?seq(?:uencing)?|whole\s+transcriptome|WTS\b|DNA\s*(?:\+|and|&|/)\s*RNA|"
            r"RNA[- ]?based\s+fusion|RNA\s+fusion\s+panel|transcriptome\s+sequencing|Tempus\s+xR|"
            r"FoundationOne\s*Heme|MI\s*Profile)\b",
            text,
            re.IGNORECASE,
        )
    ) and not bool(
        re.search(
            r"\b(?:no\s+RNA\s+(?:sequencing|panel|testing|performed)|DNA[- ]?only\s+(?:panel|assay|sequencing)|"
            r"without\s+RNA\s+(?:sequencing|fusion))\b",
            text,
            re.IGNORECASE,
        )
    )
    has_dna_only_cue = bool(
        re.search(
            r"\b(?:DNA[- ]?only|DNA\s+hybrid[- ]?capture|targeted\s+DNA\s+(?:sequencing|panel)|"
            r"somatic\s+DNA\s+panel|comprehensive\s+genomic\s+profiling|next[- ]?generation\s+sequencing|"
            r"FoundationOne\s*CDx|MSK[- ]?IMPACT)\b",
            text,
            re.IGNORECASE,
        )
    )

    if is_liquid or vendor_assay_hint == "CTDNA_LIQUID":
        meta.assay_type = "CTDNA_LIQUID"
    elif has_rna or vendor_assay_hint == "DNA_PLUS_RNA":
        meta.assay_type = "DNA_PLUS_RNA"
    elif has_dna_only_cue or vendor_assay_hint == "DNA_ONLY":
        meta.assay_type = "DNA_ONLY"
    else:
        meta.assay_type = "UNKNOWN"

    # 3. TMB (mut/Mb) & TMB status
    tmb_num_m = re.search(
        r"(?:Tumor\s+Mutational\s+Burden(?:\s*\(TMB\))?|\bTMB\b(?:\s*(?:Score|Value|Status))?)"
        r"[^\n]{0,40}?(\d+(?:\.\d+)?)\s*(?:muts?|mutations?|m)\s*/\s*(?:Mb|megabase)",
        text,
        re.IGNORECASE,
    )
    if not tmb_num_m:
        # Also match "14.2 mut/Mb (TMB-High)" or "TMB: 14.2"
        tmb_num_m = re.search(
            r"(?:Tumor\s+Mutational\s+Burden(?:\s*\(TMB\))?|\bTMB\b)\s*[:=\-]\s*(\d+(?:\.\d+)?)\b",
            text,
            re.IGNORECASE,
        )
    if tmb_num_m:
        tmb_v = _try_float(tmb_num_m.group(1))
        if tmb_v is not None and 0.0 <= tmb_v <= 5000.0:
            meta.tmb_mut_per_mb = round(tmb_v, 2)

    tmb_status_m = re.search(
        r"(?:\bTMB[- ]?(High|Low|Intermediate|H\b|L\b)|"
        r"(?:Tumor\s+Mutational\s+Burden(?:\s*\(TMB\))?|\bTMB\b)"
        r"(?:(?!(?:;|\b(?:MSI|MMR|HRD|GIS|gLOH|PD-?L1|Microsatellite|Mismatch\s+Repair)\b))"
        r"(?:[^,;\n]|,(?=\s*(?:High|Low|Intermediate|Cannot\s+Be\s+Determined|Equivocal|Indeterminate)\b))){0,55}?"
        r"\b(High|Low|Intermediate|Cannot\s+Be\s+Determined|Equivocal|Indeterminate)\b)",
        text,
        re.IGNORECASE,
    )
    if tmb_status_m:
        raw_ts = (tmb_status_m.group(1) or tmb_status_m.group(2) or "").strip().lower()
        if raw_ts in {"high", "h"}:
            meta.tmb_status = "TMB-High"
        elif raw_ts in {"low", "l"}:
            meta.tmb_status = "TMB-Low"
        elif raw_ts == "intermediate":
            meta.tmb_status = "TMB-Intermediate"
        elif raw_ts:
            meta.tmb_status = "Indeterminate"

    # 4. MSI & MMR status
    _msi_h_match = next(
        (
            m
            for m in re.finditer(
                r"\b(?:MSI[- ]?H(?:igh)?|MS[- ]?High|Microsatellite\s+Instability[- ]?High|"
                r"Microsatellite\s+status\s*[:=\-]\s*(?:MSI[- ]?)?High)\b",
                text,
                re.IGNORECASE,
            )
            if not re.search(
                r"\b(?:not|no|negative\s+for|no\s+evidence\s+of)\s+$",
                text[max(0, m.start() - 24) : m.start()],
                re.IGNORECASE,
            )
            and not re.match(
                r"^\s*[:=\-(]?\s*(?:negative|not\s+detected|not\s+tested|absent|false)\b",
                text[m.end() : m.end() + 28],
                re.IGNORECASE,
            )
        ),
        None,
    )
    if _msi_h_match is not None:
        meta.msi_status = "MSI-H"
    elif re.search(
        r"\b(?:MSI[- ]?L(?:ow)?|MS[- ]?Low|Microsatellite\s+Instability[- ]?Low|"
        r"Microsatellite\s+status\s*[:=\-]\s*(?:MSI[- ]?)?Low)\b",
        text,
        re.IGNORECASE,
    ):
        meta.msi_status = "MSI-L"
    elif re.search(
        r"\b(?:MSS|MS[- ]?Stable|MSI[- ]?Stable|Microsatellite\s+(?:Instability|status)\s*[:=\-]?\s*Stable)\b",
        text,
        re.IGNORECASE,
    ):
        meta.msi_status = "MSS"

    if re.search(
        r"\b(?:dMMR|MMR[- ]?Deficient|Mismatch\s+Repair\s+Deficien\w*|"
        r"Loss\s+of\s+(?:MLH1|PMS2|MSH2|MSH6|mismatch\s+repair))\b",
        text,
        re.IGNORECASE,
    ):
        meta.mmr_status = "dMMR"
    elif re.search(
        r"\b(?:pMMR|MMR[- ]?Proficient|Mismatch\s+Repair\s+Proficien\w*|"
        r"(?:Intact|Preserved|Retained)\s+(?:expression\s+of\s+)?(?:all\s+four\s+)?(?:MMR|mismatch\s+repair)\s*(?:proteins?)?|"
        r"(?:MMR|mismatch\s+repair)\s*(?:proteins?\s*)?(?:intact|proficient))\b",
        text,
        re.IGNORECASE,
    ):
        meta.mmr_status = "pMMR"

    # 5. HRD score / gLOH & HRD status
    hrd_num_m = re.search(
        r"(?:\bHRD\s*(?:Score|Index)?|Genomic\s+Instability\s+Score(?:\s*\(GIS\))?|\bGIS\b|"
        r"Genomic\s+Loss\s+of\s+Heterozygosity(?:\s*\(g?LOH\))?|\bgLOH\b)"
        r"\s*[:=\-]?\s*(\d+(?:\.\d+)?)\s*(%)?",
        text,
        re.IGNORECASE,
    )
    if hrd_num_m:
        hv = _try_float(hrd_num_m.group(1))
        if hv is not None and 0.0 <= hv <= 100.0:
            meta.hrd_score = round(hv, 2)

    hrd_st_m = re.search(
        r"(?:\bHRD[- ]?(Positive|Negative|Deficient|Proficient|High|Low)\b|"
        r"Homologous\s+Recombination\s+(Deficien\w*|Proficien\w*)|"
        r"(?:\bHRD\b|\bGIS\b|\bg?LOH\b)"
        r"(?:(?!(?:;|\b(?:MSI|MMR|TMB|Tumor\s+Mutational\s+Burden|PD-?L1|Microsatellite|Mismatch\s+Repair)\b))"
        r"(?:[^,;\n]|,(?=\s*(?:Positive|Negative|High|Low)\b))){0,40}?"
        r"\b(Positive|Negative|High|Low)\b)",
        text,
        re.IGNORECASE,
    )
    if hrd_st_m:
        raw_hs = (hrd_st_m.group(1) or hrd_st_m.group(2) or hrd_st_m.group(3) or "").strip().lower()
        if raw_hs.startswith(("pos", "defic", "high")):
            meta.hrd_status = "HRD-Positive"
        elif raw_hs.startswith(("neg", "profic", "low")):
            meta.hrd_status = "HRD-Negative"

    # 6. Tumor purity / cellularity / tumor fraction (%)
    purity_m = re.search(
        r"(?:(?:Computational\s+|Estimated\s+|Pathologist\s+|ctDNA\s+)?Tumor\s+"
        r"(?:Purity|Content|Cellularity|Fraction|Nuclei)|Percent\s+Tumor\s+Nuclei)"
        r"\s*[:=\-]?\s*(?:~|approx\.?\s*|[<>≤≥]\s*)?(\d{1,3}(?:\.\d+)?)\s*%",
        text,
        re.IGNORECASE,
    )
    if purity_m:
        pv = _try_float(purity_m.group(1))
        if pv is not None and 0.0 <= pv <= 100.0:
            meta.tumor_purity_pct = round(pv, 2)

    # 7. Specimen site, collection date, decalcification method
    site_m = re.search(
        r"(?:Specimen|Biopsy|Tissue|Anatomic|Sample|Collection)\s+Site\s*[:=\-]\s*([^\n;|]{2,90})",
        text,
        re.IGNORECASE,
    )
    if site_m:
        site_val = re.split(
            r"\s+(?:Collection\s+Date|Specimen\s+Date|Date\s+of|Tumor\s+Purity|Decalcification)\b",
            site_m.group(1).strip(),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" ,.;:-")
        if site_val:
            meta.specimen_site = site_val

    date_m = re.search(
        r"(?:Specimen\s+Collection\s+Date|Date\s+of\s+Collection|Collection\s+Date|"
        r"Specimen\s+Collected|Biopsy\s+Date|Specimen\s+Date)\s*[:=\-]\s*"
        r"([0-9]{4}[-/][0-9]{1,2}[-/][0-9]{1,2}|[0-9]{1,2}[-/][0-9]{1,2}[-/][0-9]{2,4}|"
        r"[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{1,2}[-\s][A-Za-z]{3,9}[-\s]\d{4})",
        text,
        re.IGNORECASE,
    )
    if date_m:
        meta.specimen_collection_date = _normalize_text_date(date_m.group(1))

    decalc_field_m = re.search(
        r"(?:Decalcification(?:\s+Method)?|Fixation\s*/\s*Decalcification)\s*[:=\-]\s*([^\n;|]{2,80})",
        text,
        re.IGNORECASE,
    )
    if decalc_field_m:
        meta.decalcification_method = decalc_field_m.group(1).strip(" ,.;:-")
    else:
        decalc_prose_m = re.search(
            r"\b((?:strong\s+|weak\s+)?(?:hydrochloric\s+acid|HCl|nitric\s+acid|formic\s+acid|"
            r"acid|non[- ]?acid|EDTA)\s+decalcifi(?:cation|ed)|decalcified\s+bone(?:\s+specimen|\s+biopsy)?)\b",
            text,
            re.IGNORECASE,
        )
        if decalc_prose_m:
            meta.decalcification_method = decalc_prose_m.group(1).strip()

    # 8. Variant VAFs (prevent 100x sub-1% ctDNA / %-header inflation!)
    has_pct_vaf_header = bool(
        re.search(
            r"(?:\b(?:VAF|MAF|AF|Allele\s*Freq(?:uency)?|Variant\s*Allele\s*Freq(?:uency)?)\s*\(\s*%\s*\)|"
            r"%\s*(?:VAF|MAF|cfDNA|ctDNA)\b)",
            text,
            re.IGNORECASE,
        )
    )
    has_decimal_vaf_header = bool(
        re.search(
            r"\b(?:VAF|MAF|AF|Allele\s*Freq(?:uency)?)\s*\(\s*(?:fraction|decimal)\s*\)",
            text,
            re.IGNORECASE,
        )
    )

    seen_vafs: set[tuple[str, str]] = set()
    for pat in _VARIANT_VAF_LINE_PATTERNS:
        for m in pat.finditer(text):
            gene = m.group(1).strip().upper()
            variant = m.group(2).strip()
            if gene in _NON_GENE_TOKENS or len(gene) < 2:
                continue
            raw_num = m.group(3) if m.group(3) is not None else m.group(5)
            has_pct = (m.group(4) == "%") if m.group(3) is not None else True
            val = _try_float(raw_num)
            if val is None or val < 0.0:
                continue
            span_txt = m.group(0)
            explicit_decimal_on_line = bool(
                re.search(r"\b(?:fraction|decimal)\b", span_txt, re.IGNORECASE)
            ) or has_decimal_vaf_header
            if has_pct:
                if val > 100.0:
                    continue
                vaf_pct = round(val, 4) if val < 1.0 else round(val, 2)
                vaf_frac = round(val / 100.0, 6 if val < 1.0 else 4)
            else:
                treat_as_percent = (
                    (meta.assay_type == "CTDNA_LIQUID" or has_pct_vaf_header)
                    and not explicit_decimal_on_line
                )
                if treat_as_percent:
                    if val > 100.0:
                        continue
                    vaf_pct = round(val, 4) if val < 1.0 else round(val, 2)
                    vaf_frac = round(val / 100.0, 6 if val < 1.0 else 4)
                elif (0.0 < val < 1.0) or (explicit_decimal_on_line and 0.0 <= val <= 1.0):
                    vaf_frac = round(val, 4)
                    vaf_pct = round(val * 100.0, 2)
                elif val <= 100.0:
                    vaf_pct = round(val, 2)
                    vaf_frac = round(val / 100.0, 4)
                else:
                    continue
            vkey = (gene, variant.lower())
            if vkey in seen_vafs:
                continue
            seen_vafs.add(vkey)
            meta.variant_vafs.append(
                {
                    "gene": gene,
                    "variant": variant,
                    "vaf_pct": vaf_pct,
                    "vaf": vaf_frac,
                }
            )

    # 9. Gene Fusions / Rearrangements (partnered GENE1-GENE2 / GENE1::GENE2 and single-gene fusions)
    seen_fusions: set[str] = set()
    neg_fusion_re = re.compile(
        r"\b(?:no|not|none|negative\s+for|without|absent|undetected|no\s+evidence\s+of)\b",
        re.IGNORECASE,
    )
    post_neg_fusion_re = re.compile(
        r"^\s*[:=\-(]?\s*(?:negative|not\s+detected|none|absent|wild[- ]?type|normal)\b",
        re.IGNORECASE,
    )
    for raw_line in text.splitlines():
        line_s = raw_line.strip()
        if not line_s:
            continue
        # 9a. HGVS double-colon GENE1::GENE2 or hyphenated GENE1-GENE2 with fusion/rearrangement context
        for fm in re.finditer(
            r"\b([A-Z][A-Z0-9]{1,9})(::|-)([A-Z][A-Z0-9]{1,9})\b",
            line_s,
        ):
            g1, sep, g2 = fm.group(1), fm.group(2), fm.group(3)
            if g1 == g2:
                continue
            if g1 in _NON_GENE_TOKENS or g2 in _NON_GENE_TOKENS:
                continue
            if g1 in _NON_FUSION_HYPHEN_PREFIXES or g2 in {"HIGH", "LOW", "POSITIVE", "NEGATIVE", "CDX", "SEQ"}:
                continue
            if sep == "-" and not re.search(
                r"\b(?:fusion|rearrangement|translocation|chimeric|transcript|exon\s*\d+)\b",
                line_s,
                re.IGNORECASE,
            ):
                continue
            prefix_ctx = line_s[max(0, fm.start() - 32) : fm.start()]
            suffix_ctx = line_s[fm.end() : fm.end() + 36]
            if neg_fusion_re.search(prefix_ctx) or post_neg_fusion_re.match(suffix_ctx):
                continue
            fusion_name = f"{g1}-{g2}"
            if fusion_name not in seen_fusions:
                seen_fusions.add(fusion_name)
                meta.fusions.append(
                    {
                        "fusion": fusion_name,
                        "gene_5p": g1,
                        "gene_3p": g2,
                        "status": "DETECTED",
                    }
                )

        # 9b. Single-gene fusion / rearrangement calls (e.g., "ALK rearrangement detected", "FGFR2 fusion positive")
        for sm in re.finditer(
            r"\b([A-Z][A-Z0-9]{1,9})\s+(?:gene\s+)?(?:fusion|rearrangement)\b",
            line_s,
            re.IGNORECASE,
        ):
            sgene = sm.group(1).upper()
            if sgene not in _CANONICAL_SINGLE_FUSION_GENES:
                continue
            if any(sgene in (f["gene_5p"], f["gene_3p"]) for f in meta.fusions):
                continue
            prefix_ctx = line_s[max(0, sm.start() - 32) : sm.start()]
            suffix_ctx = line_s[sm.end() : sm.end() + 40]
            if neg_fusion_re.search(prefix_ctx) or post_neg_fusion_re.match(suffix_ctx):
                continue
            if re.search(r"^\s*(?:panel|testing|assay|analysis|coverage)\b", suffix_ctx, re.IGNORECASE):
                continue
            fusion_key = f"{sgene}_FUSION"
            if fusion_key not in seen_fusions:
                seen_fusions.add(fusion_key)
                meta.fusions.append(
                    {
                        "fusion": f"{sgene} fusion",
                        "gene_5p": sgene,
                        "gene_3p": None,
                        "status": "DETECTED",
                    }
                )

    # 10. Copy Number Alterations (amplifications and homozygous deletions / deep losses)
    seen_cnas: set[tuple[str, str]] = set()
    for raw_line in text.splitlines():
        line_s = raw_line.strip()
        if not line_s:
            continue
        for am in re.finditer(
            r"\b([A-Z][A-Z0-9]{1,9})\s+(?:gene\s+)?(?:focal\s+|high[- ]level\s+)?amplification\b",
            line_s,
            re.IGNORECASE,
        ):
            agene = am.group(1).upper()
            if agene in _NON_GENE_TOKENS or agene in _NON_FUSION_HYPHEN_PREFIXES or not am.group(1)[0].isupper():
                continue
            prefix_ctx = line_s[max(0, am.start() - 28) : am.start()]
            suffix_ctx = line_s[am.end() : am.end() + 36]
            if neg_fusion_re.search(prefix_ctx) or post_neg_fusion_re.match(suffix_ctx):
                continue
            cn_m = re.search(
                r"(?:\bCN\b|copy\s*number)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
                line_s,
                re.IGNORECASE,
            )
            cn_val = _try_float(cn_m.group(1)) if cn_m else None
            ckey = (agene, "AMPLIFICATION")
            if ckey not in seen_cnas:
                seen_cnas.add(ckey)
                cna_entry: dict[str, Any] = {"gene": agene, "alteration_type": "AMPLIFICATION"}
                if cn_val is not None:
                    cna_entry["copy_number"] = round(cn_val, 2)
                meta.copy_number_alterations.append(cna_entry)

        for dm in re.finditer(
            r"\b([A-Z][A-Z0-9]{1,9})\s+(?:gene\s+)?(?:homozygous\s+deletion|biallelic\s+(?:deletion|loss)|deep\s+deletion|copy\s+number\s+loss)\b",
            line_s,
            re.IGNORECASE,
        ):
            dgene = dm.group(1).upper()
            if dgene in _NON_GENE_TOKENS or dgene in {"MLH1", "PMS2", "MSH2", "MSH6"} or not dm.group(1)[0].isupper():
                continue
            prefix_ctx = line_s[max(0, dm.start() - 28) : dm.start()]
            suffix_ctx = line_s[dm.end() : dm.end() + 36]
            if neg_fusion_re.search(prefix_ctx) or post_neg_fusion_re.match(suffix_ctx):
                continue
            ckey = (dgene, "DELETION")
            if ckey not in seen_cnas:
                seen_cnas.add(ckey)
                meta.copy_number_alterations.append({"gene": dgene, "alteration_type": "HOMOZYGOUS_DELETION"})

    # 11. PD-L1 IHC (TPS / CPS / IC + antibody clone)
    pdl1_m = re.search(
        r"\bPD-?L1\b([^\n]{0,120})",
        text,
        re.IGNORECASE,
    )
    if pdl1_m:
        pdl1_ctx = pdl1_m.group(0)
        score_m = re.search(
            r"\b(TPS|CPS|IC|Tumor\s+Proportion\s+Score|Combined\s+Positive\s+Score)\b"
            r"\s*[:=\-(]?\s*([<>]=?|≤|≥)?\s*(\d{1,3}(?:\.\d+)?)\s*%?",
            pdl1_ctx,
            re.IGNORECASE,
        ) or re.search(
            r"[:=\-]\s*([<>]=?|≤|≥)?\s*(\d{1,3}(?:\.\d+)?)\s*%",
            pdl1_ctx,
        )
        clone_m = re.search(r"\b(22C3|28-8|SP263|SP142|73-10)\b", pdl1_ctx, re.IGNORECASE)
        if score_m:
            if score_m.lastindex and score_m.lastindex >= 3:
                raw_metric = score_m.group(1).strip().upper()
                if "TUMOR PROPORTION" in raw_metric:
                    metric_lbl = "TPS"
                elif "COMBINED POSITIVE" in raw_metric:
                    metric_lbl = "CPS"
                else:
                    metric_lbl = raw_metric
                comp_tok = _normalize_comparator_token(score_m.group(2)) if score_m.group(2) else None
                sval = _try_float(score_m.group(3))
            else:
                metric_lbl = "PERCENT"
                comp_tok = _normalize_comparator_token(score_m.group(1)) if score_m.group(1) else None
                sval = _try_float(score_m.group(2))
            if sval is not None and 0.0 <= sval <= 100.0:
                pdl1_dict: dict[str, Any] = {
                    "metric": metric_lbl,
                    "value": round(sval, 2),
                }
                if comp_tok:
                    pdl1_dict["comparator"] = comp_tok
                if clone_m:
                    pdl1_dict["clone"] = clone_m.group(1).upper()
                meta.pdl1_status = pdl1_dict

    # Determine whether this text represents a genuine NGS / molecular pathology report
    signal_count = sum(
        1
        for flag in (
            meta.vendor_detected != "UNKNOWN",
            meta.assay_type != "UNKNOWN",
            meta.tmb_mut_per_mb is not None or meta.tmb_status is not None,
            meta.msi_status != "UNKNOWN",
            meta.hrd_score is not None or meta.hrd_status is not None,
            meta.tumor_purity_pct is not None,
            bool(meta.variant_vafs),
            bool(meta.fusions),
            bool(meta.copy_number_alterations),
            meta.pdl1_status is not None,
        )
        if flag
    )
    has_ngs_keyword = bool(
        re.search(
            r"\b(?:next[- ]?generation\s+sequencing|comprehensive\s+genomic\s+profiling|"
            r"molecular\s+pathology|somatic\s+variant|genomic\s+alteration|variant\s+allele\s+freq)\b",
            text,
            re.IGNORECASE,
        )
    )
    if signal_count >= 2 or (meta.vendor_detected != "UNKNOWN" and signal_count >= 1) or (
        has_ngs_keyword
        and (
            bool(meta.variant_vafs)
            or bool(meta.fusions)
            or bool(meta.copy_number_alterations)
            or meta.tmb_mut_per_mb is not None
            or meta.msi_status != "UNKNOWN"
        )
    ):
        meta.is_ngs_report = True
        if meta.vendor_detected == "UNKNOWN":
            meta.vendor_detected = "GENERIC_MOLECULAR"

    return meta


__all__ = [
    "CCDA_SECTION_LOINC_MAP",
    "MAX_DICOM_HEADER_BYTES_DEFAULT",
    "MAX_OOXML_DECOMPRESSED_BYTES_DEFAULT",
    "MAX_OOXML_ENTRIES_DEFAULT",
    "MAX_OOXML_ENTRY_BYTES_DEFAULT",
    "MAX_XML_BYTES_DEFAULT",
    "MAX_ZIP_COMPRESSION_RATIO_DEFAULT",
    "ZIP_BOMB_RATIO_MIN_BYTES_DEFAULT",
    "ArchiveSecurityError",
    "CcdaParseResult",
    "ClinicalParserSecurityError",
    "DicomMetadataRecord",
    "DicomParseResult",
    "DocxParseResult",
    "NgsPdfMetadata",
    "NotCcdaDocumentError",
    "XmlSecurityError",
    "XlsxParseResult",
    "XlsxSheetData",
    "build_imaging_timeline_and_comparability",
    "extract_ngs_pdf_metadata",
    "is_ccda_xml",
    "is_dicom_magic",
    "parse_ccda_xml",
    "parse_docx_file",
    "parse_dicom_metadata",
    "parse_xlsx_file",
]
