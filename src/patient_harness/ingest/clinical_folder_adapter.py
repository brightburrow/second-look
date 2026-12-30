"""Stage 1 local clinical patient folder ingestion adapter.

Ingests JSON, CSV, TSV, TXT, MD, and PDF files from a local case folder,
extracts PDF text via PyMuPDF (`pymupdf` / `fitz`), measures `chars_per_page`,
flags sparse/scanned PDFs (`< 50 chars/page` by default) into
`CoverageManifest.docs_ocr_fallback` + `ocr_fallback_files`, excludes OS junk
such as `.DS_Store`, verifies `.md5` / `.sha256` sidecars, and emits a validated
`CoverageManifest`.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import posixpath
import re
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field
import yaml

from patient_harness.core.io_utils import compute_md5, compute_sha256, verify_checksum
from patient_harness.ingest.clinical_parsers import (
    DicomMetadataRecord,
    NotCcdaDocumentError,
    build_imaging_timeline_and_comparability,
    extract_ngs_pdf_metadata,
    is_dicom_magic,
    parse_ccda_xml,
    parse_dicom_metadata,
    parse_docx_file,
    parse_xlsx_file,
)
from patient_harness.ingest.pdf_ocr import (
    DEFAULT_OCR_DPI,
    DEFAULT_OCR_MAX_PAGES,
    DEFAULT_OCR_TIMEOUT_S,
    OcrBackend,
    OcrEngine,
    PdfOcrResult,
    run_pdf_ocr,
)
from patient_harness.schemas.contracts import CoverageManifest

DEFAULT_SPARSE_PDF_CHARS_PER_PAGE: float = 50.0


def load_sparse_pdf_threshold(config_path: Optional[Path | str] = None) -> float:
    """Load `gate3_pharmacology_defaults.sparse_pdf_chars_per_page_threshold` from YAML config."""
    path = (
        Path(config_path)
        if config_path is not None
        else (Path(__file__).resolve().parents[3] / "config" / "oncology_multiomic.yaml")
    )
    if path.is_file():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            loaded = None
        if isinstance(loaded, dict):
            g3 = loaded.get("gate3_pharmacology_defaults")
            if isinstance(g3, dict) and g3.get("sparse_pdf_chars_per_page_threshold") is not None:
                try:
                    val = float(g3["sparse_pdf_chars_per_page_threshold"])
                    if val > 0.0:
                        return val
                except (TypeError, ValueError):
                    pass
    return DEFAULT_SPARSE_PDF_CHARS_PER_PAGE

EXCLUDED_JUNK_FILENAMES: frozenset[str] = frozenset(
    {".ds_store", "thumbs.db", "desktop.ini"}
)
SIDECAR_EXTENSIONS: frozenset[str] = frozenset({".md5", ".sha256", ".sha256sum"})
MANIFEST_FILENAMES: frozenset[str] = frozenset(
    {"md5sums", "md5sums.txt", "sha256sums", "sha256sums.txt"}
)
CLINICAL_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".json", ".csv", ".tsv", ".txt", ".md", ".xml", ".docx", ".xlsx", ".dcm", ".dicom"}
)
DICOM_EXTENSIONS: frozenset[str] = frozenset({".dcm", ".dicom"})

_BSD_CHECKSUM_RE = re.compile(
    r"^(?:MD5|SHA256)\s*\((.+?)\)\s*=\s*([0-9a-fA-F]{32}|[0-9a-fA-F]{64})\s*$"
)
_HEX_RE = re.compile(r"^(?:[0-9a-fA-F]{32}|[0-9a-fA-F]{64})$")


def _normalize_manifest_entry_path(raw_name: str) -> str:
    """Normalize a manifest path entry (`*`, backslashes, leading `./`, `..`) into POSIX form."""
    cleaned = raw_name.strip().lstrip("*").replace("\\", "/")
    if not cleaned:
        return ""
    norm = posixpath.normpath(cleaned)
    if norm in {"", "."}:
        return ""
    return norm


def is_junk_file(path: Path) -> bool:
    """Return True if path is OS metadata junk (`.DS_Store`, `Thumbs.db`, `._*`, `__MACOSX`)."""
    name = path.name
    if name.lower() in EXCLUDED_JUNK_FILENAMES or name.startswith("._"):
        return True
    return "__MACOSX" in path.parts


def parse_checksum_sidecar(sidecar_path: Path) -> Optional[str]:
    """Extract an expected MD5/SHA-256 hex digest from a single-file sidecar."""
    try:
        content = sidecar_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        bsd = _BSD_CHECKSUM_RE.match(stripped)
        if bsd:
            return bsd.group(2).lower()
        first_tok = stripped.split()[0]
        if _HEX_RE.match(first_tok):
            return first_tok.lower()
    return None


def parse_checksum_manifest(manifest_path: Path) -> dict[str, tuple[str, Literal["md5", "sha256"]]]:
    """Parse an `MD5SUMS` or `SHA256SUMS.txt` file into `{filename: (digest, algo)}`."""
    results: dict[str, tuple[str, Literal["md5", "sha256"]]] = {}
    default_algo: Literal["md5", "sha256"] = (
        "sha256" if "sha256" in manifest_path.name.lower() else "md5"
    )
    try:
        lines = manifest_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return results

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        bsd = _BSD_CHECKSUM_RE.match(stripped)
        if bsd:
            fname = _normalize_manifest_entry_path(bsd.group(1))
            digest = bsd.group(2).lower()
            algo: Literal["md5", "sha256"] = "sha256" if len(digest) == 64 else "md5"
            if fname:
                results[fname] = (digest, algo)
            continue
        parts = stripped.split(maxsplit=1)
        if len(parts) == 2 and _HEX_RE.match(parts[0]):
            digest = parts[0].lower()
            fname = _normalize_manifest_entry_path(parts[1])
            algo = "sha256" if len(digest) == 64 else default_algo
            if fname:
                results[fname] = (digest, algo)
    return results


def merge_manifest_digests(
    manifest_path: Path,
    root: Path,
    scoped_digests: dict[str, tuple[str, Literal["md5", "sha256"]]],
    root_basename_digests: dict[str, tuple[str, Literal["md5", "sha256"]]],
) -> None:
    """Merge checksum manifest entries rebased relative to `root` without subdir clobbering."""
    parsed = parse_checksum_manifest(manifest_path)
    rel_dir = manifest_path.parent.relative_to(root).as_posix()
    is_root = rel_dir in {"", "."}
    for entry_name, digest_info in parsed.items():
        if not entry_name:
            continue
        scoped_raw = entry_name if is_root else f"{rel_dir}/{entry_name}"
        scoped_key = posixpath.normpath(scoped_raw)
        if (
            not scoped_key
            or scoped_key in {".", ".."}
            or scoped_key.startswith("/")
            or scoped_key.startswith("../")
        ):
            continue
        scoped_digests[scoped_key] = digest_info
        if is_root and "/" not in scoped_key:
            root_basename_digests[scoped_key] = digest_info


def _extract_pdf_pages_and_sparse_indices(
    pdf_path: Path | str,
    threshold: float,
) -> tuple[list[str], int, list[int]]:
    """Extract per-page text via PyMuPDF and return ``(page_texts, page_count, sparse_page_indices)``."""
    try:
        import pymupdf as _pdf_mod  # type: ignore[import-untyped]
    except ImportError:
        import fitz as _pdf_mod  # type: ignore[import-untyped]

    path = Path(pdf_path)
    page_texts: list[str] = []
    with _pdf_mod.open(path) as doc:
        page_count = len(doc)
        for page in doc:
            page_texts.append(page.get_text("text") or "")

    sparse_indices = [
        idx
        for idx, ptxt in enumerate(page_texts)
        if len("".join(ptxt.split())) < threshold
    ]
    return page_texts, page_count, sparse_indices


def extract_pdf_with_density(
    pdf_path: Path | str,
    *,
    min_chars_per_page: Optional[float] = None,
    enable_ocr: bool = False,
    ocr_backend: Optional[OcrBackend] = None,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    ocr_max_pages: int = DEFAULT_OCR_MAX_PAGES,
    ocr_timeout_s: float = DEFAULT_OCR_TIMEOUT_S,
) -> tuple[str, int, float, bool]:
    """Extract PDF text using PyMuPDF and flag sparse/scanned PDFs per page (`non_ws_chars < threshold`).

    When ``enable_ocr=True`` and one or more pages have embedded text density below
    ``min_chars_per_page``, automatically invokes Stage 1B ``run_pdf_ocr`` ONLY on the
    sparse pages (preserving dense digital pages untouched) and splices recovered OCR text in.

    Returns `(text, page_count, chars_per_page, ocr_fallback_required)`.
    """
    threshold = (
        float(min_chars_per_page)
        if min_chars_per_page is not None
        else load_sparse_pdf_threshold()
    )
    path = Path(pdf_path)
    page_texts, page_count, sparse_indices = _extract_pdf_pages_and_sparse_indices(path, threshold)

    full_text = "\n".join(page_texts)
    non_ws_chars = len("".join(full_text.split()))
    chars_per_page = (non_ws_chars / page_count) if page_count > 0 else 0.0
    ocr_required = page_count == 0 or bool(sparse_indices)

    if ocr_required and enable_ocr and page_count > 0 and sparse_indices:
        ocr_res = run_pdf_ocr(
            path,
            dpi=ocr_dpi,
            max_pages=ocr_max_pages,
            page_indices=sparse_indices,
            ocr_backend=ocr_backend,
            timeout_s=ocr_timeout_s,
        )
        if ocr_res.ocr_applied:
            spliced = False
            for idx in sparse_indices:
                pnum = idx + 1
                cand = ocr_res.page_texts.get(pnum, "")
                if len("".join(cand.split())) > len("".join(page_texts[idx].split())):
                    page_texts[idx] = cand
                    spliced = True
            if spliced:
                full_text = "\n".join(page_texts)
                non_ws_chars = len("".join(full_text.split()))
                chars_per_page = (non_ws_chars / page_count) if page_count > 0 else 0.0
                remaining_sparse = [
                    idx
                    for idx, ptxt in enumerate(page_texts)
                    if len("".join(ptxt.split())) < threshold
                ]
                ocr_required = page_count == 0 or bool(remaining_sparse)

    return full_text, page_count, round(chars_per_page, 2), ocr_required


class ExtractedClinicalDocument(BaseModel):
    """Single document ingested from a local patient folder."""

    doc_id: str
    rel_path: str
    file_type: Literal["pdf", "json", "csv", "tsv", "txt", "md", "ccda", "docx", "xlsx", "dicom"]
    text: str = ""
    page_count: int = Field(default=1, ge=0)
    char_count: int = Field(default=0, ge=0)
    chars_per_page: float = Field(default=0.0, ge=0.0)
    ocr_fallback_required: bool = False
    ocr_applied: bool = False
    ocr_engine: Optional[OcrEngine] = None
    ocr_warnings: list[str] = Field(default_factory=list)
    sha256: str = ""
    md5: str = ""
    checksum_status: Literal["PASS", "FAIL", "UNCHECKED"] = "UNCHECKED"
    structured_json: Optional[Any] = None
    tabular_rows: list[dict[str, str]] = Field(default_factory=list)
    sheet_tables: dict[str, list[dict[str, str]]] = Field(default_factory=dict)
    ngs_pdf_metadata: Optional[dict[str, Any]] = None


class ClinicalFolderIngestionResult(BaseModel):
    """Output of Stage 1 local clinical folder ingestion."""

    case_id: str
    root_dir: str
    documents: list[ExtractedClinicalDocument] = Field(default_factory=list)
    ocr_fallback_files: list[str] = Field(default_factory=list)
    ocr_applied_files: list[str] = Field(default_factory=list)
    ocr_results: dict[str, PdfOcrResult] = Field(default_factory=dict)
    ocr_warnings: list[str] = Field(default_factory=list)
    excluded_junk_files: list[str] = Field(default_factory=list)
    checksum_failures: list[str] = Field(default_factory=list)
    ccda_files_parsed: int = 0
    docx_files_parsed: int = 0
    xlsx_files_parsed: int = 0
    dicom_headers_parsed: int = 0
    ngs_pdf_metadata_extracted: int = 0
    ccda_records: list[dict[str, Any]] = Field(default_factory=list)
    ccda_lab_rows: list[dict[str, Any]] = Field(default_factory=list)
    ccda_medications: list[dict[str, Any]] = Field(default_factory=list)
    ccda_problems: list[dict[str, Any]] = Field(default_factory=list)
    ccda_allergies: list[dict[str, Any]] = Field(default_factory=list)
    ccda_procedures: list[dict[str, Any]] = Field(default_factory=list)
    ccda_vitals: list[dict[str, Any]] = Field(default_factory=list)
    ccda_patient_demographics: dict[str, Any] = Field(default_factory=dict)
    latest_vitals: dict[str, Any] = Field(default_factory=dict)
    dicom_imaging_timeline: list[dict[str, Any]] = Field(default_factory=list)
    dicom_comparability_hints: list[dict[str, Any]] = Field(default_factory=list)
    ngs_pdf_metadata: list[dict[str, Any]] = Field(default_factory=list)
    coverage_manifest: CoverageManifest


def _verify_file_checksums(
    file_path: Path,
    rel_path: str,
    manifest_digests: dict[str, tuple[str, Literal["md5", "sha256"]]],
    root_basename_digests: Optional[dict[str, tuple[str, Literal["md5", "sha256"]]]] = None,
) -> Literal["PASS", "FAIL", "UNCHECKED"]:
    """Check sibling `.md5`/`.sha256`/`.sha256sum` sidecars or directory checksum manifest."""
    checks: list[tuple[str, Literal["md5", "sha256"]]] = []

    md5_sidecar = Path(f"{file_path}.md5")
    if md5_sidecar.is_file():
        expected = parse_checksum_sidecar(md5_sidecar)
        if expected:
            checks.append((expected, "md5"))

    for sha_ext in (".sha256", ".sha256sum"):
        sha_sidecar = Path(f"{file_path}{sha_ext}")
        if sha_sidecar.is_file():
            expected = parse_checksum_sidecar(sha_sidecar)
            if expected:
                checks.append((expected, "sha256"))

    if rel_path in manifest_digests:
        checks.append(manifest_digests[rel_path])
    elif root_basename_digests is not None and file_path.name in root_basename_digests:
        checks.append(root_basename_digests[file_path.name])
    elif root_basename_digests is None and file_path.name in manifest_digests:
        checks.append(manifest_digests[file_path.name])

    if not checks:
        return "UNCHECKED"

    for expected, algo in checks:
        if not verify_checksum(file_path, expected, algorithm=algo):
            return "FAIL"
    return "PASS"


def ingest_clinical_folder(
    folder_path: Path | str,
    *,
    case_id: str,
    min_chars_per_page: Optional[float] = None,
    recursive: bool = True,
    extra_exclude_names: Sequence[str] = (),
    captured_at_utc: Optional[datetime] = None,
    enable_ocr: bool = False,
    ocr_backend: Optional[OcrBackend] = None,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    ocr_max_pages: int = DEFAULT_OCR_MAX_PAGES,
    ocr_timeout_s: float = DEFAULT_OCR_TIMEOUT_S,
) -> ClinicalFolderIngestionResult:
    """Ingest a local patient case folder into structured documents + `CoverageManifest`."""
    root = Path(folder_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Clinical case folder not found: {root}")
    root_resolved = root.resolve()

    sparse_threshold = (
        float(min_chars_per_page)
        if min_chars_per_page is not None
        else load_sparse_pdf_threshold()
    )

    extra_excl = {name.lower() for name in extra_exclude_names}
    excluded_junk: list[str] = []
    manifest_digests: dict[str, tuple[str, Literal["md5", "sha256"]]] = {}
    root_basename_digests: dict[str, tuple[str, Literal["md5", "sha256"]]] = {}
    candidate_files: list[Path] = []
    unread_items: list[str] = []

    def _is_safe_case_file(fpath: Path, rel: str) -> bool:
        if fpath.is_symlink():
            try:
                resolved = fpath.resolve(strict=False)
            except OSError as exc:
                unread_items.append(f"symlink_error:{rel}:{type(exc).__name__}:{exc}")
                return False
            if not resolved.is_relative_to(root_resolved):
                unread_items.append(f"symlink_escape:{rel}")
                return False
            if not fpath.exists():
                unread_items.append(f"broken_symlink:{rel}")
                return False
        return True

    # Collect files deterministically in sorted order
    if recursive:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d != "__MACOSX" and not d.startswith("."))
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                rel = fpath.relative_to(root).as_posix()
                if is_junk_file(fpath) or fname.lower() in extra_excl:
                    excluded_junk.append(rel)
                    continue
                if not _is_safe_case_file(fpath, rel):
                    continue
                if fname.lower() in MANIFEST_FILENAMES:
                    merge_manifest_digests(fpath, root, manifest_digests, root_basename_digests)
                    continue
                if fpath.suffix.lower() in SIDECAR_EXTENSIONS:
                    continue
                candidate_files.append(fpath)
    else:
        for fpath in sorted(root.iterdir()):
            rel = fpath.relative_to(root).as_posix()
            if fpath.is_symlink() and not _is_safe_case_file(fpath, rel):
                continue
            if not fpath.is_file():
                continue
            if is_junk_file(fpath) or fpath.name.lower() in extra_excl:
                excluded_junk.append(rel)
                continue
            if fpath.name.lower() in MANIFEST_FILENAMES:
                merge_manifest_digests(fpath, root, manifest_digests, root_basename_digests)
                continue
            if fpath.suffix.lower() in SIDECAR_EXTENSIONS:
                continue
            candidate_files.append(fpath)

    documents: list[ExtractedClinicalDocument] = []
    ocr_fallback_files: list[str] = []
    ocr_applied_files: list[str] = []
    ocr_results: dict[str, PdfOcrResult] = {}
    ocr_warnings: list[str] = []
    checksum_failures: list[str] = []
    raw_archives_md5_verified: dict[str, Literal["PASS", "FAIL", "UNCHECKED"]] = {}
    fallback_mappings: dict[str, str] = {}
    modalities_seen: set[str] = set()

    docs_total = 0
    docs_extracted = 0
    ccda_files_parsed = 0
    docx_files_parsed = 0
    xlsx_files_parsed = 0
    dicom_headers_parsed = 0
    ngs_pdf_metadata_extracted = 0
    ccda_records: list[dict[str, Any]] = []
    ccda_lab_rows: list[dict[str, Any]] = []
    ccda_medications: list[dict[str, Any]] = []
    ccda_problems: list[dict[str, Any]] = []
    ccda_allergies: list[dict[str, Any]] = []
    ccda_procedures: list[dict[str, Any]] = []
    ccda_vitals: list[dict[str, Any]] = []
    ccda_patient_demographics: dict[str, Any] = {}
    latest_vitals: dict[str, Any] = {}
    latest_vital_dates: dict[str, str] = {}
    dicom_raw_records: list[DicomMetadataRecord] = []
    ngs_pdf_metadata_list: list[dict[str, Any]] = []

    for fpath in candidate_files:
        rel = fpath.relative_to(root).as_posix()
        suffix = fpath.suffix.lower()
        is_dicom_file = (
            suffix in DICOM_EXTENSIONS
            or fpath.name.upper() == "DICOMDIR"
            or (suffix == "" and is_dicom_magic(fpath))
        )
        is_clinical_candidate = suffix in CLINICAL_EXTENSIONS or is_dicom_file

        counted_in_docs_total = is_clinical_candidate and suffix != ".xml"
        if counted_in_docs_total:
            docs_total += 1
        try:
            chk_status = _verify_file_checksums(fpath, rel, manifest_digests, root_basename_digests)
        except OSError as exc:
            if not counted_in_docs_total and is_clinical_candidate:
                docs_total += 1
            unread_items.append(f"extract_error:{rel}:{type(exc).__name__}:{exc}")
            continue
        if chk_status != "UNCHECKED":
            raw_archives_md5_verified[rel] = chk_status
            if chk_status == "FAIL":
                if is_clinical_candidate and not counted_in_docs_total:
                    docs_total += 1
                    counted_in_docs_total = True
                checksum_failures.append(rel)
                unread_items.append(f"checksum_fail:{rel}")
                continue

        if not is_clinical_candidate:
            # Track non-clinical companion files (e.g., BAM/VCF) in checksum map if checked, else unread
            if chk_status == "UNCHECKED":
                raw_archives_md5_verified[rel] = "UNCHECKED"
            continue

        doc_id = f"doc_{docs_total + (1 if suffix == '.xml' else 0):03d}_{fpath.stem}"

        try:
            if is_dicom_file:
                # CRITICAL PRIVACY & SAFETY RULE: Never hash or read full .dcm files (would read pixel data)!
                dicom_res = parse_dicom_metadata(fpath, source_label=rel)
                dicom_headers_parsed += 1
                dicom_raw_records.extend(dicom_res.records)
                modalities_seen.add("dicom_imaging_metadata")
                documents.append(
                    ExtractedClinicalDocument(
                        doc_id=doc_id,
                        rel_path=rel,
                        file_type="dicom",
                        text=dicom_res.rendered_text,
                        page_count=1,
                        char_count=len(dicom_res.rendered_text),
                        chars_per_page=float(len(dicom_res.rendered_text)),
                        ocr_fallback_required=False,
                        sha256=dicom_res.header_sha256,
                        md5="",
                        checksum_status=chk_status,
                        structured_json=dicom_res.to_dict(),
                    )
                )
                docs_extracted += 1
                continue

            if suffix == ".xml":
                try:
                    ccda_res = parse_ccda_xml(fpath, source_label=rel)
                except NotCcdaDocumentError:
                    # Safe, well-formed non-C-CDA XML: skip without failing clinical extraction
                    if chk_status == "UNCHECKED":
                        raw_archives_md5_verified[rel] = "UNCHECKED"
                    unread_items.append(f"non_ccda_xml:{rel}")
                    continue
                docs_total += 1
                counted_in_docs_total = True
                doc_id = f"doc_{docs_total:03d}_{fpath.stem}"
                file_sha = compute_sha256(fpath)
                file_md5 = compute_md5(fpath)
                ccda_dict = ccda_res.to_dict()
                ccda_files_parsed += 1
                ccda_records.append(ccda_dict)
                ccda_lab_rows.extend(ccda_res.labs)
                ccda_medications.extend(ccda_res.medications)
                ccda_problems.extend(ccda_res.problems)
                ccda_allergies.extend(ccda_res.allergies)
                ccda_procedures.extend(ccda_res.procedures)
                ccda_vitals.extend(ccda_res.vitals)
                for dk, dv in getattr(ccda_res, "patient_demographics", {}).items():
                    if dv is not None and dk not in ccda_patient_demographics:
                        ccda_patient_demographics[dk] = dv
                for v in ccda_res.vitals:
                    ckey = v.get("canonical_key")
                    cval = v.get("canonical_value")
                    if ckey and cval is not None:
                        vdt = str(v.get("date") or "")
                        if ckey not in latest_vitals or vdt >= latest_vital_dates.get(ckey, ""):
                            latest_vitals[ckey] = cval
                            latest_vital_dates[ckey] = vdt
                for k, v in ccda_res.latest_vitals.items():
                    if k not in latest_vitals:
                        latest_vitals[k] = v
                modalities_seen.add("ccda_xml")
                documents.append(
                    ExtractedClinicalDocument(
                        doc_id=doc_id,
                        rel_path=rel,
                        file_type="ccda",
                        text=ccda_res.rendered_text,
                        page_count=1,
                        char_count=len(ccda_res.rendered_text),
                        chars_per_page=float(len(ccda_res.rendered_text)),
                        ocr_fallback_required=False,
                        sha256=file_sha,
                        md5=file_md5,
                        checksum_status=chk_status,
                        structured_json=ccda_dict,
                    )
                )
                docs_extracted += 1
                continue

            file_sha = compute_sha256(fpath)
            file_md5 = compute_md5(fpath)
            if suffix == ".pdf":
                page_texts, page_count, sparse_indices = _extract_pdf_pages_and_sparse_indices(
                    fpath, sparse_threshold
                )
                text = "\n".join(page_texts)
                non_ws_total = len("".join(text.split()))
                cpp = round((non_ws_total / page_count) if page_count > 0 else 0.0, 2)
                ocr_req = page_count == 0 or bool(sparse_indices)
                modalities_seen.add("clinical_pdf")
                doc_ocr_applied = False
                doc_ocr_engine: Optional[OcrEngine] = None
                doc_ocr_warnings: list[str] = []
                if ocr_req and enable_ocr:
                    ocr_res = run_pdf_ocr(
                        fpath,
                        dpi=ocr_dpi,
                        max_pages=ocr_max_pages,
                        page_indices=sparse_indices if page_count > 0 else None,
                        ocr_backend=ocr_backend,
                        timeout_s=ocr_timeout_s,
                    )
                    ocr_results[rel] = ocr_res
                    doc_ocr_engine = ocr_res.ocr_engine
                    doc_ocr_warnings = list(ocr_res.warnings)
                    for warning in ocr_res.warnings:
                        ocr_warnings.append(f"{rel}: {warning}")
                    if ocr_res.pages_truncated > 0 and ocr_res.unprocessed_page_range:
                        unread_items.append(
                            f"pdf_ocr_page_cap:{rel}:pages_{ocr_res.unprocessed_page_range}"
                        )
                    spliced = False
                    if ocr_res.ocr_applied and page_count > 0:
                        for idx in sparse_indices:
                            pnum = idx + 1
                            cand = ocr_res.page_texts.get(pnum, "")
                            if len("".join(cand.split())) > len("".join(page_texts[idx].split())):
                                page_texts[idx] = cand
                                spliced = True
                    if spliced:
                        text = "\n".join(page_texts)
                        cpp = round(len("".join(text.split())) / page_count, 2)
                        doc_ocr_applied = True
                        ocr_applied_files.append(rel)
                        remaining_sparse = [
                            idx
                            for idx, ptxt in enumerate(page_texts)
                            if len("".join(ptxt.split())) < sparse_threshold
                        ]
                        ocr_req = page_count == 0 or bool(remaining_sparse)
                        if not ocr_req:
                            fallback_mappings[rel] = (
                                f"ocr_applied:{ocr_res.ocr_engine}:chars_per_page={cpp}"
                            )
                        else:
                            ocr_fallback_files.append(rel)
                            fallback_mappings[rel] = (
                                f"ocr_applied_still_sparse:{ocr_res.ocr_engine}:chars_per_page={cpp}"
                            )
                    else:
                        ocr_fallback_files.append(rel)
                        fallback_mappings[rel] = (
                            f"ocr_fallback_{ocr_res.ocr_engine}:chars_per_page={cpp}"
                        )
                elif ocr_req:
                    ocr_fallback_files.append(rel)
                    fallback_mappings[rel] = f"ocr_fallback_required:chars_per_page={cpp}"

                ngs_meta_dict: Optional[dict[str, Any]] = None
                if text.strip():
                    ngs_meta = extract_ngs_pdf_metadata(text, source_label=rel)
                    if ngs_meta.is_ngs_report:
                        ngs_meta_dict = ngs_meta.to_dict()
                        ngs_pdf_metadata_list.append(ngs_meta_dict)
                        ngs_pdf_metadata_extracted += 1

                documents.append(
                    ExtractedClinicalDocument(
                        doc_id=doc_id,
                        rel_path=rel,
                        file_type="pdf",
                        text=text,
                        page_count=page_count,
                        char_count=len("".join(text.split())),
                        chars_per_page=cpp,
                        ocr_fallback_required=ocr_req,
                        ocr_applied=doc_ocr_applied,
                        ocr_engine=doc_ocr_engine,
                        ocr_warnings=doc_ocr_warnings,
                        sha256=file_sha,
                        md5=file_md5,
                        checksum_status=chk_status,
                        ngs_pdf_metadata=ngs_meta_dict,
                    )
                )
                docs_extracted += 1

            elif suffix == ".docx":
                docx_res = parse_docx_file(fpath)
                docx_files_parsed += 1
                modalities_seen.add("clinical_docx")
                documents.append(
                    ExtractedClinicalDocument(
                        doc_id=doc_id,
                        rel_path=rel,
                        file_type="docx",
                        text=docx_res.full_text,
                        page_count=1,
                        char_count=len(docx_res.full_text),
                        chars_per_page=float(len(docx_res.full_text)),
                        ocr_fallback_required=False,
                        sha256=file_sha,
                        md5=file_md5,
                        checksum_status=chk_status,
                        structured_json=docx_res.to_dict(),
                    )
                )
                docs_extracted += 1

            elif suffix == ".xlsx":
                xlsx_res = parse_xlsx_file(fpath)
                xlsx_files_parsed += 1
                modalities_seen.add("tabular_labs_or_clinical")
                modalities_seen.add("tabular_xlsx")
                sheet_tables = {
                    sheet.name: sheet.tabular_rows
                    for sheet in xlsx_res.sheets
                    if sheet.tabular_rows
                }
                primary_rows = (
                    next(iter(sheet_tables.values()), []) if sheet_tables else []
                )
                documents.append(
                    ExtractedClinicalDocument(
                        doc_id=doc_id,
                        rel_path=rel,
                        file_type="xlsx",
                        text=xlsx_res.full_text,
                        page_count=max(1, len(xlsx_res.sheets)),
                        char_count=len(xlsx_res.full_text),
                        chars_per_page=float(len(xlsx_res.full_text)),
                        ocr_fallback_required=False,
                        sha256=file_sha,
                        md5=file_md5,
                        checksum_status=chk_status,
                        structured_json=xlsx_res.to_dict(),
                        tabular_rows=primary_rows,
                        sheet_tables=sheet_tables,
                    )
                )
                docs_extracted += 1

            elif suffix == ".json":
                raw_text = fpath.read_text(encoding="utf-8-sig")
                parsed_json = json.loads(raw_text)
                modalities_seen.add("structured_json")
                documents.append(
                    ExtractedClinicalDocument(
                        doc_id=doc_id,
                        rel_path=rel,
                        file_type="json",
                        text=raw_text,
                        page_count=1,
                        char_count=len(raw_text),
                        chars_per_page=float(len(raw_text)),
                        ocr_fallback_required=False,
                        sha256=file_sha,
                        md5=file_md5,
                        checksum_status=chk_status,
                        structured_json=parsed_json,
                    )
                )
                docs_extracted += 1

            elif suffix in {".csv", ".tsv"}:
                raw_text = fpath.read_text(encoding="utf-8", errors="replace")
                delim = "\t" if suffix == ".tsv" else ","
                reader = csv.DictReader(
                    io.StringIO(raw_text.lstrip("\ufeff"), newline=""),
                    delimiter=delim,
                )
                rows = [
                    {
                        str(k).lstrip("\ufeff"): ("" if v is None else str(v))
                        for k, v in row.items()
                        if k is not None
                    }
                    for row in reader
                ]
                modalities_seen.add("tabular_labs_or_clinical")
                documents.append(
                    ExtractedClinicalDocument(
                        doc_id=doc_id,
                        rel_path=rel,
                        file_type="tsv" if suffix == ".tsv" else "csv",
                        text=raw_text,
                        page_count=1,
                        char_count=len(raw_text),
                        chars_per_page=float(len(raw_text)),
                        ocr_fallback_required=False,
                        sha256=file_sha,
                        md5=file_md5,
                        checksum_status=chk_status,
                        tabular_rows=rows,
                    )
                )
                docs_extracted += 1

            else:
                raw_text = fpath.read_text(encoding="utf-8", errors="replace")
                modalities_seen.add("clinical_notes")
                documents.append(
                    ExtractedClinicalDocument(
                        doc_id=doc_id,
                        rel_path=rel,
                        file_type="md" if suffix == ".md" else "txt",
                        text=raw_text,
                        page_count=1,
                        char_count=len(raw_text),
                        chars_per_page=float(len(raw_text)),
                        ocr_fallback_required=False,
                        sha256=file_sha,
                        md5=file_md5,
                        checksum_status=chk_status,
                    )
                )
                docs_extracted += 1

        except Exception as exc:
            if not counted_in_docs_total and is_clinical_candidate:
                docs_total += 1
            unread_items.append(f"extract_error:{rel}:{type(exc).__name__}:{exc}")

    dicom_imaging_timeline, dicom_comparability_hints = build_imaging_timeline_and_comparability(
        dicom_raw_records
    )

    expected_modalities = (
        "clinical_pdf",
        "structured_json",
        "tabular_labs_or_clinical",
        "clinical_notes",
    )
    modalities_present = sorted(modalities_seen)
    modalities_absent = [m for m in expected_modalities if m not in modalities_seen]

    manifest = CoverageManifest(
        case_id=case_id,
        captured_at_utc=captured_at_utc or datetime.now(timezone.utc),
        docs_total=docs_total,
        docs_extracted=docs_extracted,
        docs_ocr_fallback=len(ocr_fallback_files),
        tables_total=0,
        tables_downloaded=0,
        tables_413_capped=[],
        raw_archives_md5_verified=raw_archives_md5_verified,
        fallback_mappings=fallback_mappings,
        modalities_present=modalities_present,
        modalities_absent=modalities_absent,
        unread_items=unread_items,
    )

    return ClinicalFolderIngestionResult(
        case_id=case_id,
        root_dir=str(root),
        documents=documents,
        ocr_fallback_files=ocr_fallback_files,
        ocr_applied_files=ocr_applied_files,
        ocr_results=ocr_results,
        ocr_warnings=ocr_warnings,
        excluded_junk_files=excluded_junk,
        checksum_failures=checksum_failures,
        ccda_files_parsed=ccda_files_parsed,
        docx_files_parsed=docx_files_parsed,
        xlsx_files_parsed=xlsx_files_parsed,
        dicom_headers_parsed=dicom_headers_parsed,
        ngs_pdf_metadata_extracted=ngs_pdf_metadata_extracted,
        ccda_records=ccda_records,
        ccda_lab_rows=ccda_lab_rows,
        ccda_medications=ccda_medications,
        ccda_problems=ccda_problems,
        ccda_allergies=ccda_allergies,
        ccda_procedures=ccda_procedures,
        ccda_vitals=ccda_vitals,
        ccda_patient_demographics=ccda_patient_demographics,
        latest_vitals=latest_vitals,
        dicom_imaging_timeline=dicom_imaging_timeline,
        dicom_comparability_hints=dicom_comparability_hints,
        ngs_pdf_metadata=ngs_pdf_metadata_list,
        coverage_manifest=manifest,
    )
