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
import re
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field
import yaml

from patient_harness.core.io_utils import compute_md5, compute_sha256, verify_checksum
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
    {".pdf", ".json", ".csv", ".tsv", ".txt", ".md"}
)

_BSD_CHECKSUM_RE = re.compile(
    r"^(?:MD5|SHA256)\s*\((.+?)\)\s*=\s*([0-9a-fA-F]{32}|[0-9a-fA-F]{64})\s*$"
)
_HEX_RE = re.compile(r"^(?:[0-9a-fA-F]{32}|[0-9a-fA-F]{64})$")


def _normalize_manifest_entry_path(raw_name: str) -> str:
    """Normalize a manifest path entry (`*`, backslashes, leading `./`) into POSIX form."""
    cleaned = raw_name.strip().lstrip("*").replace("\\", "/")
    parts = [p for p in cleaned.split("/") if p not in {"", "."}]
    return "/".join(parts)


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
        scoped_key = entry_name if is_root else f"{rel_dir}/{entry_name}"
        scoped_digests[scoped_key] = digest_info
        if is_root and "/" not in entry_name:
            root_basename_digests[entry_name] = digest_info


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
    """Extract PDF text using PyMuPDF and flag sparse/scanned PDFs (`chars_per_page < threshold`).

    When ``enable_ocr=True`` and embedded text density is below ``min_chars_per_page``,
    automatically invokes Stage 1B ``run_pdf_ocr`` (using ``ocr_backend`` or local
    ``tesseract``) and upgrades the returned text/density if OCR recovers more text.

    Returns `(text, page_count, chars_per_page, ocr_fallback_required)`.
    """
    threshold = (
        float(min_chars_per_page)
        if min_chars_per_page is not None
        else load_sparse_pdf_threshold()
    )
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

    full_text = "\n".join(page_texts)
    non_ws_chars = len("".join(full_text.split()))
    chars_per_page = (non_ws_chars / page_count) if page_count > 0 else 0.0
    ocr_required = page_count == 0 or chars_per_page < threshold

    if ocr_required and enable_ocr and page_count > 0:
        ocr_res = run_pdf_ocr(
            path,
            dpi=ocr_dpi,
            max_pages=ocr_max_pages,
            ocr_backend=ocr_backend,
            timeout_s=ocr_timeout_s,
        )
        if ocr_res.ocr_applied and ocr_res.chars_per_page_after_ocr > chars_per_page:
            full_text = ocr_res.extracted_text
            chars_per_page = ocr_res.chars_per_page_after_ocr
            ocr_required = page_count == 0 or chars_per_page < threshold

    return full_text, page_count, round(chars_per_page, 2), ocr_required


class ExtractedClinicalDocument(BaseModel):
    """Single document ingested from a local patient folder."""

    doc_id: str
    rel_path: str
    file_type: Literal["pdf", "json", "csv", "tsv", "txt", "md"]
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
                if fname.lower() in MANIFEST_FILENAMES:
                    merge_manifest_digests(fpath, root, manifest_digests, root_basename_digests)
                    continue
                if fpath.suffix.lower() in SIDECAR_EXTENSIONS:
                    continue
                candidate_files.append(fpath)
    else:
        for fpath in sorted(root.iterdir()):
            if not fpath.is_file():
                continue
            rel = fpath.relative_to(root).as_posix()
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
    unread_items: list[str] = []
    modalities_seen: set[str] = set()

    docs_total = 0
    docs_extracted = 0

    for fpath in candidate_files:
        rel = fpath.relative_to(root).as_posix()
        suffix = fpath.suffix.lower()
        chk_status = _verify_file_checksums(fpath, rel, manifest_digests, root_basename_digests)
        if chk_status != "UNCHECKED":
            raw_archives_md5_verified[rel] = chk_status
            if chk_status == "FAIL":
                checksum_failures.append(rel)
                unread_items.append(f"checksum_fail:{rel}")

        if suffix not in CLINICAL_EXTENSIONS:
            # Track non-clinical companion files (e.g., BAM/VCF) in checksum map if checked, else unread
            if chk_status == "UNCHECKED":
                raw_archives_md5_verified[rel] = "UNCHECKED"
            continue

        docs_total += 1
        doc_id = f"doc_{docs_total:03d}_{fpath.stem}"
        file_sha = compute_sha256(fpath)
        file_md5 = compute_md5(fpath)

        try:
            if suffix == ".pdf":
                text, page_count, cpp, ocr_req = extract_pdf_with_density(
                    fpath, min_chars_per_page=sparse_threshold, enable_ocr=False
                )
                modalities_seen.add("clinical_pdf")
                doc_ocr_applied = False
                doc_ocr_engine: Optional[OcrEngine] = None
                doc_ocr_warnings: list[str] = []
                if ocr_req and enable_ocr:
                    ocr_res = run_pdf_ocr(
                        fpath,
                        dpi=ocr_dpi,
                        max_pages=ocr_max_pages,
                        ocr_backend=ocr_backend,
                        timeout_s=ocr_timeout_s,
                    )
                    ocr_results[rel] = ocr_res
                    doc_ocr_engine = ocr_res.ocr_engine
                    doc_ocr_warnings = list(ocr_res.warnings)
                    for warning in ocr_res.warnings:
                        ocr_warnings.append(f"{rel}: {warning}")
                    if ocr_res.ocr_applied and ocr_res.chars_per_page_after_ocr > cpp:
                        text = ocr_res.extracted_text
                        cpp = ocr_res.chars_per_page_after_ocr
                        doc_ocr_applied = True
                        ocr_applied_files.append(rel)
                        ocr_req = page_count == 0 or cpp < sparse_threshold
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
            unread_items.append(f"extract_error:{rel}:{type(exc).__name__}:{exc}")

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
        coverage_manifest=manifest,
    )
