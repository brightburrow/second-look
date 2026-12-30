"""Stage 1B automatic scanned-PDF rasterization & OCR adapter.

Rasterizes sparse/scanned PDF pages to temporary PNG images via PyMuPDF
(`pymupdf` / `fitz`), runs either an injectable `ocr_backend(png_path, page_num)`
callable or the local `tesseract` CLI (`--psm 6`), cleans up all temporary PNG
files automatically, and returns a validated `PdfOcrResult`.
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Callable, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

OcrEngine = Literal["tesseract", "custom_backend", "unavailable"]
OcrBackend = Callable[[Path, int], str]

TESSERACT_INSTALL_WARNING: str = (
    "Install tesseract (brew install tesseract) to enable automatic OCR for scanned PDFs"
)
DEFAULT_OCR_DPI: int = 300
DEFAULT_OCR_MAX_PAGES: int = 200
DEFAULT_OCR_PSM: int = 3
DEFAULT_OCR_TIMEOUT_S: float = 60.0
LOW_CONFIDENCE_THRESHOLD_PCT: float = 75.0
OCR_LOW_CONFIDENCE_WARNING_CODE: str = "OCR_LOW_CONFIDENCE_VERIFY_NUMBERS"


class PdfOcrResult(BaseModel):
    """Structured output of Stage 1B scanned-PDF OCR."""

    model_config = ConfigDict(allow_inf_nan=False)

    pdf_path: str
    page_count: int = Field(default=0, ge=0)
    ocr_attempted: bool = False
    ocr_applied: bool = False
    ocr_engine: OcrEngine
    extracted_text: str = ""
    chars_per_page_after_ocr: float = Field(default=0.0, ge=0.0)
    pages_truncated: int = Field(default=0, ge=0)
    unprocessed_page_range: Optional[str] = None
    mean_confidence_pct: Optional[float] = None
    low_confidence_flagged: bool = False
    page_texts: dict[int, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


def _import_pymupdf() -> object:
    try:
        import pymupdf as _pdf_mod  # type: ignore[import-untyped]
    except ImportError:
        import fitz as _pdf_mod  # type: ignore[import-untyped]
    return _pdf_mod


def is_tesseract_available() -> bool:
    """Return True when the local `tesseract` binary is available on PATH."""
    return shutil.which("tesseract") is not None


def _compute_chars_per_page(text: str, page_count: int) -> float:
    if page_count <= 0:
        return 0.0
    non_ws_chars = len("".join(text.split()))
    return round(non_ws_chars / page_count, 2)


def _parse_tesseract_tsv_or_plain(raw_stdout: str) -> tuple[str, list[float]]:
    """Parse Tesseract TSV output into reconstructed page text + word confidences.

    Falls back transparently to ``(raw_stdout, [])`` when ``raw_stdout`` is plain
    text (e.g. from test doubles or custom Tesseract output configurations).
    """
    if not raw_stdout:
        return "", []
    lines = raw_stdout.splitlines()
    if not lines:
        return "", []
    header_cols = lines[0].strip().split("\t")
    if len(header_cols) < 12 or header_cols[:3] != ["level", "page_num", "block_num"]:
        return raw_stdout, []

    col_idx = {name: idx for idx, name in enumerate(header_cols)}
    conf_i = col_idx.get("conf", 10)
    text_i = col_idx.get("text", 11)
    block_i = col_idx.get("block_num", 2)
    par_i = col_idx.get("par_num", 3)
    line_i = col_idx.get("line_num", 4)

    grouped_lines: list[list[str]] = []
    prev_key: Optional[tuple[str, str, str]] = None
    confidences: list[float] = []

    for row in lines[1:]:
        if not row:
            continue
        parts = row.split("\t")
        if len(parts) <= max(conf_i, text_i):
            continue
        token = parts[text_i].strip()
        raw_conf = parts[conf_i].strip()
        if token:
            key = (
                parts[block_i] if block_i < len(parts) else "0",
                parts[par_i] if par_i < len(parts) else "0",
                parts[line_i] if line_i < len(parts) else "0",
            )
            if key != prev_key:
                grouped_lines.append([token])
                prev_key = key
            else:
                grouped_lines[-1].append(token)
            try:
                cval = float(raw_conf)
            except ValueError:
                cval = -1.0
            if math.isfinite(cval) and cval >= 0.0:
                confidences.append(cval)

    reconstructed = "\n".join(" ".join(words) for words in grouped_lines)
    return reconstructed, confidences


def run_pdf_ocr(
    pdf_path: Path | str,
    *,
    dpi: int = DEFAULT_OCR_DPI,
    max_pages: int = DEFAULT_OCR_MAX_PAGES,
    psm: int = DEFAULT_OCR_PSM,
    page_indices: Optional[Sequence[int]] = None,
    parse_tsv_confidence: bool = True,
    ocr_backend: Optional[OcrBackend] = None,
    timeout_s: float = DEFAULT_OCR_TIMEOUT_S,
) -> PdfOcrResult:
    """Rasterize PDF pages to PNG in a temporary directory and run OCR.

    Parameters
    ----------
    pdf_path:
        Local path to the PDF document.
    dpi:
        Rasterization resolution in dots per inch (default: 300).
    max_pages:
        Maximum number of pages to rasterize and OCR (default: 200).
    psm:
        Tesseract page segmentation mode (default: 3, fully automatic clinical page layout).
    page_indices:
        Optional 0-indexed subset of sparse pages to rasterize/OCR (for hybrid PDFs).
    parse_tsv_confidence:
        When True (default), requests Tesseract TSV output to compute per-word confidence
        and emit ``OCR_LOW_CONFIDENCE_VERIFY_NUMBERS`` when mean confidence ``< 75%``.
    ocr_backend:
        Optional injectable callable ``(png_path: Path, page_num: int) -> str``
        receiving each temporary PNG path and 1-indexed page number.
    timeout_s:
        Total timeout budget in seconds for ``tesseract`` CLI invocations (default: 60.0).
    """
    if isinstance(dpi, bool) or dpi <= 0:
        raise ValueError(f"dpi must be a positive integer, got {dpi!r}")
    if isinstance(max_pages, bool) or max_pages < 0:
        raise ValueError(f"max_pages must be >= 0, got {max_pages!r}")
    if isinstance(psm, bool) or psm < 0 or psm > 13:
        raise ValueError(f"psm must be an integer in [0, 13], got {psm!r}")
    if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError(f"timeout_s must be a finite number > 0, got {timeout_s!r}")

    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    pdf_mod: object = _import_pymupdf()
    warnings: list[str] = []

    with pdf_mod.open(path) as doc:  # type: ignore[attr-defined]
        page_count = len(doc)

        if ocr_backend is not None:
            engine: OcrEngine = "custom_backend"
        elif is_tesseract_available():
            engine = "tesseract"
        else:
            return PdfOcrResult(
                pdf_path=str(path),
                page_count=page_count,
                ocr_attempted=True,
                ocr_applied=False,
                ocr_engine="unavailable",
                extracted_text="",
                chars_per_page_after_ocr=0.0,
                warnings=[TESSERACT_INSTALL_WARNING],
            )

        if page_count == 0:
            return PdfOcrResult(
                pdf_path=str(path),
                page_count=0,
                ocr_attempted=True,
                ocr_applied=False,
                ocr_engine=engine,
                extracted_text="",
                chars_per_page_after_ocr=0.0,
                warnings=["PDF contains 0 pages; OCR skipped."],
            )

        if page_indices is not None:
            seen_idx: set[int] = set()
            all_targets: list[int] = []
            for raw_i in page_indices:
                idx_int = int(raw_i)
                if 0 <= idx_int < page_count and idx_int not in seen_idx:
                    seen_idx.add(idx_int)
                    all_targets.append(idx_int)
        else:
            all_targets = list(range(page_count))

        pages_truncated = 0
        unprocessed_page_range: Optional[str] = None
        if len(all_targets) > max_pages:
            skipped_targets = all_targets[max_pages:]
            target_indices = all_targets[:max_pages]
            pages_truncated = len(skipped_targets)
            unprocessed_page_range = f"{skipped_targets[0] + 1}-{skipped_targets[-1] + 1}"
            warnings.append(
                f"PDF has {page_count} pages; OCR capped at max_pages={max_pages} "
                f"(unprocessed pages {unprocessed_page_range})."
            )
        else:
            target_indices = all_targets

        page_texts: list[str] = []
        page_texts_by_num: dict[int, str] = {}
        all_confidences: list[float] = []
        any_page_succeeded = False
        deadline = time.monotonic() + float(timeout_s)
        total_targeted = len(target_indices)

        with tempfile.TemporaryDirectory(prefix="secondlook_pdf_ocr_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            for step_num, page_idx in enumerate(target_indices, start=1):
                page_num = page_idx + 1
                page = doc[page_idx]
                png_path = tmp_root / f"page_{page_num:04d}.png"
                try:
                    pix = page.get_pixmap(dpi=dpi)
                    pix.save(str(png_path))
                except Exception as exc:
                    warnings.append(
                        f"Failed to rasterize page {page_num}: {type(exc).__name__}: {exc}"
                    )
                    page_texts.append("")
                    page_texts_by_num[page_num] = ""
                    continue

                if ocr_backend is not None:
                    try:
                        raw_out = ocr_backend(png_path, page_num)
                        page_text = "" if raw_out is None else str(raw_out)
                        any_page_succeeded = True
                    except Exception as exc:
                        warnings.append(
                            f"Custom OCR backend failed on page {page_num}: {type(exc).__name__}: {exc}"
                        )
                        page_text = ""
                    page_texts.append(page_text)
                    page_texts_by_num[page_num] = page_text
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        warnings.append(
                            f"Tesseract OCR timed out after {timeout_s:.1f}s before page {page_num} ({step_num}/{total_targeted})."
                        )
                        break
                    tess_cmd = ["tesseract", str(png_path), "stdout", "--psm", str(psm)]
                    if parse_tsv_confidence:
                        tess_cmd.append("tsv")
                    try:
                        proc = subprocess.run(
                            tess_cmd,
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=remaining,
                            check=False,
                        )
                    except subprocess.TimeoutExpired:
                        warnings.append(
                            f"Tesseract OCR timed out on page {page_num} ({step_num}/{total_targeted}, "
                            f"limit {timeout_s:.1f}s)."
                        )
                        break
                    except OSError as exc:
                        warnings.append(
                            f"Tesseract execution error on page {page_num}: {type(exc).__name__}: {exc}"
                        )
                        break

                    if proc.returncode != 0:
                        err_msg = (proc.stderr or "").strip().splitlines()
                        err_tail = err_msg[0][:200] if err_msg else f"exit_code={proc.returncode}"
                        warnings.append(
                            f"Tesseract returned non-zero exit code {proc.returncode} on page {page_num}: {err_tail}"
                        )
                        page_texts.append("")
                        page_texts_by_num[page_num] = ""
                    else:
                        parsed_txt, page_confs = _parse_tesseract_tsv_or_plain(proc.stdout or "")
                        page_texts.append(parsed_txt)
                        page_texts_by_num[page_num] = parsed_txt
                        all_confidences.extend(page_confs)
                        any_page_succeeded = True

    extracted_text = "\n".join(page_texts)
    chars_denom = len(target_indices) if (page_indices is not None and target_indices) else page_count
    chars_per_page_after_ocr = _compute_chars_per_page(extracted_text, chars_denom)
    non_ws_chars = len("".join(extracted_text.split()))
    ocr_applied = any_page_succeeded and non_ws_chars > 0

    mean_confidence_pct: Optional[float] = None
    low_confidence_flagged = False
    if all_confidences:
        mean_confidence_pct = round(sum(all_confidences) / len(all_confidences), 2)
        if mean_confidence_pct < LOW_CONFIDENCE_THRESHOLD_PCT:
            low_confidence_flagged = True
            warnings.append(
                f"{OCR_LOW_CONFIDENCE_WARNING_CODE}: mean Tesseract OCR confidence "
                f"{mean_confidence_pct:.1f}% is below {LOW_CONFIDENCE_THRESHOLD_PCT:.1f}%; "
                "verify numeric laboratory values and medication doses against original source."
            )

    if not ocr_applied and not warnings:
        warnings.append("OCR completed but extracted no readable text.")

    return PdfOcrResult(
        pdf_path=str(path),
        page_count=page_count,
        ocr_attempted=True,
        ocr_applied=ocr_applied,
        ocr_engine=engine,
        extracted_text=extracted_text,
        chars_per_page_after_ocr=chars_per_page_after_ocr,
        pages_truncated=pages_truncated,
        unprocessed_page_range=unprocessed_page_range,
        mean_confidence_pct=mean_confidence_pct,
        low_confidence_flagged=low_confidence_flagged,
        page_texts=page_texts_by_num,
        warnings=warnings,
    )


__all__ = [
    "DEFAULT_OCR_DPI",
    "DEFAULT_OCR_MAX_PAGES",
    "DEFAULT_OCR_PSM",
    "DEFAULT_OCR_TIMEOUT_S",
    "LOW_CONFIDENCE_THRESHOLD_PCT",
    "OCR_LOW_CONFIDENCE_WARNING_CODE",
    "OcrBackend",
    "OcrEngine",
    "PdfOcrResult",
    "TESSERACT_INSTALL_WARNING",
    "is_tesseract_available",
    "run_pdf_ocr",
]
