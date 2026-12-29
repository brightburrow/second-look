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
from typing import Callable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

OcrEngine = Literal["tesseract", "custom_backend", "unavailable"]
OcrBackend = Callable[[Path, int], str]

TESSERACT_INSTALL_WARNING: str = (
    "Install tesseract (brew install tesseract) to enable automatic OCR for scanned PDFs"
)
DEFAULT_OCR_DPI: int = 250
DEFAULT_OCR_MAX_PAGES: int = 50
DEFAULT_OCR_TIMEOUT_S: float = 60.0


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


def run_pdf_ocr(
    pdf_path: Path | str,
    *,
    dpi: int = DEFAULT_OCR_DPI,
    max_pages: int = DEFAULT_OCR_MAX_PAGES,
    ocr_backend: Optional[OcrBackend] = None,
    timeout_s: float = DEFAULT_OCR_TIMEOUT_S,
) -> PdfOcrResult:
    """Rasterize PDF pages to PNG in a temporary directory and run OCR.

    Parameters
    ----------
    pdf_path:
        Local path to the PDF document.
    dpi:
        Rasterization resolution in dots per inch (default: 250).
    max_pages:
        Maximum number of pages to rasterize and OCR (default: 50).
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

        pages_to_process = min(page_count, max_pages)
        if page_count > max_pages:
            warnings.append(
                f"PDF has {page_count} pages; OCR capped at max_pages={max_pages}."
            )

        page_texts: list[str] = []
        any_page_succeeded = False
        deadline = time.monotonic() + float(timeout_s)

        with tempfile.TemporaryDirectory(prefix="secondlook_pdf_ocr_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            for page_idx in range(pages_to_process):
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
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        warnings.append(
                            f"Tesseract OCR timed out after {timeout_s:.1f}s before page {page_num}/{pages_to_process}."
                        )
                        break
                    try:
                        proc = subprocess.run(
                            ["tesseract", str(png_path), "stdout", "--psm", "6"],
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=remaining,
                            check=False,
                        )
                    except subprocess.TimeoutExpired:
                        warnings.append(
                            f"Tesseract OCR timed out on page {page_num}/{pages_to_process} "
                            f"(limit {timeout_s:.1f}s)."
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
                    else:
                        page_texts.append(proc.stdout or "")
                        any_page_succeeded = True

    extracted_text = "\n".join(page_texts)
    chars_per_page_after_ocr = _compute_chars_per_page(extracted_text, page_count)
    non_ws_chars = len("".join(extracted_text.split()))
    ocr_applied = any_page_succeeded and non_ws_chars > 0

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
        warnings=warnings,
    )


__all__ = [
    "DEFAULT_OCR_DPI",
    "DEFAULT_OCR_MAX_PAGES",
    "DEFAULT_OCR_TIMEOUT_S",
    "OcrBackend",
    "OcrEngine",
    "PdfOcrResult",
    "TESSERACT_INSTALL_WARNING",
    "is_tesseract_available",
    "run_pdf_ocr",
]
