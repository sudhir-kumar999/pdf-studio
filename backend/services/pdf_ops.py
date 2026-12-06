"""Core PyMuPDF (fitz) PDF validation, conversion, inspection, and page operations."""

from __future__ import annotations

import csv
import html
import io
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import openpyxl
from PIL import Image
import pymupdf as fitz

from services.fonts import (
    FONTS_BY_ID,
    FONTS_DIR,
    build_htmlbox_font_css,
    contains_rtl_script,
    detect_script_font_for_text,
    get_font_file_path,
    normalize_font_id,
)

NOTO_SANS_REGULAR = FONTS_DIR / "NotoSans-Regular.ttf"
NOTO_SANS_BOLD = FONTS_DIR / "NotoSans-Bold.ttf"
NOTO_DEV_REGULAR = FONTS_DIR / "NotoSansDevanagari-Regular.ttf"
NOTO_DEV_BOLD = FONTS_DIR / "NotoSansDevanagari-Bold.ttf"

SUPPORTED_IMAGE_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "webp",
    "bmp",
    "tif",
    "tiff",
    "gif",
}
SUPPORTED_DOCUMENT_EXTENSIONS = {"xps", "epub", "cbz"}
SUPPORTED_UPLOAD_EXTENSIONS = (
    {"pdf"} | SUPPORTED_DOCUMENT_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS
)

PDF_MAGIC_PREFIX = b"%PDF-"
MAX_UPLOAD_PAGES = 300
MAX_PAGE_DIMENSION_PT = 14400.0
MAX_RENDER_DPI = 600
MAX_RENDER_PIXELS = 40_000_000


def sanitize_filename(filename: str | None, fallback: str = "file.pdf") -> str:
    """Strip directory traversal components, null bytes, and control chars from client filenames."""
    raw = (filename or "").replace("\x00", "").replace("\\", "/")
    base = Path(raw).name.strip().lstrip(".")
    cleaned = "".join(ch for ch in base if ch.isalnum() or ch in ("-", "_", ".", " "))
    return cleaned[:140] or fallback


class PdfValidationError(Exception):
    """Raised when an uploaded file fails size, magic-byte, or structural PDF checks."""

    def __init__(self, message: str, code: str = "INVALID_PDF") -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class PdfOperationError(Exception):
    """Raised when a PDF edit operation receives invalid parameters or fails."""

    def __init__(self, message: str, code: str = "INVALID_OPERATION") -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def validate_pdf_bytes(data: bytes, allow_encrypted: bool = False) -> None:
    """Verify PDF magic bytes and confirm structural parse via PyMuPDF."""
    if not data:
        raise PdfValidationError("Uploaded file is empty.", code="EMPTY_FILE")

    # Allow leading whitespace/BOM before %PDF- only minimally, standard check within first 1024 bytes or prefix
    head = data[:16].lstrip()
    if not head.startswith(PDF_MAGIC_PREFIX):
        raise PdfValidationError(
            "Invalid PDF file: missing %PDF- header.",
            code="INVALID_MAGIC_BYTES",
        )

    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            locked = doc.is_encrypted and not doc.authenticate("")
            if locked and not allow_encrypted:
                raise PdfValidationError(
                    "Password-protected PDFs cannot be opened without unlocking first.",
                    code="ENCRYPTED_PDF",
                )
            if doc.page_count < 1:
                raise PdfValidationError(
                    "PDF document contains zero pages.",
                    code="EMPTY_PDF",
                )
            if doc.page_count > MAX_UPLOAD_PAGES:
                raise PdfValidationError(
                    f"PDF exceeds maximum allowed page limit of {MAX_UPLOAD_PAGES} pages.",
                    code="TOO_MANY_PAGES",
                )
            if not locked:
                # Verify page tree integrity and guard against absurd/bomb page dimensions
                for page_idx in range(doc.page_count):
                    r = doc[page_idx].rect
                    if (
                        r.width <= 0
                        or r.height <= 0
                        or r.width > MAX_PAGE_DIMENSION_PT
                        or r.height > MAX_PAGE_DIMENSION_PT
                    ):
                        raise PdfValidationError(
                            f"Page {page_idx + 1} dimensions exceed safe maximum limits.",
                            code="PAGE_TOO_LARGE",
                        )
    except PdfValidationError:
        raise
    except Exception as exc:
        raise PdfValidationError(
            "File could not be parsed as a valid PDF document.",
            code="CORRUPT_PDF",
        ) from exc


def ingest_upload(
    data: bytes,
    filename: str | None,
    max_file_size_bytes: int,
    allow_encrypted: bool = False,
) -> tuple[bytes, str | None]:
    """Validate uploaded bytes and convert supported non-PDF formats to PDF.

    Returns (pdf_bytes, converted_from_extension_or_none).
    """
    if not data:
        raise PdfValidationError("Uploaded file is empty.", code="EMPTY_FILE")

    if len(data) > max_file_size_bytes:
        limit_mb = max_file_size_bytes // (1024 * 1024)
        raise PdfValidationError(
            f"File exceeds maximum allowed size of {limit_mb} MB.",
            code="FILE_TOO_LARGE",
        )

    ext = Path(filename or "").suffix.lower().lstrip(".")
    if not ext:
        ext = "pdf" if data[:16].lstrip().startswith(PDF_MAGIC_PREFIX) else ""

    if ext not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise PdfValidationError(
            "Unsupported file format. Supported formats: PDF, XPS, EPUB, CBZ, PNG, JPG, WEBP, BMP, TIFF, GIF.",
            code="UNSUPPORTED_FORMAT",
        )

    try:
        doc_bytes = data
        if ext == "pdf":
            validate_pdf_bytes(doc_bytes, allow_encrypted=allow_encrypted)
            doc_bytes, _stripped = sanitize_active_content(doc_bytes)
            return doc_bytes, None
    except PdfValidationError:
        raise

    # Convert XPS, EPUB, CBZ, or image into PDF via PyMuPDF
    filetype = "jpeg" if ext == "jpg" else ("tiff" if ext == "tif" else ext)
    try:
        with fitz.open(stream=data, filetype=filetype) as src_doc:
            if src_doc.page_count < 1:
                raise PdfValidationError(
                    f"Uploaded {ext.upper()} file contains no pages.",
                    code="CONVERSION_FAILED",
                )
            pdf_bytes = src_doc.convert_to_pdf()
    except PdfValidationError:
        raise
    except Exception as exc:
        raise PdfValidationError(
            f"Could not read or convert {ext.upper()} file to PDF.",
            code="CONVERSION_FAILED",
        ) from exc

    validate_pdf_bytes(pdf_bytes)
    pdf_bytes, _stripped = sanitize_active_content(pdf_bytes)
    return pdf_bytes, ext


def sanitize_active_content(pdf_bytes: bytes) -> tuple[bytes, dict[str, int]]:
    """Disable/strip PDF JavaScript, OpenAction, Additional Actions, Launch, and RichMedia."""
    counts = {"js_removed": 0, "launch_removed": 0, "actions_removed": 0}
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        locked = doc.is_encrypted and not doc.authenticate("")
        if locked:
            return pdf_bytes, counts

        cat_xref = doc.pdf_catalog()
        for key in ("OpenAction", "AA"):
            val = doc.xref_get_key(cat_xref, key)
            if val and val[0] != "null":
                doc.xref_set_key(cat_xref, key, "null")
                counts["actions_removed"] += 1

        names_ref = doc.xref_get_key(cat_xref, "Names")
        if names_ref and names_ref[0] == "xref":
            names_xref = int(names_ref[1].split()[0])
            js_ref = doc.xref_get_key(names_xref, "JavaScript")
            if js_ref and js_ref[0] != "null":
                doc.xref_set_key(names_xref, "JavaScript", "null")
                counts["js_removed"] += 1

        for page in doc:
            aa = doc.xref_get_key(page.xref, "AA")
            if aa and aa[0] != "null":
                doc.xref_set_key(page.xref, "AA", "null")
                counts["actions_removed"] += 1
            for annot in page.annots() or []:
                ax = annot.xref
                if ax > 0:
                    aaa = doc.xref_get_key(ax, "AA")
                    if aaa and aaa[0] != "null":
                        doc.xref_set_key(ax, "AA", "null")
                        counts["actions_removed"] += 1
                    sub = doc.xref_get_key(ax, "Subtype")
                    if sub and "RichMedia" in sub[1]:
                        doc.xref_set_key(ax, "A", "null")
                        counts["actions_removed"] += 1

        # Scan xrefs for /S /JavaScript or /S /Launch action dictionaries and neutralize them
        for xref in range(1, doc.xref_length()):
            try:
                if doc.xref_is_stream(xref):
                    continue
                obj_str = doc.xref_object(xref, compressed=False)
                if "/JavaScript" in obj_str or "/JS " in obj_str or "/JS(" in obj_str or "/JS<" in obj_str:
                    s_type = doc.xref_get_key(xref, "S")
                    if s_type and "JavaScript" in s_type[1]:
                        doc.xref_set_key(xref, "S", "null")
                        doc.xref_set_key(xref, "JS", "null")
                        counts["js_removed"] += 1
                if "/Launch" in obj_str:
                    s_type = doc.xref_get_key(xref, "S")
                    if s_type and "Launch" in s_type[1]:
                        doc.xref_set_key(xref, "S", "null")
                        doc.xref_set_key(xref, "F", "null")
                        counts["launch_removed"] += 1
            except Exception:
                continue

        # Scrub document-level JS objects while leaving clean text/forms/embedded-files inspectable
        doc.scrub(
            attached_files=False,
            clean_pages=False,
            embedded_files=False,
            hidden_text=False,
            javascript=True,
            metadata=False,
            redactions=False,
            remove_links=False,
            reset_fields=False,
            reset_responses=False,
            thumbnails=False,
        )
        if sum(counts.values()) > 0:
            return _save_doc_bytes(doc), counts
        return pdf_bytes, counts


def inspect_pdf_safe(pdf_bytes: bytes) -> dict[str, Any]:
    """Inspect PDF metadata including encryption status and AcroForm widget count."""
    validate_pdf_bytes(pdf_bytes, allow_encrypted=True)
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        locked = doc.is_encrypted and not doc.authenticate("")
        if locked:
            return {
                "page_count": doc.page_count,
                "pages": [
                    {"page_number": i + 1, "width": 595.0, "height": 842.0, "rotation": 0}
                    for i in range(doc.page_count)
                ],
                "is_scanned_hint": False,
                "is_encrypted": True,
                "forms_count": 0,
            }
        pages: list[dict[str, Any]] = []
        has_any_text = False
        forms_count = 0
        for idx in range(doc.page_count):
            page = doc[idx]
            rect = page.rect
            pages.append(
                {
                    "page_number": idx + 1,
                    "width": round(float(rect.width), 2),
                    "height": round(float(rect.height), 2),
                    "rotation": int(page.rotation) % 360,
                }
            )
            if not has_any_text and page.get_text("text").strip():
                has_any_text = True
            widgets = page.widgets()
            if widgets:
                forms_count += sum(1 for _ in widgets)
        return {
            "page_count": doc.page_count,
            "pages": pages,
            "is_scanned_hint": not has_any_text,
            "is_encrypted": False,
            "forms_count": forms_count,
        }


def inspect_pdf(pdf_bytes: bytes) -> tuple[int, list[dict[str, Any]], bool]:
    """Return (page_count, pages_metadata, is_scanned_hint) without retaining text."""
    validate_pdf_bytes(pdf_bytes)
    info = inspect_pdf_safe(pdf_bytes)
    return info["page_count"], info["pages"], info["is_scanned_hint"]


def _save_doc_bytes(doc: fitz.Document) -> bytes:
    return doc.tobytes(garbage=4, deflate=True)


def _validate_page_numbers(pages: list[int], page_count: int) -> list[int]:
    if not pages:
        raise PdfOperationError("At least one page number must be provided.")
    validated: list[int] = []
    for p in pages:
        if not isinstance(p, int) or p < 1 or p > page_count:
            raise PdfOperationError(
                f"Page number {p} is out of range (1..{page_count})."
            )
        if p not in validated:
            validated.append(p)
    return validated


def add_blank_page(
    pdf_bytes: bytes,
    index: int | None = None,
    width: float | None = None,
    height: float | None = None,
) -> bytes:
    """Insert a blank page at 0-based `index` (default: end of document)."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        pcount = doc.page_count
        insert_pos = pcount if index is None else index
        if not isinstance(insert_pos, int) or insert_pos < 0 or insert_pos > pcount:
            raise PdfOperationError(
                f"Insert index {insert_pos} is out of range (0..{pcount})."
            )

        if width is None or height is None:
            ref_idx = min(max(insert_pos - 1, 0), pcount - 1)
            ref_rect = doc[ref_idx].rect
            page_w = float(width) if width is not None else float(ref_rect.width)
            page_h = float(height) if height is not None else float(ref_rect.height)
        else:
            page_w = float(width)
            page_h = float(height)

        if page_w <= 0 or page_h <= 0:
            raise PdfOperationError("Page dimensions must be positive.")

        doc.new_page(pno=insert_pos, width=page_w, height=page_h)
        return _save_doc_bytes(doc)


def delete_pages(pdf_bytes: bytes, pages: list[int]) -> bytes:
    """Delete one or more 1-based pages, keeping at least one page."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        pcount = doc.page_count
        targets = _validate_page_numbers(pages, pcount)
        if len(targets) >= pcount:
            raise PdfOperationError(
                "Cannot delete all pages; at least one page must remain."
            )
        zero_based = sorted([p - 1 for p in targets], reverse=True)
        for idx in zero_based:
            doc.delete_page(idx)
        return _save_doc_bytes(doc)


def duplicate_page(
    pdf_bytes: bytes,
    page: int,
    insert_at: int | None = None,
) -> bytes:
    """Duplicate a 1-based page and insert it immediately after (or at 0-based `insert_at`)."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        pcount = doc.page_count
        _validate_page_numbers([page], pcount)
        src_idx = page - 1
        dest_idx = (src_idx + 1) if insert_at is None else insert_at
        if not isinstance(dest_idx, int) or dest_idx < 0 or dest_idx > pcount:
            raise PdfOperationError(
                f"Target insert position {dest_idx} is out of range (0..{pcount})."
            )
        with fitz.open(stream=pdf_bytes, filetype="pdf") as src_doc:
            doc.insert_pdf(src_doc, from_page=src_idx, to_page=src_idx, start_at=dest_idx)
        return _save_doc_bytes(doc)


def reorder_pages(pdf_bytes: bytes, order: list[int]) -> bytes:
    """Reorder pages according to a 1-based permutation `order`."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        pcount = doc.page_count
        if len(order) != pcount or sorted(order) != list(range(1, pcount + 1)):
            raise PdfOperationError(
                f"Order must be a complete permutation of pages 1..{pcount}."
            )
        doc.select([p - 1 for p in order])
        return _save_doc_bytes(doc)


def rotate_pages(pdf_bytes: bytes, pages: list[int], angle: int) -> bytes:
    """Rotate specified 1-based pages by `angle` degrees (multiple of 90)."""
    if not isinstance(angle, int) or angle % 90 != 0:
        raise PdfOperationError("Rotation angle must be a multiple of 90 degrees.")
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        targets = _validate_page_numbers(pages, doc.page_count)
        for p in targets:
            page_obj = doc[p - 1]
            new_rot = (int(page_obj.rotation) + angle) % 360
            page_obj.set_rotation(new_rot)
        return _save_doc_bytes(doc)


def crop_pages(
    pdf_bytes: bytes,
    pages: list[int],
    box: dict[str, float],
) -> bytes:
    """Crop specified 1-based pages using normalized [0..1] visual coordinates.

    `box` keys: `x`, `y`, `width`, `height` relative to the visible page rect (top-left origin).
    """
    required_keys = ("x", "y", "width", "height")
    if not isinstance(box, dict) or any(k not in box for k in required_keys):
        raise PdfOperationError("Crop box must contain x, y, width, and height.")

    try:
        nx = float(box["x"])
        ny = float(box["y"])
        nw = float(box["width"])
        nh = float(box["height"])
    except (TypeError, ValueError) as exc:
        raise PdfOperationError("Crop box values must be numeric.") from exc

    if nx < 0 or ny < 0 or nw <= 0 or nh <= 0 or nx + nw > 1.0001 or ny + nh > 1.0001:
        raise PdfOperationError(
            "Crop box values must lie within [0, 1] with positive width and height."
        )

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        targets = _validate_page_numbers(pages, doc.page_count)
        for p in targets:
            page_obj = doc[p - 1]
            vis_rect = page_obj.rect
            crop_vis = fitz.Rect(
                vis_rect.x0 + nx * vis_rect.width,
                vis_rect.y0 + ny * vis_rect.height,
                vis_rect.x0 + min(1.0, nx + nw) * vis_rect.width,
                vis_rect.y0 + min(1.0, ny + nh) * vis_rect.height,
            )
            # Transform visual rect back into unrotated PDF coordinate space
            unrotated_rect = (crop_vis * page_obj.derotation_matrix).normalize()
            unrotated_rect = unrotated_rect & page_obj.mediabox
            if unrotated_rect.width < 5 or unrotated_rect.height < 5:
                raise PdfOperationError("Crop region is too small.")
            page_obj.set_cropbox(unrotated_rect)
        return _save_doc_bytes(doc)


def merge_pdfs(pdf_bytes_list: list[bytes]) -> bytes:
    """Merge two or more PDF byte payloads in sequence."""
    if len(pdf_bytes_list) < 2:
        raise PdfOperationError("At least two PDFs are required to merge.")
    with fitz.open() as merged:
        for payload in pdf_bytes_list:
            with fitz.open(stream=payload, filetype="pdf") as src:
                merged.insert_pdf(src)
        return _save_doc_bytes(merged)


def parse_page_ranges(range_str: str, max_page: int) -> list[int]:
    """Parse a 1-based range string like '1-3, 5' into an ordered list of page numbers."""
    if not range_str or not range_str.strip():
        raise PdfOperationError("Page range must not be empty.")

    pages: list[int] = []
    for raw_part in range_str.split(","):
        part = raw_part.strip()
        if not part:
            raise PdfOperationError("Invalid empty segment in page range.")
        if "-" in part:
            pieces = part.split("-")
            if len(pieces) != 2 or not pieces[0].strip().isdigit() or not pieces[1].strip().isdigit():
                raise PdfOperationError(f"Invalid range token: '{part}'.")
            start = int(pieces[0].strip())
            end = int(pieces[1].strip())
            if start < 1 or end > max_page or start > end:
                raise PdfOperationError(
                    f"Range '{part}' is invalid for document with {max_page} pages."
                )
            for p in range(start, end + 1):
                if p not in pages:
                    pages.append(p)
        else:
            if not part.isdigit():
                raise PdfOperationError(f"Invalid page number: '{part}'.")
            p = int(part)
            if p < 1 or p > max_page:
                raise PdfOperationError(
                    f"Page {p} is out of range (1..{max_page})."
                )
            if p not in pages:
                pages.append(p)

    if not pages:
        raise PdfOperationError("No valid pages selected in range.")
    return pages


def split_pdf_by_range(pdf_bytes: bytes, page_range: str) -> bytes:
    """Create a new PDF containing only the 1-based pages specified by `page_range`."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        selected = parse_page_ranges(page_range, doc.page_count)
        doc.select([p - 1 for p in selected])
        return _save_doc_bytes(doc)


def insert_pages_from_pdf(
    target_bytes: bytes,
    source_bytes: bytes,
    at_page: int,
    source_pages: list[int] | None = None,
) -> bytes:
    """Insert pages from `source_bytes` into `target_bytes` at 0-based `at_page`."""
    with fitz.open(stream=target_bytes, filetype="pdf") as target_doc:
        if not isinstance(at_page, int) or at_page < 0 or at_page > target_doc.page_count:
            raise PdfOperationError(
                f"Insertion position {at_page} is out of range (0..{target_doc.page_count})."
            )
        with fitz.open(stream=source_bytes, filetype="pdf") as source_doc:
            if source_pages is not None:
                validated_src = _validate_page_numbers(source_pages, source_doc.page_count)
                with fitz.open() as subset:
                    for p in validated_src:
                        subset.insert_pdf(source_doc, from_page=p - 1, to_page=p - 1)
                    target_doc.insert_pdf(subset, start_at=at_page)
            else:
                target_doc.insert_pdf(source_doc, start_at=at_page)
        return _save_doc_bytes(target_doc)


# ---------------------------------------------------------------------------
# Phase 2: Font resolution, Text editing/extraction/tables, Image operations
# ---------------------------------------------------------------------------

_ALIGN_MAP = {
    "left": fitz.TEXT_ALIGN_LEFT,
    "center": fitz.TEXT_ALIGN_CENTER,
    "right": fitz.TEXT_ALIGN_RIGHT,
    "justify": fitz.TEXT_ALIGN_JUSTIFY,
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_ALPHA_RE = re.compile(r"[A-Za-z]")


def _contains_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text))


def _contains_latin_alpha(text: str) -> bool:
    return bool(_LATIN_ALPHA_RE.search(text))


def _hex_to_rgb(color: str | None) -> tuple[float, float, float]:
    if not color:
        return (0.07, 0.09, 0.15)
    raw = color.strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(c * 2 for c in raw)
    if len(raw) != 6:
        return (0.07, 0.09, 0.15)
    try:
        r = int(raw[0:2], 16) / 255.0
        g = int(raw[2:4], 16) / 255.0
        b = int(raw[4:6], 16) / 255.0
        return (r, g, b)
    except ValueError:
        return (0.07, 0.09, 0.15)


def _int_to_hex(color_int: int | None) -> str:
    if color_int is None or not isinstance(color_int, int):
        return "#111827"
    return f"#{color_int & 0xFFFFFF:06x}"


def _normalize_font_choice(font_name: str | None) -> str:
    return normalize_font_id(font_name)


def _load_font_obj(font_key: str) -> fitz.Font:
    fpath = get_font_file_path(font_key)
    if fpath is not None:
        return fitz.Font(fontfile=str(fpath))
    if font_key in ("helv", "hebo", "times", "cour"):
        return fitz.Font(font_key)
    if NOTO_SANS_REGULAR.exists():
        return fitz.Font(fontfile=str(NOTO_SANS_REGULAR))
    return fitz.Font("helv")


def _register_page_font(page: fitz.Page, font_key: str) -> str:
    fpath = get_font_file_path(font_key)
    if fpath is not None:
        short_name = f"pdf_{font_key.replace('-', '_')}"
        page.insert_font(fontname=short_name, fontfile=str(fpath))
        return short_name
    if font_key in ("helv", "hebo", "times", "cour"):
        return font_key
    if NOTO_SANS_REGULAR.exists():
        page.insert_font(fontname="pdf_noto_sans", fontfile=str(NOTO_SANS_REGULAR))
        return "pdf_noto_sans"
    return "helv"


@lru_cache(maxsize=1)
def _get_htmlbox_archive() -> fitz.Archive:
    return fitz.Archive(str(FONTS_DIR))


@lru_cache(maxsize=1)
def _get_htmlbox_css() -> str:
    return build_htmlbox_font_css()


def insert_htmlbox_fit(
    page: fitz.Page,
    rect: fitz.Rect,
    text: str,
    *,
    font_id: str = "noto-sans",
    fontsize: float = 12.0,
    color_hex: str = "#111827",
    align: str = "left",
    rtl: bool = False,
    allow_expand: bool = True,
) -> tuple[float, float]:
    """Insert text into `rect` via PyMuPDF `insert_htmlbox`, auto-shrinking to fit with RTL support."""
    if not text or not text.strip():
        return (0.0, 1.0)
    resolved_id = normalize_font_id(font_id)
    if resolved_id in ("noto-sans", "helv", "times", "cour"):
        detected = detect_script_font_for_text(text, preferred_font=resolved_id)
        if detected != resolved_id:
            resolved_id = detected

    spec = FONTS_BY_ID.get(resolved_id) or FONTS_BY_ID.get("noto-sans")
    css_family = spec.css_family if spec else "PdfNotoSans"
    is_rtl = rtl or (spec.rtl if spec else False) or contains_rtl_script(text)

    align_key = align.lower() if align and align.lower() in ("left", "center", "right", "justify") else "left"
    if is_rtl and align_key == "left":
        align_key = "right"

    safe_size = max(5.0, min(96.0, float(fontsize)))
    if allow_expand:
        fit_rect = fitz.Rect(
            rect.x0,
            rect.y0,
            min(page.rect.x1 - 4, max(rect.x1, rect.x0 + 60)),
            min(page.rect.y1 - 4, max(rect.y1 + 4, rect.y0 + safe_size * 1.45)),
        )
    else:
        fit_rect = fitz.Rect(
            rect.x0,
            rect.y0,
            min(page.rect.x1 - 4, max(rect.x1, rect.x0 + 20)),
            min(page.rect.y1 - 4, max(rect.y1, rect.y0 + 10)),
        )

    # LTR TrueType scripts (Indic, Latin, Cyrillic, Greek, Thai) preserve clean ToUnicode CMaps via insert_textbox + auto-shrink
    if not is_rtl and resolved_id not in ("noto-sans-sc", "noto-sans-jp", "noto-sans-kr"):
        rgb = _hex_to_rgb(color_hex)
        align_code = _ALIGN_MAP.get(align_key, fitz.TEXT_ALIGN_LEFT)
        if _contains_devanagari(text) and _contains_latin_alpha(text):
            _insert_mixed_text(
                page,
                fit_rect,
                text,
                latin_font_key="noto-sans",
                fontsize=max(6.0, safe_size * 0.85),
                color_rgb=rgb,
                align=align_key if align_key != "justify" else "left",
                allow_expand=allow_expand,
            )
            return (0.0, 0.85)
        reg_font = _register_page_font(page, resolved_id)
        for factor in (1.0, 0.92, 0.84, 0.76, 0.68, 0.60, 0.52, 0.44, 0.36, 0.28, 0.22, 0.16):
            attempt_size = max(4.0, safe_size * factor)
            rc = page.insert_textbox(
                fit_rect,
                text,
                fontname=reg_font,
                fontsize=attempt_size,
                color=rgb,
                align=align_code,
            )
            if rc >= 0:
                return (float(rc), factor)
        if allow_expand:
            expanded = fitz.Rect(
                fit_rect.x0,
                fit_rect.y0,
                min(page.rect.x1 - 4, max(fit_rect.x1, fit_rect.x0 + 160)),
                min(page.rect.y1 - 4, max(fit_rect.y1 + safe_size * 2.5, fit_rect.y0 + safe_size * 4)),
            )
            rc = page.insert_textbox(
                expanded,
                text,
                fontname=reg_font,
                fontsize=max(5.0, safe_size * 0.65),
                color=rgb,
                align=align_code,
            )
            return (float(rc), 0.65)
        return (0.0, 0.28)

    # RTL (Arabic/Urdu/Hebrew) and CJK use PyMuPDF insert_htmlbox for HarfBuzz shaping & subset OTF support
    escaped_html = "<br/>".join(html.escape(line) for line in text.splitlines())
    dir_attr = ' dir="rtl"' if is_rtl else ""
    rtl_css = "direction: rtl; unicode-bidi: plaintext; " if is_rtl else ""
    box_html = (
        f'<div{dir_attr} style="font-family: \'{css_family}\', \'PdfNotoSans\'; '
        f"font-size: {safe_size:.1f}pt; color: {color_hex or '#111827'}; "
        f'text-align: {align_key}; line-height: 1.2; margin: 0; padding: 0; {rtl_css}">'
        f"{escaped_html}</div>"
    )

    css = _get_htmlbox_css()
    archive = _get_htmlbox_archive()
    spare, scale = page.insert_htmlbox(
        fit_rect,
        box_html,
        css=css,
        scale_low=0.15 if not allow_expand else 0.25,
        archive=archive,
    )
    if spare < 0 and allow_expand:
        # If very dense box still overflowed at 0.25 scale, give vertical room downward safely
        expanded = fitz.Rect(
            fit_rect.x0,
            fit_rect.y0,
            fit_rect.x1,
            min(page.rect.y1 - 4, max(fit_rect.y1 + safe_size * 2.5, fit_rect.y0 + safe_size * 4)),
        )
        spare, scale = page.insert_htmlbox(
            expanded,
            box_html,
            css=css,
            scale_low=0.15,
            archive=archive,
        )
    return spare, scale


def _split_script_runs(text: str) -> list[tuple[str, bool]]:
    """Split text into contiguous (segment, is_devanagari) runs."""
    runs: list[tuple[str, bool]] = []
    if not text:
        return runs
    current = text[0]
    current_is_dev = bool(_DEVANAGARI_RE.match(text[0]))
    for ch in text[1:]:
        ch_is_dev = bool(_DEVANAGARI_RE.match(ch))
        # Keep spaces/digits with the current run to avoid unnecessary switches
        if ch.isspace() or ch.isdigit() or ch_is_dev == current_is_dev:
            current += ch
        else:
            runs.append((current, current_is_dev))
            current = ch
            current_is_dev = ch_is_dev
    runs.append((current, current_is_dev))
    return runs


def _measure_mixed_width(
    text: str,
    latin_font: fitz.Font,
    dev_font: fitz.Font,
    fontsize: float,
) -> float:
    return sum(
        (dev_font if is_dev else latin_font).text_length(seg, fontsize=fontsize)
        for seg, is_dev in _split_script_runs(text)
    )


def _wrap_mixed_lines(
    text: str,
    latin_font: fitz.Font,
    dev_font: fitz.Font,
    fontsize: float,
    max_width: float,
) -> list[str]:
    avail_w = max(12.0, max_width)
    wrapped: list[str] = []
    for raw_line in text.splitlines() or [""]:
        words = raw_line.split(" ")
        cur = ""
        for w in words:
            cand = w if not cur else f"{cur} {w}"
            if _measure_mixed_width(cand, latin_font, dev_font, fontsize) <= avail_w or not cur:
                cur = cand
            else:
                wrapped.append(cur)
                cur = w
        wrapped.append(cur)
    return wrapped


def _insert_mixed_text(
    page: fitz.Page,
    rect: fitz.Rect,
    text: str,
    *,
    latin_font_key: str,
    fontsize: float,
    color_rgb: tuple[float, float, float],
    align: str,
    allow_expand: bool = True,
) -> None:
    latin_font = _load_font_obj(latin_font_key)
    dev_font = _load_font_obj("noto-sans-devanagari")
    max_w = max(12.0, float(rect.width))
    max_y = page.rect.y1 - 4.0 if allow_expand else min(page.rect.y1 - 4.0, float(rect.y1))

    factors = (
        (1.0,)
        if allow_expand
        else (1.0, 0.92, 0.84, 0.76, 0.68, 0.60, 0.52, 0.44, 0.36, 0.28, 0.22, 0.16)
    )
    chosen_sz = max(4.0, float(fontsize))
    chosen_lines = text.splitlines() or [""]

    for factor in factors:
        sz = max(4.0, float(fontsize) * factor)
        lines = _wrap_mixed_lines(text, latin_font, dev_font, sz, max_w)
        line_h = sz * 1.28
        max_line_w = max(
            (_measure_mixed_width(ln, latin_font, dev_font, sz) for ln in lines),
            default=0.0,
        )
        needed_h = len(lines) * line_h
        chosen_sz = sz
        chosen_lines = lines
        if allow_expand or (
            max_line_w <= max_w + 1.5
            and (rect.y0 + needed_h <= max_y + 1.5)
        ):
            break

    tw = fitz.TextWriter(page.rect)
    line_height = chosen_sz * 1.28
    y = rect.y0 + chosen_sz

    for line_str in chosen_lines:
        if y > max_y + 1.0:
            break
        runs = _split_script_runs(line_str)
        total_w = sum(
            (dev_font if is_dev else latin_font).text_length(seg, fontsize=chosen_sz)
            for seg, is_dev in runs
        )
        if align == "center":
            x = rect.x0 + max(0.0, (rect.width - total_w) / 2.0)
        elif align == "right":
            x = max(rect.x0, rect.x1 - total_w)
        else:
            x = rect.x0

        for seg, is_dev in runs:
            f = dev_font if is_dev else latin_font
            tw.append((x, y), seg, font=f, fontsize=chosen_sz)
            x += f.text_length(seg, fontsize=chosen_sz)
        y += line_height

    tw.write_text(page, color=color_rgb)


def _insert_text_smart(
    page: fitz.Page,
    rect: fitz.Rect,
    text: str,
    *,
    font_name: str | None = None,
    fontsize: float = 12.0,
    color_hex: str | None = None,
    align: str = "left",
    allow_expand: bool = True,
) -> None:
    """Insert text into `rect` with automatic Noto Sans Devanagari fallback for Hindi."""
    if not text:
        return
    align_key = align.lower() if align and align.lower() in _ALIGN_MAP else "left"
    align_code = _ALIGN_MAP[align_key]
    rgb = _hex_to_rgb(color_hex)
    font_key = _normalize_font_choice(font_name)
    size = max(4.0, min(144.0, float(fontsize)))

    has_dev = _contains_devanagari(text)
    has_lat = _contains_latin_alpha(text)

    if has_dev and has_lat:
        latin_key = "noto-sans" if font_key == "noto-sans-devanagari" else font_key
        _insert_mixed_text(
            page,
            rect,
            text,
            latin_font_key=latin_key,
            fontsize=size,
            color_rgb=rgb,
            align=align_key,
            allow_expand=allow_expand,
        )
        return

    chosen_key = detect_script_font_for_text(text, preferred_font=font_key)
    if chosen_key != "noto-sans-devanagari" and (
        chosen_key not in ("noto-sans", "noto-sans-bold", "helv", "hebo", "times", "cour")
        or contains_rtl_script(text)
    ):
        insert_htmlbox_fit(
            page,
            rect,
            text,
            font_id=chosen_key,
            fontsize=size,
            color_hex=color_hex or "#111827",
            align=align_key,
            allow_expand=allow_expand,
        )
        return

    registered_name = _register_page_font(page, chosen_key)

    factors = (
        (1.0,)
        if allow_expand
        else (1.0, 0.92, 0.84, 0.76, 0.68, 0.60, 0.52, 0.44, 0.36, 0.28, 0.22, 0.16)
    )
    for factor in factors:
        attempt_sz = max(4.0, size * factor)
        rc = page.insert_textbox(
            rect,
            text,
            fontname=registered_name,
            fontsize=attempt_sz,
            color=rgb,
            align=align_code,
        )
        if rc >= 0:
            return
    if allow_expand:
        expanded = fitz.Rect(
            rect.x0,
            rect.y0,
            min(page.rect.x1 - 8, max(rect.x1, rect.x0 + 200)),
            min(page.rect.y1 - 8, max(rect.y1 + size * 2, rect.y0 + size * 3)),
        )
        page.insert_textbox(
            expanded,
            text,
            fontname=registered_name,
            fontsize=size,
            color=rgb,
            align=align_code,
        )


def _normalized_box_to_rect(page: fitz.Page, box: dict[str, float]) -> fitz.Rect:
    required = ("x", "y", "width", "height")
    if not isinstance(box, dict) or any(k not in box for k in required):
        raise PdfOperationError("Box must contain x, y, width, and height.")
    try:
        nx = float(box["x"])
        ny = float(box["y"])
        nw = float(box["width"])
        nh = float(box["height"])
    except (TypeError, ValueError) as exc:
        raise PdfOperationError("Box values must be numeric.") from exc

    if nx < 0 or ny < 0 or nw <= 0 or nh <= 0 or nx > 1 or ny > 1:
        raise PdfOperationError("Box coordinates must lie within [0, 1].")

    vis = page.rect
    return fitz.Rect(
        vis.x0 + nx * vis.width,
        vis.y0 + ny * vis.height,
        vis.x0 + min(1.0, nx + nw) * vis.width,
        vis.y0 + min(1.0, ny + nh) * vis.height,
    )


def _rect_to_normalized_box(page: fitz.Page, rect: fitz.Rect) -> dict[str, float]:
    vis = page.rect
    w = max(vis.width, 1.0)
    h = max(vis.height, 1.0)
    return {
        "x": round(max(0.0, (rect.x0 - vis.x0) / w), 4),
        "y": round(max(0.0, (rect.y0 - vis.y0) / h), 4),
        "width": round(min(1.0, max(0.01, rect.width / w)), 4),
        "height": round(min(1.0, max(0.01, rect.height / h)), 4),
    }


def _find_matching_span_style(page: fitz.Page, target_rect: fitz.Rect) -> tuple[str, float, str]:
    """Inspect text dict spans overlapping `target_rect` to infer font, size, and hex color."""
    text_dict = page.get_text("dict")
    best_overlap = 0.0
    best_style = ("noto-sans", 12.0, "#111827")
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                s_rect = fitz.Rect(span["bbox"])
                inter = s_rect & target_rect
                area = max(0.0, inter.width) * max(0.0, inter.height)
                if area > best_overlap:
                    best_overlap = area
                    matched_font = str(span.get("font") or "noto-sans")
                    if "glyphless" in matched_font.lower():
                        matched_font = "noto-sans"
                    best_style = (
                        matched_font,
                        float(span.get("size") or 12.0),
                        _int_to_hex(span.get("color")),
                    )
    return best_style


def _is_ocr_glyphless_line(line: dict[str, Any]) -> bool:
    """Return True for invisible Tesseract OCR overlay spans that must not be redacted/shifted."""
    return "glyphless" in str(line.get("font") or "").lower()


def _sample_rect_bg_color(page_obj: fitz.Page, rect: fitz.Rect) -> tuple[float, float, float]:
    """Sample background fill RGB around `rect` so redactions blend cleanly with tinted table headers."""
    try:
        if not page_obj.get_drawings() and not page_obj.get_images():
            return (1.0, 1.0, 1.0)
        import numpy as np

        clip = rect & page_obj.rect
        if clip.is_empty or clip.width < 2 or clip.height < 2:
            return (1.0, 1.0, 1.0)
        pix = page_obj.get_pixmap(dpi=144, clip=clip, colorspace=fitz.csRGB, alpha=False)
        if pix.width < 3 or pix.height < 3:
            return (1.0, 1.0, 1.0)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
        # Sample lightest 30% of pixels (background behind text/strokes)
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        thresh = np.percentile(lum, 70)
        bg_pixels = arr[lum >= thresh]
        if bg_pixels.size == 0:
            return (1.0, 1.0, 1.0)
        r, g, b = (float(v) / 255.0 for v in np.median(bg_pixels, axis=0))
        if r > 0.96 and g > 0.96 and b > 0.96:
            return (1.0, 1.0, 1.0)
        return (round(r, 3), round(g, 3), round(b, 3))
    except Exception:
        return (1.0, 1.0, 1.0)


def _boxes_overlap_significantly(box_a: dict[str, float], box_b: dict[str, float], threshold: float = 0.3) -> bool:
    """Return True if two normalized boxes overlap by at least `threshold` of the smaller box area."""
    ax0, ay0 = float(box_a["x"]), float(box_a["y"])
    ax1, ay1 = ax0 + float(box_a["width"]), ay0 + float(box_a["height"])
    bx0, by0 = float(box_b["x"]), float(box_b["y"])
    bx1, by1 = bx0 + float(box_b["width"]), by0 + float(box_b["height"])
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1e-6, (bx1 - bx0) * (by1 - by0))
    return (inter / min(area_a, area_b)) >= threshold


def _page_needs_ocr_fallback(page_obj: fitz.Page, embedded_blocks: list[dict[str, Any]]) -> bool:
    """Return True when a page lacks native text or has sparse edits atop vector-outlined/scanned graphics."""
    drawings_count = len(page_obj.get_drawings())
    images_count = len(page_obj.get_images())
    if not embedded_blocks:
        return drawings_count > 0 or images_count > 0
    # Preserve remaining unedited blocks on vector-outlined / scanned PDFs after a few blocks are edited
    if drawings_count >= 150 and len(embedded_blocks) <= 25:
        return True
    if images_count > 0 and len(embedded_blocks) <= 25:
        page_area = max(1.0, float(page_obj.rect.width) * float(page_obj.rect.height))
        for img in page_obj.get_images(full=True):
            for rect in page_obj.get_image_rects(img[0]):
                if (rect.width * rect.height) / page_area >= 0.65:
                    return True
    return False


def _split_line_segments(line: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a PyMuPDF dict line into horizontally contiguous segments across wide column gaps."""
    raw_spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
    if not raw_spans:
        return []
    raw_spans.sort(key=lambda s: float(s["bbox"][0]))

    groups: list[list[dict[str, Any]]] = [[raw_spans[0]]]
    for span in raw_spans[1:]:
        prev = groups[-1][-1]
        prev_size = float(prev.get("size") or 12.0)
        gap = float(span["bbox"][0]) - float(prev["bbox"][2])
        if gap > max(16.0, prev_size * 1.65):
            groups.append([span])
        else:
            groups[-1].append(span)

    segments: list[dict[str, Any]] = []
    for grp in groups:
        rect = fitz.Rect(grp[0]["bbox"])
        parts: list[str] = []
        for idx, sp in enumerate(grp):
            sr = fitz.Rect(sp["bbox"])
            if idx > 0:
                prev_sr = fitz.Rect(grp[idx - 1]["bbox"])
                if sr.x0 - prev_sr.x1 > max(1.5, float(sp.get("size") or 12.0) * 0.18) and parts and not parts[-1].endswith(" "):
                    parts.append(" ")
            rect |= sr
            parts.append(str(sp.get("text") or ""))
        txt = "".join(parts).strip()
        if not txt:
            continue
        first = grp[0]
        segments.append(
            {
                "rect": rect,
                "text": txt,
                "font": str(first.get("font") or "noto-sans"),
                "size": float(first.get("size") or 12.0),
                "color": _int_to_hex(first.get("color")),
            }
        )
    return segments


def get_text_blocks(
    pdf_bytes: bytes,
    page: int | None = None,
    *,
    include_ocr_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Extract clickable text blocks with normalized bounding boxes, splitting distinct columns cleanly."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_nums = (
            _validate_page_numbers([page], doc.page_count)
            if page is not None
            else list(range(1, doc.page_count + 1))
        )
        blocks_out: list[dict[str, Any]] = []
        ocr_pages_done = 0
        for pno in page_nums:
            page_obj = doc[pno - 1]
            tdict = page_obj.get_text("dict")
            page_w = max(1.0, float(page_obj.rect.width))
            page_blocks: list[dict[str, Any]] = []

            for idx, blk in enumerate(tdict.get("blocks", [])):
                if blk.get("type") != 0:
                    continue
                segments: list[dict[str, Any]] = []
                for line in blk.get("lines", []):
                    segments.extend(_split_line_segments(line))
                if not segments:
                    continue

                # Cluster segments that actually belong to the same vertical column/paragraph,
                # rather than merging side-by-side form fields or table columns into one newline block.
                sub_clusters: list[dict[str, Any]] = []
                for seg in segments:
                    sr: fitz.Rect = seg["rect"]
                    sz = max(6.0, float(seg["size"]))
                    matched_cluster = None
                    for cl in reversed(sub_clusters):
                        cr: fitz.Rect = cl["rect"]
                        last_sr: fitz.Rect = cl["last_rect"]
                        same_row_band = abs(((sr.y0 + sr.y1) / 2.0) - ((last_sr.y0 + last_sr.y1) / 2.0)) <= max(4.0, sz * 0.5)
                        if same_row_band:
                            # Side-by-side at same Y with horizontal gap -> separate column cell
                            if sr.x0 - last_sr.x1 > max(16.0, sz * 1.65) or last_sr.x0 - sr.x1 > max(16.0, sz * 1.65):
                                continue
                        vertical_gap = sr.y0 - cr.y1
                        horiz_overlap = min(sr.x1, cr.x1) - max(sr.x0, cr.x0)
                        aligned_left = abs(sr.x0 - cr.x0) <= max(18.0, sz * 1.8)
                        if vertical_gap <= max(14.0, sz * 1.6) and (horiz_overlap > 0 or aligned_left):
                            matched_cluster = cl
                            break
                    if matched_cluster is None:
                        sub_clusters.append(
                            {
                                "rect": fitz.Rect(sr),
                                "last_rect": fitz.Rect(sr),
                                "lines": [seg["text"]],
                                "font": seg["font"],
                                "size": round(float(seg["size"]), 1),
                                "color": seg["color"],
                            }
                        )
                    else:
                        matched_cluster["rect"] |= sr
                        matched_cluster["last_rect"] = fitz.Rect(sr)
                        matched_cluster["lines"].append(seg["text"])

                for sub_idx, cl in enumerate(sub_clusters):
                    combined = "\n".join(cl["lines"]).strip()
                    if not combined:
                        continue
                    bbox = cl["rect"]
                    blk_center = (bbox.x0 + bbox.x1) / 2.0
                    if abs(blk_center - page_w / 2.0) <= page_w * 0.06 and bbox.x0 > page_w * 0.15 and (page_w - bbox.x1) > page_w * 0.15:
                        inferred_align = "center"
                    elif bbox.x0 > page_w * 0.55 and (page_w - bbox.x1) < page_w * 0.12:
                        inferred_align = "right"
                    else:
                        inferred_align = "left"
                    block_id = f"p{pno}-b{idx}" if len(sub_clusters) == 1 else f"p{pno}-b{idx}-{sub_idx}"
                    page_blocks.append(
                        {
                            "block_id": block_id,
                            "page": pno,
                            "bbox": _rect_to_normalized_box(page_obj, bbox),
                            "text": combined,
                            "font": cl["font"],
                            "size": cl["size"],
                            "color": cl["color"],
                            "align": inferred_align,
                        }
                    )

            if include_ocr_fallback and _page_needs_ocr_fallback(page_obj, page_blocks):
                if page is not None or ocr_pages_done < 5:
                    from services.ocr import detect_pdf_page_ocr_blocks

                    ocr_blocks = detect_pdf_page_ocr_blocks(page_obj, pno)
                    ocr_pages_done += 1
                    for ob in ocr_blocks:
                        if any(_boxes_overlap_significantly(ob["bbox"], eb["bbox"]) for eb in page_blocks):
                            continue
                        page_blocks.append(ob)

            blocks_out.extend(page_blocks)
        return blocks_out


def _collect_page_lines(page_obj: fitz.Page) -> list[dict[str, Any]]:
    """Collect horizontally separated line segment bounding boxes and primary styles on a page."""
    lines_out: list[dict[str, Any]] = []
    tdict = page_obj.get_text("dict")
    for blk in tdict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for line in blk.get("lines", []):
            lines_out.extend(_split_line_segments(line))
    return lines_out


def _measure_needed_text_height(
    text: str,
    width: float,
    fontsize: float,
    font_name: str | None = None,
) -> float:
    """Measure exact rendered paragraph height in PDF points inside `width` using PyMuPDF."""
    if not text or not text.strip():
        return fontsize * 1.3 + 4.0
    avail_w = max(24.0, float(width))
    font_key = _normalize_font_choice(font_name)

    if _contains_devanagari(text) and _contains_latin_alpha(text):
        latin_key = "noto-sans" if font_key == "noto-sans-devanagari" else font_key
        lines = _wrap_mixed_lines(
            text,
            _load_font_obj(latin_key),
            _load_font_obj("noto-sans-devanagari"),
            fontsize,
            avail_w,
        )
        return max(1, len(lines)) * fontsize * 1.30 + 4.0

    chosen_key = detect_script_font_for_text(text, preferred_font=font_key)
    probe_h = 1900.0
    try:
        with fitz.open() as tmp_doc:
            tmp_page = tmp_doc.new_page(width=max(595.0, avail_w + 40.0), height=probe_h + 40.0)
            if chosen_key != "noto-sans-devanagari" and (
                chosen_key not in ("noto-sans", "noto-sans-bold", "helv", "hebo", "times", "cour")
                or contains_rtl_script(text)
            ):
                spare, _ = insert_htmlbox_fit(
                    tmp_page,
                    fitz.Rect(10.0, 10.0, 10.0 + avail_w, 10.0 + probe_h),
                    text,
                    font_id=chosen_key,
                    fontsize=fontsize,
                    allow_expand=False,
                )
                if spare >= 0:
                    return max(fontsize * 1.3, (probe_h - spare)) + 4.0
            else:
                reg = _register_page_font(tmp_page, chosen_key)
                rc = tmp_page.insert_textbox(
                    fitz.Rect(10.0, 10.0, 10.0 + avail_w, 10.0 + probe_h),
                    text,
                    fontname=reg,
                    fontsize=fontsize,
                )
                if rc >= 0:
                    return max(fontsize * 1.3, (probe_h - rc)) + 4.0
    except Exception:
        pass

    font_obj = _load_font_obj("noto-sans-devanagari" if _contains_devanagari(text) else font_key)
    line_count = 0
    for para in text.splitlines() or [""]:
        words = para.split(" ")
        cur = ""
        for word in words:
            cand = word if not cur else f"{cur} {word}"
            if font_obj.text_length(cand, fontsize=fontsize) <= avail_w or not cur:
                cur = cand
            else:
                line_count += 1
                cur = word
        line_count += 1
    return max(1, line_count) * fontsize * 1.36 + 4.0


def _reinsert_shifted_line(
    page_obj: fitz.Page,
    line: dict[str, Any],
    dx: float,
    dy: float,
    *,
    sibling_lines: list[dict[str, Any]] | None = None,
) -> None:
    """Re-insert a previously redacted single line shifted by `(dx, dy)` without wrapping into lower rows."""
    orig_r = line["rect"]
    sz = max(5.0, float(line["size"]))
    new_x0 = max(page_obj.rect.x0 + 2.0, orig_r.x0 + dx)
    new_y0 = max(page_obj.rect.y0 + 2.0, orig_r.y0 + dy)

    # Bound right edge before any sibling line on the same shifted horizontal band
    max_x1 = page_obj.rect.x1 - 6.0
    if sibling_lines:
        line_ymid = (orig_r.y0 + orig_r.y1) / 2.0
        right_sibs = [
            sib["rect"].x0 + dx - 3.0
            for sib in sibling_lines
            if sib is not line
            and sib["rect"].x0 >= orig_r.x1 - 2.0
            and abs(((sib["rect"].y0 + sib["rect"].y1) / 2.0) - line_ymid) <= max(4.0, orig_r.height * 0.55)
        ]
        if right_sibs:
            max_x1 = min(max_x1, max(new_x0 + 16.0, min(right_sibs)))

    # Give shifted single line extra width up to `max_x1` so Noto fonts never wrap onto line 2
    font_key = _normalize_font_choice(line["font"])
    chosen_key = detect_script_font_for_text(line["text"], preferred_font=font_key)
    avail_w = max(16.0, max_x1 - new_x0)
    fit_sz = sz
    if not (_contains_devanagari(line["text"]) and _contains_latin_alpha(line["text"])):
        try:
            f_obj = _load_font_obj(chosen_key)
            needed_line_w = f_obj.text_length(line["text"], fontsize=sz)
            if needed_line_w > avail_w - 2.0 and needed_line_w > 0:
                fit_sz = max(5.0, sz * ((avail_w - 2.0) / needed_line_w))
        except Exception:
            pass

    target_x1 = min(max_x1, max(orig_r.x1 + dx + 36.0, max_x1 if not sibling_lines else max_x1))
    # Cap height strictly above the nearest shifted line directly below
    max_y1 = min(page_obj.rect.y1 - 4.0, new_y0 + max(orig_r.height, sz * 1.45) + 2.0)
    if sibling_lines:
        below_sibs = [
            sib["rect"].y0 + dy - 1.5
            for sib in sibling_lines
            if sib is not line
            and sib["rect"].y0 > orig_r.y0 + max(3.0, orig_r.height * 0.45)
            and sib["rect"].x0 < target_x1
            and (sib["rect"].x1 + dx) > new_x0
        ]
        if below_sibs:
            max_y1 = min(max_y1, max(new_y0 + 9.0, min(below_sibs)))

    new_r = fitz.Rect(new_x0, new_y0, max(new_x0 + 16.0, target_x1), max(new_y0 + 9.0, max_y1))
    _insert_text_smart(
        page_obj,
        new_r,
        line["text"],
        font_name=line["font"],
        fontsize=fit_sz,
        color_hex=line["color"],
        align="left",
        allow_expand=False,
    )


def search_and_replace_text(
    pdf_bytes: bytes,
    search_text: str,
    replace_text: str,
    pages: list[int] | None = None,
    case_sensitive: bool = False,
) -> tuple[bytes, int]:
    """Find `search_text`, redact occurrences, adjust horizontal room if needed, and insert `replace_text`."""
    if not search_text:
        raise PdfOperationError("Search text must not be empty.")

    total_replacements = 0
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        target_pages = (
            _validate_page_numbers(pages, doc.page_count)
            if pages
            else list(range(1, doc.page_count + 1))
        )

        for pno in target_pages:
            page_obj = doc[pno - 1]
            raw_rects = page_obj.search_for(search_text)
            if not raw_rects:
                continue

            matched_items: list[tuple[fitz.Rect, str, float, str]] = []
            for r in raw_rects:
                if case_sensitive:
                    extracted_slice = page_obj.get_textbox(r).strip()
                    if search_text not in extracted_slice:
                        continue
                font_name, span_size, color_hex = _find_matching_span_style(page_obj, r)
                matched_items.append((r, font_name, span_size, color_hex))

            if not matched_items:
                continue

            for r, _, _, _ in matched_items:
                redact_rect = fitz.Rect(r.x0, r.y0 + 0.8, r.x1, max(r.y0 + 2, r.y1 - 0.8))
                page_obj.add_redact_annot(redact_rect, fill=(1, 1, 1))

            page_obj.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)

            # Process bottom-to-top / right-to-left so horizontal line shifts remain isolated cleanly
            matched_items.sort(key=lambda item: (-round(item[0].y0, 1), -item[0].x0))
            for r, font_name, span_size, color_hex in matched_items:
                if replace_text:
                    font_key = _normalize_font_choice(font_name)
                    if _contains_devanagari(replace_text):
                        font_obj = _load_font_obj("noto-sans-devanagari")
                    else:
                        font_obj = _load_font_obj(font_key)
                    exact_w = font_obj.text_length(replace_text, fontsize=span_size)
                    needed_w = exact_w + 1.5

                    # Inspect remaining lines on same band & immediately below to prevent any overlap
                    remaining_lines = _collect_page_lines(page_obj)
                    r_ymid = (r.y0 + r.y1) / 2.0
                    same_line_right = sorted(
                        (
                            ln
                            for ln in remaining_lines
                            if ln["rect"].x0 >= r.x1 - 2.0
                            and abs(((ln["rect"].y0 + ln["rect"].y1) / 2.0) - r_ymid) <= max(4.0, r.height * 0.55)
                        ),
                        key=lambda ln: ln["rect"].x0,
                    )

                    max_x1 = page_obj.rect.x1 - 8.0
                    insert_x1 = min(max_x1, max(r.x1 + 2.0, r.x0 + needed_w + 2.0))
                    if same_line_right:
                        first_right_x0 = same_line_right[0]["rect"].x0
                        avail_slot = first_right_x0 - r.x0
                        if exact_w <= avail_slot - 0.5:
                            # Fits cleanly in existing slot without moving right-hand text or columns
                            insert_x1 = min(max_x1, first_right_x0 - 0.5)
                        else:
                            # Only shift the contiguous trailing text group (stop before separate right columns)
                            contiguous_right: list[dict[str, Any]] = []
                            prev_x1 = r.x1
                            column_wall_x0 = max_x1
                            gap_limit = max(16.0, span_size * 1.8)
                            for ln in same_line_right:
                                if ln["rect"].x0 - prev_x1 > gap_limit and (contiguous_right or (ln["rect"].x0 - r.x0) > exact_w + 4.0):
                                    column_wall_x0 = ln["rect"].x0 - 4.0
                                    break
                                contiguous_right.append(ln)
                                prev_x1 = ln["rect"].x1

                            overlap_x = (r.x0 + exact_w + 3.0) - first_right_x0
                            if contiguous_right and overlap_x > 0 and not any(_is_ocr_glyphless_line(ln) for ln in contiguous_right):
                                last_right_x1 = max(ln["rect"].x1 for ln in contiguous_right)
                                shift_x = overlap_x + 2.0
                                if last_right_x1 + shift_x <= column_wall_x0:
                                    for ln in contiguous_right:
                                        lr = ln["rect"]
                                        page_obj.add_redact_annot(
                                            fitz.Rect(lr.x0, lr.y0 + 0.5, lr.x1, max(lr.y0 + 2, lr.y1 - 0.5)),
                                            fill=(1, 1, 1),
                                        )
                                    page_obj.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)
                                    for ln in contiguous_right:
                                        _reinsert_shifted_line(
                                            page_obj,
                                            ln,
                                            shift_x,
                                            0.0,
                                            sibling_lines=same_line_right,
                                        )
                                    insert_x1 = min(column_wall_x0, r.x0 + needed_w + 2.0)
                                else:
                                    insert_x1 = max(r.x0 + 16.0, first_right_x0 - 2.0)
                            else:
                                insert_x1 = max(r.x0 + 16.0, min(column_wall_x0, first_right_x0 - 2.0))

                    below_lines = [
                        ln
                        for ln in remaining_lines
                        if ln["rect"].y0 >= r.y0 + max(4.0, r.height * 0.45)
                        and ln["rect"].x0 < insert_x1
                        and ln["rect"].x1 > r.x0
                    ]
                    if below_lines:
                        nearest_below = min(ln["rect"].y0 for ln in below_lines)
                        needed_h = _measure_needed_text_height(
                            replace_text,
                            width=insert_x1 - r.x0,
                            fontsize=span_size,
                            font_name=font_name,
                        )
                        avail_h = (nearest_below - 2.0) - max(page_obj.rect.y0, r.y0 - 1.2)
                        if needed_h > avail_h and not same_line_right:
                            # If replacement wraps vertically in a standalone column, push lower lines down cleanly
                            all_below = [
                                ln
                                for ln in remaining_lines
                                if ln["rect"].y0 >= r.y0 + max(4.0, r.height * 0.45)
                            ]
                            max_below_y1 = max(ln["rect"].y1 for ln in all_below)
                            shift_y = min(
                                (needed_h - avail_h) + 3.0,
                                max(0.0, (page_obj.rect.y1 - 8.0) - max_below_y1),
                            )
                            if shift_y > 2.0 and not any(_is_ocr_glyphless_line(ln) for ln in all_below):
                                for ln in all_below:
                                    lr = ln["rect"]
                                    page_obj.add_redact_annot(
                                        fitz.Rect(lr.x0, lr.y0 + 0.5, lr.x1, max(lr.y0 + 2, lr.y1 - 0.5)),
                                        fill=(1, 1, 1),
                                    )
                                page_obj.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)
                                for ln in all_below:
                                    _reinsert_shifted_line(
                                        page_obj,
                                        ln,
                                        0.0,
                                        shift_y,
                                        sibling_lines=all_below,
                                    )
                                max_y1 = max(r.y0 + 10.0, nearest_below + shift_y - 2.0)
                            else:
                                max_y1 = max(r.y0 + 10.0, nearest_below - 2.0)
                        else:
                            max_y1 = max(r.y0 + 10.0, nearest_below - 2.0)
                    else:
                        max_y1 = min(page_obj.rect.y1 - 4.0, r.y1 + span_size * 0.5)

                    insert_rect = fitz.Rect(
                        r.x0,
                        r.y0,
                        insert_x1,
                        max_y1,
                    )
                    _insert_text_smart(
                        page_obj,
                        insert_rect,
                        replace_text,
                        font_name=font_name,
                        fontsize=span_size,
                        color_hex=color_hex,
                        align="left",
                        allow_expand=False,
                    )
                total_replacements += 1

        if total_replacements == 0:
            raise PdfOperationError(f"No matches found for '{search_text}'.", code="NO_MATCHES")

        return _save_doc_bytes(doc), total_replacements


def edit_text_block(
    pdf_bytes: bytes,
    page: int,
    box: dict[str, float],
    new_text: str,
    font: str | None = None,
    size: float | None = None,
    color: str | None = None,
    align: str = "left",
    target_box: dict[str, float] | None = None,
) -> bytes:
    """Redact an existing text block at normalized `box`, adjust space if needed, and render at `target_box` (or `box`) without overlap."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        _validate_page_numbers([page], doc.page_count)
        page_obj = doc[page - 1]
        orig_rect = _normalized_box_to_rect(page_obj, box)
        rect = _normalized_box_to_rect(page_obj, target_box) if target_box is not None else orig_rect
        orig_font, orig_size, orig_color = _find_matching_span_style(page_obj, orig_rect)

        redact_rect = fitz.Rect(
            orig_rect.x0,
            orig_rect.y0 + 0.5,
            orig_rect.x1,
            max(orig_rect.y0 + 2, orig_rect.y1 - 0.5),
        )
        bg_fill = _sample_rect_bg_color(page_obj, redact_rect)
        page_obj.add_redact_annot(redact_rect, fill=bg_fill)
        page_obj.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)

        if new_text.strip():
            final_size = float(size) if size is not None else orig_size
            target_font = font or orig_font
            remaining_lines = _collect_page_lines(page_obj)

            # Bound right side strictly before any same-band horizontal neighbor
            right_neighbors = [
                ln
                for ln in remaining_lines
                if ln["rect"].x0 >= rect.x1 - 2.0
                and ln["rect"].y0 < max(rect.y1, rect.y0 + final_size * 1.4)
                and ln["rect"].y1 > rect.y0 + 1.0
            ]
            max_right_x1 = min(
                [page_obj.rect.x1 - 8.0] + [ln["rect"].x0 - 4.0 for ln in right_neighbors]
            )
            align_key = align.lower() if align and align.lower() in _ALIGN_MAP else "left"
            target_x0 = rect.x0

            font_key_measure = _normalize_font_choice(target_font)
            try:
                if _contains_devanagari(new_text) and _contains_latin_alpha(new_text):
                    lat_f = _load_font_obj("noto-sans" if font_key_measure == "noto-sans-devanagari" else font_key_measure)
                    dev_f = _load_font_obj("noto-sans-devanagari")
                    max_line_w = max(
                        (_measure_mixed_width(ln, lat_f, dev_f, final_size) for ln in new_text.splitlines() or [""]),
                        default=rect.width,
                    )
                else:
                    f_obj = _load_font_obj(detect_script_font_for_text(new_text, preferred_font=font_key_measure))
                    max_line_w = max(
                        (f_obj.text_length(ln, fontsize=final_size) for ln in new_text.splitlines() or [""]),
                        default=rect.width,
                    )
            except Exception:
                max_line_w = rect.width

            if right_neighbors:
                target_x1 = min(max_right_x1, max(rect.x1, rect.x0 + max_line_w + 8.0))
            else:
                # Expand cleanly into available page margin when no right-hand column exists,
                # so adding words like "and Time" at the end of a line keeps them on that same line.

                left_margin = max(24.0, rect.x0 - page_obj.rect.x0)
                page_margin_x1 = min(
                    max_right_x1,
                    page_obj.rect.x1 - max(24.0, left_margin * 0.65),
                )
                doc_col_x1 = max([rect.x1] + [ln["rect"].x1 for ln in remaining_lines])
                single_line_cap = min(page_margin_x1, max(rect.x1, doc_col_x1) + 120.0)

                if align_key == "center":
                    left_neighbors = [
                        ln
                        for ln in remaining_lines
                        if ln["rect"].x1 <= rect.x0 + 2.0
                        and ln["rect"].y0 < max(rect.y1, rect.y0 + final_size * 1.4)
                        and ln["rect"].y1 > rect.y0 + 1.0
                    ]
                    min_left_x0 = max([page_obj.rect.x0 + 16.0] + [ln["rect"].x1 + 4.0 for ln in left_neighbors])
                    desired_w = min(max_right_x1 - min_left_x0, max(rect.width, max_line_w + 12.0))
                    half_extra = max(0.0, (desired_w - rect.width) / 2.0)
                    target_x0 = max(min_left_x0, rect.x0 - half_extra)
                    target_x1 = min(max_right_x1, rect.x1 + half_extra)
                elif max_line_w + 8.0 <= (single_line_cap - rect.x0):
                    target_x1 = min(max_right_x1, max(rect.x1, rect.x0 + max_line_w + 8.0))
                else:
                    target_x1 = min(
                        max_right_x1,
                        max(rect.x1, min(page_margin_x1, max(doc_col_x1 + 24.0, rect.x0 + 220.0))),
                    )
            target_x1 = max(target_x0 + 20.0, target_x1)

            needed_h = _measure_needed_text_height(
                new_text,
                width=target_x1 - target_x0,
                fontsize=final_size,
                font_name=target_font,
            )

            cutoff_y = rect.y0 + min(max(4.0, rect.height * 0.4), max(4.0, final_size * 0.6))
            # If no independent right-side column exists alongside `rect`, shift entire rows below so tables/columns stay aligned
            if right_neighbors:
                below_lines = [
                    ln
                    for ln in remaining_lines
                    if ln["rect"].y0 >= cutoff_y
                    and ln["rect"].x0 < max_right_x1 + 2.0
                    and ln["rect"].x1 > rect.x0 - 8.0
                ]
            else:
                below_lines = [
                    ln
                    for ln in remaining_lines
                    if ln["rect"].y0 >= cutoff_y
                ]

            if below_lines:
                nearest_below_y0 = min(ln["rect"].y0 for ln in below_lines)
                available_h = (nearest_below_y0 - 4.0) - rect.y0
                if needed_h > available_h:
                    desired_shift = (needed_h - available_h) + 4.0
                    max_below_y1 = max(ln["rect"].y1 for ln in below_lines)
                    possible_shift = max(0.0, (page_obj.rect.y1 - 8.0) - max_below_y1)
                    actual_shift = min(desired_shift, possible_shift)
                    if actual_shift > 1.5 and not any(_is_ocr_glyphless_line(ln) for ln in below_lines):
                        for ln in below_lines:
                            lr = ln["rect"]
                            page_obj.add_redact_annot(
                                fitz.Rect(lr.x0, lr.y0 + 0.5, lr.x1, max(lr.y0 + 2, lr.y1 - 0.5)),
                                fill=(1, 1, 1),
                            )
                        page_obj.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)
                        for ln in below_lines:
                            _reinsert_shifted_line(
                                page_obj,
                                ln,
                                0.0,
                                actual_shift,
                                sibling_lines=below_lines,
                            )
                        safe_y1 = max(rect.y0 + 12.0, nearest_below_y0 + actual_shift - 4.0)
                    else:
                        safe_y1 = max(rect.y0 + 12.0, nearest_below_y0 - 3.0)
                else:
                    safe_y1 = max(rect.y0 + 12.0, nearest_below_y0 - 3.0)
            else:
                safe_y1 = min(
                    page_obj.rect.y1 - 8.0,
                    max(rect.y1 + final_size * 0.5, rect.y0 + needed_h + 4.0),
                )

            insert_rect = fitz.Rect(target_x0, rect.y0, target_x1, safe_y1)
            _insert_text_smart(
                page_obj,
                insert_rect,
                new_text,
                font_name=target_font,
                fontsize=final_size,
                color_hex=color or orig_color,
                align=align,
                allow_expand=False,
            )
        return _save_doc_bytes(doc)


def add_textbox(
    pdf_bytes: bytes,
    page: int,
    box: dict[str, float],
    text: str,
    font: str = "noto-sans",
    size: float = 14.0,
    color: str = "#111827",
    align: str = "left",
) -> bytes:
    """Add a styled textbox onto 1-based `page` with Noto Sans Devanagari fallback for Hindi."""
    if not text or not text.strip():
        raise PdfOperationError("Textbox text must not be empty.")
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        _validate_page_numbers([page], doc.page_count)
        page_obj = doc[page - 1]
        rect = _normalized_box_to_rect(page_obj, box)
        _insert_text_smart(
            page_obj,
            rect,
            text,
            font_name=font,
            fontsize=size,
            color_hex=color,
            align=align,
        )
        return _save_doc_bytes(doc)


def extract_text_by_format(
    pdf_bytes: bytes,
    fmt: str = "plain",
    page: int | None = None,
) -> Any:
    """Extract text in one of: plain, blocks, words, html, json."""
    allowed = {"plain", "blocks", "words", "html", "json"}
    fmt_low = fmt.lower()
    if fmt_low not in allowed:
        raise PdfOperationError(f"Unsupported text format '{fmt}'. Choose from {', '.join(sorted(allowed))}.")

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_nums = (
            _validate_page_numbers([page], doc.page_count)
            if page is not None
            else list(range(1, doc.page_count + 1))
        )

        if fmt_low == "plain":
            return "\n\n".join(doc[p - 1].get_text("text").strip() for p in page_nums).strip()

        if fmt_low == "html":
            parts = [
                f"<!-- Page {p} -->\n{doc[p - 1].get_text('html')}"
                for p in page_nums
            ]
            return "\n".join(parts)

        if fmt_low == "blocks":
            blocks_list: list[dict[str, Any]] = []
            for p in page_nums:
                for b in doc[p - 1].get_text("blocks"):
                    blocks_list.append(
                        {
                            "page": p,
                            "x0": round(b[0], 2),
                            "y0": round(b[1], 2),
                            "x1": round(b[2], 2),
                            "y1": round(b[3], 2),
                            "text": b[4].strip(),
                            "block_no": b[5],
                            "type": b[6],
                        }
                    )
            return blocks_list

        if fmt_low == "words":
            words_list: list[dict[str, Any]] = []
            for p in page_nums:
                for w in doc[p - 1].get_text("words"):
                    words_list.append(
                        {
                            "page": p,
                            "x0": round(w[0], 2),
                            "y0": round(w[1], 2),
                            "x1": round(w[2], 2),
                            "y1": round(w[3], 2),
                            "word": w[4],
                            "block_no": w[5],
                            "line_no": w[6],
                            "word_no": w[7],
                        }
                    )
            return words_list

        # json
        pages_json: list[dict[str, Any]] = []
        for p in page_nums:
            d = doc[p - 1].get_text("dict")
            pages_json.append(
                {
                    "page": p,
                    "width": d.get("width"),
                    "height": d.get("height"),
                    "blocks": d.get("blocks", []),
                }
            )
        return {"pages": pages_json}


def extract_tables(pdf_bytes: bytes, page: int | None = None) -> list[dict[str, Any]]:
    """Detect structured tables using PyMuPDF `find_tables()`."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_nums = (
            _validate_page_numbers([page], doc.page_count)
            if page is not None
            else list(range(1, doc.page_count + 1))
        )
        tables_out: list[dict[str, Any]] = []
        for p in page_nums:
            finder = doc[p - 1].find_tables()
            for idx, tbl in enumerate(finder.tables, start=1):
                rows = [
                    [cell if cell is not None else "" for cell in row]
                    for row in tbl.extract()
                ]
                tables_out.append(
                    {
                        "page": p,
                        "table_index": idx,
                        "rows": rows,
                    }
                )
        return tables_out


def export_tables_csv(pdf_bytes: bytes, page: int | None = None) -> bytes:
    """Export detected tables to UTF-8 CSV bytes."""
    tables = extract_tables(pdf_bytes, page=page)
    if not tables:
        raise PdfOperationError("No tables were detected in this document.", code="NO_TABLES")
    buf = io.StringIO()
    writer = csv.writer(buf)
    for i, tbl in enumerate(tables):
        if i > 0:
            writer.writerow([])
        if len(tables) > 1:
            writer.writerow([f"# Page {tbl['page']} - Table {tbl['table_index']}"])
        for row in tbl["rows"]:
            writer.writerow(row)
    return buf.getvalue().encode("utf-8")


def export_tables_xlsx(pdf_bytes: bytes, page: int | None = None) -> bytes:
    """Export detected tables to an Excel .xlsx workbook."""
    tables = extract_tables(pdf_bytes, page=page)
    if not tables:
        raise PdfOperationError("No tables were detected in this document.", code="NO_TABLES")
    wb = openpyxl.Workbook()
    default_sheet = wb.active
    for idx, tbl in enumerate(tables):
        sheet_title = f"P{tbl['page']}_Table{tbl['table_index']}"[:31]
        ws = default_sheet if idx == 0 else wb.create_sheet(title=sheet_title)
        ws.title = sheet_title
        for row in tbl["rows"]:
            ws.append(row)
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def validate_image_asset(data: bytes, filename: str | None, max_bytes: int) -> tuple[bytes, str]:
    """Validate an uploaded image asset using Pillow before storing."""
    if not data:
        raise PdfValidationError("Uploaded image is empty.", code="EMPTY_FILE")
    if len(data) > max_bytes:
        limit_mb = max_bytes // (1024 * 1024)
        raise PdfValidationError(
            f"Image exceeds maximum allowed size of {limit_mb} MB.",
            code="FILE_TOO_LARGE",
        )
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
            fmt = (img.format or "").lower()
    except Exception as exc:
        raise PdfValidationError("Uploaded file is not a valid image.", code="INVALID_IMAGE") from exc

    ext = Path(filename or "").suffix.lower().lstrip(".") or fmt or "png"
    if ext == "jpeg":
        ext = "jpg"
    return data, ext


def insert_image_on_page(
    pdf_bytes: bytes,
    page: int,
    image_bytes: bytes,
    box: dict[str, float],
) -> bytes:
    """Insert an image onto 1-based `page` inside normalized `box`."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        _validate_page_numbers([page], doc.page_count)
        page_obj = doc[page - 1]
        rect = _normalized_box_to_rect(page_obj, box)
        page_obj.insert_image(rect, stream=image_bytes, keep_proportion=False)
        return _save_doc_bytes(doc)


def list_images(pdf_bytes: bytes, page: int | None = None) -> list[dict[str, Any]]:
    """List embedded images with xref, dimensions, and normalized bbox."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_nums = (
            _validate_page_numbers([page], doc.page_count)
            if page is not None
            else list(range(1, doc.page_count + 1))
        )
        results: list[dict[str, Any]] = []
        for pno in page_nums:
            page_obj = doc[pno - 1]
            infos = page_obj.get_image_info(xrefs=True)
            for idx, info in enumerate(infos, start=1):
                xref = int(info.get("xref") or 0)
                w = int(info.get("width") or 0)
                h = int(info.get("height") or 0)
                # PyMuPDF delete_image() replaces removed images with a 1x1 masked dummy
                if xref <= 0 or (w <= 1 and h <= 1):
                    continue
                bbox = fitz.Rect(info["bbox"])
                results.append(
                    {
                        "page": pno,
                        "index": idx,
                        "xref": xref,
                        "width": w,
                        "height": h,
                        "bbox": _rect_to_normalized_box(page_obj, bbox),
                    }
                )
        return results


def get_image_preview(pdf_bytes: bytes, xref: int) -> tuple[bytes, str]:
    """Extract raw image bytes and extension for a given `xref`."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        try:
            extracted = doc.extract_image(xref)
        except Exception as exc:
            raise PdfOperationError(f"Image xref {xref} could not be extracted.") from exc
        if not extracted or not extracted.get("image"):
            raise PdfOperationError(f"Image xref {xref} not found.")
        ext = str(extracted.get("ext") or "png").lower()
        return bytes(extracted["image"]), ext


def replace_image_by_xref(
    pdf_bytes: bytes,
    page: int,
    xref: int,
    image_bytes: bytes,
) -> bytes:
    """Replace an embedded image identified by `xref` on `page`."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        _validate_page_numbers([page], doc.page_count)
        page_obj = doc[page - 1]
        page_xrefs = {int(item[0]) for item in page_obj.get_images(full=True)}
        if xref not in page_xrefs:
            raise PdfOperationError(f"Image xref {xref} does not exist on page {page}.")
        page_obj.replace_image(xref, stream=image_bytes)
        return _save_doc_bytes(doc)


def delete_image_by_xref(pdf_bytes: bytes, page: int, xref: int) -> bytes:
    """Delete an embedded image identified by `xref` from `page`."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        _validate_page_numbers([page], doc.page_count)
        page_obj = doc[page - 1]
        page_xrefs = {int(item[0]) for item in page_obj.get_images(full=True)}
        if xref not in page_xrefs:
            raise PdfOperationError(f"Image xref {xref} does not exist on page {page}.")
        page_obj.delete_image(xref)
        return _save_doc_bytes(doc)


def extract_all_images_zip(pdf_bytes: bytes) -> tuple[bytes, int]:
    """Extract all embedded images across the PDF into a ZIP archive."""
    import zipfile

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        seen_xrefs: set[int] = set()
        buf = io.BytesIO()
        count = 0
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for pno in range(1, doc.page_count + 1):
                for info in doc[pno - 1].get_image_info(xrefs=True):
                    xref = int(info.get("xref") or 0)
                    w = int(info.get("width") or 0)
                    h = int(info.get("height") or 0)
                    if xref <= 0 or (w <= 1 and h <= 1) or xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)
                    extracted = doc.extract_image(xref)
                    if not extracted or not extracted.get("image"):
                        continue
                    ext = str(extracted.get("ext") or "png").lower()
                    count += 1
                    zf.writestr(f"page{pno}_img{count}_xref{xref}.{ext}", extracted["image"])

        if count == 0:
            raise PdfOperationError("No embedded images were found in this PDF.", code="NO_IMAGES")
        return buf.getvalue(), count


def export_pages_as_images(
    pdf_bytes: bytes,
    fmt: str = "png",
    dpi: int = 150,
    grayscale: bool = False,
    pages: list[int] | None = None,
) -> tuple[bytes, str, str]:
    """Render PDF pages to PNG or JPG (single image if 1 page, ZIP archive if multiple)."""
    import zipfile

    fmt_low = fmt.lower()
    if fmt_low == "jpeg":
        fmt_low = "jpg"
    if fmt_low not in {"png", "jpg"}:
        raise PdfOperationError("Export format must be 'png' or 'jpg'.")
    if dpi < 36 or dpi > 600:
        raise PdfOperationError("DPI must be between 36 and 600.")

    colorspace = fitz.csGRAY if grayscale else fitz.csRGB
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        target_pages = (
            _validate_page_numbers(pages, doc.page_count)
            if pages
            else list(range(1, doc.page_count + 1))
        )

        rendered: list[tuple[int, bytes]] = []
        scale = dpi / 72.0
        for pno in target_pages:
            page_obj = doc[pno - 1]
            est_pixels = (page_obj.rect.width * scale) * (page_obj.rect.height * scale)
            if est_pixels > MAX_RENDER_PIXELS:
                raise PdfOperationError(
                    f"Page {pno} render pixel budget exceeds safety cap ({MAX_RENDER_PIXELS} pixels). Lower DPI.",
                    code="RENDER_BOMB_BLOCKED",
                )
            pix = page_obj.get_pixmap(dpi=dpi, colorspace=colorspace, alpha=False)
            if fmt_low == "png":
                img_bytes = pix.tobytes("png")
            else:
                img_bytes = pix.tobytes("jpeg", jpg_quality=92)
            rendered.append((pno, img_bytes))

        if len(rendered) == 1:
            pno, payload = rendered[0]
            media = "image/png" if fmt_low == "png" else "image/jpeg"
            return payload, media, f"page-{pno}.{fmt_low}"

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for pno, payload in rendered:
                zf.writestr(f"page-{pno}.{fmt_low}", payload)
        return buf.getvalue(), "application/zip", f"pages-{fmt_low}.zip"


# ---------------------------------------------------------------------------
# Phase 3: Annotations, Watermarks, Pages Extras, Forms, Links & Bookmarks
# ---------------------------------------------------------------------------


def count_form_fields(pdf_bytes: bytes) -> int:
    """Count total AcroForm widgets across all pages without retaining field values."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        total = 0
        for page in doc:
            widgets = page.widgets()
            if widgets:
                total += sum(1 for _ in widgets)
        return total


_STAMP_MAP = {
    "Approved": fitz.STAMP_Approved,
    "AsIs": fitz.STAMP_AsIs,
    "Confidential": fitz.STAMP_Confidential,
    "Departmental": fitz.STAMP_Departmental,
    "Draft": fitz.STAMP_Draft,
    "Experimental": fitz.STAMP_Experimental,
    "Expired": fitz.STAMP_Expired,
    "Final": fitz.STAMP_Final,
    "ForComment": fitz.STAMP_ForComment,
    "ForPublicRelease": fitz.STAMP_ForPublicRelease,
    "NotApproved": fitz.STAMP_NotApproved,
    "NotForPublicRelease": fitz.STAMP_NotForPublicRelease,
    "Sold": fitz.STAMP_Sold,
    "TopSecret": fitz.STAMP_TopSecret,
}

_ANNOT_TYPE_NORMALIZE = {
    "Text": "sticky_note",
    "FreeText": "freetext",
    "Line": "line",
    "Square": "rectangle",
    "Circle": "circle",
    "Polygon": "polygon",
    "PolyLine": "polyline",
    "Highlight": "highlight",
    "Underline": "underline",
    "Squiggly": "squiggly",
    "StrikeOut": "strikeout",
    "Stamp": "stamp",
    "Caret": "caret",
    "Ink": "ink",
    "FileAttachment": "file_attachment",
}


def _rgb_seq_to_hex(seq: Any) -> str:
    if not seq or not isinstance(seq, (list, tuple)) or len(seq) < 3:
        return "#f59e0b"
    r = int(round(max(0.0, min(1.0, float(seq[0]))) * 255))
    g = int(round(max(0.0, min(1.0, float(seq[1]))) * 255))
    b = int(round(max(0.0, min(1.0, float(seq[2]))) * 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def list_annotations(pdf_bytes: bytes, page: int | None = None) -> list[dict[str, Any]]:
    """List annotations across the document or on a single 1-based page."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_nums = (
            _validate_page_numbers([page], doc.page_count)
            if page is not None
            else list(range(1, doc.page_count + 1))
        )
        items: list[dict[str, Any]] = []
        for pno in page_nums:
            page_obj = doc[pno - 1]
            annots = page_obj.annots()
            if not annots:
                continue
            for annot in annots:
                t_info = annot.type
                raw_type = t_info[1] if isinstance(t_info, (list, tuple)) and len(t_info) > 1 else "Unknown"
                if raw_type == "Widget":
                    continue
                colors = annot.colors or {}
                stroke = colors.get("stroke") or colors.get("fill")
                info = annot.info or {}
                items.append(
                    {
                        "xref": int(annot.xref),
                        "page": pno,
                        "type": _ANNOT_TYPE_NORMALIZE.get(raw_type, raw_type.lower()),
                        "raw_type": raw_type,
                        "content": str(info.get("content") or ""),
                        "rect": _rect_to_normalized_box(page_obj, annot.rect),
                        "color": _rgb_seq_to_hex(stroke),
                        "opacity": round(float(annot.opacity if annot.opacity >= 0 else 1.0), 2),
                    }
                )
        return items


def _norm_point(page: fitz.Page, pt: list[float] | tuple[float, float]) -> tuple[float, float]:
    vis = page.rect
    return (
        vis.x0 + max(0.0, min(1.0, float(pt[0]))) * vis.width,
        vis.y0 + max(0.0, min(1.0, float(pt[1]))) * vis.height,
    )


def add_annotation(
    pdf_bytes: bytes,
    page: int,
    annot_type: str,
    *,
    box: dict[str, float] | None = None,
    search_text: str | None = None,
    content: str = "",
    color: str = "#f59e0b",
    fill_color: str | None = None,
    opacity: float = 0.85,
    points: list[list[float]] | None = None,
    strokes: list[list[list[float]]] | None = None,
    stamp_name: str = "Approved",
    font_size: float = 12.0,
    attachment_bytes: bytes | None = None,
    attachment_name: str | None = None,
) -> bytes:
    """Add any of the supported Phase 3 PDF annotations on 1-based `page`."""
    kind = annot_type.lower().strip()
    opac = max(0.05, min(1.0, float(opacity)))
    rgb = _hex_to_rgb(color)
    fill_rgb = _hex_to_rgb(fill_color) if fill_color else None

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        _validate_page_numbers([page], doc.page_count)
        page_obj = doc[page - 1]
        default_box = box or {"x": 0.15, "y": 0.2, "width": 0.35, "height": 0.08}
        rect = _normalized_box_to_rect(page_obj, default_box)

        annot: fitz.Annot | None = None

        if kind in {"highlight", "underline", "squiggly", "strikeout"}:
            target_quads: Any = rect
            if search_text and search_text.strip():
                found = page_obj.search_for(search_text.strip(), quads=True)
                if not found:
                    raise PdfOperationError(
                        f"Text '{search_text}' was not found on page {page}.",
                        code="NO_MATCHES",
                    )
                target_quads = found

            if kind == "highlight":
                annot = page_obj.add_highlight_annot(target_quads)
            elif kind == "underline":
                annot = page_obj.add_underline_annot(target_quads)
            elif kind == "squiggly":
                annot = page_obj.add_squiggly_annot(target_quads)
            else:
                annot = page_obj.add_strikeout_annot(target_quads)
            annot.set_colors(stroke=rgb)
            annot.set_opacity(opac)
            if content:
                annot.set_info(content=content)
            annot.update()

        elif kind == "sticky_note":
            annot = page_obj.add_text_annot((rect.x0, rect.y0), content or "Note")
            annot.set_colors(stroke=rgb)
            annot.set_opacity(opac)
            annot.update()

        elif kind == "freetext":
            annot = page_obj.add_freetext_annot(
                rect,
                content or "Note",
                fontsize=max(6.0, min(72.0, float(font_size))),
                text_color=rgb,
                fill_color=fill_rgb or (1.0, 0.99, 0.92),
                opacity=opac,
            )

        elif kind == "stamp":
            stamp_id = _STAMP_MAP.get(stamp_name, fitz.STAMP_Approved)
            annot = page_obj.add_stamp_annot(rect, stamp=stamp_id)
            annot.set_opacity(opac)
            if content:
                annot.set_info(content=content)
            annot.update()

        elif kind == "caret":
            annot = page_obj.add_caret_annot((rect.x0, rect.y0))
            annot.set_colors(stroke=rgb)
            annot.set_opacity(opac)
            if content:
                annot.set_info(content=content)
            annot.update()

        elif kind in {"line", "arrow"}:
            if points and len(points) >= 2:
                p1 = _norm_point(page_obj, points[0])
                p2 = _norm_point(page_obj, points[1])
            else:
                p1 = (rect.x0, rect.y0 + rect.height / 2)
                p2 = (rect.x1, rect.y0 + rect.height / 2)
            annot = page_obj.add_line_annot(p1, p2)
            if kind == "arrow":
                annot.set_line_ends(fitz.PDF_ANNOT_LE_NONE, fitz.PDF_ANNOT_LE_CLOSED_ARROW)
            annot.set_colors(stroke=rgb)
            annot.set_border(width=2.0)
            annot.set_opacity(opac)
            if content:
                annot.set_info(content=content)
            annot.update()

        elif kind == "rectangle":
            annot = page_obj.add_rect_annot(rect)
            annot.set_colors(stroke=rgb, fill=fill_rgb)
            annot.set_border(width=2.0)
            annot.set_opacity(opac)
            if content:
                annot.set_info(content=content)
            annot.update()

        elif kind == "circle":
            annot = page_obj.add_circle_annot(rect)
            annot.set_colors(stroke=rgb, fill=fill_rgb)
            annot.set_border(width=2.0)
            annot.set_opacity(opac)
            if content:
                annot.set_info(content=content)
            annot.update()

        elif kind in {"polygon", "polyline"}:
            if points and len(points) >= 3:
                pts = [_norm_point(page_obj, pt) for pt in points]
            elif kind == "polygon":
                cx = rect.x0 + rect.width / 2
                cy = rect.y0 + rect.height / 2
                pts = [(cx, rect.y0), (rect.x1, cy), (cx, rect.y1), (rect.x0, cy)]
            else:
                pts = [
                    (rect.x0, rect.y1),
                    (rect.x0 + rect.width * 0.35, rect.y0),
                    (rect.x0 + rect.width * 0.7, rect.y1),
                    (rect.x1, rect.y0),
                ]
            annot = (
                page_obj.add_polygon_annot(pts)
                if kind == "polygon"
                else page_obj.add_polyline_annot(pts)
            )
            annot.set_colors(stroke=rgb, fill=fill_rgb if kind == "polygon" else None)
            annot.set_border(width=2.0)
            annot.set_opacity(opac)
            if content:
                annot.set_info(content=content)
            annot.update()

        elif kind == "ink":
            if strokes and len(strokes) > 0:
                handwriting = [
                    [_norm_point(page_obj, pt) for pt in stroke]
                    for stroke in strokes
                    if len(stroke) >= 2
                ]
            else:
                handwriting = [
                    [
                        (rect.x0, rect.y1),
                        (rect.x0 + rect.width * 0.3, rect.y0),
                        (rect.x0 + rect.width * 0.65, rect.y1),
                        (rect.x1, rect.y0),
                    ]
                ]
            if not handwriting:
                raise PdfOperationError("Ink annotation requires at least one stroke with 2+ points.")
            annot = page_obj.add_ink_annot(handwriting)
            annot.set_colors(stroke=rgb)
            annot.set_border(width=2.5)
            annot.set_opacity(opac)
            if content:
                annot.set_info(content=content)
            annot.update()

        elif kind == "file_attachment":
            if not attachment_bytes:
                raise PdfOperationError("Attachment file bytes are required for file_attachment.")
            fname = attachment_name or "attachment.bin"
            annot = page_obj.add_file_annot(
                (rect.x0, rect.y0),
                attachment_bytes,
                fname,
                desc=content or fname,
            )
            annot.set_opacity(opac)
            annot.update()

        else:
            raise PdfOperationError(f"Unsupported annotation type '{annot_type}'.")

        return _save_doc_bytes(doc)


def _find_annot_by_xref(page_obj: fitz.Page, xref: int) -> fitz.Annot:
    for annot in page_obj.annots() or []:
        if int(annot.xref) == xref:
            return annot
    raise PdfOperationError(f"Annotation xref {xref} not found on page {page_obj.number + 1}.")


def update_annotation(
    pdf_bytes: bytes,
    page: int,
    xref: int,
    *,
    content: str | None = None,
    color: str | None = None,
    opacity: float | None = None,
) -> bytes:
    """Update content, color, or opacity on an existing annotation."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        _validate_page_numbers([page], doc.page_count)
        page_obj = doc[page - 1]
        annot = _find_annot_by_xref(page_obj, xref)
        if content is not None:
            annot.set_info(content=content)
        if color is not None:
            annot.set_colors(stroke=_hex_to_rgb(color))
        if opacity is not None:
            annot.set_opacity(max(0.05, min(1.0, float(opacity))))
        annot.update()
        return _save_doc_bytes(doc)


def delete_annotation(pdf_bytes: bytes, page: int, xref: int) -> bytes:
    """Delete an annotation identified by `xref` from 1-based `page`."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        _validate_page_numbers([page], doc.page_count)
        page_obj = doc[page - 1]
        annot = _find_annot_by_xref(page_obj, xref)
        page_obj.delete_annot(annot)
        return _save_doc_bytes(doc)


def add_text_watermark(
    pdf_bytes: bytes,
    text: str,
    *,
    font_size: float = 44.0,
    color: str = "#64748b",
    opacity: float = 0.25,
    angle: float = 45.0,
    pages: list[int] | None = None,
) -> bytes:
    """Stamp a rotated semi-transparent text watermark across pages."""
    if not text or not text.strip():
        raise PdfOperationError("Watermark text must not be empty.")
    rgb = _hex_to_rgb(color)
    opac = max(0.05, min(1.0, float(opacity)))
    size = max(10.0, min(144.0, float(font_size)))
    font_obj = _load_font_obj("noto-sans-devanagari" if _contains_devanagari(text) else "noto-sans-bold")

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        targets = _validate_page_numbers(pages, doc.page_count) if pages else list(range(1, doc.page_count + 1))
        for pno in targets:
            page_obj = doc[pno - 1]
            vis = page_obj.rect
            cx = vis.x0 + vis.width / 2.0
            cy = vis.y0 + vis.height / 2.0
            text_w = font_obj.text_length(text.strip(), fontsize=size)
            tw = fitz.TextWriter(vis)
            tw.append((cx - text_w / 2.0, cy + size * 0.35), text.strip(), font=font_obj, fontsize=size)
            tw.write_text(
                page_obj,
                color=rgb,
                opacity=opac,
                morph=(fitz.Point(cx, cy), fitz.Matrix(angle)),
            )
        return _save_doc_bytes(doc)


def add_image_watermark(
    pdf_bytes: bytes,
    image_bytes: bytes,
    *,
    opacity: float = 0.25,
    scale: float = 0.45,
    pages: list[int] | None = None,
) -> bytes:
    """Stamp a semi-transparent centered image watermark across pages."""
    opac = max(0.05, min(1.0, float(opacity)))
    sc = max(0.1, min(0.95, float(scale)))

    with Image.open(io.BytesIO(image_bytes)) as img:
        rgba = img.convert("RGBA")
        alpha = rgba.getchannel("A").point(lambda a: int(round(a * opac)))
        rgba.putalpha(alpha)
        img_w, img_h = rgba.size
        buf = io.BytesIO()
        rgba.save(buf, format="PNG")
        wm_png = buf.getvalue()

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        targets = _validate_page_numbers(pages, doc.page_count) if pages else list(range(1, doc.page_count + 1))
        for pno in targets:
            page_obj = doc[pno - 1]
            vis = page_obj.rect
            target_w = vis.width * sc
            aspect = img_h / max(1, img_w)
            target_h = min(vis.height * sc, target_w * aspect)
            cx = vis.x0 + vis.width / 2.0
            cy = vis.y0 + vis.height / 2.0
            rect = fitz.Rect(
                cx - target_w / 2.0,
                cy - target_h / 2.0,
                cx + target_w / 2.0,
                cy + target_h / 2.0,
            )
            page_obj.insert_image(rect, stream=wm_png, keep_proportion=True)
        return _save_doc_bytes(doc)


def _place_margin_stamp(
    page_obj: fitz.Page,
    text: str,
    position: str,
    fontsize: float,
    color_hex: str,
) -> None:
    if not text:
        return
    vis = page_obj.rect
    margin_x = 32.0
    margin_y = 18.0
    box_h = max(24.0, fontsize * 1.8)
    is_top = position.startswith("top")
    y0 = vis.y0 + margin_y if is_top else max(vis.y0, vis.y1 - margin_y - box_h)
    y1 = y0 + box_h

    if position.endswith("left"):
        align = "left"
    elif position.endswith("right"):
        align = "right"
    else:
        align = "center"

    rect = fitz.Rect(vis.x0 + margin_x, y0, max(vis.x0 + margin_x + 40, vis.x1 - margin_x), y1)
    _insert_text_smart(page_obj, rect, text, fontsize=fontsize, color_hex=color_hex, align=align)


def add_page_numbers(
    pdf_bytes: bytes,
    *,
    position: str = "bottom-center",
    fmt: str = "Page {n} of {total}",
    start_number: int = 1,
    font_size: float = 10.0,
    color: str = "#334155",
    pages: list[int] | None = None,
) -> bytes:
    """Stamp formatted page numbers across selected or all pages."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        total = doc.page_count
        targets = _validate_page_numbers(pages, total) if pages else list(range(1, total + 1))
        for idx, pno in enumerate(targets):
            n_val = start_number + idx
            label = fmt.replace("{n}", str(n_val)).replace("{total}", str(total))
            _place_margin_stamp(doc[pno - 1], label, position, font_size, color)
        return _save_doc_bytes(doc)


def add_header_footer(
    pdf_bytes: bytes,
    *,
    header_left: str = "",
    header_center: str = "",
    header_right: str = "",
    footer_left: str = "",
    footer_center: str = "",
    footer_right: str = "",
    font_size: float = 10.0,
    color: str = "#334155",
    pages: list[int] | None = None,
) -> bytes:
    """Add header and/or footer text across left, center, and right slots."""
    slots = [
        ("top-left", header_left),
        ("top-center", header_center),
        ("top-right", header_right),
        ("bottom-left", footer_left),
        ("bottom-center", footer_center),
        ("bottom-right", footer_right),
    ]
    if not any(v.strip() for _, v in slots):
        raise PdfOperationError("Provide at least one header or footer text field.")

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        total = doc.page_count
        targets = _validate_page_numbers(pages, total) if pages else list(range(1, total + 1))
        for pno in targets:
            page_obj = doc[pno - 1]
            for pos, raw_val in slots:
                txt = raw_val.strip()
                if not txt:
                    continue
                rendered = txt.replace("{page}", str(pno)).replace("{total}", str(total))
                _place_margin_stamp(page_obj, rendered, pos, font_size, color)
        return _save_doc_bytes(doc)


def add_bates_stamp(
    pdf_bytes: bytes,
    *,
    prefix: str = "DOC-",
    start_number: int = 1,
    digits: int = 6,
    position: str = "bottom-right",
    font_size: float = 10.0,
    color: str = "#1e293b",
    pages: list[int] | None = None,
) -> bytes:
    """Stamp sequential Bates numbers (e.g. DOC-000001) onto pages."""
    pad = max(1, min(12, int(digits)))
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        targets = _validate_page_numbers(pages, doc.page_count) if pages else list(range(1, doc.page_count + 1))
        for idx, pno in enumerate(targets):
            num = start_number + idx
            code = f"{prefix}{num:0{pad}d}"
            _place_margin_stamp(doc[pno - 1], code, position, font_size, color)
        return _save_doc_bytes(doc)


def get_page_labels(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Return page label definitions with 1-based `start_page`."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        raw = doc.get_page_labels() or []
        return [
            {
                "start_page": int(item.get("startpage", 0)) + 1,
                "style": str(item.get("style", "D")),
                "prefix": str(item.get("prefix", "")),
                "first_num": int(item.get("firstpagenum", 1)),
            }
            for item in raw
        ]


def set_page_labels(pdf_bytes: bytes, labels: list[dict[str, Any]]) -> bytes:
    """Set PDF page numbering labels (Arabic, Roman, Alpha, custom prefix)."""
    allowed_styles = {"D", "r", "R", "a", "A", ""}
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        converted: list[dict[str, Any]] = []
        for entry in labels:
            start_page = int(entry.get("start_page", 1))
            if start_page < 1 or start_page > doc.page_count:
                raise PdfOperationError(f"Page label start_page {start_page} out of range.")
            style = str(entry.get("style", "D"))
            if style not in allowed_styles:
                raise PdfOperationError(f"Unsupported page label style '{style}'.")
            converted.append(
                {
                    "startpage": start_page - 1,
                    "style": style,
                    "prefix": str(entry.get("prefix", "")),
                    "firstpagenum": max(1, int(entry.get("first_num", 1))),
                }
            )
        doc.set_page_labels(converted)
        return _save_doc_bytes(doc)


def apply_nup_layout(
    pdf_bytes: bytes,
    *,
    cols: int = 2,
    rows: int = 1,
    landscape: bool = True,
) -> bytes:
    """Arrange multiple source pages per output sheet (N-up layout)."""
    if cols < 1 or cols > 4 or rows < 1 or rows > 4 or (cols * rows) < 2:
        raise PdfOperationError("N-up grid must have cols and rows between 1..4 and at least 2 cells.")

    sheet_w, sheet_h = (842.0, 595.0) if landscape else (595.0, 842.0)
    margin = 18.0
    gap = 10.0
    cell_w = (sheet_w - 2 * margin - (cols - 1) * gap) / cols
    cell_h = (sheet_h - 2 * margin - (rows - 1) * gap) / rows
    per_sheet = cols * rows

    with fitz.open(stream=pdf_bytes, filetype="pdf") as src:
        with fitz.open() as out:
            for start_idx in range(0, src.page_count, per_sheet):
                sheet = out.new_page(width=sheet_w, height=sheet_h)
                for slot in range(per_sheet):
                    src_idx = start_idx + slot
                    if src_idx >= src.page_count:
                        break
                    r = slot // cols
                    c = slot % cols
                    x0 = margin + c * (cell_w + gap)
                    y0 = margin + r * (cell_h + gap)
                    cell_rect = fitz.Rect(x0, y0, x0 + cell_w, y0 + cell_h)
                    sheet.show_pdf_page(cell_rect, src, src_idx)
            return _save_doc_bytes(out)


def _widget_type_key(widget: fitz.Widget) -> str:
    ft = widget.field_type
    if ft == fitz.PDF_WIDGET_TYPE_TEXT:
        return "text"
    if ft == fitz.PDF_WIDGET_TYPE_CHECKBOX:
        return "checkbox"
    if ft == fitz.PDF_WIDGET_TYPE_RADIOBUTTON:
        return "radio"
    if ft == fitz.PDF_WIDGET_TYPE_COMBOBOX:
        return "combobox"
    if ft == fitz.PDF_WIDGET_TYPE_LISTBOX:
        return "listbox"
    if ft == fitz.PDF_WIDGET_TYPE_BUTTON:
        return "button"
    return "unknown"


def list_form_fields(pdf_bytes: bytes, page: int | None = None) -> list[dict[str, Any]]:
    """Inspect all AcroForm widgets with current values, options, and normalized bounds."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_nums = (
            _validate_page_numbers([page], doc.page_count)
            if page is not None
            else list(range(1, doc.page_count + 1))
        )
        fields: list[dict[str, Any]] = []
        for pno in page_nums:
            page_obj = doc[pno - 1]
            for w in page_obj.widgets() or []:
                ftype = _widget_type_key(w)
                val = w.field_value
                if ftype in ("checkbox", "radio"):
                    checked = bool(val) and str(val).lower() != "off"
                    norm_val: Any = checked
                else:
                    norm_val = "" if val is None else str(val)
                fields.append(
                    {
                        "page": pno,
                        "xref": int(w.xref),
                        "field_name": str(w.field_name or f"field_{w.xref}"),
                        "field_type": ftype,
                        "value": norm_val,
                        "options": list(w.choice_values or []),
                        "rect": _rect_to_normalized_box(page_obj, w.rect),
                        "read_only": bool(w.field_flags & fitz.PDF_FIELD_IS_READ_ONLY),
                        "on_state": str(w.on_state() or "Yes") if ftype in ("checkbox", "radio") else None,
                    }
                )
        return fields


def fill_form_fields(pdf_bytes: bytes, values: dict[str, Any]) -> bytes:
    """Populate AcroForm widgets keyed by `field_name` (or `page:xref`)."""
    if not isinstance(values, dict) or not values:
        raise PdfOperationError("Provide a non-empty 'values' dictionary.")

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        updated_any = False
        for page_obj in doc:
            for w in page_obj.widgets() or []:
                key_name = str(w.field_name or "")
                key_ref = f"{page_obj.number + 1}:{w.xref}"
                if key_ref in values:
                    new_val = values[key_ref]
                elif key_name in values:
                    new_val = values[key_name]
                else:
                    continue

                ftype = _widget_type_key(w)
                if ftype in ("checkbox", "radio"):
                    is_on = (
                        new_val is True
                        or (isinstance(new_val, str) and new_val.lower() not in ("false", "off", "0", ""))
                    )
                    w.field_value = (w.on_state() or "Yes") if is_on else "Off"
                else:
                    w.field_value = "" if new_val is None else str(new_val)
                w.update()
                updated_any = True

        if not updated_any:
            raise PdfOperationError("No matching form fields were found to update.")
        return _save_doc_bytes(doc)


def add_form_field(
    pdf_bytes: bytes,
    page: int,
    *,
    field_name: str,
    field_type: str,
    box: dict[str, float],
    options: list[str] | None = None,
    default_value: str = "",
) -> bytes:
    """Create a new AcroForm widget (text, checkbox, radio, combobox, listbox) on `page`."""
    if not field_name or not field_name.strip():
        raise PdfOperationError("Field name must not be empty.")
    type_map = {
        "text": fitz.PDF_WIDGET_TYPE_TEXT,
        "checkbox": fitz.PDF_WIDGET_TYPE_CHECKBOX,
        "radio": fitz.PDF_WIDGET_TYPE_RADIOBUTTON,
        "combobox": fitz.PDF_WIDGET_TYPE_COMBOBOX,
        "dropdown": fitz.PDF_WIDGET_TYPE_COMBOBOX,
        "listbox": fitz.PDF_WIDGET_TYPE_LISTBOX,
    }
    ft_key = field_type.lower().strip()
    if ft_key not in type_map:
        raise PdfOperationError(f"Unsupported form field type '{field_type}'.")

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        _validate_page_numbers([page], doc.page_count)
        page_obj = doc[page - 1]
        rect = _normalized_box_to_rect(page_obj, box)

        w = fitz.Widget()
        w.field_name = field_name.strip()
        w.field_type = type_map[ft_key]
        w.rect = rect
        w.border_color = (0.25, 0.35, 0.55)
        w.border_width = 1.0
        w.fill_color = (0.97, 0.98, 1.0)

        if ft_key in ("combobox", "dropdown", "listbox"):
            clean_opts = [o.strip() for o in (options or ["Option 1", "Option 2"]) if o.strip()]
            if not clean_opts:
                clean_opts = ["Option 1", "Option 2"]
            w.choice_values = clean_opts
            w.field_value = default_value if default_value in clean_opts else clean_opts[0]
        elif ft_key == "radio":
            w.field_value = "Off"
        elif ft_key == "checkbox":
            w.field_value = "Yes" if default_value.lower() in ("true", "yes", "1") else "Off"
        else:
            w.field_value = default_value

        page_obj.add_widget(w)
        return _save_doc_bytes(doc)


def flatten_forms(pdf_bytes: bytes) -> bytes:
    """Flatten all AcroForm fields permanently into static page content."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        doc.bake(annots=False, widgets=True)
        return _save_doc_bytes(doc)


def list_links(pdf_bytes: bytes, page: int | None = None) -> list[dict[str, Any]]:
    """List URI and internal page-jump links with normalized bounding boxes."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_nums = (
            _validate_page_numbers([page], doc.page_count)
            if page is not None
            else list(range(1, doc.page_count + 1))
        )
        out: list[dict[str, Any]] = []
        for pno in page_nums:
            page_obj = doc[pno - 1]
            for idx, lnk in enumerate(page_obj.get_links()):
                lkind = lnk.get("kind")
                if lkind == fitz.LINK_URI:
                    kind_str = "uri"
                elif lkind == fitz.LINK_GOTO:
                    kind_str = "goto"
                else:
                    kind_str = "other"
                target_page = (int(lnk["page"]) + 1) if "page" in lnk and lnk["page"] is not None else None
                out.append(
                    {
                        "page": pno,
                        "index": idx,
                        "kind": kind_str,
                        "uri": lnk.get("uri") or "",
                        "target_page": target_page,
                        "rect": _rect_to_normalized_box(page_obj, fitz.Rect(lnk["from"])),
                    }
                )
        return out


def add_link(
    pdf_bytes: bytes,
    page: int,
    box: dict[str, float],
    *,
    kind: str = "uri",
    uri: str | None = None,
    target_page: int | None = None,
) -> bytes:
    """Insert a clickable URI or internal page-jump link on 1-based `page`."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        _validate_page_numbers([page], doc.page_count)
        page_obj = doc[page - 1]
        rect = _normalized_box_to_rect(page_obj, box)
        link_dict: dict[str, Any] = {"from": rect}
        if kind == "uri":
            if not uri or not uri.strip():
                raise PdfOperationError("URI must not be empty for URL links.")
            link_dict["kind"] = fitz.LINK_URI
            link_dict["uri"] = uri.strip()
        elif kind == "goto":
            if target_page is None or target_page < 1 or target_page > doc.page_count:
                raise PdfOperationError(f"Target page must be between 1 and {doc.page_count}.")
            link_dict["kind"] = fitz.LINK_GOTO
            link_dict["page"] = target_page - 1
        else:
            raise PdfOperationError("Link kind must be 'uri' or 'goto'.")

        page_obj.insert_link(link_dict)
        return _save_doc_bytes(doc)


def update_link(
    pdf_bytes: bytes,
    page: int,
    index: int,
    *,
    kind: str | None = None,
    uri: str | None = None,
    target_page: int | None = None,
    box: dict[str, float] | None = None,
) -> bytes:
    """Update an existing link by 0-based `index` on `page`."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        _validate_page_numbers([page], doc.page_count)
        page_obj = doc[page - 1]
        links = page_obj.get_links()
        if index < 0 or index >= len(links):
            raise PdfOperationError(f"Link index {index} out of range on page {page}.")
        lnk = dict(links[index])
        if box is not None:
            lnk["from"] = _normalized_box_to_rect(page_obj, box)
        target_kind = kind or ("uri" if lnk.get("kind") == fitz.LINK_URI else "goto")
        if target_kind == "uri":
            if not uri or not uri.strip():
                raise PdfOperationError("URI must not be empty for URL links.")
            lnk["kind"] = fitz.LINK_URI
            lnk["uri"] = uri.strip()
            lnk.pop("page", None)
        elif target_kind == "goto":
            tp = target_page if target_page is not None else (int(lnk.get("page", 0)) + 1)
            if tp < 1 or tp > doc.page_count:
                raise PdfOperationError(f"Target page must be between 1 and {doc.page_count}.")
            lnk["kind"] = fitz.LINK_GOTO
            lnk["page"] = tp - 1
            lnk.pop("uri", None)
        else:
            raise PdfOperationError("Link kind must be 'uri' or 'goto'.")
        page_obj.update_link(lnk)
        return _save_doc_bytes(doc)


def delete_link(pdf_bytes: bytes, page: int, index: int) -> bytes:
    """Delete a link by 0-based `index` on 1-based `page`."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        _validate_page_numbers([page], doc.page_count)
        page_obj = doc[page - 1]
        links = page_obj.get_links()
        if index < 0 or index >= len(links):
            raise PdfOperationError(f"Link index {index} out of range on page {page}.")
        page_obj.delete_link(links[index])
        return _save_doc_bytes(doc)


def get_toc_entries(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Return document bookmarks / Table of Contents entries."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        toc = doc.get_toc(simple=True) or []
        return [
            {"level": int(lvl), "title": str(title), "page": int(pg)}
            for lvl, title, pg in toc
        ]


def set_toc_entries(pdf_bytes: bytes, entries: list[dict[str, Any]]) -> bytes:
    """Replace the document bookmarks / Table of Contents."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        toc_rows: list[list[Any]] = []
        for idx, item in enumerate(entries):
            lvl = int(item.get("level", 1))
            if idx == 0 and lvl != 1:
                lvl = 1
            lvl = max(1, min(6, lvl))
            title = str(item.get("title", "")).strip()
            if not title:
                raise PdfOperationError("Bookmark title must not be empty.")
            pg = int(item.get("page", 1))
            if pg < 1 or pg > doc.page_count:
                raise PdfOperationError(f"Bookmark page {pg} out of range (1..{doc.page_count}).")
            toc_rows.append([lvl, title, pg])
        doc.set_toc(toc_rows)
        return _save_doc_bytes(doc)


# ---------------------------------------------------------------------------
# Phase 4: Security, Optimize, and More (Embedded, OCG Layers, Markup, Diff)
# ---------------------------------------------------------------------------


def encrypt_pdf(
    pdf_bytes: bytes,
    *,
    user_pw: str = "",
    owner_pw: str = "",
    allow_print: bool = True,
    allow_copy: bool = True,
    allow_modify: bool = True,
    allow_annotate: bool = True,
) -> bytes:
    """Encrypt a PDF with AES-256 and permission flags."""
    if not user_pw and not owner_pw:
        raise PdfOperationError("Provide a user password or an owner password.")
    perm = int(fitz.PDF_PERM_ACCESSIBILITY)
    if allow_print:
        perm |= int(fitz.PDF_PERM_PRINT)
    if allow_copy:
        perm |= int(fitz.PDF_PERM_COPY)
    if allow_modify:
        perm |= int(fitz.PDF_PERM_MODIFY)
    if allow_annotate:
        perm |= int(fitz.PDF_PERM_ANNOTATE)

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return doc.tobytes(
            garbage=3,
            deflate=True,
            encryption=fitz.PDF_ENCRYPT_AES_256,
            user_pw=user_pw,
            owner_pw=owner_pw or user_pw,
            permissions=perm,
        )


def decrypt_pdf(pdf_bytes: bytes, password: str) -> bytes:
    """Decrypt/unlock a password-protected PDF using `password`."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        if doc.is_encrypted:
            auth = doc.authenticate(password or "")
            if auth == 0:
                raise PdfOperationError("Incorrect password for this PDF.", code="WRONG_PASSWORD")
        return doc.tobytes(garbage=3, deflate=True, encryption=fitz.PDF_ENCRYPT_NONE)


_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "aadhaar": re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"),
    "pan": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"(?:\+?\d{1,3}[\s-]?)?\b[6-9]\d{9}\b"),
    "card": re.compile(r"\b(?:\d{4}[\s-]?){3}\d{4}\b"),
}


def _mask_pii_preview(val: str) -> str:
    s = val.strip()
    if "@" in s:
        user, dom = s.split("@", 1)
        return f"{user[:1]}***@{dom}"
    if len(s) <= 4:
        return "*" * len(s)
    return f"{'*' * max(2, len(s) - 4)}{s[-4:]}"


def detect_sensitive_pii(
    pdf_bytes: bytes,
    *,
    categories: list[str] | None = None,
    pages: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Auto-detect Aadhaar, PAN, Email, Phone, and Card numbers with normalized bounding boxes."""
    cats = [c.strip().lower() for c in (categories or list(_PII_PATTERNS.keys())) if c.strip().lower() in _PII_PATTERNS]
    if not cats:
        cats = list(_PII_PATTERNS.keys())

    items: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int, int, int]] = set()
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        targets = _validate_page_numbers(pages, doc.page_count) if pages else list(range(1, doc.page_count + 1))
        for pno in targets:
            page_obj = doc[pno - 1]
            pw = max(1.0, float(page_obj.rect.width))
            ph = max(1.0, float(page_obj.rect.height))
            text = page_obj.get_text("text") or ""
            for cat in cats:
                pat = _PII_PATTERNS[cat]
                for m in pat.finditer(text):
                    raw_val = m.group(0).strip()
                    if not raw_val:
                        continue
                    rects = page_obj.search_for(raw_val)
                    for r in rects:
                        key = (pno, int(round(r.x0)), int(round(r.y0)), int(round(r.x1)), int(round(r.y1)))
                        if key in seen:
                            continue
                        seen.add(key)
                        items.append(
                            {
                                "id": f"pii-{pno}-{len(items) + 1}",
                                "page": pno,
                                "category": cat,
                                "value": raw_val,
                                "masked_value": _mask_pii_preview(raw_val),
                                "bbox": {
                                    "x": round(float(r.x0) / pw, 6),
                                    "y": round(float(r.y0) / ph, 6),
                                    "width": round(max(1.0, float(r.width)) / pw, 6),
                                    "height": round(max(1.0, float(r.height)) / ph, 6),
                                },
                            }
                        )
    return items


def redact_pdf(
    pdf_bytes: bytes,
    *,
    search_text: str | None = None,
    page: int | None = None,
    box: dict[str, float] | None = None,
    pages: list[int] | None = None,
    items: list[dict[str, Any]] | None = None,
    auto_pii: bool = False,
    pii_categories: list[str] | None = None,
    fill_color: str = "#000000",
) -> tuple[bytes, int]:
    """Permanently redact matching text, a rectangular region, selected boxes, or auto-detected PII."""
    fill_rgb = _hex_to_rgb(fill_color)
    count = 0
    if auto_pii and not items:
        items = [{"page": it["page"], "box": it["bbox"]} for it in detect_sensitive_pii(pdf_bytes, categories=pii_categories, pages=pages)]

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        if search_text and search_text.strip():
            targets = _validate_page_numbers(pages, doc.page_count) if pages else list(range(1, doc.page_count + 1))
            for pno in targets:
                page_obj = doc[pno - 1]
                rects = page_obj.search_for(search_text.strip())
                for r in rects:
                    page_obj.add_redact_annot(r, fill=fill_rgb)
                    count += 1
                if rects:
                    page_obj.apply_redactions()
            if count == 0:
                raise PdfOperationError(f"No matches found to redact for '{search_text}'.", code="NO_MATCHES")
        elif items:
            by_page: dict[int, list[dict[str, float]]] = {}
            for entry in items:
                pno = int(entry.get("page", 0))
                b = entry.get("box")
                if pno >= 1 and isinstance(b, dict):
                    by_page.setdefault(pno, []).append(b)
            for pno, boxes in by_page.items():
                _validate_page_numbers([pno], doc.page_count)
                page_obj = doc[pno - 1]
                for b in boxes:
                    rect = _normalized_box_to_rect(page_obj, b)
                    page_obj.add_redact_annot(rect, fill=fill_rgb)
                    count += 1
                page_obj.apply_redactions()
            if count == 0:
                raise PdfOperationError("No sensitive items selected to redact.", code="NO_MATCHES")
        elif page is not None and box is not None:
            _validate_page_numbers([page], doc.page_count)
            page_obj = doc[page - 1]
            rect = _normalized_box_to_rect(page_obj, box)
            page_obj.add_redact_annot(rect, fill=fill_rgb)
            page_obj.apply_redactions()
            count = 1
        else:
            raise PdfOperationError("Provide 'search_text', ('page' and 'box'), 'items', or 'auto_pii=True' for redaction.")

        return _save_doc_bytes(doc), count


def scrub_pdf(pdf_bytes: bytes, *, reset_fields: bool = False) -> bytes:
    """Scrub hidden metadata, XMP, thumbnails, JavaScript, and embedded files."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        doc.scrub(
            attached_files=True,
            clean_pages=True,
            embedded_files=True,
            hidden_text=True,
            javascript=True,
            metadata=True,
            redactions=True,
            remove_links=False,
            reset_fields=reset_fields,
            reset_responses=reset_fields,
            thumbnails=True,
            xml_metadata=True,
        )
        return _save_doc_bytes(doc)


def get_pdf_metadata(pdf_bytes: bytes) -> dict[str, Any]:
    """Return standard PDF metadata fields and raw XMP XML string."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        meta = dict(doc.metadata or {})
        clean_meta = {
            k: str(meta.get(k) or "")
            for k in ("title", "author", "subject", "keywords", "creator", "producer")
        }
        xmp = doc.get_xml_metadata() or ""
        return {"metadata": clean_meta, "xmp": xmp}


def set_pdf_metadata(
    pdf_bytes: bytes,
    metadata: dict[str, str],
    xmp: str | None = None,
) -> bytes:
    """Update standard PDF metadata dictionary and optional XMP XML."""
    allowed = ("title", "author", "subject", "keywords", "creator", "producer")
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        current = dict(doc.metadata or {})
        for k in allowed:
            if k in metadata:
                current[k] = str(metadata[k] or "")
        doc.set_metadata(current)
        if xmp is not None:
            if xmp.strip():
                doc.set_xml_metadata(xmp)
            else:
                doc.del_xml_metadata()
        return _save_doc_bytes(doc)


def optimize_pdf(
    pdf_bytes: bytes,
    *,
    subset_fonts: bool = True,
    clean_contents: bool = True,
    remove_embedded_files: bool = False,
    use_ez_save: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """Compress and optimize a PDF using garbage=4, deflate, ez_save, font subsetting, and content cleaning."""
    import tempfile

    size_before = len(pdf_bytes)
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        if remove_embedded_files:
            for name in list(doc.embfile_names()):
                doc.embfile_del(name)

        if clean_contents:
            for page_obj in doc:
                page_obj.clean_contents()

        if subset_fonts:
            try:
                doc.subset_fonts()
            except Exception:
                pass

        if use_ez_save:
            with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
                doc.ez_save(
                    tmp.name,
                    garbage=4,
                    clean=clean_contents,
                    deflate=True,
                    deflate_images=True,
                    deflate_fonts=True,
                )
                out_bytes = Path(tmp.name).read_bytes()
        else:
            out_bytes = doc.tobytes(
                garbage=4,
                clean=clean_contents,
                deflate=True,
                deflate_images=True,
                deflate_fonts=True,
            )

    size_after = len(out_bytes)
    saved_bytes = size_before - size_after
    saved_percent = round((saved_bytes / max(1, size_before)) * 100.0, 1)
    return out_bytes, {
        "size_before": size_before,
        "size_after": size_after,
        "saved_bytes": saved_bytes,
        "saved_percent": saved_percent,
    }


def list_embedded_files(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """List files embedded in the PDF."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        out: list[dict[str, Any]] = []
        for name in doc.embfile_names():
            info = doc.embfile_info(name) or {}
            out.append(
                {
                    "name": name,
                    "filename": str(info.get("filename") or name),
                    "size": int(info.get("size") or 0),
                    "desc": str(info.get("desc") or ""),
                }
            )
        return out


def add_embedded_file(
    pdf_bytes: bytes,
    name: str,
    data: bytes,
    desc: str = "",
) -> bytes:
    """Attach an embedded file inside the PDF using a sanitized basename."""
    if not name or not data:
        raise PdfOperationError("Embedded file name and data are required.")
    clean_name = sanitize_filename(name, fallback="attachment.bin")
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        if clean_name in doc.embfile_names():
            doc.embfile_del(clean_name)
        doc.embfile_add(clean_name, data, filename=clean_name, desc=desc or clean_name)
        return _save_doc_bytes(doc)


def extract_embedded_file(pdf_bytes: bytes, name: str) -> bytes:
    """Extract bytes of an embedded file by sanitized name."""
    clean_name = sanitize_filename(name, fallback="")
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        if not clean_name or clean_name not in doc.embfile_names():
            raise PdfOperationError(f"Embedded file '{clean_name or name}' not found.", code="NOT_FOUND")
        return bytes(doc.embfile_get(clean_name))


def list_ocg_layers(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Return Optional Content Group (OCG) layer UI configurations."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        configs = doc.layer_ui_configs() or []
        return [
            {
                "number": int(cfg.get("number", i)),
                "text": str(cfg.get("text") or f"Layer {i + 1}"),
                "on": bool(cfg.get("on", True)),
                "locked": bool(cfg.get("locked", False)),
            }
            for i, cfg in enumerate(configs)
        ]


def toggle_ocg_layer(pdf_bytes: bytes, number: int, visible: bool) -> bytes:
    """Toggle an OCG layer visibility persistently in the PDF catalog."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        configs = doc.layer_ui_configs() or []
        valid_nums = {int(c.get("number", i)): c for i, c in enumerate(configs)}
        if number not in valid_nums:
            raise PdfOperationError(f"OCG layer {number} not found.")

        ocgs = doc.get_ocgs() or {}
        target_name = str(valid_nums[number].get("text") or "")
        ocg_items = list(ocgs.items())
        target_xref = None
        for xref, info in ocg_items:
            if str(info.get("name") or "") == target_name:
                target_xref = xref
                break
        if target_xref is None and 0 <= number < len(ocg_items):
            target_xref = ocg_items[number][0]

        if target_xref is not None:
            on_xrefs = [
                x for x, info in ocg_items if (visible if x == target_xref else bool(info.get("on", True)))
            ]
            off_xrefs = [
                x for x, info in ocg_items if not (visible if x == target_xref else bool(info.get("on", True)))
            ]
            doc.set_layer(-1, on=on_xrefs, off=off_xrefs)
        else:
            doc.set_layer_ui_config(number, action=0 if visible else 2)
        return _save_doc_bytes(doc)


def _markdown_to_html(md_text: str) -> str:
    """Lightweight Markdown-to-HTML converter for headings, lists, code, bold, and italic."""
    import html as html_mod

    def inline_fmt(raw: str) -> str:
        esc = html_mod.escape(raw)
        esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
        esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", esc)
        esc = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", esc)
        return esc

    lines = md_text.splitlines()
    out: list[str] = []
    in_list = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_list:
                out.append("</ul>")
                in_list = False
            continue
        if stripped.startswith("### "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h3>{inline_fmt(stripped[4:])}</h3>")
        elif stripped.startswith("## "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h2>{inline_fmt(stripped[3:])}</h2>")
        elif stripped.startswith("# "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h1>{inline_fmt(stripped[2:])}</h1>")
        elif stripped.startswith("- ") or stripped.startswith("* "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline_fmt(stripped[2:])}</li>")
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<p>{inline_fmt(stripped)}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out) or "<p></p>"


def markup_to_pdf(content: str, *, mode: str = "markdown") -> bytes:
    """Convert HTML or Markdown content into a multi-page PDF via PyMuPDF Story."""
    if not content or not content.strip():
        raise PdfOperationError("HTML or Markdown content must not be empty.")

    body_html = _markdown_to_html(content) if mode.lower() == "markdown" else content
    css = """
    @font-face { font-family: "NotoSans"; src: url("NotoSans-Regular.ttf"); }
    @font-face { font-family: "NotoDevanagari"; src: url("NotoSansDevanagari-Regular.ttf"); }
    body { font-family: "NotoSans", "NotoDevanagari", sans-serif; font-size: 11pt; line-height: 1.5; color: #111827; }
    h1, h2, h3 { color: #1e3a8a; margin-top: 12pt; margin-bottom: 6pt; }
    code { background: #f1f5f9; padding: 1pt 3pt; font-family: monospace; }
    """
    archive = fitz.Archive(str(FONTS_DIR)) if FONTS_DIR.exists() else None
    story = fitz.Story(html=f"<html><body>{body_html}</body></html>", user_css=css, archive=archive)

    mediabox = fitz.paper_rect("a4")
    where = mediabox + (36, 36, -36, -36)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, None)
        writer.end_page()
    writer.close()
    return buf.getvalue()


def compare_pdfs_text(bytes_a: bytes, bytes_b: bytes) -> dict[str, Any]:
    """Compare extracted page text between two PDFs and return unified diffs."""
    import difflib

    with fitz.open(stream=bytes_a, filetype="pdf") as doc_a, fitz.open(
        stream=bytes_b, filetype="pdf"
    ) as doc_b:
        max_pages = max(doc_a.page_count, doc_b.page_count)
        diffs: list[dict[str, Any]] = []
        changed_pages = 0
        for idx in range(max_pages):
            lines_a = (
                doc_a[idx].get_text("text").splitlines() if idx < doc_a.page_count else []
            )
            lines_b = (
                doc_b[idx].get_text("text").splitlines() if idx < doc_b.page_count else []
            )
            diff_lines = list(
                difflib.unified_diff(
                    lines_a,
                    lines_b,
                    fromfile=f"A:Page {idx + 1}",
                    tofile=f"B:Page {idx + 1}",
                    lineterm="",
                )
            )
            has_changes = len(diff_lines) > 0
            if has_changes:
                changed_pages += 1
            diffs.append(
                {
                    "page": idx + 1,
                    "has_changes": has_changes,
                    "diff_lines": diff_lines,
                }
            )
        return {
            "pages_a": doc_a.page_count,
            "pages_b": doc_b.page_count,
            "changed_pages": changed_pages,
            "diffs": diffs,
        }
