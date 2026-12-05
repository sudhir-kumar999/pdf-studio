"""Tesseract OCR service, startup diagnostics, and background job runner."""

from __future__ import annotations

import concurrent.futures
import logging
import multiprocessing
import os
try:
    import resource
except ImportError:  # Windows does not provide the Unix `resource` module
    resource = None
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf as fitz

from services.pdf_ops import (
    MAX_RENDER_PIXELS,
    PdfOperationError,
    inspect_pdf_safe,
    parse_page_ranges,
)
from services.security import AccessDeniedError, ConcurrencyTracker
from services.store import TempFileStore

logger = logging.getLogger("pdf_studio.ocr")

MAX_OCR_PAGES = 30
MIN_OCR_DPI = 200
MAX_OCR_DPI = 300
ALLOWED_OCR_LANGUAGES = {"eng", "hin", "eng+hin"}
ALLOWED_OCR_OUTPUT_MODES = {"searchable_pdf", "text_only"}
OCR_WARNING_TEXT = "OCR 100% accurate nahi hota, output check kar lo"


def find_tesseract_binary() -> str | None:
    """Locate the `tesseract` executable on PATH or standard OS install locations."""
    found = shutil.which("tesseract")
    if found:
        return found
    candidates = [
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/usr/bin/tesseract",
    ]
    if sys.platform == "win32":
        local_app = os.getenv("LOCALAPPDATA", "")
        prog_files = os.getenv("ProgramFiles", r"C:\Program Files")
        if local_app:
            candidates.append(str(Path(local_app) / "Programs" / "Tesseract-OCR" / "tesseract.exe"))
        candidates.append(str(Path(prog_files) / "Tesseract-OCR" / "tesseract.exe"))
    for candidate in candidates:
        if Path(candidate).exists():
            return candidate
    return None


def find_tessdata_dir() -> str | None:
    """Locate tessdata directory from TESSDATA_PREFIX or common install paths."""
    env_dir = os.getenv("TESSDATA_PREFIX")
    if env_dir and Path(env_dir).is_dir():
        return env_dir
    candidates = [
        "/opt/homebrew/share/tessdata",
        "/usr/local/share/tessdata",
        "/usr/share/tesseract-ocr/5/tessdata",
        "/usr/share/tesseract-ocr/4.00/tessdata",
        "/usr/share/tessdata",
    ]
    if sys.platform == "win32":
        local_app = os.getenv("LOCALAPPDATA", "")
        prog_files = os.getenv("ProgramFiles", r"C:\Program Files")
        if local_app:
            candidates.append(str(Path(local_app) / "Programs" / "Tesseract-OCR" / "tessdata"))
        candidates.append(str(Path(prog_files) / "Tesseract-OCR" / "tessdata"))
    for candidate in candidates:
        if Path(candidate).is_dir():
            return candidate
    return None


def check_tesseract_startup() -> dict[str, Any]:
    """Inspect Tesseract availability, version, tessdata path, and eng/hin languages at startup."""
    binary = find_tesseract_binary()
    tessdata = find_tessdata_dir()
    info: dict[str, Any] = {
        "available": False,
        "binary": binary,
        "tessdata": tessdata,
        "version": None,
        "languages": [],
        "has_eng": False,
        "has_hin": False,
    }
    if not binary:
        logger.warning("Tesseract binary not found on system; OCR will be unavailable.")
        return info

    env = os.environ.copy()
    if tessdata:
        env["TESSDATA_PREFIX"] = tessdata

    try:
        ver = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            env=env,
        )
        first_line = (ver.stdout or ver.stderr or "").splitlines()[0:1]
        info["version"] = first_line[0] if first_line else "unknown"
        info["available"] = ver.returncode == 0

        langs_res = subprocess.run(
            [binary, "--list-langs"],
            capture_output=True,
            text=True,
            timeout=5,
            env=env,
        )
        langs = [
            ln.strip()
            for ln in (langs_res.stdout or "").splitlines()[1:]
            if ln.strip()
        ]
        info["languages"] = langs
        info["has_eng"] = "eng" in langs
        info["has_hin"] = "hin" in langs
        logger.info(
            "Tesseract startup check: available=%s version=%s tessdata=%s eng=%s hin=%s",
            info["available"],
            info["version"],
            tessdata,
            info["has_eng"],
            info["has_hin"],
        )
    except Exception as exc:
        logger.warning("Tesseract startup check failed: %s", exc)
    return info


@dataclass
class OcrJob:
    """State of a background OCR job."""

    job_id: str
    file_id: str
    language: str
    output_mode: str
    dpi: int
    total_pages: int
    processed_pages: int = 0
    status: str = "running"
    progress_percent: int = 0
    result_file_id: str | None = None
    result_metadata: dict[str, Any] | None = None
    extracted_text: str | None = None
    error: str | None = None
    created_at: float = 0.0
    owner_session_id: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "file_id": self.file_id,
            "language": self.language,
            "output_mode": self.output_mode,
            "dpi": self.dpi,
            "status": self.status,
            "processed_pages": self.processed_pages,
            "total_pages": self.total_pages,
            "progress_percent": self.progress_percent,
            "result_file_id": self.result_file_id,
            "result_metadata": self.result_metadata,
            "extracted_text": self.extracted_text,
            "error": self.error,
            "warning": OCR_WARNING_TEXT,
        }


def _ocr_single_page_worker(
    pdf_bytes: bytes,
    page_idx: int,
    dpi: int,
    language: str,
    output_mode: str,
    binary: str,
    tessdata: str | None,
    timeout_seconds: float,
    max_render_pixels: int,
) -> bytes | str:
    """Isolated worker-process OCR task with memory cap and pixel guard."""
    if resource is not None and sys.platform.startswith("linux"):
        try:
            mem_cap = 1024 * 1024 * 1024  # 1 GB virtual memory guard inside worker
            resource.setrlimit(resource.RLIMIT_AS, (mem_cap, mem_cap))
        except (OSError, ValueError):
            pass

    scale = dpi / 72.0
    with fitz.open(stream=pdf_bytes, filetype="pdf") as src_doc:
        page_obj = src_doc[page_idx]
        est_pixels = (page_obj.rect.width * scale) * (page_obj.rect.height * scale)
        if est_pixels > max_render_pixels:
            raise PdfOperationError(
                f"Page {page_idx + 1} exceeds OCR pixel limit ({max_render_pixels}).",
                code="RENDER_BOMB_BLOCKED",
            )
        pix = page_obj.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)

    if output_mode == "searchable_pdf":
        return bytes(pix.pdfocr_tobytes(compress=True, language=language, tessdata=tessdata))
    return _ocr_single_page_text(pix, binary, language, tessdata, timeout_seconds)


def _ocr_single_page_text(
    pix: fitz.Pixmap,
    binary: str,
    language: str,
    tessdata: str | None,
    timeout_seconds: float,
) -> str:
    """Run tesseract CLI directly for text-only output with explicit subprocess timeout."""
    env = os.environ.copy()
    if tessdata:
        env["TESSDATA_PREFIX"] = tessdata

    fd, tmp_path = tempfile.mkstemp(suffix=".png")
    try:
        os.close(fd)
        Path(tmp_path).write_bytes(pix.tobytes("png"))
        proc = subprocess.run(
            [binary, tmp_path, "stdout", "-l", language],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or "Tesseract OCR failed.").strip()
            raise PdfOperationError(err_msg, code="OCR_FAILED")
        return (proc.stdout or "").strip()
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except OSError:
            pass


class OcrJobManager:
    """Manage background OCR jobs with progress tracking, page cap, and timeout handling."""

    def __init__(self, page_timeout_seconds: float = 45.0) -> None:
        self.page_timeout_seconds = page_timeout_seconds
        self._jobs: dict[str, OcrJob] = {}
        self._lock = threading.Lock()

    def start_job(
        self,
        store: TempFileStore,
        file_id: str,
        *,
        language: str = "eng",
        output_mode: str = "searchable_pdf",
        dpi: int = 250,
        page_range: str | None = None,
        session_id: str | None = None,
        concurrency: ConcurrencyTracker | None = None,
    ) -> OcrJob:
        """Validate OCR parameters and launch a background worker job."""
        lang = language.strip().lower()
        if lang not in ALLOWED_OCR_LANGUAGES:
            raise PdfOperationError(
                f"Unsupported OCR language '{language}'. Choose eng, hin, or eng+hin."
            )
        mode = output_mode.strip().lower()
        if mode not in ALLOWED_OCR_OUTPUT_MODES:
            raise PdfOperationError(
                "OCR output_mode must be 'searchable_pdf' or 'text_only'."
            )
        if dpi < MIN_OCR_DPI or dpi > MAX_OCR_DPI:
            raise PdfOperationError(
                f"OCR DPI must be between {MIN_OCR_DPI} and {MAX_OCR_DPI}."
            )

        binary = find_tesseract_binary()
        tessdata = find_tessdata_dir()
        if not binary:
            raise PdfOperationError(
                "Tesseract OCR is not installed on this server.",
                code="TESSERACT_UNAVAILABLE",
            )

        pdf_bytes = store.read_bytes(file_id, session_id=session_id)
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            target_pages = (
                parse_page_ranges(page_range, doc.page_count)
                if page_range and page_range.strip()
                else list(range(1, doc.page_count + 1))
            )

        if len(target_pages) > MAX_OCR_PAGES:
            raise PdfOperationError(
                f"OCR supports a maximum of {MAX_OCR_PAGES} pages per job (requested {len(target_pages)}).",
                code="OCR_PAGE_LIMIT_EXCEEDED",
            )

        owner_sid = session_id or "default"
        if concurrency is not None:
            concurrency.acquire(owner_sid)

        job_id = str(uuid.uuid4())
        job = OcrJob(
            job_id=job_id,
            file_id=file_id,
            language=lang,
            output_mode=mode,
            dpi=dpi,
            total_pages=len(target_pages),
            created_at=time.time(),
            owner_session_id=owner_sid,
        )
        with self._lock:
            self._jobs[job_id] = job

        worker = threading.Thread(
            target=self._run_job,
            args=(job, store, pdf_bytes, target_pages, binary, tessdata, concurrency),
            daemon=True,
        )
        worker.start()
        return job

    def get_job(self, job_id: str, *, session_id: str | None = None) -> OcrJob:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise PdfOperationError("OCR job not found.", code="OCR_JOB_NOT_FOUND")
            if session_id is not None and job.owner_session_id != session_id:
                raise AccessDeniedError("Access denied: OCR job belongs to another session.")
            return job

    def _run_job(
        self,
        job: OcrJob,
        store: TempFileStore,
        pdf_bytes: bytes,
        target_pages: list[int],
        binary: str,
        tessdata: str | None,
        concurrency: ConcurrencyTracker | None = None,
    ) -> None:
        mp_ctx = multiprocessing.get_context("spawn")
        pool = concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=mp_ctx)
        try:
            with fitz.open(stream=pdf_bytes, filetype="pdf") as src_doc:
                if job.output_mode == "searchable_pdf":
                    out_doc = fitz.open()
                    target_set = set(target_pages)
                    for idx in range(src_doc.page_count):
                        pno = idx + 1
                        if pno not in target_set:
                            out_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)
                            continue

                        fut = pool.submit(
                            _ocr_single_page_worker,
                            pdf_bytes,
                            idx,
                            job.dpi,
                            job.language,
                            "searchable_pdf",
                            binary,
                            tessdata,
                            self.page_timeout_seconds,
                            MAX_RENDER_PIXELS,
                        )
                        try:
                            ocr_page_bytes = fut.result(timeout=self.page_timeout_seconds)
                        except concurrent.futures.TimeoutError as exc:
                            raise TimeoutError(
                                f"OCR timed out on page {pno} after {self.page_timeout_seconds}s."
                            ) from exc

                        with fitz.open(stream=ocr_page_bytes, filetype="pdf") as ocr_page_doc:
                            out_doc.insert_pdf(ocr_page_doc)

                        with self._lock:
                            job.processed_pages += 1
                            job.progress_percent = int(
                                round((job.processed_pages / max(1, job.total_pages)) * 100)
                            )

                    result_bytes = out_doc.tobytes(garbage=3, deflate=True)
                    out_doc.close()
                    meta = inspect_pdf_safe(result_bytes)
                    rec = store.save_pdf(
                        result_bytes,
                        page_count=meta["page_count"],
                        pages=meta["pages"],
                        is_scanned_hint=meta["is_scanned_hint"],
                        forms_count=meta["forms_count"],
                        is_encrypted=meta["is_encrypted"],
                        parent_id=job.file_id,
                        op="ocr",
                        owner_session_id=job.owner_session_id,
                    )
                    with self._lock:
                        job.result_file_id = rec.file_id
                        job.result_metadata = rec.to_metadata()
                        job.status = "completed"
                        job.progress_percent = 100
                else:
                    text_chunks: list[str] = []
                    for pno in target_pages:
                        fut = pool.submit(
                            _ocr_single_page_worker,
                            pdf_bytes,
                            pno - 1,
                            job.dpi,
                            job.language,
                            "text_only",
                            binary,
                            tessdata,
                            self.page_timeout_seconds,
                            MAX_RENDER_PIXELS,
                        )
                        try:
                            page_text = str(fut.result(timeout=self.page_timeout_seconds))
                        except concurrent.futures.TimeoutError as exc:
                            raise TimeoutError(
                                f"OCR timed out on page {pno} after {self.page_timeout_seconds}s."
                            ) from exc
                        text_chunks.append(f"--- Page {pno} ---\n{page_text}")
                        with self._lock:
                            job.processed_pages += 1
                            job.progress_percent = int(
                                round((job.processed_pages / max(1, job.total_pages)) * 100)
                            )

                    with self._lock:
                        job.extracted_text = "\n\n".join(text_chunks).strip()
                        job.status = "completed"
                        job.progress_percent = 100
        except Exception as exc:
            logger.warning("OCR job %s failed: %s", job.job_id, type(exc).__name__)
            with self._lock:
                job.status = "failed"
                job.error = str(exc)
        finally:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            if concurrency is not None:
                concurrency.release(job.owner_session_id)


def _ocr_image_tsv_worker(
    png_bytes: bytes,
    language: str,
    binary: str,
    tessdata: str | None,
    timeout_seconds: float,
) -> dict[str, Any]:
    """Isolated worker-process Tesseract TSV OCR for uploaded raster images."""
    if resource is not None and sys.platform.startswith("linux"):
        try:
            mem_cap = 1024 * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem_cap, mem_cap))
        except (OSError, ValueError):
            pass

    env = os.environ.copy()
    if tessdata:
        env["TESSDATA_PREFIX"] = tessdata

    fd, tmp_path = tempfile.mkstemp(suffix=".png")
    try:
        os.close(fd)
        Path(tmp_path).write_bytes(png_bytes)
        proc = subprocess.run(
            [binary, tmp_path, "stdout", "-l", language, "--psm", "6", "tsv"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or "Tesseract OCR failed.").strip()
            raise PdfOperationError(err_msg, code="OCR_FAILED")
        return _parse_tesseract_tsv(proc.stdout or "")
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except OSError:
            pass


def _parse_tesseract_tsv(tsv_output: str) -> dict[str, Any]:
    """Group Tesseract TSV word rows into clean phrase/line bounding boxes."""
    lines_raw = tsv_output.splitlines()
    if len(lines_raw) < 2:
        return {"boxes": [], "full_text": ""}

    header = lines_raw[0].split("\t")
    col = {name: idx for idx, name in enumerate(header)}
    required = ("level", "block_num", "par_num", "line_num", "left", "top", "width", "height", "conf", "text")
    if not all(k in col for k in required):
        return {"boxes": [], "full_text": ""}

    grouped_words: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row_line in lines_raw[1:]:
        parts = row_line.split("\t")
        if len(parts) <= col["text"]:
            continue
        text = parts[col["text"]].strip()
        if not text:
            continue
        try:
            left = int(parts[col["left"]])
            top = int(parts[col["top"]])
            width = int(parts[col["width"]])
            height = int(parts[col["height"]])
            conf = float(parts[col["conf"]])
        except ValueError:
            continue
        if width <= 0 or height <= 0 or conf < 15:
            continue
        key = (
            parts[col["block_num"]],
            parts[col["par_num"]],
            parts[col["line_num"]],
        )
        grouped_words.setdefault(key, []).append(
            {
                "text": text,
                "x": left,
                "y": top,
                "width": width,
                "height": height,
                "conf": conf,
            }
        )

    boxes: list[dict[str, Any]] = []
    full_lines: list[str] = []
    idx_counter = 1
    for words in grouped_words.values():
        words.sort(key=lambda w: w["x"])
        segments: list[list[dict[str, Any]]] = []
        current_seg: list[dict[str, Any]] = []
        for word in words:
            if not current_seg:
                current_seg.append(word)
                continue
            prev = current_seg[-1]
            prev_right = prev["x"] + prev["width"]
            gap = word["x"] - prev_right
            max_gap = max(24.0, max(prev["height"], word["height"]) * 1.8)
            if gap > max_gap:
                segments.append(current_seg)
                current_seg = [word]
            else:
                current_seg.append(word)
        if current_seg:
            segments.append(current_seg)

        line_texts: list[str] = []
        for seg in segments:
            seg_text = " ".join(w["text"] for w in seg).strip()
            if not seg_text:
                continue
            x0 = min(w["x"] for w in seg)
            y0 = min(w["y"] for w in seg)
            x1 = max(w["x"] + w["width"] for w in seg)
            y1 = max(w["y"] + w["height"] for w in seg)
            avg_conf = sum(w["conf"] for w in seg) / len(seg)
            boxes.append(
                {
                    "box_id": f"imgbox_{idx_counter}",
                    "text": seg_text,
                    "x": x0,
                    "y": y0,
                    "width": max(1, x1 - x0),
                    "height": max(1, y1 - y0),
                    "confidence": round(avg_conf, 1),
                }
            )
            line_texts.append(seg_text)
            idx_counter += 1
        if line_texts:
            full_lines.append(" ".join(line_texts))

    return {"boxes": boxes, "full_text": "\n".join(full_lines)}


def run_image_ocr_tsv(
    png_bytes: bytes,
    *,
    language: str = "eng+hin",
    timeout_seconds: float = 25.0,
) -> dict[str, Any]:
    """Run isolated Tesseract TSV OCR on PNG image bytes and return line boxes + text."""
    lang_clean = language.strip().lower()
    if lang_clean not in ALLOWED_OCR_LANGUAGES:
        raise PdfOperationError(
            "OCR language must be 'eng', 'hin', or 'eng+hin'.",
            code="INVALID_OCR_LANGUAGE",
        )
    binary = find_tesseract_binary()
    if not binary:
        raise PdfOperationError(
            "Tesseract OCR is not installed on this server.",
            code="OCR_UNAVAILABLE",
        )
    tessdata = find_tessdata_dir()
    ctx = multiprocessing.get_context("spawn")
    pool = concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx)
    try:
        fut = pool.submit(
            _ocr_image_tsv_worker,
            png_bytes,
            lang_clean,
            binary,
            tessdata,
            timeout_seconds,
        )
        try:
            return fut.result(timeout=timeout_seconds)
        except concurrent.futures.TimeoutError as exc:
            raise PdfOperationError(
                f"Image OCR timed out after {int(timeout_seconds)}s.",
                code="OCR_TIMEOUT",
            ) from exc
    finally:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


_OCR_PAGE_BLOCK_CACHE: dict[str, list[dict[str, Any]]] = {}
_OCR_PAGE_BLOCK_CACHE_LOCK = threading.Lock()
_MAX_OCR_CACHE_ENTRIES = 64


def _sample_ocr_box_fg_color(pix: fitz.Pixmap, x0: int, y0: int, w: int, h: int) -> str:
    """Estimate foreground ink color inside an OCR pixel box, defaulting to dark slate."""
    try:
        import numpy as np

        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        bx0 = max(0, min(pix.width - 1, x0))
        by0 = max(0, min(pix.height - 1, y0))
        bx1 = max(bx0 + 1, min(pix.width, x0 + w))
        by1 = max(by0 + 1, min(pix.height, y0 + h))
        crop = arr[by0:by1, bx0:bx1, :3]
        if crop.size == 0:
            return "#111827"
        lum = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
        bg_lum = float(np.percentile(lum, 85))
        if bg_lum < 110.0:
            # Light text on dark background
            fg_mask = lum >= np.percentile(lum, 85)
        else:
            # Dark text on light background
            fg_mask = lum <= np.percentile(lum, 15)
        fg_pixels = crop[fg_mask]
        if fg_pixels.size == 0:
            return "#111827"
        r, g, b = (int(v) for v in np.median(fg_pixels, axis=0))
        return f"#{r:02x}{g:02x}{b:02x}"
    except Exception:
        return "#111827"


def detect_pdf_page_ocr_blocks(
    page_obj: fitz.Page,
    page_num: int,
    *,
    dpi: int = 200,
    timeout_seconds: float = 20.0,
) -> list[dict[str, Any]]:
    """Detect clickable text blocks on a raster/vector-outlined PDF page via Tesseract TSV."""
    binary = find_tesseract_binary()
    if not binary:
        return []
    tessdata = find_tessdata_dir()
    has_hin = bool(tessdata and (Path(tessdata) / "hin.traineddata").is_file())
    language = "eng+hin" if has_hin else "eng"

    scale = dpi / 72.0
    est_pixels = (page_obj.rect.width * scale) * (page_obj.rect.height * scale)
    eff_dpi = dpi
    if est_pixels > MAX_RENDER_PIXELS and est_pixels > 0:
        eff_dpi = max(100, int(dpi * ((MAX_RENDER_PIXELS / est_pixels) ** 0.5)))

    pix = page_obj.get_pixmap(dpi=eff_dpi, colorspace=fitz.csRGB, alpha=False)
    if pix.width <= 0 or pix.height <= 0:
        return []

    import hashlib

    cache_key = hashlib.sha256(pix.samples).hexdigest() + f":{pix.width}x{pix.height}:{language}"
    with _OCR_PAGE_BLOCK_CACHE_LOCK:
        cached = _OCR_PAGE_BLOCK_CACHE.get(cache_key)
    if cached is not None:
        return [
            {
                **blk,
                "block_id": f"p{page_num}-ocr-{idx}",
                "page": page_num,
                "bbox": dict(blk["bbox"]),
            }
            for idx, blk in enumerate(cached)
        ]

    env = os.environ.copy()
    if tessdata:
        env["TESSDATA_PREFIX"] = tessdata

    fd, tmp_path = tempfile.mkstemp(suffix=".png")
    try:
        os.close(fd)
        pix.save(tmp_path)
        proc = subprocess.run(
            [binary, tmp_path, "stdout", "-l", language, "--psm", "6", "tsv"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env,
        )
        if proc.returncode != 0:
            logger.warning("Tesseract TSV fallback exited with %d on page %d.", proc.returncode, page_num)
            return []
        parsed = _parse_tesseract_tsv(proc.stdout or "")
    except Exception as exc:
        logger.warning("OCR block fallback failed on page %d: %s", page_num, type(exc).__name__)
        return []
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except OSError:
            pass

    pw = float(pix.width)
    ph = float(pix.height)
    page_pt_h = max(1.0, float(page_obj.rect.height))
    blocks_out: list[dict[str, Any]] = []
    for raw in parsed.get("boxes", []):
        txt = str(raw.get("text") or "").strip()
        conf = float(raw.get("confidence") or 0.0)
        if not txt:
            continue
        if conf < 25.0:
            continue
        if conf < 40.0 and len(txt) <= 3 and not any(ch.isalnum() for ch in txt):
            continue

        x = int(raw["x"])
        y = int(raw["y"])
        w = int(raw["width"])
        h = int(raw["height"])
        # Pad box slightly in normalized space so click/redaction covers descenders & strokes cleanly
        pad_x = max(2.0, h * 0.15)
        pad_y = max(2.0, h * 0.14)
        nx = max(0.0, (x - pad_x) / pw)
        ny = max(0.0, (y - pad_y) / ph)
        nx1 = min(1.0, (x + w + pad_x) / pw)
        ny1 = min(1.0, (y + h + pad_y) / ph)
        nw = max(0.01, nx1 - nx)
        nh = max(0.01, ny1 - ny)

        est_pt = round(max(6.0, min(48.0, (h / ph) * page_pt_h * 0.78)), 1)
        has_devanagari = any("\u0900" <= ch <= "\u097f" for ch in txt)
        font_id = "noto-sans-devanagari" if has_devanagari else "noto-sans"
        color = _sample_ocr_box_fg_color(pix, x, y, w, h)

        center_x = nx + nw / 2.0
        if abs(center_x - 0.5) <= 0.06 and nx > 0.15 and (1.0 - nx1) > 0.15:
            align = "center"
        elif nx > 0.55 and (1.0 - nx1) < 0.12:
            align = "right"
        else:
            align = "left"

        blocks_out.append(
            {
                "block_id": f"p{page_num}-ocr-{len(blocks_out)}",
                "page": page_num,
                "bbox": {
                    "x": round(nx, 4),
                    "y": round(ny, 4),
                    "width": round(nw, 4),
                    "height": round(nh, 4),
                },
                "text": txt,
                "font": font_id,
                "size": est_pt,
                "color": color,
                "align": align,
                "source": "ocr",
            }
        )

    with _OCR_PAGE_BLOCK_CACHE_LOCK:
        if len(_OCR_PAGE_BLOCK_CACHE) >= _MAX_OCR_CACHE_ENTRIES:
            _OCR_PAGE_BLOCK_CACHE.clear()
        _OCR_PAGE_BLOCK_CACHE[cache_key] = [
            {**blk, "bbox": dict(blk["bbox"])} for blk in blocks_out
        ]

    return blocks_out
