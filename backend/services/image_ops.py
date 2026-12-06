"""Core Pillow / OpenCV / OCR / AI image processing operations with strict security bounds."""

from __future__ import annotations

import concurrent.futures
import io
import math
import threading
from typing import Any

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps, ImageSequence, features

try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
    HAS_HEIF = True
except Exception:  # pragma: no cover
    HAS_HEIF = False

try:
    import pyoxipng  # type: ignore

    HAS_OXIPNG = True
except Exception:  # pragma: no cover
    pyoxipng = None  # type: ignore
    HAS_OXIPNG = False

from services.fonts import (
    FONTS_DIR,
    contains_rtl_script,
    detect_script_font_for_text,
    get_font_file_path,
    normalize_font_id,
)

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    HAS_OPENCV = True
except Exception:  # pragma: no cover - fallback tested conditionally
    cv2 = None  # type: ignore
    np = None  # type: ignore
    HAS_OPENCV = False

MAX_IMAGE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB strict cap (Image Studio)
MAX_IMAGE_DIMENSION_PX = 4000
MAX_IMAGE_PIXELS = MAX_IMAGE_DIMENSION_PX * MAX_IMAGE_DIMENSION_PX
REMBG_MAX_DIMENSION_PX = 2048

MAX_IMAGE_TOOLS_BYTES = 25 * 1024 * 1024  # 25 MB cap for Image Tools
MAX_IMAGE_TOOLS_PIXELS = 50_000_000  # 50 MP decompression-bomb limit

# Allow up to 50 MP in Image Tools while Image Studio keeps its 4000x4000 check
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_TOOLS_PIXELS + 1024

ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
ALLOWED_PIL_FORMATS = {
    "JPEG": ("jpg", "image/jpeg"),
    "PNG": ("png", "image/png"),
    "WEBP": ("webp", "image/webp"),
}

IMAGE_DISCLAIMER_TEXT = (
    "Do not alter official documents such as marksheets, IDs, certificates or tickets."
)


class ImageValidationError(Exception):
    """Raised when an uploaded image fails security, size, dimension, or format validation."""

    def __init__(self, message: str, code: str = "INVALID_IMAGE") -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ImageOperationError(Exception):
    """Raised when an image edit or conversion fails cleanly."""

    def __init__(self, message: str, code: str = "IMAGE_OPERATION_FAILED") -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ImageFeatureUnavailableError(Exception):
    """Raised when an optional dependency (such as rembg) is not installed."""

    def __init__(self, message: str, code: str = "FEATURE_UNAVAILABLE") -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _has_raqm() -> bool:
    try:
        return bool(features.check("raqm"))
    except Exception:
        return False


def _detect_magic_format(raw_bytes: bytes) -> str | None:
    if len(raw_bytes) < 12:
        return None
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "WEBP"
    return None


def _parse_hex_color(color_str: str | None, default: tuple[int, int, int] = (17, 24, 39)) -> tuple[int, int, int]:
    if not color_str or color_str.strip().lower() == "auto":
        return default
    raw = color_str.strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) != 6:
        return default
    try:
        return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))
    except ValueError:
        return default


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _encode_clean_image(
    img: Image.Image,
    *,
    fmt: str = "PNG",
    quality: int = 92,
) -> tuple[bytes, str, str]:
    """Encode a PIL image without EXIF/metadata payloads and return (bytes, ext, mime_type)."""
    fmt_upper = fmt.upper()
    if fmt_upper == "JPG":
        fmt_upper = "JPEG"
    if fmt_upper not in ALLOWED_PIL_FORMATS:
        raise ImageOperationError(
            "Export format must be 'png', 'jpg', or 'webp'.",
            code="INVALID_FORMAT",
        )
    ext, mime = ALLOWED_PIL_FORMATS[fmt_upper]
    buf = io.BytesIO()
    if fmt_upper == "JPEG":
        if img.mode in ("RGBA", "LA", "P"):
            base = Image.new("RGB", img.size, (255, 255, 255))
            rgba = img.convert("RGBA")
            base.paste(rgba, mask=rgba.split()[3])
            out_img = base
        else:
            out_img = img.convert("RGB")
        out_img.save(buf, format="JPEG", quality=max(50, min(100, quality)), optimize=True)
    elif fmt_upper == "WEBP":
        out_img = img.convert("RGBA") if img.mode in ("RGBA", "LA", "P") else img.convert("RGB")
        out_img.save(buf, format="WEBP", quality=max(50, min(100, quality)))
    else:
        out_img = img.convert("RGBA") if "A" in img.getbands() else img.convert("RGB")
        out_img.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), ext, mime


def validate_and_ingest_image(
    raw_bytes: bytes,
    filename: str = "upload.png",
    *,
    max_bytes: int = MAX_IMAGE_SIZE_BYTES,
    max_dim_px: int = MAX_IMAGE_DIMENSION_PX,
) -> dict[str, Any]:
    """Validate uploaded JPG/PNG/WebP image, enforce bounds, strip metadata, and return metadata."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded image is empty.", code="EMPTY_FILE")

    if len(raw_bytes) > max_bytes:
        limit_mb = max(1, max_bytes // (1024 * 1024))
        raise ImageValidationError(
            f"Image exceeds maximum allowed size of {limit_mb} MB.",
            code="FILE_TOO_LARGE",
        )

    ext = filename.rsplit(".", 1)[-1].lower().strip() if "." in filename else ""
    if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ImageValidationError(
            "Only JPG, PNG, and WebP images are supported in the Image Editor.",
            code="UNSUPPORTED_IMAGE_FORMAT",
        )

    magic_fmt = _detect_magic_format(raw_bytes)
    if not magic_fmt:
        raise ImageValidationError(
            "File does not have valid JPG, PNG, or WebP magic bytes.",
            code="INVALID_IMAGE",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            if (probe.format or "").upper() != magic_fmt:
                raise ImageValidationError(
                    "Image structure does not match file signature.",
                    code="INVALID_IMAGE",
                )
            w, h = probe.size
            if w <= 0 or h <= 0:
                raise ImageValidationError("Image has zero dimensions.", code="INVALID_IMAGE")
            if w > max_dim_px or h > max_dim_px:
                raise ImageValidationError(
                    f"Image dimensions {w}x{h} exceed maximum {max_dim_px}px per side.",
                    code="IMAGE_DIMENSIONS_TOO_LARGE",
                )
            if w * h > max_dim_px * max_dim_px:
                raise ImageValidationError(
                    "Image pixel count exceeds decompression limit.",
                    code="IMAGE_TOO_MANY_PIXELS",
                )
            probe.verify()
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError(
            "Image file is corrupted or unreadable.",
            code="CORRUPT_IMAGE",
        ) from exc

    # Re-open cleanly, normalize orientation, and strip EXIF/ancillary payloads
    try:
        with Image.open(io.BytesIO(raw_bytes)) as src:
            src.load()
            normalized = ImageOps.exif_transpose(src)
            if normalized.width > max_dim_px or normalized.height > max_dim_px:
                raise ImageValidationError(
                    f"Image dimensions {normalized.width}x{normalized.height} exceed maximum {max_dim_px}px.",
                    code="IMAGE_DIMENSIONS_TOO_LARGE",
                )
            clean_bytes, clean_ext, mime = _encode_clean_image(normalized, fmt=magic_fmt, quality=95)
            has_alpha = "A" in normalized.getbands()
            mode = "RGBA" if has_alpha else "RGB"
            width, height = normalized.size
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError(
            "Failed to decode uploaded image.",
            code="CORRUPT_IMAGE",
        ) from exc

    return {
        "bytes": clean_bytes,
        "ext": clean_ext,
        "mime_type": mime,
        "width": width,
        "height": height,
        "mode": mode,
        "has_alpha": has_alpha,
    }


def _open_image(image_bytes: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
        return img
    except Exception as exc:
        raise ImageOperationError("Stored image could not be opened.", code="CORRUPT_IMAGE") from exc


def _image_to_png_bytes(image_bytes: bytes) -> bytes:
    with _open_image(image_bytes) as img:
        buf = io.BytesIO()
        out = img.convert("RGBA") if "A" in img.getbands() else img.convert("RGB")
        out.save(buf, format="PNG")
        return buf.getvalue()


def _resolve_pil_font(font_id: str | None, text: str, size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    resolved_id = normalize_font_id(font_id) if font_id and font_id != "auto" else "noto-sans"
    # Auto-fallback to appropriate bundled Noto font when text uses non-Latin script
    auto_script_id = detect_script_font_for_text(text, preferred_font=resolved_id)
    if auto_script_id != resolved_id and resolved_id in ("noto-sans", "noto-sans-bold", "noto-serif", "noto-sans-mono", "helv", "hebo", "times", "cour"):
        resolved_id = auto_script_id

    if bold and resolved_id == "noto-sans":
        resolved_id = "noto-sans-bold"

    font_path = get_font_file_path(resolved_id)
    if bold and resolved_id == "noto-sans-devanagari":
        bold_dev = FONTS_DIR / "NotoSansDevanagari-Bold.ttf"
        if bold_dev.exists():
            font_path = bold_dev

    if font_path is None:
        font_path = get_font_file_path("noto-sans")
    if font_path is None:
        raise ImageOperationError("Bundled Noto font files not found on server.", code="FONT_MISSING")
    return ImageFont.truetype(str(font_path), size=max(8, size))


def _sample_box_colors(
    rgb_img: Image.Image,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Sample background color from 4px exterior ring and foreground text color inside box."""
    w, h = rgb_img.size
    bx0 = max(0, x0)
    by0 = max(0, y0)
    bx1 = min(w, max(bx0 + 1, x1))
    by1 = min(h, max(by0 + 1, y1))

    if HAS_OPENCV and np is not None:
        arr = np.asarray(rgb_img.convert("RGB"))
        ox0 = max(0, bx0 - 4)
        oy0 = max(0, by0 - 4)
        ox1 = min(w, bx1 + 4)
        oy1 = min(h, by1 + 4)

        ring_pixels: list[Any] = []
        if by0 > oy0:
            ring_pixels.append(arr[oy0:by0, ox0:ox1].reshape(-1, 3))
        if oy1 > by1:
            ring_pixels.append(arr[by1:oy1, ox0:ox1].reshape(-1, 3))
        if bx0 > ox0:
            ring_pixels.append(arr[by0:by1, ox0:bx0].reshape(-1, 3))
        if ox1 > bx1:
            ring_pixels.append(arr[by0:by1, bx1:ox1].reshape(-1, 3))

        if ring_pixels:
            ring_cat = np.concatenate(ring_pixels, axis=0)
            bg_rgb = tuple(int(v) for v in np.median(ring_cat, axis=0))
        else:
            patch = arr[by0:by1, bx0:bx1].reshape(-1, 3)
            bg_rgb = tuple(int(v) for v in np.median(patch, axis=0))

        inner = arr[by0:by1, bx0:bx1].reshape(-1, 3).astype(np.int16)
        bg_vec = np.array(bg_rgb, dtype=np.int16)
        dist = np.linalg.norm(inner - bg_vec, axis=1)
        fg_mask = dist > 28.0
        if np.any(fg_mask):
            fg_candidates = inner[fg_mask]
            fg_dists = dist[fg_mask]
            # Pick top 45% highest-contrast pixels to skip anti-aliased fringe
            cutoff = np.percentile(fg_dists, 55)
            strong = fg_candidates[fg_dists >= cutoff]
            fg_rgb = tuple(int(v) for v in np.median(strong if len(strong) else fg_candidates, axis=0))
        else:
            bg_lum = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
            fg_rgb = (15, 23, 42) if bg_lum > 140 else (248, 250, 252)
        return bg_rgb, fg_rgb

    # Pure Pillow fallback
    bg_rgb = rgb_img.getpixel((max(0, bx0 - 2), max(0, by0 - 2)))[:3]
    bg_lum = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
    fg_rgb = (15, 23, 42) if bg_lum > 140 else (248, 250, 252)
    return bg_rgb, fg_rgb


def detect_image_text_boxes(
    image_bytes: bytes,
    *,
    language: str = "eng+hin",
    timeout_seconds: float = 25.0,
) -> dict[str, Any]:
    """Run Tesseract TSV OCR on an image and enrich boxes with color & script hints."""
    from services.ocr import run_image_ocr_tsv

    png_bytes = _image_to_png_bytes(image_bytes)
    with _open_image(png_bytes) as img:
        rgb_img = img.convert("RGB")
        w, h = rgb_img.size
        ocr_res = run_image_ocr_tsv(
            png_bytes,
            language=language,
            timeout_seconds=timeout_seconds,
        )
        enriched_boxes: list[dict[str, Any]] = []
        for raw in ocr_res.get("boxes", []):
            x0 = max(0, int(raw["x"]))
            y0 = max(0, int(raw["y"]))
            bw = max(1, int(raw["width"]))
            bh = max(1, int(raw["height"]))
            x1 = min(w, x0 + bw)
            y1 = min(h, y0 + bh)
            bg_rgb, fg_rgb = _sample_box_colors(rgb_img, x0, y0, x1, y1)
            text = str(raw["text"])
            suggested_font = detect_script_font_for_text(text, preferred_font="noto-sans")
            enriched_boxes.append(
                {
                    "box_id": raw["box_id"],
                    "text": text,
                    "confidence": raw["confidence"],
                    "bbox_px": {"x": x0, "y": y0, "width": max(1, x1 - x0), "height": max(1, y1 - y0)},
                    "bbox": {
                        "x": round(x0 / max(1, w), 5),
                        "y": round(y0 / max(1, h), 5),
                        "width": round((x1 - x0) / max(1, w), 5),
                        "height": round((y1 - y0) / max(1, h), 5),
                    },
                    "color": _rgb_to_hex(fg_rgb),
                    "bg_color": _rgb_to_hex(bg_rgb),
                    "font_id": suggested_font,
                    "font_size_est": max(10, int(round(bh * 0.85))),
                    "rtl": contains_rtl_script(text),
                }
            )
    return {
        "boxes": enriched_boxes,
        "full_text": ocr_res.get("full_text", ""),
        "language": language,
    }


def _inpaint_text_box(
    rgb_img: Image.Image,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    bg_rgb: tuple[int, int, int],
) -> Image.Image:
    """Erase ONLY old text glyph strokes via local glyph-mask TELEA inpainting, keeping background pixels sharp."""
    w, h = rgb_img.size
    pad = max(4, int(round(min(max(1, x1 - x0), max(1, y1 - y0)) * 0.16)))
    ix0 = max(0, x0 - pad)
    iy0 = max(0, y0 - pad)
    ix1 = min(w, x1 + pad)
    iy1 = min(h, y1 + pad)

    if HAS_OPENCV and cv2 is not None and np is not None:
        rgb_arr = np.asarray(rgb_img.convert("RGB")).copy()
        patch = rgb_arr[iy0:iy1, ix0:ix1]
        ph, pw = patch.shape[:2]
        if ph < 3 or pw < 3:
            return Image.fromarray(rgb_arr)

        cy0 = max(0, y0 - iy0)
        cx0 = max(0, x0 - ix0)
        cy1 = min(ph, max(cy0 + 1, y1 - iy0))
        cx1 = min(pw, max(cx0 + 1, x1 - ix0))

        interior_mask = np.zeros((ph, pw), dtype=bool)
        interior_mask[cy0:cy1, cx0:cx1] = True
        border_mask = ~interior_mask

        patch_f = patch.astype(np.float32)
        if np.any(border_mask):
            local_bg = np.median(patch_f[border_mask], axis=0)
            border_dist = np.linalg.norm(patch_f[border_mask] - local_bg, axis=1)
            border_p95 = float(np.percentile(border_dist, 95))
        else:
            local_bg = np.array(bg_rgb, dtype=np.float32)
            border_p95 = 4.0

        dist = np.linalg.norm(patch_f - local_bg, axis=2)
        dist_thresh = max(24.0, border_p95 + 12.0)

        # Adaptive luminance stroke detection (handles gradients/textured backgrounds without blurring them)
        patch_gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        blk_sz = max(7, min(25, ((max(3, (cy1 - cy0) // 2)) | 1)))
        bg_lum = float(0.299 * local_bg[0] + 0.587 * local_bg[1] + 0.114 * local_bg[2])
        int_gray = patch_gray[cy0:cy1, cx0:cx1]
        dark_text = float(np.percentile(int_gray, 15)) < bg_lum - 12.0
        light_text = float(np.percentile(int_gray, 85)) > bg_lum + 12.0

        adapt_fg = np.zeros((ph, pw), dtype=bool)
        if dark_text:
            th_dark = cv2.adaptiveThreshold(
                patch_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blk_sz, 10
            )
            adapt_fg |= th_dark > 0
        if light_text:
            th_light = cv2.adaptiveThreshold(
                patch_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blk_sz, -10
            )
            adapt_fg |= th_light > 0

        glyph_bool = interior_mask & ((dist > dist_thresh) | (adapt_fg & (dist > max(20.0, border_p95 + 8.0))))
        if int(np.count_nonzero(glyph_bool)) < max(4, int(0.01 * (cy1 - cy0) * (cx1 - cx0))):
            glyph_bool = interior_mask & (dist > max(16.0, border_p95 * 0.8 + 8.0))

        glyph_mask = (glyph_bool.astype(np.uint8) * 255)
        kernel = np.ones((3, 3), dtype=np.uint8)
        glyph_mask = cv2.dilate(glyph_mask, kernel, iterations=1)

        if int(np.count_nonzero(glyph_mask)) > 0:
            patch_bgr = cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)
            inpainted_bgr = cv2.inpaint(patch_bgr, glyph_mask, 3, cv2.INPAINT_TELEA)
            inpainted_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
            # Only overwrite glyph pixels; keep 100% of non-glyph background pixels untouched and sharp
            keep = glyph_mask > 0
            patch_out = patch.copy()
            patch_out[keep] = inpainted_rgb[keep]
            rgb_arr[iy0:iy1, ix0:ix1] = patch_out
        return Image.fromarray(rgb_arr)

    out = rgb_img.copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle([ix0, iy0, ix1, iy1], fill=bg_rgb)
    return out


def _wrap_text_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    direction: str | None,
) -> list[str]:
    """Wrap paragraph lines softly to stay within `max_width`."""
    paragraphs = text.splitlines() or [text]
    lines: list[str] = []
    for para in paragraphs:
        words = para.split(" ")
        current = ""
        for word in words:
            candidate = word if not current else f"{current} {word}"
            kwargs: dict[str, Any] = {"font": font}
            if direction:
                kwargs["direction"] = direction
            bbox = draw.textbbox((0, 0), candidate, **kwargs)
            tw = bbox[2] - bbox[0]
            if tw <= max_width or not current:
                current = candidate
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
    return lines or [text]


def _fit_text_layout(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    font_id: str | None,
    bold: bool,
    box_w: int,
    box_h: int,
    rtl: bool,
) -> tuple[ImageFont.FreeTypeFont, list[str], int, int]:
    """Auto-fit bundled Noto font size cleanly so text fits within (box_w, box_h)."""
    direction = "rtl" if (rtl and _has_raqm()) else None
    max_start = max(14, min(180, int(round(box_h * 1.4))))
    chosen_font = _resolve_pil_font(font_id, text, max_start, bold=bold)
    chosen_lines = [text]
    total_h = box_h

    def _measure_lines(font: ImageFont.FreeTypeFont, lines: list[str], sz: int) -> tuple[int, int]:
        line_spacing = max(2, int(round(sz * 0.16)))
        max_lw = 0
        sum_h = 0
        for ln in lines:
            kw: dict[str, Any] = {"font": font}
            if direction:
                kw["direction"] = direction
            bb = draw.textbbox((0, 0), ln, **kw)
            lw = bb[2] - bb[0]
            lh = max(8, bb[3] - bb[1])
            max_lw = max(max_lw, lw)
            sum_h += lh
        return max_lw, sum_h + line_spacing * max(0, len(lines) - 1)

    # First pass for single-line labels: fit cleanly on 1 line down to ~55% of box height without overlapping neighbors
    if "\n" not in text:
        min_single = max(12, int(round(box_h * 0.55)))
        for sz in range(max_start, min_single - 1, -1):
            font = _resolve_pil_font(font_id, text, sz, bold=bold)
            lw, lh = _measure_lines(font, [text], sz)
            if lw <= max(12, int(box_w)) and lh <= max(14, int(box_h * 1.18)):
                return font, [text], sz, lh

    # Second pass: wrap lines if text is multi-line or much wider than narrow box
    for sz in range(max_start, 7, -1):
        font = _resolve_pil_font(font_id, text, sz, bold=bold)
        wrapped = _wrap_text_lines(draw, text, font, max_width=max(12, box_w), direction=direction)
        max_lw, total_h_candidate = _measure_lines(font, wrapped, sz)
        if max_lw <= max(12, int(box_w)) and total_h_candidate <= max(14, int(box_h * 1.18)):
            return font, wrapped, sz, total_h_candidate
        chosen_font = font
        chosen_lines = wrapped
        total_h = total_h_candidate
    return chosen_font, chosen_lines, 8, total_h


def erase_and_render_text_boxes(
    image_bytes: bytes,
    replacements: list[dict[str, Any]],
) -> dict[str, Any]:
    """Erase original OCR text boxes (inpaint) and render replacement text with bundled Noto fonts."""
    if not replacements:
        raise ImageOperationError("At least one text replacement is required.", code="INVALID_REQUEST")

    with _open_image(image_bytes) as src_img:
        has_alpha = "A" in src_img.getbands()
        alpha_chan = src_img.convert("RGBA").split()[3] if has_alpha else None
        work_rgb = src_img.convert("RGB")
        w, h = work_rgb.size

        for item in replacements:
            bbox = item.get("bbox") or {}
            nx = max(0.0, min(1.0, float(bbox.get("x", 0.0))))
            ny = max(0.0, min(1.0, float(bbox.get("y", 0.0))))
            nw = max(0.005, min(1.0, float(bbox.get("width", 0.1))))
            nh = max(0.005, min(1.0, float(bbox.get("height", 0.05))))
            x0 = int(round(nx * w))
            y0 = int(round(ny * h))
            x1 = min(w, max(x0 + 6, int(round((nx + nw) * w))))
            y1 = min(h, max(y0 + 6, int(round((ny + nh) * h))))

            new_text = str(item.get("new_text", "")).strip()
            bg_rgb, sampled_fg = _sample_box_colors(work_rgb, x0, y0, x1, y1)
            fg_spec = item.get("color")
            fg_rgb = _parse_hex_color(fg_spec, default=sampled_fg)

            work_rgb = _inpaint_text_box(work_rgb, x0, y0, x1, y1, bg_rgb)
            if not new_text:
                continue

            rtl = bool(item.get("rtl", False)) or contains_rtl_script(new_text)
            align = str(item.get("align", "right" if rtl else "left")).lower()
            if align not in ("left", "center", "right"):
                align = "left"
            bold = bool(item.get("bold", False))
            font_id = item.get("font_id") or "auto"

            draw = ImageDraw.Draw(work_rgb)
            box_w = max(12, x1 - x0)
            box_h = max(12, y1 - y0)
            font, lines, sz, total_h = _fit_text_layout(
                draw,
                new_text,
                font_id=str(font_id),
                bold=bold,
                box_w=box_w,
                box_h=box_h,
                rtl=rtl,
            )

            direction = "rtl" if (rtl and _has_raqm()) else None
            line_spacing = max(2, int(round(sz * 0.16)))
            cur_y = y0 + (box_h - total_h) / 2.0
            for ln in lines:
                measure_kw: dict[str, Any] = {"font": font}
                if direction:
                    measure_kw["direction"] = direction
                bb = draw.textbbox((0, 0), ln, **measure_kw)
                lw = bb[2] - bb[0]
                lh = max(8, bb[3] - bb[1])

                if align == "center":
                    tx = x0 + (box_w - lw) / 2.0 - bb[0]
                elif align == "right":
                    tx = max(float(x0), float(x1 - lw)) - bb[0]
                else:
                    tx = x0 - bb[0]
                ty = cur_y - bb[1]

                draw_kw: dict[str, Any] = {"font": font, "fill": fg_rgb}
                if direction:
                    draw_kw["direction"] = direction
                if bold and str(font_id) not in ("noto-sans", "noto-sans-bold", "noto-sans-devanagari"):
                    draw_kw["stroke_width"] = max(1, sz // 28)
                    draw_kw["stroke_fill"] = fg_rgb

                draw.text((tx, ty), ln, **draw_kw)
                cur_y += lh + line_spacing

        out_img: Image.Image = work_rgb
        if alpha_chan is not None:
            out_img = work_rgb.convert("RGBA")
            out_img.putalpha(alpha_chan)

        out_bytes, ext, mime = _encode_clean_image(out_img, fmt="PNG")
        return {
            "bytes": out_bytes,
            "ext": ext,
            "mime_type": mime,
            "width": out_img.width,
            "height": out_img.height,
            "mode": out_img.mode,
            "has_alpha": "A" in out_img.getbands(),
        }


def _draw_sticker_vector(
    layer: Image.Image,
    sticker_id: str,
    cx: float,
    cy: float,
    size: float,
    color_rgb: tuple[int, int, int],
) -> None:
    """Draw sharp vector stickers directly onto RGBA layer without relying on system emoji fonts."""
    draw = ImageDraw.Draw(layer)
    r = max(10.0, size / 2.0)

    if sticker_id == "star":
        pts: list[tuple[float, float]] = []
        for i in range(10):
            ang = math.radians(-90 + i * 36)
            rad = r if i % 2 == 0 else r * 0.44
            pts.append((cx + math.cos(ang) * rad, cy + math.sin(ang) * rad))
        draw.polygon(pts, fill=color_rgb + (255,), outline=(255, 255, 255, 230))
    elif sticker_id == "check":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color_rgb + (255,), outline=(255, 255, 255, 230), width=max(2, int(r * 0.1)))
        p1 = (cx - r * 0.42, cy + r * 0.04)
        p2 = (cx - r * 0.1, cy + r * 0.36)
        p3 = (cx + r * 0.46, cy - r * 0.32)
        draw.line([p1, p2, p3], fill=(255, 255, 255, 255), width=max(3, int(r * 0.22)), joint="curve")
    elif sticker_id == "warning":
        pts = [
            (cx, cy - r),
            (cx + r * 0.92, cy + r * 0.8),
            (cx - r * 0.92, cy + r * 0.8),
        ]
        draw.polygon(pts, fill=color_rgb + (255,), outline=(15, 23, 42, 230))
        bw = max(2, int(r * 0.16))
        draw.line([(cx, cy - r * 0.35), (cx, cy + r * 0.25)], fill=(15, 23, 42, 255), width=bw)
        draw.ellipse([cx - bw * 0.7, cy + r * 0.42, cx + bw * 0.7, cy + r * 0.58], fill=(15, 23, 42, 255))
    elif sticker_id == "heart":
        left_c = (cx - r * 0.38, cy - r * 0.24)
        right_c = (cx + r * 0.38, cy - r * 0.24)
        cr = r * 0.44
        draw.ellipse([left_c[0] - cr, left_c[1] - cr, left_c[0] + cr, left_c[1] + cr], fill=color_rgb + (255,))
        draw.ellipse([right_c[0] - cr, right_c[1] - cr, right_c[0] + cr, right_c[1] + cr], fill=color_rgb + (255,))
        draw.polygon([(cx - r * 0.82, cy - r * 0.08), (cx + r * 0.82, cy - r * 0.08), (cx, cy + r * 0.86)], fill=color_rgb + (255,))
    else:  # badge / sparkle default
        draw.rounded_rectangle(
            [cx - r, cy - r * 0.55, cx + r, cy + r * 0.55],
            radius=max(6, int(r * 0.28)),
            fill=color_rgb + (255,),
            outline=(255, 255, 255, 240),
            width=max(2, int(r * 0.1)),
        )
        font = _resolve_pil_font("noto-sans-bold", "OK", max(10, int(r * 0.5)))
        bb = draw.textbbox((0, 0), sticker_id.upper()[:8], font=font)
        draw.text(
            (cx - (bb[2] - bb[0]) / 2, cy - (bb[3] - bb[1]) / 2 - bb[1]),
            sticker_id.upper()[:8],
            font=font,
            fill=(255, 255, 255, 255),
        )


def apply_image_layers(image_bytes: bytes, layers: list[dict[str, Any]]) -> dict[str, Any]:
    """Composite interactive Konva text layers, shapes, arrows, and stickers onto the image."""
    if not layers:
        raise ImageOperationError("At least one layer is required.", code="INVALID_REQUEST")

    with _open_image(image_bytes) as src_img:
        base = src_img.convert("RGBA")
        w, h = base.size

        for item in layers:
            kind = str(item.get("kind", "text")).lower()
            nx = float(item.get("x", 0.1))
            ny = float(item.get("y", 0.1))
            nw = max(0.01, float(item.get("width", 0.2)))
            nh = max(0.01, float(item.get("height", 0.1)))
            rotation = float(item.get("rotation", 0.0))

            px = nx * w
            py = ny * h
            pw = max(12.0, nw * w)
            ph = max(12.0, nh * h)
            color_rgb = _parse_hex_color(item.get("color"), default=(17, 24, 39))

            overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            if kind == "text":
                text_val = str(item.get("text", "")).strip()
                if not text_val:
                    continue
                font_size = max(10, min(260, int(round(float(item.get("font_size", 32))))))
                bold = bool(item.get("bold", False))
                italic = bool(item.get("italic", False))
                rtl = bool(item.get("rtl", False)) or contains_rtl_script(text_val)
                outline_color = item.get("outline_color")
                outline_width = max(0, min(12, int(item.get("outline_width", 0))))
                shadow = bool(item.get("shadow", False))
                font_id = str(item.get("font_id") or "noto-sans")

                font = _resolve_pil_font(font_id, text_val, font_size, bold=bold)
                direction = "rtl" if (rtl and _has_raqm()) else None

                # Render onto padded tight patch so italic shear + rotation remain crisp
                pad = max(24, outline_width * 2 + 16)
                tw_box = max(32, int(pw + pad * 2))
                th_box = max(32, int(ph + pad * 4))
                txt_layer = Image.new("RGBA", (tw_box, th_box), (0, 0, 0, 0))
                td = ImageDraw.Draw(txt_layer)

                wrapped = _wrap_text_lines(td, text_val, font, max_width=max(24, int(pw)), direction=direction)
                line_sp = max(4, int(round(font_size * 0.2)))
                cy_off = pad
                stroke_rgb = _parse_hex_color(outline_color, default=(255, 255, 255)) if outline_width > 0 else None
                eff_stroke_w = outline_width if outline_width > 0 else (max(1, font_size // 28) if bold and font_id not in ("noto-sans", "noto-sans-bold", "noto-sans-devanagari") else 0)
                eff_stroke_fill = stroke_rgb if outline_width > 0 else color_rgb

                for ln in wrapped:
                    kw: dict[str, Any] = {"font": font}
                    if direction:
                        kw["direction"] = direction
                    bb = td.textbbox((0, 0), ln, **kw)
                    lh = max(font_size, bb[3] - bb[1])
                    if shadow:
                        sh_kw = dict(kw)
                        td.text((pad + 2 - bb[0], cy_off + 2 - bb[1]), ln, fill=(0, 0, 0, 140), **sh_kw)
                    draw_kw = dict(kw)
                    if eff_stroke_w > 0:
                        draw_kw["stroke_width"] = eff_stroke_w
                        draw_kw["stroke_fill"] = eff_stroke_fill + (255,)
                    td.text((pad - bb[0], cy_off - bb[1]), ln, fill=color_rgb + (255,), **draw_kw)
                    cy_off += lh + line_sp

                if italic:
                    shear = 0.22
                    xshift = int(round(th_box * shear))
                    txt_layer = txt_layer.transform(
                        (tw_box + xshift, th_box),
                        Image.Transform.AFFINE,
                        (1, shear, -xshift * 0.35, 0, 1, 0),
                        resample=Image.Resampling.BICUBIC,
                    )

                if abs(rotation) > 0.1:
                    txt_layer = txt_layer.rotate(-rotation, expand=True, resample=Image.Resampling.BICUBIC)
                    ox = int(round(px + pw / 2 - txt_layer.width / 2))
                    oy = int(round(py + ph / 2 - txt_layer.height / 2))
                else:
                    ox = int(round(px - pad))
                    oy = int(round(py - pad))
                overlay.alpha_composite(txt_layer, dest=(ox, oy))

            elif kind in ("rect", "circle", "line", "arrow"):
                stroke_w = max(1, min(30, int(round(float(item.get("stroke_width", 4))))))
                fill_hex = item.get("fill_color")
                fill_rgba = (_parse_hex_color(fill_hex) + (180,)) if fill_hex and str(fill_hex).lower() != "transparent" else None
                draw = ImageDraw.Draw(overlay)
                x0, y0, x1, y1 = int(px), int(py), int(px + pw), int(py + ph)
                if kind == "rect":
                    draw.rectangle([x0, y0, x1, y1], fill=fill_rgba, outline=color_rgb + (255,), width=stroke_w)
                elif kind == "circle":
                    draw.ellipse([x0, y0, x1, y1], fill=fill_rgba, outline=color_rgb + (255,), width=stroke_w)
                else:
                    # Line or Arrow uses explicit start/end points or bounding diagonal
                    p1 = (px, py + ph * 0.5)
                    p2 = (px + pw, py + ph * 0.5)
                    if "points" in item and isinstance(item["points"], list) and len(item["points"]) >= 4:
                        pts_raw = [float(v) for v in item["points"][:4]]
                        p1 = (pts_raw[0] * w, pts_raw[1] * h)
                        p2 = (pts_raw[2] * w, pts_raw[3] * h)
                    draw.line([p1, p2], fill=color_rgb + (255,), width=stroke_w)
                    if kind == "arrow":
                        ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
                        head_len = max(12.0, stroke_w * 3.2)
                        a1 = (p2[0] - head_len * math.cos(ang - 0.5), p2[1] - head_len * math.sin(ang - 0.5))
                        a2 = (p2[0] - head_len * math.cos(ang + 0.5), p2[1] - head_len * math.sin(ang + 0.5))
                        draw.polygon([p2, a1, a2], fill=color_rgb + (255,))
            elif kind == "sticker":
                sticker_id = str(item.get("sticker_id") or "star").lower()
                _draw_sticker_vector(
                    overlay,
                    sticker_id,
                    cx=px + pw / 2.0,
                    cy=py + ph / 2.0,
                    size=min(pw, ph),
                    color_rgb=color_rgb,
                )

            base = Image.alpha_composite(base, overlay)

        out_bytes, ext, mime = _encode_clean_image(base, fmt="PNG")
        return {
            "bytes": out_bytes,
            "ext": ext,
            "mime_type": mime,
            "width": base.width,
            "height": base.height,
            "mode": base.mode,
            "has_alpha": True,
        }


def crop_image(image_bytes: bytes, box: dict[str, float]) -> dict[str, Any]:
    with _open_image(image_bytes) as src:
        w, h = src.size
        nx = max(0.0, min(0.98, float(box.get("x", 0.0))))
        ny = max(0.0, min(0.98, float(box.get("y", 0.0))))
        nw = max(0.02, min(1.0 - nx, float(box.get("width", 1.0))))
        nh = max(0.02, min(1.0 - ny, float(box.get("height", 1.0))))
        x0 = max(0, int(round(nx * w)))
        y0 = max(0, int(round(ny * h)))
        x1 = min(w, max(x0 + 8, int(round((nx + nw) * w))))
        y1 = min(h, max(y0 + 8, int(round((ny + nh) * h))))
        cropped = src.crop((x0, y0, x1, y1))
        out_bytes, ext, mime = _encode_clean_image(cropped, fmt="PNG")
        return {
            "bytes": out_bytes,
            "ext": ext,
            "mime_type": mime,
            "width": cropped.width,
            "height": cropped.height,
            "mode": cropped.mode,
            "has_alpha": "A" in cropped.getbands(),
        }


def rotate_image(image_bytes: bytes, angle: float) -> dict[str, Any]:
    with _open_image(image_bytes) as src:
        base = src.convert("RGBA")
        # Pillow rotate() is counter-clockwise; negate so positive angle rotates clockwise like PDF/UI
        rotated = base.rotate(-angle, expand=True, resample=Image.Resampling.BICUBIC)
        if rotated.width > MAX_IMAGE_DIMENSION_PX or rotated.height > MAX_IMAGE_DIMENSION_PX:
            rotated.thumbnail((MAX_IMAGE_DIMENSION_PX, MAX_IMAGE_DIMENSION_PX), Image.Resampling.LANCZOS)
        out_bytes, ext, mime = _encode_clean_image(rotated, fmt="PNG")
        return {
            "bytes": out_bytes,
            "ext": ext,
            "mime_type": mime,
            "width": rotated.width,
            "height": rotated.height,
            "mode": rotated.mode,
            "has_alpha": "A" in rotated.getbands(),
        }


def flip_image(image_bytes: bytes, direction: str) -> dict[str, Any]:
    d = direction.strip().lower()
    if d not in ("horizontal", "vertical"):
        raise ImageOperationError("Flip direction must be 'horizontal' or 'vertical'.", code="INVALID_REQUEST")
    with _open_image(image_bytes) as src:
        method = Image.Transpose.FLIP_LEFT_RIGHT if d == "horizontal" else Image.Transpose.FLIP_TOP_BOTTOM
        flipped = src.transpose(method)
        out_bytes, ext, mime = _encode_clean_image(flipped, fmt="PNG")
        return {
            "bytes": out_bytes,
            "ext": ext,
            "mime_type": mime,
            "width": flipped.width,
            "height": flipped.height,
            "mode": flipped.mode,
            "has_alpha": "A" in flipped.getbands(),
        }


def resize_image(
    image_bytes: bytes,
    *,
    width: int,
    height: int,
    max_dim_px: int = MAX_IMAGE_DIMENSION_PX,
) -> dict[str, Any]:
    if width < 1 or height < 1 or width > max_dim_px or height > max_dim_px:
        raise ImageOperationError(
            f"Target dimensions must be between 1 and {max_dim_px} pixels.",
            code="IMAGE_DIMENSIONS_TOO_LARGE",
        )
    with _open_image(image_bytes) as src:
        resized = src.resize((width, height), Image.Resampling.LANCZOS)
        out_bytes, ext, mime = _encode_clean_image(resized, fmt="PNG")
        return {
            "bytes": out_bytes,
            "ext": ext,
            "mime_type": mime,
            "width": resized.width,
            "height": resized.height,
            "mode": resized.mode,
            "has_alpha": "A" in resized.getbands(),
        }


def adjust_image(
    image_bytes: bytes,
    *,
    brightness: float = 1.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
) -> dict[str, Any]:
    with _open_image(image_bytes) as src:
        alpha = src.convert("RGBA").split()[3] if "A" in src.getbands() else None
        rgb = src.convert("RGB")
        rgb = ImageEnhance.Brightness(rgb).enhance(max(0.1, min(3.0, brightness)))
        rgb = ImageEnhance.Contrast(rgb).enhance(max(0.1, min(3.0, contrast)))
        rgb = ImageEnhance.Color(rgb).enhance(max(0.0, min(3.0, saturation)))
        out: Image.Image = rgb
        if alpha is not None:
            out = rgb.convert("RGBA")
            out.putalpha(alpha)
        out_bytes, ext, mime = _encode_clean_image(out, fmt="PNG")
        return {
            "bytes": out_bytes,
            "ext": ext,
            "mime_type": mime,
            "width": out.width,
            "height": out.height,
            "mode": out.mode,
            "has_alpha": alpha is not None,
        }


def filter_image(image_bytes: bytes, filter_name: str) -> dict[str, Any]:
    fname = filter_name.strip().lower()
    if fname not in ("none", "grayscale", "sepia", "invert", "sharpen", "soft_blur"):
        raise ImageOperationError(
            "Filter must be none, grayscale, sepia, invert, sharpen, or soft_blur.",
            code="INVALID_FILTER",
        )
    with _open_image(image_bytes) as src:
        alpha = src.convert("RGBA").split()[3] if "A" in src.getbands() else None
        rgb = src.convert("RGB")
        if fname == "grayscale":
            rgb = ImageOps.grayscale(rgb).convert("RGB")
        elif fname == "sepia":
            gray = ImageOps.grayscale(rgb)
            rgb = ImageOps.colorize(gray, black="#2c1d0f", white="#f5e6cf").convert("RGB")
        elif fname == "invert":
            rgb = ImageOps.invert(rgb)
        elif fname == "sharpen":
            rgb = rgb.filter(ImageFilter.SHARPEN)
        elif fname == "soft_blur":
            rgb = rgb.filter(ImageFilter.GaussianBlur(radius=2.2))

        out: Image.Image = rgb
        if alpha is not None:
            out = rgb.convert("RGBA")
            out.putalpha(alpha)
        out_bytes, ext, mime = _encode_clean_image(out, fmt="PNG")
        return {
            "bytes": out_bytes,
            "ext": ext,
            "mime_type": mime,
            "width": out.width,
            "height": out.height,
            "mode": out.mode,
            "has_alpha": alpha is not None,
        }


def apply_region_effect(
    image_bytes: bytes,
    *,
    mode: str,
    box: dict[str, float],
    strength: int = 12,
) -> dict[str, Any]:
    """Apply localized Gaussian blur or pixelation mosaic over a normalized region."""
    m = mode.strip().lower()
    if m not in ("blur", "pixelate"):
        raise ImageOperationError("Region effect mode must be 'blur' or 'pixelate'.", code="INVALID_REQUEST")
    with _open_image(image_bytes) as src:
        out = src.convert("RGBA")
        w, h = out.size
        nx = max(0.0, min(0.99, float(box.get("x", 0.1))))
        ny = max(0.0, min(0.99, float(box.get("y", 0.1))))
        nw = max(0.01, min(1.0 - nx, float(box.get("width", 0.25))))
        nh = max(0.01, min(1.0 - ny, float(box.get("height", 0.2))))
        x0 = max(0, int(round(nx * w)))
        y0 = max(0, int(round(ny * h)))
        x1 = min(w, max(x0 + 4, int(round((nx + nw) * w))))
        y1 = min(h, max(y0 + 4, int(round((ny + nh) * h))))
        region = out.crop((x0, y0, x1, y1))

        if m == "blur":
            radius = max(2, min(40, strength))
            processed = region.filter(ImageFilter.GaussianBlur(radius=radius))
        else:
            block = max(4, min(48, strength))
            rw, rh = region.size
            sw = max(1, rw // block)
            sh = max(1, rh // block)
            tiny = region.resize((sw, sh), Image.Resampling.BILINEAR)
            processed = tiny.resize((rw, rh), Image.Resampling.NEAREST)

        out.paste(processed, (x0, y0))
        out_bytes, ext, mime = _encode_clean_image(out, fmt="PNG")
        return {
            "bytes": out_bytes,
            "ext": ext,
            "mime_type": mime,
            "width": out.width,
            "height": out.height,
            "mode": out.mode,
            "has_alpha": True,
        }


_REMBG_LOCK = threading.Lock()
_REMBG_SESSION: Any = None


def remove_background_optional(
    image_bytes: bytes,
    *,
    max_dim_px: int = REMBG_MAX_DIMENSION_PX,
    timeout_seconds: float = 45.0,
) -> dict[str, Any]:
    """Lazy-load and cache optional `rembg` session under strict dimension & timeout guards."""
    global _REMBG_SESSION
    with _open_image(image_bytes) as src:
        if src.width > max_dim_px or src.height > max_dim_px:
            raise ImageValidationError(
                f"Background removal is limited to images up to {max_dim_px}px per side.",
                code="IMAGE_DIMENSIONS_TOO_LARGE",
            )
    try:
        import rembg  # type: ignore
    except ImportError as exc:
        raise ImageFeatureUnavailableError(
            "Background removal requires the optional 'rembg' package, which is not installed.",
            code="FEATURE_UNAVAILABLE",
        ) from exc

    png_in = _image_to_png_bytes(image_bytes)

    def _run_rembg() -> bytes:
        global _REMBG_SESSION
        with _REMBG_LOCK:
            if _REMBG_SESSION is None and hasattr(rembg, "new_session"):
                _REMBG_SESSION = rembg.new_session("u2netp")
            sess = _REMBG_SESSION
        if sess is not None:
            return rembg.remove(png_in, session=sess)
        return rembg.remove(png_in)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        fut = pool.submit(_run_rembg)
        try:
            removed_bytes = fut.result(timeout=timeout_seconds)
        except concurrent.futures.TimeoutError as exc:
            raise ImageOperationError(
                "Background removal timed out on first model initialization. Please retry.",
                code="REMBG_TIMEOUT",
            ) from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    with _open_image(removed_bytes) as res:
        out_bytes, ext, mime = _encode_clean_image(res.convert("RGBA"), fmt="PNG")
        return {
            "bytes": out_bytes,
            "ext": ext,
            "mime_type": mime,
            "width": res.width,
            "height": res.height,
            "mode": "RGBA",
            "has_alpha": True,
        }


def export_image_format(
    image_bytes: bytes,
    *,
    fmt: str = "png",
    quality: int = 92,
) -> tuple[bytes, str, str]:
    """Convert stored image safely to PNG, JPG, or WebP with EXIF stripped."""
    with _open_image(image_bytes) as img:
        return _encode_clean_image(img, fmt=fmt, quality=quality)


def image_to_pdf_bytes(image_bytes: bytes) -> bytes:
    """Convert a raster image into a single-page PDF via PyMuPDF."""
    png_bytes = _image_to_png_bytes(image_bytes)
    with _open_image(png_bytes) as img:
        w, h = img.size
        # Scale large images down cleanly to standard points while preserving aspect ratio
        max_pt = 1200.0
        scale = min(1.0, max_pt / max(w, h))
        pw = max(72.0, round(w * scale, 2))
        ph = max(72.0, round(h * scale, 2))

    doc = fitz.open()
    page = doc.new_page(width=pw, height=ph)
    page.insert_image(fitz.Rect(0, 0, pw, ph), stream=png_bytes)
    out_bytes = doc.tobytes(garbage=3, deflate=True)
    doc.close()
    return out_bytes


# ==============================================================================
# Image Tools (Part A: Formats, Validation, SSIM/PSNR, Resize/Crop, Target Compression)
# ==============================================================================

IMAGE_TOOLS_FORMAT_MAP: dict[str, tuple[str, str]] = {
    "JPEG": ("jpg", "image/jpeg"),
    "JPG": ("jpg", "image/jpeg"),
    "PNG": ("png", "image/png"),
    "WEBP": ("webp", "image/webp"),
    "BMP": ("bmp", "image/bmp"),
    "TIFF": ("tiff", "image/tiff"),
    "GIF": ("gif", "image/gif"),
    "HEIF": ("heic", "image/heic"),
    "AVIF": ("avif", "image/avif"),
    "ICO": ("ico", "image/x-icon"),
}

IMAGE_TOOLS_OUTPUT_FORMATS: dict[str, tuple[str, str, str]] = {
    "jpg": ("JPEG", "jpg", "image/jpeg"),
    "jpeg": ("JPEG", "jpeg", "image/jpeg"),
    "png": ("PNG", "png", "image/png"),
    "webp": ("WEBP", "webp", "image/webp"),
    "bmp": ("BMP", "bmp", "image/bmp"),
    "tiff": ("TIFF", "tiff", "image/tiff"),
    "gif": ("GIF", "gif", "image/gif"),
    "ico": ("ICO", "ico", "image/x-icon"),
    "avif": ("AVIF", "avif", "image/avif"),
}

IMAGE_TOOLS_COMPRESS_PRESETS: dict[str, dict[str, Any]] = {
    "web": {"quality": 82, "max_longest_side": 1920, "progressive": True, "subsampling": "4:2:0", "strip_exif": True},
    "email": {"quality": 75, "max_longest_side": 1280, "progressive": True, "subsampling": "4:2:0", "strip_exif": True},
    "whatsapp": {"quality": 72, "max_longest_side": 1600, "progressive": True, "subsampling": "4:2:0", "strip_exif": True},
    "print": {"quality": 95, "max_longest_side": None, "progressive": False, "subsampling": "4:4:4", "strip_exif": False},
    "thumbnail": {"quality": 70, "max_longest_side": 400, "progressive": True, "subsampling": "4:2:0", "strip_exif": True},
}

_RESAMPLE_MAP = {
    "lanczos": Image.Resampling.LANCZOS,
    "bicubic": Image.Resampling.BICUBIC,
    "bilinear": Image.Resampling.BILINEAR,
    "nearest": Image.Resampling.NEAREST,
}

_SUBSAMPLING_MAP = {
    "4:4:4": 0,
    "4:2:2": 1,
    "4:2:0": 2,
}


def detect_image_magic(raw_bytes: bytes) -> str | None:
    """Identify image format strictly by magic bytes (ignores client extensions)."""
    if not raw_bytes or len(raw_bytes) < 4:
        return None
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if len(raw_bytes) >= 8 and raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "WEBP"
    if raw_bytes.startswith(b"BM"):
        return "BMP"
    if raw_bytes[:4] in (b"II*\x00", b"MM\x00*"):
        return "TIFF"
    if len(raw_bytes) >= 6 and raw_bytes[:6] in (b"GIF87a", b"GIF89a"):
        return "GIF"
    if raw_bytes[:4] == b"\x00\x00\x01\x00":
        return "ICO"
    if len(raw_bytes) >= 12 and raw_bytes[4:8] == b"ftyp":
        brand_slice = raw_bytes[8 : min(len(raw_bytes), 64)]
        if b"avif" in brand_slice or b"avis" in brand_slice:
            return "AVIF"
        for heif_brand in (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"heif"):
            if heif_brand in brand_slice:
                return "HEIF"
    return None


def _strip_gps_from_exif(img: Image.Image) -> bytes | None:
    """Return EXIF bytes with GPS IFD (0x8825) stripped and orientation normalized to 1."""
    try:
        exif = img.getexif()
        if not exif:
            return None
        if 0x8825 in exif:
            del exif[0x8825]
        exif[0x0112] = 1
        return exif.tobytes()
    except Exception:
        return None


def _normalize_pil_mode_for_processing(img: Image.Image) -> Image.Image:
    """Convert exotic image modes (CMYK, 16-bit, palette, LA) into clean 8-bit RGB/RGBA."""
    mode = img.mode
    if mode == "CMYK":
        return img.convert("RGB")
    if mode in ("I;16", "I;16L", "I;16B", "I"):
        if np is not None:
            arr = np.asarray(img, dtype=np.float64)
            hi = 65535.0 if arr.max() > 255.0 else 255.0
            scaled = np.clip((arr / hi) * 255.0, 0, 255).astype(np.uint8)
            return Image.fromarray(scaled, mode="L").convert("RGB")
        return img.point(lambda v: int(v * (255.0 / 65535.0))).convert("RGB")
    if mode == "P":
        if "transparency" in img.info:
            return img.convert("RGBA")
        return img.convert("RGB")
    if mode in ("LA", "PA"):
        return img.convert("RGBA")
    if mode in ("1", "L"):
        return img.convert("RGB")
    if mode not in ("RGB", "RGBA"):
        return img.convert("RGBA" if "A" in img.getbands() else "RGB")
    return img


def compute_ssim_psnr(orig_img: Image.Image, proc_img: Image.Image) -> tuple[float, float]:
    """Compute Wang et al. SSIM (0..1) and PSNR (dB) between original and processed images."""
    if np is None:
        return (1.0, 100.0)
    a = orig_img.convert("RGB")
    b = proc_img.convert("RGB")
    if b.size != a.size:
        b = b.resize(a.size, Image.Resampling.LANCZOS)

    # Cap comparison evaluation size for speed on huge 50MP photos while preserving exact degradation signal
    max_eval = 1024
    if max(a.size) > max_eval:
        scale = max_eval / float(max(a.size))
        ew = max(16, int(round(a.width * scale)))
        eh = max(16, int(round(a.height * scale)))
        a = a.resize((ew, eh), Image.Resampling.LANCZOS)
        b = b.resize((ew, eh), Image.Resampling.LANCZOS)

    arr1 = np.asarray(a, dtype=np.float64)
    arr2 = np.asarray(b, dtype=np.float64)
    mse = float(np.mean((arr1 - arr2) ** 2))
    psnr = 100.0 if mse <= 1e-10 else min(100.0, 10.0 * math.log10((255.0 ** 2) / mse))

    # Luminance channel (BT.601)
    y1 = 0.299 * arr1[:, :, 0] + 0.587 * arr1[:, :, 1] + 0.114 * arr1[:, :, 2]
    y2 = 0.299 * arr2[:, :, 0] + 0.587 * arr2[:, :, 1] + 0.114 * arr2[:, :, 2]

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    if HAS_OPENCV and cv2 is not None:
        mu1 = cv2.GaussianBlur(y1, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(y2, (11, 11), 1.5)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = np.maximum(0.0, cv2.GaussianBlur(y1 * y1, (11, 11), 1.5) - mu1_sq)
        sigma2_sq = np.maximum(0.0, cv2.GaussianBlur(y2 * y2, (11, 11), 1.5) - mu2_sq)
        sigma12 = cv2.GaussianBlur(y1 * y2, (11, 11), 1.5) - mu1_mu2
    else:
        mu1 = float(np.mean(y1))
        mu2 = float(np.mean(y2))
        sigma1_sq = float(np.var(y1))
        sigma2_sq = float(np.var(y2))
        sigma12 = float(np.mean((y1 - mu1) * (y2 - mu2)))
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    ssim_val = float(np.clip(np.mean(ssim_map), 0.0, 1.0))
    return (round(ssim_val, 4), round(psnr, 2))


def _resolve_output_spec(fmt: str) -> tuple[str, str, str]:
    key = (fmt or "jpg").strip().lower().lstrip(".")
    if key not in IMAGE_TOOLS_OUTPUT_FORMATS:
        raise ImageOperationError(
            f"Unsupported output image format '{fmt}'.",
            code="INVALID_FORMAT",
        )
    return IMAGE_TOOLS_OUTPUT_FORMATS[key]


def encode_image_bytes(
    img: Image.Image,
    fmt: str,
    *,
    quality: int = 85,
    subsampling: str = "4:2:0",
    progressive: bool = True,
    optimize: bool = True,
    bg_color: str = "#ffffff",
    dpi: int | None = None,
    exif_bytes: bytes | None = None,
    png_colors: int | None = None,
    png_dither: bool = True,
    oxipng_optimize: bool = False,
) -> tuple[bytes, str, str]:
    """Encode a PIL image to the target raster format with full quality/metadata controls."""
    pil_fmt, ext, mime = _resolve_output_spec(fmt)
    work = _normalize_pil_mode_for_processing(img)
    bg_rgb = _parse_hex_color(bg_color, (255, 255, 255))

    def _flatten_rgb(im: Image.Image) -> Image.Image:
        if "A" in im.getbands():
            base = Image.new("RGB", im.size, bg_rgb)
            rgba = im.convert("RGBA")
            base.paste(rgba, mask=rgba.split()[3])
            return base
        return im.convert("RGB")

    save_kwargs: dict[str, Any] = {}
    if dpi and dpi > 0:
        save_kwargs["dpi"] = (int(dpi), int(dpi))
    if exif_bytes and pil_fmt in ("JPEG", "WEBP", "PNG", "TIFF"):
        save_kwargs["exif"] = exif_bytes

    buf = io.BytesIO()
    if pil_fmt == "JPEG":
        out_img = _flatten_rgb(work)
        sub_val = _SUBSAMPLING_MAP.get(subsampling, 2)
        out_img.save(
            buf,
            format="JPEG",
            quality=max(1, min(100, int(quality))),
            optimize=bool(optimize),
            progressive=bool(progressive),
            subsampling=sub_val,
            **save_kwargs,
        )
    elif pil_fmt == "WEBP":
        out_img = work.convert("RGBA") if "A" in work.getbands() else work.convert("RGB")
        out_img.save(
            buf,
            format="WEBP",
            quality=max(1, min(100, int(quality))),
            method=4,
            **save_kwargs,
        )
    elif pil_fmt == "AVIF":
        if not features.check("avif"):
            raise ImageOperationError("AVIF encoding is not available on this server.", code="UNSUPPORTED_FORMAT")
        out_img = work.convert("RGBA") if "A" in work.getbands() else work.convert("RGB")
        out_img.save(
            buf,
            format="AVIF",
            quality=max(1, min(100, int(quality))),
            **{k: v for k, v in save_kwargs.items() if k != "dpi"},
        )
    elif pil_fmt == "PNG":
        out_img = work.convert("RGBA") if "A" in work.getbands() else work.convert("RGB")
        if png_colors is not None and 2 <= int(png_colors) <= 256:
            dither_mode = Image.Dither.FLOYDSTEINBERG if png_dither else Image.Dither.NONE
            if out_img.mode == "RGBA":
                out_img = out_img.quantize(colors=int(png_colors), method=Image.Quantize.FASTOCTREE, dither=dither_mode)
            else:
                out_img = out_img.quantize(colors=int(png_colors), dither=dither_mode)
        out_img.save(buf, format="PNG", optimize=bool(optimize), compress_level=9, **save_kwargs)
        raw_png = buf.getvalue()
        if oxipng_optimize and HAS_OXIPNG and pyoxipng is not None and not exif_bytes:
            try:
                raw_png = pyoxipng.optimize_from_memory(raw_png, level=3)
            except Exception:
                pass
        return raw_png, ext, mime
    elif pil_fmt == "BMP":
        out_img = _flatten_rgb(work)
        out_img.save(buf, format="BMP")
    elif pil_fmt == "TIFF":
        out_img = work.convert("RGBA") if "A" in work.getbands() else work.convert("RGB")
        out_img.save(buf, format="TIFF", compression="tiff_deflate", **save_kwargs)
    elif pil_fmt == "GIF":
        out_img = work.convert("RGBA") if "A" in work.getbands() else work.convert("RGB")
        pal = out_img.quantize(colors=256)
        pal.save(buf, format="GIF", optimize=bool(optimize))
    elif pil_fmt == "ICO":
        out_img = work.convert("RGBA")
        sizes = [(s, s) for s in (16, 32, 48, 64, 128, 256) if s <= max(out_img.size) or s <= 48]
        out_img.save(buf, format="ICO", sizes=sizes or [(32, 32)])
    return buf.getvalue(), ext, mime


def validate_and_ingest_image_tool(
    raw_bytes: bytes,
    filename: str = "image.png",
    *,
    max_bytes: int = MAX_IMAGE_TOOLS_BYTES,
    max_pixels: int = MAX_IMAGE_TOOLS_PIXELS,
    keep_exif: bool = False,
    keep_animation: bool = False,
) -> dict[str, Any]:
    """Validate uploaded image via magic bytes, prevent decompression bombs, apply EXIF orientation, and store clean raster."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded image is empty.", code="EMPTY_FILE")
    if len(raw_bytes) > max_bytes:
        limit_mb = max(1, max_bytes // (1024 * 1024))
        raise ImageValidationError(
            f"Image exceeds maximum allowed size of {limit_mb} MB.",
            code="FILE_TOO_LARGE",
        )

    magic_fmt = detect_image_magic(raw_bytes)
    if not magic_fmt:
        raise ImageValidationError(
            "File signature is not a supported image format (JPG, PNG, WebP, BMP, TIFF, GIF, HEIC, AVIF, ICO).",
            code="INVALID_IMAGE",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            w, h = probe.size
            if w <= 0 or h <= 0:
                raise ImageValidationError("Image has zero dimensions.", code="INVALID_IMAGE")
            if w * h > max_pixels:
                raise ImageValidationError(
                    f"Image ({w}x{h} = {w * h:,} px) exceeds {max_pixels // 1_000_000} MP decompression-bomb limit.",
                    code="IMAGE_TOO_MANY_PIXELS",
                )
            is_animated = bool(getattr(probe, "is_animated", False))
            frame_count = int(getattr(probe, "n_frames", 1) or 1)
            probe.verify()
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError("Image exceeds decompression bomb pixel safety limit.", code="IMAGE_TOO_MANY_PIXELS") from exc
    except Exception as exc:
        raise ImageValidationError("Image file is corrupted or unreadable.", code="CORRUPT_IMAGE") from exc

    try:
        with Image.open(io.BytesIO(raw_bytes)) as src:
            src.load()
            clean_exif = _strip_gps_from_exif(src) if keep_exif else None
            # Handle animated GIF / WebP explicitly
            if is_animated and frame_count > 1 and keep_animation and magic_fmt in ("GIF", "WEBP"):
                frames = [
                    _normalize_pil_mode_for_processing(ImageOps.exif_transpose(frame.copy()))
                    for frame in ImageSequence.Iterator(src)
                ]
                durations = [int(f.info.get("duration", src.info.get("duration", 100)) or 100) for f in ImageSequence.Iterator(src)]
                out_buf = io.BytesIO()
                out_fmt = magic_fmt
                frames[0].save(
                    out_buf,
                    format=out_fmt,
                    save_all=True,
                    append_images=frames[1:],
                    loop=int(src.info.get("loop", 0) or 0),
                    duration=durations,
                )
                canonical_bytes = out_buf.getvalue()
                ext, mime = IMAGE_TOOLS_FORMAT_MAP[out_fmt]
                has_alpha = "A" in frames[0].getbands()
                width, height = frames[0].size
                mode = "RGBA" if has_alpha else "RGB"
            else:
                if is_animated and frame_count > 1:
                    src.seek(0)
                transposed = ImageOps.exif_transpose(src)
                normalized = _normalize_pil_mode_for_processing(transposed)
                if normalized.width * normalized.height > max_pixels:
                    raise ImageValidationError("Image exceeds pixel limit after orientation transform.", code="IMAGE_TOO_MANY_PIXELS")
                # Keep lossy formats canonical in their native format at q=95 to avoid ballooning sizes;
                # store lossless/HEIC/TIFF/BMP/ICO cleanly as lossless PNG (preserving alpha cleanly).
                store_fmt = "jpg" if magic_fmt == "JPEG" else ("webp" if magic_fmt == "WEBP" else ("avif" if magic_fmt == "AVIF" else "png"))
                canonical_bytes, ext, mime = encode_image_bytes(
                    normalized,
                    store_fmt,
                    quality=95,
                    subsampling="4:4:4",
                    progressive=False,
                    optimize=True,
                    exif_bytes=clean_exif,
                )
                has_alpha = "A" in normalized.getbands()
                width, height = normalized.size
                mode = "RGBA" if has_alpha else "RGB"
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError("Image exceeds decompression bomb pixel limit.", code="IMAGE_TOO_MANY_PIXELS") from exc
    except Exception as exc:
        raise ImageValidationError("Failed to decode uploaded image.", code="CORRUPT_IMAGE") from exc

    return {
        "bytes": canonical_bytes,
        "ext": ext,
        "mime_type": mime,
        "source_format": IMAGE_TOOLS_FORMAT_MAP.get(magic_fmt, ("bin", "application/octet-stream"))[0],
        "width": width,
        "height": height,
        "mode": mode,
        "has_alpha": has_alpha,
        "is_animated": is_animated,
        "frame_count": frame_count,
        "original_size_bytes": len(raw_bytes),
    }


def transform_image_pipeline(
    img: Image.Image,
    *,
    crop_box: dict[str, float] | None = None,
    crop_unit: str = "norm",
    rotate_deg: float = 0.0,
    straighten_deg: float = 0.0,
    flip_h: bool = False,
    flip_v: bool = False,
    resize_mode: str | None = None,
    resize_width: int | None = None,
    resize_height: int | None = None,
    resize_percent: float | None = None,
    longest_side: int | None = None,
    shortest_side: int | None = None,
    lock_aspect: bool = True,
    fit_mode: str = "stretch",
    bg_color: str = "#ffffff",
    resample: str = "lanczos",
    sharpen: float = 0.0,
    max_longest_side: int | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Fixed order of operations: orient -> crop -> rotate/flip -> resize -> optional sharpen."""
    warnings: list[str] = []
    work = _normalize_pil_mode_for_processing(ImageOps.exif_transpose(img))
    orig_w, orig_h = work.size

    # 1. Crop (normalized [0..1] or exact pixel box x, y, width/w, height/h)
    if crop_box is not None:
        if crop_unit == "px":
            cx0 = max(0, min(work.width - 1, int(round(crop_box.get("x", 0)))))
            cy0 = max(0, min(work.height - 1, int(round(crop_box.get("y", 0)))))
            cw = int(round(crop_box.get("width", crop_box.get("w", work.width - cx0))))
            ch = int(round(crop_box.get("height", crop_box.get("h", work.height - cy0))))
            cx1 = min(work.width, max(cx0 + 1, cx0 + max(1, cw)))
            cy1 = min(work.height, max(cy0 + 1, cy0 + max(1, ch)))
        else:
            nx = max(0.0, min(0.99, float(crop_box.get("x", 0.0))))
            ny = max(0.0, min(0.99, float(crop_box.get("y", 0.0))))
            nw = max(0.005, min(1.0 - nx, float(crop_box.get("width", 1.0 - nx))))
            nh = max(0.005, min(1.0 - ny, float(crop_box.get("height", 1.0 - ny))))
            cx0 = max(0, int(round(nx * work.width)))
            cy0 = max(0, int(round(ny * work.height)))
            cx1 = min(work.width, max(cx0 + 1, int(round((nx + nw) * work.width))))
            cy1 = min(work.height, max(cy0 + 1, int(round((ny + nh) * work.height))))
        work = work.crop((cx0, cy0, cx1, cy1))

    # 2. Rotate / Straighten / Flip
    total_rot = float(rotate_deg or 0.0) + float(straighten_deg or 0.0)
    if abs(total_rot % 360.0) > 1e-3:
        rgba = work.convert("RGBA")
        # Positive angle clockwise visually matches Image Tools UI intuition -> PIL rotates CCW so negate
        work = rgba.rotate(-total_rot, resample=Image.Resampling.BICUBIC, expand=True)
    if flip_h:
        work = work.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if flip_v:
        work = work.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    # 3. Resize
    resamp = _RESAMPLE_MAP.get((resample or "lanczos").lower(), Image.Resampling.LANCZOS)
    pre_w, pre_h = work.size
    target_w, target_h = pre_w, pre_h

    rmode = (resize_mode or "").strip().lower()
    if rmode == "percent" and resize_percent is not None:
        pct = max(1.0, min(500.0, float(resize_percent))) / 100.0
        target_w = max(1, int(round(pre_w * pct)))
        target_h = max(1, int(round(pre_h * pct)))
    elif rmode == "longest_side" and longest_side is not None and longest_side > 0:
        scale = float(longest_side) / float(max(pre_w, pre_h))
        target_w = max(1, int(round(pre_w * scale)))
        target_h = max(1, int(round(pre_h * scale)))
    elif rmode == "shortest_side" and shortest_side is not None and shortest_side > 0:
        scale = float(shortest_side) / float(min(pre_w, pre_h))
        target_w = max(1, int(round(pre_w * scale)))
        target_h = max(1, int(round(pre_h * scale)))
    elif rmode == "exact" and (resize_width is not None or resize_height is not None):
        if lock_aspect:
            if resize_width is not None and resize_height is None:
                scale = float(resize_width) / float(pre_w)
                target_w = max(1, int(resize_width))
                target_h = max(1, int(round(pre_h * scale)))
            elif resize_height is not None and resize_width is None:
                scale = float(resize_height) / float(pre_h)
                target_h = max(1, int(resize_height))
                target_w = max(1, int(round(pre_w * scale)))
            else:
                target_w = max(1, int(resize_width or pre_w))
                target_h = max(1, int(resize_height or pre_h))
        else:
            target_w = max(1, int(resize_width or pre_w))
            target_h = max(1, int(resize_height or pre_h))

    if max_longest_side is not None and max_longest_side > 0 and max(target_w, target_h) > max_longest_side:
        cap_scale = float(max_longest_side) / float(max(target_w, target_h))
        target_w = max(1, int(round(target_w * cap_scale)))
        target_h = max(1, int(round(target_h * cap_scale)))

    if target_w * target_h > MAX_IMAGE_TOOLS_PIXELS:
        raise ImageOperationError("Target resize dimensions exceed 50 MP safety limit.", code="IMAGE_TOO_MANY_PIXELS")

    upscaled = target_w > pre_w or target_h > pre_h
    if upscaled:
        warnings.append("Upscaling enlarges pixels without improving source detail.")

    if (target_w, target_h) != (pre_w, pre_h):
        fmode = (fit_mode or "stretch").strip().lower()
        if fmode == "cover":
            work = ImageOps.fit(work, (target_w, target_h), method=resamp)
        elif fmode == "contain":
            fitted = ImageOps.contain(work, (target_w, target_h), method=resamp)
            if (bg_color or "").strip().lower() == "transparent":
                canvas = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
                fitted_rgba = fitted.convert("RGBA")
                ox = (target_w - fitted_rgba.width) // 2
                oy = (target_h - fitted_rgba.height) // 2
                canvas.paste(fitted_rgba, (ox, oy), mask=fitted_rgba.split()[3])
                work = canvas
            else:
                bg_rgb = _parse_hex_color(bg_color, (255, 255, 255))
                canvas = Image.new("RGB", (target_w, target_h), bg_rgb)
                ox = (target_w - fitted.width) // 2
                oy = (target_h - fitted.height) // 2
                if "A" in fitted.getbands():
                    rgba = fitted.convert("RGBA")
                    canvas.paste(rgba, (ox, oy), mask=rgba.split()[3])
                else:
                    canvas.paste(fitted.convert("RGB"), (ox, oy))
                work = canvas
        else:
            work = work.resize((target_w, target_h), resamp)

    # 4. Optional sharpen
    if sharpen and float(sharpen) > 0.0:
        pct_sharp = int(min(250, max(20, round(float(sharpen) * 100))))
        work = work.filter(ImageFilter.UnsharpMask(radius=1.2, percent=pct_sharp, threshold=2))

    return work, {
        "input_width": orig_w,
        "input_height": orig_h,
        "output_width": work.width,
        "output_height": work.height,
        "upscaled": upscaled,
        "warnings": warnings,
    }


def _pad_encoded_to_min(raw_bytes: bytes, fmt_upper: str, min_bytes: int) -> tuple[bytes, bool]:
    """Append harmless metadata padding (without touching pixel data) when source < min_bytes."""
    if len(raw_bytes) >= min_bytes:
        return raw_bytes, False
    needed = min_bytes - len(raw_bytes)
    if fmt_upper == "JPEG" and raw_bytes.startswith(b"\xff\xd8") and raw_bytes.endswith(b"\xff\xd9"):
        # Insert COM (0xFF 0xFE) segments (max ~65530 payload each) right before EOI
        chunks: list[bytes] = []
        rem = needed
        while rem > 0:
            overhead = 4
            if rem <= overhead:
                payload_len = 1
            else:
                payload_len = min(65500, rem - overhead)
            seg_len = payload_len + 2
            chunks.append(b"\xff\xfe" + seg_len.to_bytes(2, "big") + (b" " * payload_len))
            rem -= payload_len + overhead
        return raw_bytes[:-2] + b"".join(chunks) + b"\xff\xd9", True

    if fmt_upper == "PNG" and len(raw_bytes) > 12:
        # Insert harmless tEXt chunk cleanly right before IEND (last 12 bytes)
        import zlib
        key = b"PDFStudioPad\x00"
        payload_len = max(1, needed - (12 + len(key)))
        data = key + (b" " * payload_len)
        ctype = b"tEXt"
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        chunk = len(data).to_bytes(4, "big") + ctype + data + crc.to_bytes(4, "big")
        return raw_bytes[:-12] + chunk + raw_bytes[-12:], True

    return raw_bytes, False


def compress_to_target(
    image: Image.Image | bytes,
    min_bytes: int | None,
    max_bytes: int,
    format: str = "jpg",
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compress an image to hit max_bytes (and optional min_bytes range) via quality binary search & Lanczos scaling."""
    opts = dict(options or {})
    if isinstance(image, (bytes, bytearray)):
        src_img = _open_image(bytes(image))
        orig_len = len(image)
    else:
        src_img = _normalize_pil_mode_for_processing(image)
        orig_len = len(encode_image_bytes(src_img, format, quality=95)[0])

    src_img = _normalize_pil_mode_for_processing(src_img)
    orig_w, orig_h = src_img.size
    target_max = max(1024, int(max_bytes))
    target_min = max(0, int(min_bytes)) if min_bytes is not None else None
    if target_min is not None and target_min > target_max:
        target_min = target_max

    pil_fmt, out_ext, out_mime = _resolve_output_spec(format)
    subsampling = str(opts.get("subsampling", "4:2:0"))
    progressive = bool(opts.get("progressive", True))
    optimize = bool(opts.get("optimize", True))
    bg_color = str(opts.get("bg_color", "#ffffff"))
    min_quality = max(1, min(80, int(opts.get("min_quality", 30))))
    png_dither = bool(opts.get("png_dither", True))
    oxipng_opt = bool(opts.get("oxipng_optimize", False))
    pad_to_min = bool(opts.get("pad_to_min", False))
    dpi = opts.get("dpi")
    exif_bytes = opts.get("exif_bytes") if not opts.get("strip_exif", True) else None

    source_hint_fmt = str(opts.get("source_format") or "").lower()
    suggest_lossy_format: str | None = None
    if source_hint_fmt in ("png", "bmp", "tiff", "gif") and pil_fmt == "PNG" and target_max <= 300_000:
        suggest_lossy_format = "jpg"

    warnings: list[str] = []
    padded = False
    best_bytes: bytes = b""
    best_q = 95
    best_img = src_img

    def _encode_candidate(cand_img: Image.Image, q: int, *, sub: str = subsampling, colors: int | None = None) -> bytes:
        b, _, _ = encode_image_bytes(
            cand_img,
            out_ext,
            quality=q,
            subsampling=sub,
            progressive=progressive,
            optimize=optimize,
            bg_color=bg_color,
            dpi=dpi,
            exif_bytes=exif_bytes,
            png_colors=colors,
            png_dither=png_dither,
            oxipng_optimize=oxipng_opt,
        )
        return b

    def _bsearch_quality(cand_img: Image.Image, q_low: int, q_high: int, *, sub: str = subsampling) -> tuple[bytes | None, int | None]:
        lo, hi = q_low, q_high
        winner_b: bytes | None = None
        winner_q: int | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            enc = _encode_candidate(cand_img, mid, sub=sub)
            if len(enc) <= target_max:
                winner_b = enc
                winner_q = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return winner_b, winner_q

    if pil_fmt in ("JPEG", "WEBP", "AVIF"):
        # Step 1: Try quality search [min_quality..95] at original dimensions
        found_b, found_q = _bsearch_quality(src_img, min_quality, 95)
        if found_b is not None and found_q is not None:
            best_bytes, best_q, best_img = found_b, found_q, src_img
        else:
            # Step 2: Scale down ~10% per step (Lanczos) until min_quality fits, then maximize quality again
            cur_img = src_img
            scale = 1.0
            for _ in range(36):
                next_scale = scale * 0.9
                nw = max(32, min(cur_img.width - 1 if cur_img.width > 32 else 32, int(round(orig_w * next_scale))))
                nh = max(32, min(cur_img.height - 1 if cur_img.height > 32 else 32, int(round(orig_h * next_scale))))
                scale = min(nw / max(1, orig_w), nh / max(1, orig_h))
                cur_img = src_img.resize((nw, nh), Image.Resampling.LANCZOS)
                probe_b = _encode_candidate(cur_img, min_quality)
                if len(probe_b) <= target_max:
                    # Step 4: Maximize visual quality up to 95 at these dimensions
                    hi_b, hi_q = _bsearch_quality(cur_img, min_quality, 95)
                    best_bytes = hi_b if hi_b is not None else probe_b
                    best_q = hi_q if hi_q is not None else min_quality
                    best_img = cur_img
                    break
                if nw <= 32 and nh <= 32:
                    # Hard floor 32px: drop quality below min_quality (down to 1)
                    low_b, low_q = _bsearch_quality(cur_img, 1, min_quality - 1)
                    if low_b is not None and low_q is not None:
                        best_bytes, best_q, best_img = low_b, low_q, cur_img
                    else:
                        best_bytes = _encode_candidate(cur_img, 1)
                        best_q = 1
                        best_img = cur_img
                    break
            else:
                best_bytes = _encode_candidate(cur_img, 1)
                best_q = 1
                best_img = cur_img

        # Step 5: Range minimum handling
        if target_min is not None and len(best_bytes) < target_min:
            # Try disabling chroma subsampling (4:4:4) & quality up to 100 on best_img -> original
            for cand in ([best_img, src_img] if best_img is not src_img else [src_img]):
                for sub_opt in (subsampling, "4:4:4"):
                    for q_up in (95, 97, 99, 100):
                        up_b = _encode_candidate(cand, q_up, sub=sub_opt)
                        if target_min <= len(up_b) <= target_max:
                            best_bytes, best_q, best_img = up_b, q_up, cand
                            break
                        if len(up_b) <= target_max and len(up_b) > len(best_bytes):
                            best_bytes, best_q, best_img = up_b, q_up, cand
                    if len(best_bytes) >= target_min:
                        break
                if len(best_bytes) >= target_min:
                    break
            if len(best_bytes) < target_min and pad_to_min:
                best_bytes, padded = _pad_encoded_to_min(best_bytes, pil_fmt, target_min)
                if padded:
                    warnings.append("This only increases file size, not quality.")
    elif pil_fmt == "PNG":
        # Try lossless RGB/RGBA, then palette quantization (256 -> 128 -> 64 -> 32), then dimension scaling
        best_bytes = _encode_candidate(src_img, 95)
        best_q = 100
        best_img = src_img
        if len(best_bytes) > target_max:
            cur_img = src_img
            hit = False
            for step in range(36):
                for palette_n in (256, 128, 64, 32):
                    q_bytes = _encode_candidate(cur_img, 95, colors=palette_n)
                    if len(q_bytes) <= target_max:
                        best_bytes, best_q, best_img = q_bytes, 100, cur_img
                        hit = True
                        break
                    if len(q_bytes) < len(best_bytes):
                        best_bytes, best_q, best_img = q_bytes, 100, cur_img
                if hit or (cur_img.width <= 32 and cur_img.height <= 32):
                    break
                nw = max(32, min(cur_img.width - 1 if cur_img.width > 32 else 32, int(round(cur_img.width * 0.9))))
                nh = max(32, min(cur_img.height - 1 if cur_img.height > 32 else 32, int(round(cur_img.height * 0.9))))
                cur_img = src_img.resize((nw, nh), Image.Resampling.LANCZOS)
            if not hit:
                warnings.append("PNG is lossless and large by nature; consider JPG or WebP for smaller targets.")
                suggest_lossy_format = "webp"
        if target_min is not None and len(best_bytes) < target_min and pad_to_min:
            best_bytes, padded = _pad_encoded_to_min(best_bytes, "PNG", target_min)
            if padded:
                warnings.append("This only increases file size, not quality.")
    else:
        # Uncompressed / fixed-encoding formats (BMP / TIFF / GIF) -> scale down if oversized
        cur_img = src_img
        best_bytes = _encode_candidate(cur_img, 95)
        best_q = 95
        best_img = cur_img
        for _ in range(30):
            if len(best_bytes) <= target_max or (cur_img.width <= 32 and cur_img.height <= 32):
                break
            nw = max(32, min(cur_img.width - 1 if cur_img.width > 32 else 32, int(round(cur_img.width * 0.9))))
            nh = max(32, min(cur_img.height - 1 if cur_img.height > 32 else 32, int(round(cur_img.height * 0.9))))
            cur_img = src_img.resize((nw, nh), Image.Resampling.LANCZOS)
            best_bytes = _encode_candidate(cur_img, 95)
            best_img = cur_img
        if len(best_bytes) > target_max:
            suggest_lossy_format = "jpg"
            warnings.append(f"{pil_fmt} files may stay large; try JPG or WebP to hit smaller sizes.")

    # Compute exact metrics on decoded final pixels
    try:
        decoded_final = _open_image(best_bytes)
        ssim_val, psnr_val = compute_ssim_psnr(src_img, decoded_final)
    except Exception:
        ssim_val, psnr_val = compute_ssim_psnr(src_img, best_img)

    final_w, final_h = best_img.size
    dim_ratio = min(final_w / max(1, orig_w), final_h / max(1, orig_h))
    if dim_ratio < 0.30 or ssim_val < 0.85:
        warnings.append("Image will look soft or blurry")

    saved_pct = round(max(-999.0, ((orig_len - len(best_bytes)) / max(1, orig_len)) * 100.0), 1)
    target_kb_label = f"{round(target_max / 1024, 1):g} KB"
    if (final_w, final_h) != (orig_w, orig_h):
        note = f"Dimensions reduced from {orig_w}x{orig_h} to {final_w}x{final_h} to reach {target_kb_label}."
    elif padded:
        note = f"Metadata padded to reach minimum target size ({round(len(best_bytes) / 1024, 1):g} KB). This only increases file size, not quality."
    else:
        note = f"Reached {round(len(best_bytes) / 1024, 1):g} KB at original {orig_w}x{orig_h} (quality {best_q})."

    return {
        "bytes": best_bytes,
        "ext": out_ext,
        "mime_type": out_mime,
        "original_width": orig_w,
        "original_height": orig_h,
        "width": final_w,
        "height": final_h,
        "original_size_bytes": orig_len,
        "size_bytes": len(best_bytes),
        "saved_percent": saved_pct,
        "quality_used": best_q,
        "ssim": ssim_val,
        "psnr": psnr_val,
        "scale_ratio": round(dim_ratio, 3),
        "blur_warning": any("soft or blurry" in w for w in warnings),
        "suggest_lossy_format": suggest_lossy_format,
        "padded_to_min": padded,
        "target_met": len(best_bytes) <= target_max and (target_min is None or len(best_bytes) >= target_min),
        "warnings": warnings,
        "note": note,
    }

