"""Background removal, edge refine, backdrop replace, Magic Eraser (LaMa), and distraction detector."""

from __future__ import annotations

import base64
import io
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from services.photo.enhance import _apply_tone_and_color_rgb
from services.photo.models import AI_ENHANCED_NOTE, PhotoStudioError
from services.photo.provider import ModelProvider


def _parse_hex_rgb(hex_color: str | None, default: tuple[int, int, int] = (255, 255, 255)) -> tuple[int, int, int]:
    if not hex_color:
        return default
    raw = hex_color.strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) != 6:
        return default
    try:
        return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))
    except ValueError:
        return default


def decode_mask_data_url(mask_b64: str | None, target_size: tuple[int, int]) -> np.ndarray | None:
    """Decode base64/data-URL PNG mask safely into `(H, W)` uint8 array resized to `target_size=(W, H)`."""
    if not mask_b64 or not mask_b64.strip():
        return None
    raw_str = mask_b64.strip()
    if "," in raw_str and raw_str.startswith("data:"):
        raw_str = raw_str.split(",", 1)[1]
    try:
        raw_bytes = base64.b64decode(raw_str, validate=True)
    except Exception as exc:
        raise PhotoStudioError("Malformed brush mask data.", code="INVALID_MASK", status_code=400) from exc
    if len(raw_bytes) > 10 * 1024 * 1024:
        raise PhotoStudioError("Mask image too large.", code="MASK_TOO_LARGE", status_code=413)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as m_im:
            # Prefer alpha channel when present (white strokes drawn onto transparent canvas), else luminance
            if "A" in m_im.getbands():
                alpha = np.array(m_im.convert("RGBA").split()[3], dtype=np.uint8)
                lum = np.array(m_im.convert("L"), dtype=np.uint8)
                arr = np.maximum(alpha, lum)
            else:
                arr = np.array(m_im.convert("L"), dtype=np.uint8)
            w, h = target_size
            if arr.shape != (h, w):
                arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
            return arr
    except Exception as exc:
        raise PhotoStudioError("Could not decode mask image.", code="INVALID_MASK", status_code=400) from exc


def remove_background_refined(
    img: Image.Image,
    provider: ModelProvider,
    *,
    model_id: str = "rembg_isnet",
    feather: float = 1.2,
    shift_edge: int = 0,
    hair_detail: float = 0.5,
    halo_cleanup: float = 0.35,
    add_mask: np.ndarray | None = None,
    erase_mask: np.ndarray | None = None,
) -> tuple[Image.Image, np.ndarray, dict[str, Any]]:
    """Remove background with rembg/BiRefNet + edge refine, hair detail, halo cleanup & brush overrides."""
    if model_id not in ("rembg_isnet", "birefnet_general"):
        model_id = "rembg_isnet"

    rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    raw_matte = provider.predict_bg_mask(rgb, model_id)
    mask_u8 = np.clip(np.rint(raw_matte * 255.0), 0, 255).astype(np.uint8)

    # 0. Remove stray disconnected specks (e.g. scan border artifacts) when a primary subject exists
    fg_bin = (mask_u8 > 32).astype(np.uint8)
    num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    if num_lbl > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max()) if areas.size > 0 else 0
        min_keep = max(32, int(max_area * 0.008))
        if max_area > 200:
            keep_mask = np.zeros_like(fg_bin, dtype=bool)
            for idx_lbl in range(1, num_lbl):
                if int(stats[idx_lbl, cv2.CC_STAT_AREA]) >= min_keep:
                    keep_mask |= lbl_map == idx_lbl
            mask_u8 = np.where(keep_mask, mask_u8, np.uint8(0))

    # 1. Edge shift (-10 erode .. +10 dilate)
    se = max(-10, min(10, int(shift_edge)))
    if se != 0:
        k = abs(se) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        if se > 0:
            mask_u8 = cv2.dilate(mask_u8, kernel, iterations=1)
        else:
            mask_u8 = cv2.erode(mask_u8, kernel, iterations=1)

    # 2. Hair detail edge contrast sharpening along transition zone (only where alpha is partial 15..240)
    hd = max(0.0, min(1.0, float(hair_detail)))
    if hd > 0.0:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = np.clip(np.sqrt(gx * gx + gy * gy) * 2.5, 0.0, 1.0)
        transition = (mask_u8 > 12) & (mask_u8 < 245)
        boosted = np.clip(mask_u8.astype(np.float32) * (1.0 + 0.35 * hd * edge_mag), 0.0, 255.0)
        mask_u8 = np.where(transition, np.rint(boosted), mask_u8).astype(np.uint8)

    # 3. Feather edge smoothing
    ft = max(0.0, min(10.0, float(feather)))
    if ft > 0.1:
        k = int(ft * 2) * 2 + 1
        blurred = cv2.GaussianBlur(mask_u8, (k, k), sigmaX=ft)
        edge_band = (mask_u8 > 8) & (mask_u8 < 248)
        mask_u8 = np.where(edge_band, blurred, mask_u8)

    # 4. User manual brush overrides
    if add_mask is not None:
        mask_u8 = np.maximum(mask_u8, add_mask)
    if erase_mask is not None:
        mask_u8 = np.where(erase_mask > 20, np.uint8(0), mask_u8)

    # 5. Edge halo decontamination (suppress color spill inside semi-transparent fringe)
    hc = max(0.0, min(1.0, float(halo_cleanup)))
    out_rgb = rgb.copy()
    if hc > 0.0:
        core_fg = mask_u8 > 220
        fringe = (mask_u8 > 5) & (mask_u8 <= 220)
        if np.any(core_fg) and np.any(fringe):
            k9 = np.ones((9, 9), np.uint8)
            near_core = cv2.dilate(core_fg.astype(np.uint8), k9, iterations=1) > 0
            fg_dilated = cv2.dilate(
                np.where(core_fg[..., None], out_rgb, np.uint8(0)),
                k9,
                iterations=1,
            )
            blended = np.rint(
                out_rgb.astype(np.float32) * (1.0 - 0.65 * hc)
                + fg_dilated.astype(np.float32) * (0.65 * hc)
            ).astype(np.uint8)
            out_rgb = np.where((fringe & near_core)[..., None], blended, out_rgb)

    rgba = np.dstack([out_rgb, mask_u8])
    return (
        Image.fromarray(rgba, mode="RGBA"),
        mask_u8,
        {
            "model_id": model_id,
            "ai_enhanced": provider.is_ai_neural,
            "ai_note": AI_ENHANCED_NOTE if provider.is_ai_neural else None,
        },
    )


def replace_background_photo(
    fg_rgba: Image.Image,
    *,
    mode: str = "transparent",
    color: str = "#ffffff",
    gradient_start: str = "#dbeafe",
    gradient_end: str = "#f8fafc",
    bg_image: Image.Image | None = None,
    blur_strength: int = 16,
    original_rgb: Image.Image | None = None,
) -> Image.Image:
    """Composite RGBA cutout over transparent, solid color, linear gradient, uploaded image, or blurred bokeh."""
    m = mode.strip().lower()
    w, h = fg_rgba.size

    if m == "transparent":
        return fg_rgba.copy()

    if m == "solid":
        rgb_col = _parse_hex_rgb(color, (255, 255, 255))
        bg = Image.new("RGBA", (w, h), (*rgb_col, 255))
    elif m == "gradient":
        c0 = np.array(_parse_hex_rgb(gradient_start, (219, 234, 254)), dtype=np.float32)
        c1 = np.array(_parse_hex_rgb(gradient_end, (248, 250, 252)), dtype=np.float32)
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        grad = np.rint(c0[None, None, :] * (1.0 - t) + c1[None, None, :] * t).astype(np.uint8)
        grad_full = np.broadcast_to(grad, (h, w, 3)).copy()
        bg = Image.fromarray(grad_full, mode="RGB").convert("RGBA")
    elif m == "image":
        if bg_image is None:
            raise PhotoStudioError("Custom background image was not provided.", code="MISSING_BG_IMAGE", status_code=400)
        bg = ImageOps.fit(bg_image.convert("RGBA"), (w, h), method=Image.Resampling.LANCZOS)
    elif m == "blur":
        src_for_blur = (original_rgb or fg_rgba).convert("RGB")
        if src_for_blur.size != (w, h):
            src_for_blur = src_for_blur.resize((w, h), Image.Resampling.LANCZOS)
        src_arr = np.array(src_for_blur, dtype=np.uint8)
        rad = max(3, min(61, int(blur_strength) * 2 + 1))
        blurred = cv2.GaussianBlur(src_arr, (rad, rad), sigmaX=max(1.5, blur_strength / 2.0))
        bg = Image.fromarray(blurred, mode="RGB").convert("RGBA")
    else:
        raise PhotoStudioError(
            "Background mode must be transparent, solid, gradient, image, or blur.",
            code="INVALID_BG_MODE",
            status_code=400,
        )

    return Image.alpha_composite(bg, fg_rgba.convert("RGBA"))


def magic_eraser_photo(
    img: Image.Image,
    mask_u8: np.ndarray,
    provider: ModelProvider,
) -> tuple[Image.Image, dict[str, Any]]:
    """Erase objects covered by `mask_u8 > 0` via LaMa while keeping unmasked pixels bit-identical."""
    has_alpha = "A" in img.getbands()
    alpha_band = img.convert("RGBA").split()[3] if has_alpha else None
    orig_rgb = np.array(img.convert("RGB"), dtype=np.uint8)

    if mask_u8.shape[:2] != orig_rgb.shape[:2]:
        mask_u8 = cv2.resize(mask_u8, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

    if int(mask_u8.max()) == 0:
        return img.copy(), {"inpainted_pixels": 0, "ai_enhanced": False}

    inpainted = provider.inpaint_lama(orig_rgb, mask_u8)
    # Guarantee pixels strictly outside mask_u8 == 0 remain untouched bit-for-bit
    binary_inside = (mask_u8 > 0)[..., None]
    final_rgb = np.where(binary_inside, inpainted, orig_rgb)

    out_img: Image.Image = Image.fromarray(final_rgb, mode="RGB")
    if alpha_band is not None:
        out_img = out_img.convert("RGBA")
        out_img.putalpha(alpha_band)

    return out_img, {
        "inpainted_pixels": int(np.count_nonzero(mask_u8 > 0)),
        "ai_enhanced": provider.is_ai_neural,
        "ai_note": AI_ENHANCED_NOTE if provider.is_ai_neural else None,
    }


def detect_small_distractions(img: Image.Image, *, max_suggestions: int = 12) -> list[dict[str, Any]]:
    """Locate small high-contrast distracting spots/specks for quick Magic Eraser suggestions."""
    rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    combined = np.maximum(tophat, blackhat)

    thresh_val = max(24, int(np.percentile(combined, 98.5)))
    _, bw = cv2.threshold(combined, thresh_val, 255, cv2.THRESH_BINARY)
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)

    img_area = float(max(1, h * w))
    min_area = max(9.0, img_area * 0.0001)
    max_area = max(min_area + 20.0, img_area * 0.015)

    boxes: list[dict[str, Any]] = []
    for idx in range(1, num_labels):
        x, y, bw_px, bh_px, area = [int(v) for v in stats[idx]]
        if area < min_area or area > max_area:
            continue
        pad = 3
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw_px + pad)
        y1 = min(h, y + bh_px + pad)
        boxes.append(
            {
                "id": f"spot-{len(boxes) + 1}",
                "x": round(x0 / w, 4),
                "y": round(y0 / h, 4),
                "width": round((x1 - x0) / w, 4),
                "height": round((y1 - y0) / h, 4),
                "area_px": area,
            }
        )
        if len(boxes) >= max_suggestions:
            break

    return boxes


def enhance_background_only(
    img: Image.Image,
    fg_mask_u8: np.ndarray,
    *,
    denoise: float = 0.0,
    dehaze: float = 0.0,
    auto_tone: bool = False,
    exposure: float = 0.0,
) -> Image.Image:
    """Enhance background pixels cleanly (`fg_mask == 0`) while leaving foreground pixels intact."""
    has_alpha = "A" in img.getbands()
    alpha_band = img.convert("RGBA").split()[3] if has_alpha else None
    orig_rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    enh_rgb = _apply_tone_and_color_rgb(
        orig_rgb,
        denoise=denoise,
        dehaze=dehaze,
        auto_tone=auto_tone,
        exposure=exposure,
    )
    bg_weight = (1.0 - np.clip(fg_mask_u8.astype(np.float32) / 255.0, 0.0, 1.0))[..., None]
    out_rgb = np.rint(enh_rgb.astype(np.float32) * bg_weight + orig_rgb.astype(np.float32) * (1.0 - bg_weight)).astype(
        np.uint8
    )
    out: Image.Image = Image.fromarray(out_rgb, mode="RGB")
    if alpha_band is not None:
        out = out.convert("RGBA")
        out.putalpha(alpha_band)
    return out
