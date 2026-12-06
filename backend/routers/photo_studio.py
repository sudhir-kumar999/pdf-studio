"""FastAPI routes for Photo Studio (Models, Hardware, Queue, Enhance, Background, Magic Eraser, Face, Retouch, Passport, Privacy, Restore, Creative & Batch)."""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, File, Query, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from middleware import error_response
from routers.files import _check_turnstile, _get_session_id, _get_store, _read_upload_limited
from services.image_ops import (
    IMAGE_DISCLAIMER_TEXT,
    ImageValidationError,
    _open_image,
    compress_to_target,
    encode_image_bytes,
    image_to_pdf_bytes,
    transform_image_pipeline,
    validate_and_ingest_image_tool,
)
from services.pdf_ops import inspect_pdf_safe
from services.photo.background import (
    decode_mask_data_url,
    detect_small_distractions,
    enhance_background_only,
    magic_eraser_photo,
    remove_background_refined,
    replace_background_photo,
)
from services.photo.batch import MAX_BATCH_FILES, PhotoBatchManager
from services.photo.creative import apply_creative_effects, create_collage_or_contact_sheet
from services.photo.dslr import SKY_REPLACED_NOTE, apply_dslr_look_chain, replace_sky_ai
from services.photo.enhance import auto_enhance_chain, enhance_photo, estimate_enhance_time_sec
from services.photo.face import (
    auto_crop_headshot,
    detect_faces_and_landmarks,
    polish_face_features,
    restore_faces_pipeline,
)
from services.photo.models import (
    AI_ENHANCED_NOTE,
    ModelManager,
    PhotoStudioError,
    detect_hardware,
)
from services.photo.passport import (
    PASSPORT_DISCLAIMER,
    PASSPORT_PRESETS,
    create_passport_photo,
    generate_print_sheet,
)
from services.photo.privacy import (
    clean_photo_exif,
    inspect_photo_exif,
    privacy_anonymize_faces,
    privacy_anonymize_regions,
)
from services.photo.provider import ModelProvider
from services.photo.restore import COLORIZE_DISCLAIMER, detect_scratches_mask, restore_old_photo
from services.photo.retouch import RETOUCH_PRESETS, retouch_faces
from services.photo.worker import PhotoJobManager
from services.security import sign_download_params, verify_download_params

# Operational logger only: never log client filenames, image pixels, face crops, or landmarks.
logger = logging.getLogger("pdf_studio.photo.router")

router = APIRouter(prefix="/photo-studio", tags=["photo-studio"])


class PhotoEnhanceParams(BaseModel):
    denoise: float = Field(default=0.0, ge=0.0, le=1.0)
    deblur: float = Field(default=0.0, ge=0.0, le=1.0)
    low_light: float = Field(default=0.0, ge=0.0, le=1.0)
    dehaze: float = Field(default=0.0, ge=0.0, le=1.0)
    auto_tone: bool = False
    white_balance: float = Field(default=0.0, ge=-1.0, le=1.0)
    exposure: float = Field(default=0.0, ge=-1.0, le=1.0)
    shadows: float = Field(default=0.0, ge=-1.0, le=1.0)
    highlights: float = Field(default=0.0, ge=-1.0, le=1.0)
    vibrance: float = Field(default=0.0, ge=-1.0, le=1.0)
    upscale_scale: Literal[1, 2, 4] = 1
    tile_size: int = Field(default=256, ge=64, le=1024)
    max_longest_side: int = Field(default=8000, ge=256, le=12000)
    grain_match: float = Field(default=0.0, ge=0.0, le=1.0)


class PhotoBackgroundParams(BaseModel):
    action: Literal["remove", "replace", "enhance_bg"] = "replace"
    model_id: Literal["rembg_isnet", "birefnet_general"] = "rembg_isnet"
    feather: float = Field(default=1.2, ge=0.0, le=10.0)
    shift_edge: int = Field(default=0, ge=-10, le=10)
    hair_detail: float = Field(default=0.5, ge=0.0, le=1.0)
    halo_cleanup: float = Field(default=0.35, ge=0.0, le=1.0)
    add_mask_b64: str | None = Field(default=None, max_length=12_000_000)
    erase_mask_b64: str | None = Field(default=None, max_length=12_000_000)
    replace_mode: Literal["transparent", "solid", "gradient", "image", "blur"] = "transparent"
    color: str = Field(default="#ffffff", max_length=24)
    gradient_start: str = Field(default="#dbeafe", max_length=24)
    gradient_end: str = Field(default="#f8fafc", max_length=24)
    bg_image_id: str | None = Field(default=None, min_length=10, max_length=128)
    blur_strength: int = Field(default=16, ge=2, le=40)
    bg_denoise: float = Field(default=0.0, ge=0.0, le=1.0)
    bg_dehaze: float = Field(default=0.0, ge=0.0, le=1.0)
    bg_auto_tone: bool = False
    bg_exposure: float = Field(default=0.0, ge=-1.0, le=1.0)


class PhotoMagicEraserParams(BaseModel):
    mask_b64: str = Field(..., min_length=10, max_length=12_000_000)


class PhotoFaceParams(BaseModel):
    action: Literal["restore", "headshot_crop", "polish", "combined"] = "restore"
    selected_face_indices: list[int] = Field(default_factory=list, max_length=25)
    restore_method: Literal["codeformer", "gfpgan_v1_4"] = "codeformer"
    fidelity: float = Field(default=0.7, ge=0.0, le=1.0)
    strength: float = Field(default=0.65, ge=0.0, le=1.0)
    stronger_mode: bool = False
    upscale_background: bool = False
    upscale_scale: Literal[2, 4] = 2
    crop_preset: Literal["square", "4:5", "profile", "linkedin"] = "square"
    headroom: float = Field(default=0.28, ge=0.08, le=0.65)
    level_eyes: bool = True
    red_eye: float = Field(default=0.0, ge=0.0, le=1.0)
    eye_brighten: float = Field(default=0.0, ge=0.0, le=1.0)
    teeth_whiten: float = Field(default=0.0, ge=0.0, le=1.0)
    under_eye_soften: float = Field(default=0.0, ge=0.0, le=1.0)
    include_face_compares: bool = False


class PhotoRetouchParams(BaseModel):
    preset: Literal["natural", "clean", "studio", "custom"] = "natural"
    selected_face_indices: list[int] = Field(default_factory=list, max_length=25)
    blemish: float = Field(default=0.2, ge=0.0, le=1.0)
    tone_evenness: float = Field(default=0.15, ge=0.0, le=1.0)
    shine_reduction: float = Field(default=0.15, ge=0.0, le=1.0)
    portrait_light: float = Field(default=0.1, ge=0.0, le=1.0)
    shadow_fill: float = Field(default=0.1, ge=0.0, le=1.0)


class PhotoAutoEnhanceParams(BaseModel):
    enable_denoise: bool = True
    source_quality: Literal["auto", "clean", "low_light", "very_noisy"] = "auto"
    enable_face_restore: bool = True
    enable_upscale: bool = False
    enable_tone: bool = True
    enable_sharpen: bool = True
    upscale_scale: Literal[2, 4] = 2
    restore_method: Literal["codeformer", "gfpgan_v1_4"] = "codeformer"
    fidelity: float = Field(default=0.7, ge=0.0, le=1.0)


class PhotoDslrLookParams(BaseModel):
    preset: Literal["natural", "portrait", "landscape"] = "natural"
    background_mode: Literal["sharp", "portrait_blur", "off"] | None = None
    focus_x: float | None = Field(default=None, ge=0.0, le=1.0)
    focus_y: float | None = Field(default=None, ge=0.0, le=1.0)
    strength: float = Field(default=1.0, ge=0.0, le=1.0)
    enable_wb_exposure: bool | None = None
    wb_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    exposure_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    enable_local_tone: bool | None = None
    local_tone_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    enable_bokeh: bool | None = None
    bokeh_radius: float | None = Field(default=None, ge=0.0, le=60.0)
    bokeh_feather: float | None = Field(default=None, ge=0.0, le=30.0)
    enable_clarity: bool | None = None
    clarity_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    enable_denoise: bool | None = None
    denoise_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    enable_sharpen: bool | None = None
    sharpen_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    enable_upscale: bool | None = None
    grain_match: float | None = Field(default=None, ge=0.0, le=1.0)
    enable_grade_vignette: bool | None = None
    grade_preset: Literal["natural", "warm", "cool", "studio"] | None = None
    grade_opacity: float | None = Field(default=None, ge=0.0, le=1.0)
    vignette_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    detail_enhance_enabled: bool = False
    detail_preset: Literal["natural", "natural_plus", "crisp"] = "natural"
    detail_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    show_texture_heatmap: bool = False
    enable_dehaze: bool = False
    dehaze_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    nature_vivid_enabled: bool = False
    nature_vivid_strength: float = Field(default=0.40, ge=0.0, le=1.0)
    protect_skin_tones: bool = True
    tile_size: int = Field(default=256, ge=64, le=1024)
    max_longest_side: int = Field(default=8000, ge=256, le=12000)


class PhotoSkyReplaceParams(BaseModel):
    sky_preset: Literal["clear_blue", "sunset", "dramatic_clouds", "custom"] = "clear_blue"
    sky_image_b64: str | None = Field(default=None, max_length=12000000)
    blend_strength: float = Field(default=0.92, ge=0.0, le=1.0)
    confirmed: bool = False


class PhotoPassportParams(BaseModel):
    preset: str = Field(default="india_passport_35x45", max_length=64)
    width_mm: float | None = Field(default=None, ge=10.0, le=300.0)
    height_mm: float | None = Field(default=None, ge=10.0, le=300.0)
    width_px: int | None = Field(default=None, ge=64, le=4000)
    height_px: int | None = Field(default=None, ge=64, le=4000)
    dpi: int = Field(default=300, ge=72, le=1200)
    bg_choice: Literal["white", "light_blue", "keep"] = "white"
    target_kb: int | None = Field(default=None, ge=5, le=20480)


class PhotoPrivacyParams(BaseModel):
    action: Literal["faces", "region_plates", "combined"] = "faces"
    selected_face_indices: list[int] = Field(default_factory=list)
    effect: Literal["blur", "pixelate", "sticker"] = "blur"
    strength: int = Field(default=24, ge=4, le=80)
    sticker_style: Literal["circle", "smile", "bar"] = "circle"
    detect_plates: bool = False
    mask_data_url: str | None = Field(default=None, max_length=8000000)


class PhotoRestoreParams(BaseModel):
    auto_scratches: bool = False
    mask_data_url: str | None = Field(default=None, max_length=8000000)
    defade: float = Field(default=0.0, ge=0.0, le=1.0)
    scan_deskew: bool = False
    scan_crop_borders: bool = False
    colorize_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    face_restore: bool = False
    codeformer_fidelity: float = Field(default=0.7, ge=0.0, le=1.0)


class PhotoCreativeParams(BaseModel):
    filter_preset: Literal["none", "natural", "warm", "cool", "bw", "film", "vivid"] = "none"
    artistic: Literal["none", "sketch", "pencil", "cartoon", "oil_paint"] = "none"
    vignette: float = Field(default=0.0, ge=0.0, le=1.0)
    grain: float = Field(default=0.0, ge=0.0, le=1.0)
    split_tone_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    split_shadow_hex: str = Field(default="#1e3a8a", max_length=16)
    split_highlight_hex: str = Field(default="#fde68a", max_length=16)
    lut_text: str | None = Field(default=None, max_length=2500000)
    border_px: int = Field(default=0, ge=0, le=300)
    border_color: str = Field(default="#ffffff", max_length=16)
    watermark_text: str | None = Field(default=None, max_length=120)
    watermark_opacity: float = Field(default=0.35, ge=0.05, le=1.0)


class PhotoStudioOpRequest(BaseModel):
    image_id: str = Field(..., min_length=10, max_length=128)
    mode: Literal[
        "enhance",
        "background",
        "magic_eraser",
        "face",
        "retouch",
        "auto_enhance",
        "dslr_look",
        "sky_replace",
        "passport",
        "privacy",
        "restore",
        "creative",
    ] = "enhance"
    full_res: bool = False
    enhance: PhotoEnhanceParams = Field(default_factory=PhotoEnhanceParams)
    background: PhotoBackgroundParams = Field(default_factory=PhotoBackgroundParams)
    magic_eraser: PhotoMagicEraserParams | None = None
    face: PhotoFaceParams = Field(default_factory=PhotoFaceParams)
    retouch: PhotoRetouchParams = Field(default_factory=PhotoRetouchParams)
    auto_enhance: PhotoAutoEnhanceParams = Field(default_factory=PhotoAutoEnhanceParams)
    dslr_look: PhotoDslrLookParams = Field(default_factory=PhotoDslrLookParams)
    sky_replace: PhotoSkyReplaceParams = Field(default_factory=PhotoSkyReplaceParams)
    passport: PhotoPassportParams = Field(default_factory=PhotoPassportParams)
    privacy: PhotoPrivacyParams = Field(default_factory=PhotoPrivacyParams)
    restore: PhotoRestoreParams = Field(default_factory=PhotoRestoreParams)
    creative: PhotoCreativeParams = Field(default_factory=PhotoCreativeParams)


class PhotoSingleRefRequest(BaseModel):
    image_id: str = Field(..., min_length=10, max_length=128)


class PhotoPassportSheetRequest(BaseModel):
    image_id: str = Field(..., min_length=10, max_length=128)
    sheet_size: Literal["4x6", "a4"] = "4x6"
    copies: int = Field(default=8, ge=1, le=40)
    cut_lines: bool = True
    dpi: int = Field(default=300, ge=72, le=1200)
    output_format: Literal["jpg", "png", "pdf"] = "jpg"


class PhotoExifCleanRequest(BaseModel):
    image_id: str = Field(..., min_length=10, max_length=128)
    remove_all: bool = False
    strip_gps: bool = True
    strip_device: bool = False
    strip_time: bool = False
    strip_other: bool = False


class PhotoCollageRequest(BaseModel):
    image_ids: list[str] = Field(..., min_length=1, max_length=36)
    cols: int = Field(default=2, ge=1, le=6)
    tile_w: int = Field(default=600, ge=120, le=2000)
    tile_h: int = Field(default=600, ge=120, le=2000)
    gap_px: int = Field(default=16, ge=0, le=120)
    bg_color: str = Field(default="#ffffff", max_length=16)
    as_pdf: bool = False


class PhotoBatchStep(BaseModel):
    kind: Literal[
        "auto_enhance",
        "enhance",
        "background",
        "retouch",
        "creative",
        "privacy",
        "restore",
        "resize",
        "compress",
    ]
    params: dict[str, Any] = Field(default_factory=dict)


class PhotoBatchRequest(BaseModel):
    image_ids: list[str] = Field(..., min_length=1, max_length=50)
    steps: list[PhotoBatchStep] = Field(..., min_length=1, max_length=12)
    naming_prefix: str = Field(default="edited_", max_length=32)
    output_format: Literal["keep", "jpg", "png", "webp"] = "keep"
    target_kb: int | None = Field(default=None, ge=5, le=20480)
    resize_max_side: int | None = Field(default=None, ge=64, le=8000)


def _get_model_manager(request: Request) -> ModelManager:
    return request.app.state.photo_model_manager


def _get_provider(request: Request) -> ModelProvider:
    return request.app.state.photo_provider


def _get_job_manager(request: Request) -> PhotoJobManager:
    return request.app.state.photo_job_manager


def _get_batch_manager(request: Request) -> PhotoBatchManager:
    return request.app.state.photo_batch_manager


def _sanitize_filename(raw_name: str | None, ext: str) -> str:
    safe_ext = re.sub(r"[^a-z0-9]", "", ext.lower()) or "png"
    base = (raw_name or "photo").replace("\\", "/").rsplit("/", 1)[-1]
    base = re.sub(r"\.[^.]+$", "", base)
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._-") or "photo"
    return f"{base[:64]}.{safe_ext}"


def _encode_zoom_safe(out_img: Any, out_fmt: str, *, quality: int = 95, marker_note: str | None = None) -> tuple[bytes, str, str]:
    """Encode image at zoom-safe quality (>= 95 for JPEG/WebP or lossless PNG) and embed any required marker."""
    import io
    from PIL import Image, PngImagePlugin

    fmt_clean = (out_fmt or "png").strip().lower()
    if fmt_clean == "jpeg":
        fmt_clean = "jpg"
    eff_q = max(95, min(100, int(quality)))
    if not marker_note:
        return encode_image_bytes(out_img, fmt_clean, quality=eff_q, optimize=True)

    buf = io.BytesIO()
    if fmt_clean == "png":
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_text("Description", marker_note)
        pnginfo.add_text("Comment", marker_note)
        out_img.save(buf, format="PNG", optimize=True, pnginfo=pnginfo)
        return buf.getvalue(), "png", "image/png"
    if fmt_clean == "jpg":
        work = out_img.convert("RGB") if out_img.mode != "RGB" else out_img
        exif = Image.Exif()
        exif[0x010E] = marker_note
        work.save(buf, format="JPEG", quality=eff_q, optimize=True, subsampling=0, exif=exif.tobytes())
        return buf.getvalue(), "jpg", "image/jpeg"
    out_bytes, ext, mime = encode_image_bytes(out_img, fmt_clean, quality=eff_q, optimize=True)
    return out_bytes, ext, mime


def _persist_photo_result(
    request: Request,
    *,
    out_img: Any,
    parent_rec: Any,
    op: str,
    meta_extra: dict[str, Any],
) -> dict[str, Any]:
    settings = request.app.state.settings
    store = _get_store(request)
    sid = _get_session_id(request)
    meta_clean = dict(meta_extra)
    pre_bytes = meta_clean.pop("compressed_jpg_bytes", None)
    marker_note = str(meta_clean.get("sky_replaced_note") or "") or None
    has_alpha = "A" in out_img.getbands()
    if isinstance(pre_bytes, (bytes, bytearray)) and not has_alpha:
        out_bytes = bytes(pre_bytes)
        ext = "jpg"
        mime = "image/jpeg"
    else:
        out_fmt = "png" if has_alpha else (parent_rec.ext if parent_rec.ext in ("jpg", "jpeg", "png", "webp") else "png")
        out_bytes, ext, mime = _encode_zoom_safe(out_img, out_fmt, quality=95, marker_note=marker_note)
    base_display = str(parent_rec.extra.get("display_name") or "photo")
    rec = store.raw.save_image(
        out_bytes,
        ext=ext,
        mime_type=mime,
        width=out_img.width,
        height=out_img.height,
        mode="RGBA" if has_alpha else "RGB",
        has_alpha=has_alpha,
        parent_id=parent_rec.image_id,
        op=op,
        owner_session_id=sid,
        no_expire=parent_rec.no_expire,
        extra={
            "source_format": ext,
            "original_size_bytes": len(out_bytes),
            "display_name": _sanitize_filename(base_display, ext),
            **meta_clean,
        },
    )
    res = rec.to_metadata()
    res.update(
        {
            "ai_enhanced": bool(meta_clean.get("ai_enhanced", False)),
            "ai_note": meta_clean.get("ai_note"),
            "meta": meta_clean,
            "download_url": f"/api/photo-studio/download/{rec.image_id}",
        }
    )
    if settings.session_secret:
        exp = int(time.time()) + int(settings.download_url_ttl_seconds)
        sig = sign_download_params(rec.image_id, exp, settings.session_secret)
        res["signed_download_url"] = f"/api/photo-studio/download/{rec.image_id}?exp={exp}&sig={sig}"
    return res


def _execute_photo_operation(
    request: Request,
    payload: PhotoStudioOpRequest,
    *,
    preview_only: bool = False,
    progress_cb: Any = None,
    cancel_check: Any = None,
) -> tuple[Any, Any, dict[str, Any]]:
    store = _get_store(request)
    provider = _get_provider(request)
    rec = store.get_image_record(payload.image_id)
    src_bytes = store.read_image_bytes(payload.image_id)

    with _open_image(src_bytes) as opened:
        work_img = opened.copy()
        if preview_only and max(work_img.size) > 720:
            work_img, _ = transform_image_pipeline(work_img, max_longest_side=720)

        bg_custom_img = None
        if payload.mode == "background" and payload.background.replace_mode == "image" and payload.background.bg_image_id:
            bg_bytes = store.read_image_bytes(payload.background.bg_image_id)
            with _open_image(bg_bytes) as bgo:
                bg_custom_img = bgo.copy()

        if payload.mode == "enhance":
            e = payload.enhance
            max_side = min(int(e.max_longest_side), request.app.state.settings.photo_max_output_dim_px)
            if preview_only and e.upscale_scale > 1:
                # In preview mode scale cleanly up to preview cap so UI remains responsive
                max_side = min(1440, max_side)
            out_img, op_meta = enhance_photo(
                work_img,
                provider,
                denoise=e.denoise,
                deblur=e.deblur,
                low_light=e.low_light,
                dehaze=e.dehaze,
                auto_tone=e.auto_tone,
                white_balance=e.white_balance,
                exposure=e.exposure,
                shadows=e.shadows,
                highlights=e.highlights,
                vibrance=e.vibrance,
                upscale_scale=e.upscale_scale,
                upscale_tile_size=e.tile_size,
                max_longest_side=max_side,
                grain_match=e.grain_match,
                cancel_check=cancel_check,
                progress_cb=progress_cb,
            )
            return out_img, rec, op_meta

        if payload.mode == "background":
            b = payload.background
            add_m = decode_mask_data_url(b.add_mask_b64, work_img.size)
            erase_m = decode_mask_data_url(b.erase_mask_b64, work_img.size)
            fg_rgba, mask_u8, bg_meta = remove_background_refined(
                work_img,
                provider,
                model_id=b.model_id,
                feather=b.feather,
                shift_edge=b.shift_edge,
                hair_detail=b.hair_detail,
                halo_cleanup=b.halo_cleanup,
                add_mask=add_m,
                erase_mask=erase_m,
            )
            if b.action == "enhance_bg":
                out_img = enhance_background_only(
                    work_img,
                    mask_u8,
                    denoise=b.bg_denoise,
                    dehaze=b.bg_dehaze,
                    auto_tone=b.bg_auto_tone,
                    exposure=b.bg_exposure,
                )
            elif b.action == "remove":
                out_img = fg_rgba
            else:
                out_img = replace_background_photo(
                    fg_rgba,
                    mode=b.replace_mode,
                    color=b.color,
                    gradient_start=b.gradient_start,
                    gradient_end=b.gradient_end,
                    bg_image=bg_custom_img,
                    blur_strength=b.blur_strength,
                    original_rgb=work_img,
                )
            return out_img, rec, bg_meta

        if payload.mode == "magic_eraser":
            if payload.magic_eraser is None:
                raise PhotoStudioError("Please brush an area to erase first.", code="MISSING_MASK", status_code=400)
            mask_u8 = decode_mask_data_url(payload.magic_eraser.mask_b64, work_img.size)
            if mask_u8 is None:
                raise PhotoStudioError("Could not decode eraser mask.", code="MISSING_MASK", status_code=400)
            out_img, er_meta = magic_eraser_photo(work_img, mask_u8, provider)
            return out_img, rec, er_meta

        if payload.mode == "face":
            fp = payload.face
            sel = fp.selected_face_indices or None
            if fp.action == "headshot_crop":
                f_idx = sel[0] if sel else 1
                out_img, f_meta = auto_crop_headshot(
                    work_img,
                    provider,
                    face_index=f_idx,
                    preset=fp.crop_preset,
                    headroom=fp.headroom,
                    level_eyes=fp.level_eyes,
                )
                return out_img, rec, f_meta
            if fp.action == "polish":
                out_img, f_meta = polish_face_features(
                    work_img,
                    provider,
                    selected_indices=sel,
                    red_eye=fp.red_eye,
                    eye_brighten=fp.eye_brighten,
                    teeth_whiten=fp.teeth_whiten,
                    under_eye_soften=fp.under_eye_soften,
                )
                return out_img, rec, f_meta
            if fp.action == "combined":
                cur_img, r_meta = restore_faces_pipeline(
                    work_img,
                    provider,
                    selected_indices=sel,
                    method=fp.restore_method,
                    fidelity=fp.fidelity,
                    strength=fp.strength,
                    stronger_mode=fp.stronger_mode,
                    upscale_background=False if preview_only else fp.upscale_background,
                    upscale_scale=fp.upscale_scale,
                    include_face_compares=fp.include_face_compares,
                )
                cur_img, _p_meta = polish_face_features(
                    cur_img,
                    provider,
                    selected_indices=sel,
                    red_eye=fp.red_eye,
                    eye_brighten=fp.eye_brighten,
                    teeth_whiten=fp.teeth_whiten,
                    under_eye_soften=fp.under_eye_soften,
                )
                return cur_img, rec, r_meta

            out_img, f_meta = restore_faces_pipeline(
                work_img,
                provider,
                selected_indices=sel,
                method=fp.restore_method,
                fidelity=fp.fidelity,
                strength=fp.strength,
                stronger_mode=fp.stronger_mode,
                upscale_background=False if preview_only else fp.upscale_background,
                upscale_scale=fp.upscale_scale,
                include_face_compares=fp.include_face_compares,
            )
            return out_img, rec, f_meta

        if payload.mode == "retouch":
            rp = payload.retouch
            cfg_vals = RETOUCH_PRESETS.get(rp.preset) if rp.preset != "custom" else None
            out_img, r_meta = retouch_faces(
                work_img,
                provider,
                selected_indices=rp.selected_face_indices or None,
                blemish=cfg_vals["blemish"] if cfg_vals else rp.blemish,
                tone_evenness=cfg_vals["tone_evenness"] if cfg_vals else rp.tone_evenness,
                shine_reduction=cfg_vals["shine_reduction"] if cfg_vals else rp.shine_reduction,
                portrait_light=cfg_vals["portrait_light"] if cfg_vals else rp.portrait_light,
                shadow_fill=cfg_vals["shadow_fill"] if cfg_vals else rp.shadow_fill,
            )
            return out_img, rec, r_meta

        if payload.mode == "auto_enhance":
            ae = payload.auto_enhance
            max_side = min(1440 if preview_only else request.app.state.settings.photo_max_output_dim_px, request.app.state.settings.photo_max_output_dim_px)
            out_img, ae_meta = auto_enhance_chain(
                work_img,
                provider,
                enable_denoise=ae.enable_denoise,
                source_quality=ae.source_quality,
                enable_face_restore=ae.enable_face_restore,
                enable_upscale=ae.enable_upscale,
                enable_tone=ae.enable_tone,
                enable_sharpen=ae.enable_sharpen,
                upscale_scale=ae.upscale_scale,
                restore_method=ae.restore_method,
                fidelity=ae.fidelity,
                max_longest_side=max_side,
                cancel_check=cancel_check,
                progress_cb=progress_cb,
            )
            return out_img, rec, ae_meta

        if payload.mode == "dslr_look":
            dl = payload.dslr_look
            max_side = min(
                1440 if preview_only else min(dl.max_longest_side, request.app.state.settings.photo_max_output_dim_px),
                request.app.state.settings.photo_max_output_dim_px,
            )
            out_img, dl_meta = apply_dslr_look_chain(
                work_img,
                provider,
                preset=dl.preset,
                background_mode=dl.background_mode,
                focus_x=dl.focus_x,
                focus_y=dl.focus_y,
                strength=dl.strength,
                enable_wb_exposure=dl.enable_wb_exposure,
                wb_strength=dl.wb_strength,
                exposure_strength=dl.exposure_strength,
                enable_local_tone=dl.enable_local_tone,
                local_tone_strength=dl.local_tone_strength,
                enable_bokeh=dl.enable_bokeh,
                bokeh_radius=dl.bokeh_radius,
                bokeh_feather=dl.bokeh_feather,
                enable_clarity=dl.enable_clarity,
                clarity_strength=dl.clarity_strength,
                enable_denoise=dl.enable_denoise,
                denoise_strength=dl.denoise_strength,
                enable_sharpen=dl.enable_sharpen,
                sharpen_strength=dl.sharpen_strength,
                enable_upscale=bool(dl.enable_upscale) if not preview_only else False,
                grain_match=dl.grain_match,
                enable_grade_vignette=dl.enable_grade_vignette,
                grade_preset=dl.grade_preset,
                grade_opacity=dl.grade_opacity,
                vignette_strength=dl.vignette_strength,
                detail_enhance_enabled=dl.detail_enhance_enabled,
                detail_preset=dl.detail_preset,
                detail_strength=dl.detail_strength,
                show_texture_heatmap=bool(dl.show_texture_heatmap) if preview_only else False,
                enable_dehaze=dl.enable_dehaze,
                dehaze_strength=dl.dehaze_strength,
                nature_vivid_enabled=dl.nature_vivid_enabled,
                nature_vivid_strength=dl.nature_vivid_strength,
                protect_skin_tones=dl.protect_skin_tones,
                tile_size=dl.tile_size,
                max_longest_side=max_side,
                cancel_check=cancel_check,
                progress_cb=progress_cb,
            )
            return out_img, rec, dl_meta

        if payload.mode == "sky_replace":
            sr = payload.sky_replace
            if not preview_only and not sr.confirmed:
                raise PhotoStudioError(
                    "Please confirm AI Sky Replacement before applying.",
                    code="CONFIRMATION_REQUIRED",
                    status_code=400,
                )
            custom_sky = None
            if sr.sky_preset == "custom" and sr.sky_image_b64:
                b64_part = sr.sky_image_b64.split(",", 1)[1] if "," in sr.sky_image_b64 else sr.sky_image_b64
                custom_sky = _open_image(base64.b64decode(b64_part))
            out_img, sr_meta = replace_sky_ai(
                work_img,
                provider,
                sky_preset=sr.sky_preset,
                custom_sky_img=custom_sky,
                blend_strength=sr.blend_strength,
            )
            return out_img, rec, sr_meta

        if payload.mode == "passport":
            pp = payload.passport
            out_img, p_meta = create_passport_photo(
                work_img,
                provider,
                preset=pp.preset,
                width_mm=pp.width_mm,
                height_mm=pp.height_mm,
                width_px=pp.width_px,
                height_px=pp.height_px,
                dpi=pp.dpi,
                bg_choice=pp.bg_choice,
                target_kb=None if preview_only else pp.target_kb,
            )
            return out_img, rec, p_meta

        if payload.mode == "privacy":
            pr = payload.privacy
            if pr.action == "faces":
                out_img, p_meta = privacy_anonymize_faces(
                    work_img,
                    provider,
                    selected_face_indices=pr.selected_face_indices or None,
                    effect=pr.effect,
                    strength=pr.strength,
                    sticker_style=pr.sticker_style,
                )
                return out_img, rec, p_meta
            if pr.action == "region_plates":
                b_mask = decode_mask_data_url(pr.mask_data_url, work_img.width, work_img.height) if pr.mask_data_url else None
                out_img, p_meta = privacy_anonymize_regions(
                    work_img,
                    brush_mask_u8=b_mask,
                    detect_plates=pr.detect_plates,
                    effect="pixelate" if pr.effect == "pixelate" else "blur",
                    strength=pr.strength,
                )
                return out_img, rec, p_meta
            cur_img, f_meta = privacy_anonymize_faces(
                work_img,
                provider,
                selected_face_indices=pr.selected_face_indices or None,
                effect=pr.effect,
                strength=pr.strength,
                sticker_style=pr.sticker_style,
            )
            b_mask = decode_mask_data_url(pr.mask_data_url, cur_img.width, cur_img.height) if pr.mask_data_url else None
            if b_mask is not None or pr.detect_plates:
                cur_img, r_meta = privacy_anonymize_regions(
                    cur_img,
                    brush_mask_u8=b_mask,
                    detect_plates=pr.detect_plates,
                    effect="pixelate" if pr.effect == "pixelate" else "blur",
                    strength=pr.strength,
                )
                f_meta["regions_anonymized"] = r_meta.get("regions_anonymized", 0)
                f_meta["plates_detected"] = r_meta.get("plates_detected", 0)
            return cur_img, rec, f_meta

        if payload.mode == "restore":
            rs = payload.restore
            b_mask = decode_mask_data_url(rs.mask_data_url, work_img.width, work_img.height) if rs.mask_data_url else None
            out_img, r_meta = restore_old_photo(
                work_img,
                provider,
                auto_scratches=rs.auto_scratches,
                brush_mask_u8=b_mask,
                defade=rs.defade,
                scan_deskew=rs.scan_deskew,
                scan_crop_borders=rs.scan_crop_borders,
                colorize_strength=rs.colorize_strength,
                face_restore=rs.face_restore,
                codeformer_fidelity=rs.codeformer_fidelity,
            )
            return out_img, rec, r_meta

        if payload.mode == "creative":
            cr = payload.creative
            out_img, c_meta = apply_creative_effects(
                work_img,
                filter_preset=cr.filter_preset,
                artistic=cr.artistic,
                vignette=cr.vignette,
                grain=cr.grain,
                split_tone_strength=cr.split_tone_strength,
                split_shadow_hex=cr.split_shadow_hex,
                split_highlight_hex=cr.split_highlight_hex,
                lut_text=cr.lut_text,
                border_px=cr.border_px,
                border_color=cr.border_color,
                watermark_text=cr.watermark_text,
                watermark_opacity=cr.watermark_opacity,
            )
            return out_img, rec, c_meta

        raise PhotoStudioError("Unsupported Photo Studio operation mode.", code="INVALID_MODE", status_code=400)


@router.get("/info")
async def photo_studio_info(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    mm = _get_model_manager(request)
    jm = _get_job_manager(request)
    provider = _get_provider(request)
    hw = detect_hardware()
    hw["loaded_models"] = mm.loaded_model_ids()
    hw["idle_unload_seconds"] = mm.idle_unload_seconds
    return {
        "hardware": hw,
        "provider": provider.name,
        "models": mm.list_models(),
        "queue": jm.queue_stats(),
        "max_file_size_bytes": settings.max_image_tools_file_bytes,
        "max_pixels": settings.max_image_tools_pixels,
        "max_output_dim_px": settings.photo_max_output_dim_px,
        "retention_mode": settings.image_tools_retention_mode,
        "disclaimer": IMAGE_DISCLAIMER_TEXT,
        "ai_note": AI_ENHANCED_NOTE,
    }


@router.post("/hardware/free-memory")
async def photo_studio_free_memory(request: Request) -> dict[str, Any]:
    return _get_model_manager(request).free_memory()


@router.post("/models/{model_id}/download")
async def photo_studio_download_model(
    request: Request,
    model_id: str,
    sync: bool = Query(default=False),
) -> dict[str, Any]:
    mm = _get_model_manager(request)
    if sync:
        return mm.download_model(model_id)
    return mm.start_download_async(model_id)


@router.get("/models/{model_id}/download-status")
async def photo_studio_download_status(request: Request, model_id: str) -> dict[str, Any]:
    return _get_model_manager(request).get_download_status(model_id)


@router.post("/upload")
async def photo_studio_upload(
    request: Request,
    files: list[UploadFile] = File(...),
    keep_exif: bool = Query(default=False),
    keep_until_deleted: bool = Query(default=False),
) -> dict[str, Any]:
    _check_turnstile(request)
    if not files or len(files) > 50:
        raise ImageValidationError("Please upload between 1 and 50 photos.", code="INVALID_BATCH_COUNT")

    settings = request.app.state.settings
    store = _get_store(request)
    sid = _get_session_id(request)
    allow_no_expire = (not settings.is_production) and (
        keep_until_deleted or settings.image_tools_retention_mode == "until_deleted"
    )

    items: list[dict[str, Any]] = []
    for f in files:
        raw = await _read_upload_limited(f, settings.max_image_tools_file_bytes)
        ingested = validate_and_ingest_image_tool(
            raw,
            f.filename or "photo.png",
            max_bytes=settings.max_image_tools_file_bytes,
            max_pixels=settings.max_image_tools_pixels,
            keep_exif=keep_exif,
            keep_animation=False,
        )
        rec = store.raw.save_image(
            ingested["bytes"],
            ext=ingested["ext"],
            mime_type=ingested["mime_type"],
            width=ingested["width"],
            height=ingested["height"],
            mode=ingested["mode"],
            has_alpha=ingested["has_alpha"],
            op="photo_studio_upload",
            owner_session_id=sid,
            no_expire=allow_no_expire,
            extra={
                "source_format": ingested["source_format"],
                "original_size_bytes": ingested["original_size_bytes"],
                "display_name": _sanitize_filename(f.filename, ingested["ext"]),
            },
        )
        items.append(rec.to_metadata())

    logger.info("Photo Studio uploaded %d photo(s).", len(items))
    return {"items": items, "disclaimer": IMAGE_DISCLAIMER_TEXT}


@router.post("/estimate")
async def photo_studio_estimate(request: Request, payload: PhotoStudioOpRequest) -> dict[str, Any]:
    rec = _get_store(request).get_image_record(payload.image_id)
    hw = detect_hardware()
    est_scale = (
        payload.enhance.upscale_scale
        if payload.mode == "enhance"
        else (2 if (payload.mode == "dslr_look" and payload.dslr_look.enable_upscale) else 1)
    )
    est_denoise = (
        (payload.enhance.denoise > 0)
        if payload.mode == "enhance"
        else (bool(payload.dslr_look.enable_denoise) if payload.mode == "dslr_look" else True)
    )
    est = estimate_enhance_time_sec(
        rec.width,
        rec.height,
        upscale_scale=est_scale,
        has_denoise=est_denoise,
        device=hw["device"],
    )
    return {"estimated_seconds": est, "device": hw["device"], "device_label": hw["device_label"]}


@router.post("/preview")
async def photo_studio_preview(request: Request, payload: PhotoStudioOpRequest) -> dict[str, Any]:
    out_img, _rec, meta = _execute_photo_operation(request, payload, preview_only=not payload.full_res)
    has_alpha = "A" in out_img.getbands()
    prev_bytes, ext, mime = encode_image_bytes(
        out_img,
        "png" if has_alpha else "jpg",
        quality=95 if payload.full_res else 88,
    )
    b64 = base64.b64encode(prev_bytes).decode("ascii")
    return {
        "preview_data_url": f"data:{mime};base64,{b64}",
        "width": out_img.width,
        "height": out_img.height,
        "ext": ext,
        "ai_enhanced": bool(meta.get("ai_enhanced", False)),
        "ai_note": meta.get("ai_note"),
        "meta": meta,
    }


@router.post("/apply")
async def photo_studio_apply(request: Request, payload: PhotoStudioOpRequest) -> dict[str, Any]:
    """Synchronously apply Enhance / Background / Magic Eraser and push a new UUID revision."""
    out_img, rec, meta = _execute_photo_operation(request, payload, preview_only=False)
    return _persist_photo_result(
        request,
        out_img=out_img,
        parent_rec=rec,
        op=f"photo_studio_{payload.mode}",
        meta_extra=meta,
    )


@router.post("/jobs/apply")
async def photo_studio_enqueue_job(request: Request, payload: PhotoStudioOpRequest) -> dict[str, Any]:
    """Queue a heavy Photo Studio job sequentially in the single-file-at-a-time worker."""
    store = _get_store(request)
    sid = _get_session_id(request)
    rec = store.get_image_record(payload.image_id)
    jm = _get_job_manager(request)
    hw = detect_hardware()
    est = estimate_enhance_time_sec(
        rec.width,
        rec.height,
        upscale_scale=payload.enhance.upscale_scale if payload.mode == "enhance" else 1,
        has_denoise=True,
        device=hw["device"],
    )

    # Validate model availability upfront before queuing heavy job if neural op selected
    def _work(progress_cb, cancel_check) -> dict[str, Any]:
        out_img, parent_rec, meta = _execute_photo_operation(
            request,
            payload,
            preview_only=False,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
        return _persist_photo_result(
            request,
            out_img=out_img,
            parent_rec=parent_rec,
            op=f"photo_studio_{payload.mode}",
            meta_extra=meta,
        )

    job = jm.enqueue(
        op=payload.mode,
        image_id=payload.image_id,
        owner_session_id=sid,
        estimated_seconds=est,
        work_fn=_work,
        concurrency=request.app.state.concurrency_tracker,
    )
    return job.to_status_dict()


@router.get("/job/{job_id}")
async def photo_studio_job_status(request: Request, job_id: str) -> dict[str, Any]:
    sid = _get_session_id(request)
    return _get_job_manager(request).get_job(job_id, session_id=sid).to_status_dict()


@router.post("/job/{job_id}/cancel")
async def photo_studio_cancel_job(request: Request, job_id: str) -> dict[str, Any]:
    sid = _get_session_id(request)
    return _get_job_manager(request).cancel_job(job_id, session_id=sid).to_status_dict()


@router.post("/face/detect")
async def photo_studio_detect_faces(request: Request, payload: PhotoSingleRefRequest) -> dict[str, Any]:
    src_bytes = _get_store(request).read_image_bytes(payload.image_id)
    provider = _get_provider(request)
    with _open_image(src_bytes) as opened:
        faces = detect_faces_and_landmarks(opened, provider)
    return {"faces": faces, "count": len(faces)}


@router.post("/distractions")
async def photo_studio_distractions(request: Request, payload: PhotoSingleRefRequest) -> dict[str, Any]:
    src_bytes = _get_store(request).read_image_bytes(payload.image_id)
    with _open_image(src_bytes) as opened:
        boxes = detect_small_distractions(opened)
    return {"suggestions": boxes}


@router.get("/download/{image_id}")
async def photo_studio_download(
    request: Request,
    image_id: str,
    format: Literal["auto", "png", "jpg", "webp"] = Query(default="auto"),
    quality: int = Query(default=95, ge=1, le=100),
    inline: bool = Query(default=False),
    name: str | None = Query(default=None),
    exp: int | None = Query(default=None),
    sig: str | None = Query(default=None),
) -> Response:
    settings = request.app.state.settings
    store = _get_store(request)
    if exp is not None or sig is not None:
        verify_download_params(image_id, str(exp) if exp is not None else None, sig, settings.session_secret)
        rec = store.raw.get_image_record(image_id, session_id=None)
        img_bytes = store.raw.read_image_bytes(image_id, session_id=None)
    else:
        rec = store.get_image_record(image_id)
        img_bytes = store.read_image_bytes(image_id)

    target_fmt = rec.ext if format == "auto" else format
    if format == "auto" and exp is not None:
        out_bytes, out_ext, out_mime = img_bytes, rec.ext, rec.mime_type
    elif format == "auto":
        out_bytes, out_ext, out_mime = img_bytes, rec.ext, rec.mime_type
    else:
        marker_note = str(rec.extra.get("sky_replaced_note") or "") or None
        with _open_image(img_bytes) as img:
            out_bytes, out_ext, out_mime = _encode_zoom_safe(img, target_fmt, quality=quality, marker_note=marker_note)

    fname = _sanitize_filename(name or str(rec.extra.get("display_name") or "photo"), out_ext)
    disp = "inline" if inline else "attachment"
    return Response(
        content=out_bytes,
        media_type=out_mime,
        headers={"Content-Disposition": f'{disp}; filename="{fname}"'},
    )


@router.delete("/file/{image_id}")
async def photo_studio_delete_file(request: Request, image_id: str) -> dict[str, Any]:
    deleted = _get_store(request).delete_image(image_id)
    if not deleted:
        raise ImageValidationError("Photo not found or already deleted.", code="FILE_NOT_FOUND")
    return {"deleted": True, "image_id": image_id}


@router.post("/to_pdf")
async def photo_studio_to_pdf(request: Request, payload: PhotoSingleRefRequest) -> dict[str, Any]:
    store = _get_store(request)
    rec = store.get_image_record(payload.image_id)
    img_bytes = store.read_image_bytes(payload.image_id)
    pdf_bytes = image_to_pdf_bytes(img_bytes)
    info = inspect_pdf_safe(pdf_bytes)
    pdf_rec = store.save_pdf(
        pdf_bytes,
        page_count=info["page_count"],
        pages=info["pages"],
        is_scanned_hint=info["is_scanned_hint"],
        forms_count=info["forms_count"],
        is_encrypted=info["is_encrypted"],
        op="from_photo_studio",
        converted_from=rec.ext,
    )
    return pdf_rec.to_metadata()


@router.post("/to_image_studio")
async def photo_studio_to_image_studio(request: Request, payload: PhotoSingleRefRequest) -> dict[str, Any]:
    settings = request.app.state.settings
    store = _get_store(request)
    sid = _get_session_id(request)
    rec = store.get_image_record(payload.image_id)
    src_bytes = store.read_image_bytes(payload.image_id)
    with _open_image(src_bytes) as opened:
        work = opened
        if max(work.size) > settings.max_image_dimension_px:
            work, _ = transform_image_pipeline(work, max_longest_side=settings.max_image_dimension_px)
        clean_bytes, ext, mime = encode_image_bytes(work, "png", optimize=True)
        studio_rec = store.raw.save_image(
            clean_bytes,
            ext=ext,
            mime_type=mime,
            width=work.width,
            height=work.height,
            mode="RGBA" if "A" in work.getbands() else "RGB",
            has_alpha="A" in work.getbands(),
            parent_id=rec.image_id,
            op="from_photo_studio",
            owner_session_id=sid,
        )
        return studio_rec.to_metadata()


@router.post("/to_image_tools")
async def photo_studio_to_image_tools(request: Request, payload: PhotoSingleRefRequest) -> dict[str, Any]:
    store = _get_store(request)
    sid = _get_session_id(request)
    rec = store.get_image_record(payload.image_id)
    src_bytes = store.read_image_bytes(payload.image_id)
    cloned = store.raw.save_image(
        src_bytes,
        ext=rec.ext,
        mime_type=rec.mime_type,
        width=rec.width,
        height=rec.height,
        mode=rec.mode,
        has_alpha=rec.has_alpha,
        parent_id=rec.image_id,
        op="from_photo_studio",
        owner_session_id=sid,
        extra=dict(rec.extra),
    )
    return cloned.to_metadata()


# ---------------------------------------------------------------------------
# Part C Routes: Passport & Print, Privacy & EXIF, Restore, Creative & Batch
# ---------------------------------------------------------------------------


@router.get("/passport/presets")
async def photo_passport_presets() -> dict[str, Any]:
    return {
        "presets": PASSPORT_PRESETS,
        "disclaimer": PASSPORT_DISCLAIMER,
    }


@router.post("/passport/crop")
async def photo_passport_crop(request: Request, payload: PhotoStudioOpRequest) -> dict[str, Any]:
    """Generate an exact mm/px passport crop with compliance check warnings."""
    store = _get_store(request)
    rec = store.get_image_record(payload.image_id)
    src_bytes = store.read_image_bytes(payload.image_id)
    provider = _get_provider(request)
    pp = payload.passport
    with _open_image(src_bytes) as opened:
        out_img, p_meta = create_passport_photo(
            opened,
            provider,
            preset=pp.preset,
            width_mm=pp.width_mm,
            height_mm=pp.height_mm,
            width_px=pp.width_px,
            height_px=pp.height_px,
            dpi=pp.dpi,
            bg_choice=pp.bg_choice,
            target_kb=pp.target_kb,
        )
        return _persist_photo_result(
            request,
            out_img=out_img,
            parent_rec=rec,
            op="photo_studio_passport",
            meta_extra=p_meta,
        )


@router.post("/passport/sheet")
async def photo_passport_sheet(request: Request, payload: PhotoPassportSheetRequest) -> Response:
    """Render an N-copy printable 4x6 or A4 sheet with cut lines as JPG, PNG, or PDF."""
    store = _get_store(request)
    store.get_image_record(payload.image_id)
    src_bytes = store.read_image_bytes(payload.image_id)
    with _open_image(src_bytes) as opened:
        _sheet_img, out_bytes, mime, s_meta = generate_print_sheet(
            opened,
            sheet_size=payload.sheet_size,
            copies=payload.copies,
            cut_lines=payload.cut_lines,
            dpi=payload.dpi,
            output_format=payload.output_format,
        )
        ext = "pdf" if payload.output_format == "pdf" else ("png" if payload.output_format == "png" else "jpg")
        return Response(
            content=out_bytes,
            media_type=mime,
            headers={
                "Content-Disposition": f'attachment; filename="passport_sheet_{payload.sheet_size}.{ext}"',
                "X-Passport-Sheet-Meta": json.dumps(s_meta),
            },
        )


@router.post("/passport/download-target")
async def photo_passport_download_target(request: Request, payload: PhotoStudioOpRequest) -> Response:
    """Produce a passport JPEG compressed strictly under target_kb for online portals."""
    store = _get_store(request)
    store.get_image_record(payload.image_id)
    src_bytes = store.read_image_bytes(payload.image_id)
    provider = _get_provider(request)
    pp = payload.passport
    target_kb = pp.target_kb or 50
    with _open_image(src_bytes) as opened:
        out_img, p_meta = create_passport_photo(
            opened,
            provider,
            preset=pp.preset,
            width_mm=pp.width_mm,
            height_mm=pp.height_mm,
            width_px=pp.width_px,
            height_px=pp.height_px,
            dpi=pp.dpi,
            bg_choice=pp.bg_choice,
            target_kb=target_kb,
        )
        raw_bytes = p_meta.get("compressed_jpg_bytes")
        if not isinstance(raw_bytes, (bytes, bytearray)):
            raw_bytes, _, _ = encode_image_bytes(out_img, "jpg", quality=92, optimize=True)
        return Response(
            content=bytes(raw_bytes),
            media_type="image/jpeg",
            headers={
                "Content-Disposition": f'attachment; filename="passport_{target_kb}kb.jpg"',
                "X-Output-Bytes": str(len(raw_bytes)),
            },
        )


@router.post("/privacy/exif/inspect")
async def photo_privacy_exif_inspect(request: Request, payload: PhotoSingleRefRequest) -> dict[str, Any]:
    store = _get_store(request)
    store.get_image_record(payload.image_id)
    raw_bytes = store.read_image_bytes(payload.image_id)
    return inspect_photo_exif(raw_bytes)


@router.post("/privacy/exif/clean")
async def photo_privacy_exif_clean(request: Request, payload: PhotoExifCleanRequest) -> dict[str, Any]:
    store = _get_store(request)
    sid = _get_session_id(request)
    rec = store.get_image_record(payload.image_id)
    raw_bytes = store.read_image_bytes(payload.image_id)
    cleaned_bytes, meta = clean_photo_exif(
        raw_bytes,
        remove_all=payload.remove_all,
        strip_gps=payload.strip_gps,
        strip_device=payload.strip_device,
        strip_time=payload.strip_time,
        strip_other=payload.strip_other,
    )
    with _open_image(cleaned_bytes) as opened:
        new_rec = store.raw.save_image(
            cleaned_bytes,
            ext=rec.ext,
            mime_type=rec.mime_type,
            width=opened.width,
            height=opened.height,
            mode=rec.mode,
            has_alpha=rec.has_alpha,
            parent_id=rec.image_id,
            op="photo_studio_exif_clean",
            owner_session_id=sid,
            no_expire=rec.no_expire,
            extra={
                "source_format": rec.ext,
                "original_size_bytes": len(cleaned_bytes),
                "display_name": _sanitize_filename(str(rec.extra.get("display_name") or "cleaned"), rec.ext),
                "exif_clean": meta,
            },
        )
        res = new_rec.to_metadata()
        res["exif_clean"] = meta
        return res


@router.post("/restore/scratches/detect")
async def photo_restore_detect_scratches(request: Request, payload: PhotoSingleRefRequest) -> dict[str, Any]:
    store = _get_store(request)
    store.get_image_record(payload.image_id)
    raw_bytes = store.read_image_bytes(payload.image_id)
    with _open_image(raw_bytes) as opened:
        mask = detect_scratches_mask(opened)
        from PIL import Image as _PilImage

        mask_img = _PilImage.fromarray(mask, mode="L")
        png_bytes, _, _ = encode_image_bytes(mask_img, "png", optimize=True)
        b64 = base64.b64encode(png_bytes).decode("ascii")
        return {
            "image_id": payload.image_id,
            "scratch_pixels": int(np.count_nonzero(mask > 0)),
            "mask_data_url": f"data:image/png;base64,{b64}",
            "colorize_note": COLORIZE_DISCLAIMER,
        }


@router.post("/creative/collage")
async def photo_creative_collage(request: Request, payload: PhotoCollageRequest) -> Response:
    store = _get_store(request)
    opened_imgs = []
    try:
        for iid in payload.image_ids:
            store.get_image_record(iid)
            raw_bytes = store.read_image_bytes(iid)
            opened_imgs.append(_open_image(raw_bytes).convert("RGB"))
        _canvas, out_bytes, mime, c_meta = create_collage_or_contact_sheet(
            opened_imgs,
            cols=payload.cols,
            tile_w=payload.tile_w,
            tile_h=payload.tile_h,
            gap_px=payload.gap_px,
            bg_color=payload.bg_color,
            as_pdf=payload.as_pdf,
        )
    finally:
        for im in opened_imgs:
            try:
                im.close()
            except Exception:
                pass
    ext = "pdf" if payload.as_pdf else "jpg"
    return Response(
        content=out_bytes,
        media_type=mime,
        headers={
            "Content-Disposition": f'attachment; filename="photo_collage.{ext}"',
            "X-Collage-Meta": json.dumps(c_meta),
        },
    )


def _run_batch_chain_for_item(
    image_id: str,
    steps: list[PhotoBatchStep],
    *,
    store: Any,
    provider: ModelProvider,
    max_output_dim: int,
    output_format: str,
    target_kb: int | None,
    resize_max_side: int | None,
) -> tuple[bytes, str, dict[str, Any]]:
    rec = store.get_image_record(image_id)
    src_bytes = store.read_image_bytes(image_id)
    with _open_image(src_bytes) as opened:
        work = opened.copy()

    for step in steps:
        p = step.params or {}
        if step.kind == "auto_enhance":
            work, _ = auto_enhance_chain(
                work,
                provider,
                enable_denoise=bool(p.get("enable_denoise", True)),
                enable_face_restore=bool(p.get("enable_face_restore", True)),
                enable_upscale=bool(p.get("enable_upscale", False)),
                enable_tone=bool(p.get("enable_tone", True)),
                enable_sharpen=bool(p.get("enable_sharpen", True)),
                upscale_scale=4 if int(p.get("upscale_scale", 2)) == 4 else 2,
                max_longest_side=max_output_dim,
            )
        elif step.kind == "enhance":
            ep = PhotoEnhanceParams(**{k: v for k, v in p.items() if k in PhotoEnhanceParams.model_fields})
            work, _ = enhance_photo(
                work,
                denoise=ep.denoise,
                sharpen=ep.sharpen,
                clarity=ep.clarity,
                exposure=ep.exposure,
                contrast=ep.contrast,
                highlights=ep.highlights,
                shadows=ep.shadows,
                vibrance=ep.vibrance,
                warmth=ep.warmth,
                white_balance=ep.white_balance,
                preserve_faces=ep.preserve_faces,
                provider=provider if ep.preserve_faces else None,
            )
        elif step.kind == "background":
            bp = PhotoBackgroundParams(**{k: v for k, v in p.items() if k in PhotoBackgroundParams.model_fields})
            work, _ = replace_background_photo(
                work,
                provider,
                action=bp.action,
                bg_color=bp.bg_color,
                bg_gradient_end=bp.bg_gradient_end,
                blur_radius=bp.blur_radius,
            )
        elif step.kind == "retouch":
            rp = PhotoRetouchParams(**{k: v for k, v in p.items() if k in PhotoRetouchParams.model_fields})
            cfg = RETOUCH_PRESETS.get(rp.preset) if rp.preset != "custom" else None
            work, _ = retouch_faces(
                work,
                provider,
                blemish=cfg["blemish"] if cfg else rp.blemish,
                tone_evenness=cfg["tone_evenness"] if cfg else rp.tone_evenness,
                shine_reduction=cfg["shine_reduction"] if cfg else rp.shine_reduction,
                portrait_light=cfg["portrait_light"] if cfg else rp.portrait_light,
                shadow_fill=cfg["shadow_fill"] if cfg else rp.shadow_fill,
            )
        elif step.kind == "creative":
            cp = PhotoCreativeParams(**{k: v for k, v in p.items() if k in PhotoCreativeParams.model_fields})
            work, _ = apply_creative_effects(
                work,
                filter_preset=cp.filter_preset,
                artistic=cp.artistic,
                vignette=cp.vignette,
                grain=cp.grain,
                split_tone_strength=cp.split_tone_strength,
                split_shadow_hex=cp.split_shadow_hex,
                split_highlight_hex=cp.split_highlight_hex,
                border_px=cp.border_px,
                border_color=cp.border_color,
                watermark_text=cp.watermark_text,
                watermark_opacity=cp.watermark_opacity,
            )
        elif step.kind == "privacy":
            pr = PhotoPrivacyParams(**{k: v for k, v in p.items() if k in PhotoPrivacyParams.model_fields})
            work, _ = privacy_anonymize_faces(
                work,
                provider,
                selected_face_indices=pr.selected_face_indices or None,
                effect=pr.effect,
                strength=pr.strength,
                sticker_style=pr.sticker_style,
            )
        elif step.kind == "restore":
            rs = PhotoRestoreParams(**{k: v for k, v in p.items() if k in PhotoRestoreParams.model_fields})
            work, _ = restore_old_photo(
                work,
                provider,
                auto_scratches=rs.auto_scratches,
                defade=rs.defade,
                scan_deskew=rs.scan_deskew,
                scan_crop_borders=rs.scan_crop_borders,
                colorize_strength=rs.colorize_strength,
                face_restore=rs.face_restore,
                codeformer_fidelity=rs.codeformer_fidelity,
            )
        elif step.kind == "resize":
            max_side = int(p.get("max_side", resize_max_side or 1600))
            work, _ = transform_image_pipeline(work, max_longest_side=max_side)
        elif step.kind == "compress":
            kb = int(p.get("target_kb", target_kb or 200))
            comp_res = compress_to_target(work, min_bytes=None, max_bytes=kb * 1024, out_format="jpg")
            return comp_res["bytes"], "jpg", {"width": comp_res["width"], "height": comp_res["height"], "has_alpha": False}

    if resize_max_side is not None and max(work.size) > resize_max_side:
        work, _ = transform_image_pipeline(work, max_longest_side=resize_max_side)

    has_alpha = "A" in work.getbands()
    if target_kb is not None and not has_alpha:
        fmt = "webp" if output_format == "webp" else "jpg"
        comp_res = compress_to_target(work, min_bytes=None, max_bytes=target_kb * 1024, out_format=fmt)
        return comp_res["bytes"], fmt, {"width": comp_res["width"], "height": comp_res["height"], "has_alpha": False}

    if output_format != "keep":
        fmt = "png" if (has_alpha and output_format == "jpg") else output_format
    else:
        fmt = "png" if has_alpha else (rec.ext if rec.ext in ("jpg", "jpeg", "png", "webp") else "jpg")
    out_bytes, ext, _ = encode_image_bytes(work, fmt, quality=92, optimize=True)
    return out_bytes, ext, {"width": work.width, "height": work.height, "has_alpha": has_alpha}


@router.post("/batch")
async def photo_batch_start(request: Request, payload: PhotoBatchRequest) -> dict[str, Any]:
    if len(payload.image_ids) > MAX_BATCH_FILES:
        raise PhotoStudioError(f"Batch supports up to {MAX_BATCH_FILES} photos.", code="INVALID_BATCH_COUNT", status_code=400)
    store = _get_store(request)
    sid = _get_session_id(request)
    provider = _get_provider(request)
    settings = request.app.state.settings
    bm = _get_batch_manager(request)

    image_items: list[tuple[str, str]] = []
    for idx, iid in enumerate(payload.image_ids):
        rec = store.get_image_record(iid)
        dname = str(rec.extra.get("display_name") or f"photo_{idx + 1}.{rec.ext}")
        image_items.append((iid, dname))

    batch = bm.enqueue_batch(
        image_items=image_items,
        owner_session_id=sid or "default",
        chain_fn=lambda img_id: _run_batch_chain_for_item(
            img_id,
            payload.steps,
            store=store,
            provider=provider,
            max_output_dim=settings.photo_max_output_dim_px,
            output_format=payload.output_format,
            target_kb=payload.target_kb,
            resize_max_side=payload.resize_max_side,
        ),
        store=store,
        naming_prefix=re.sub(r"[^A-Za-z0-9._-]+", "_", payload.naming_prefix)[:24] or "edited_",
    )
    return batch.to_status_dict()


@router.get("/batch/{batch_id}")
async def photo_batch_status(request: Request, batch_id: str) -> dict[str, Any]:
    sid = _get_session_id(request)
    batch = _get_batch_manager(request).get_batch(batch_id, session_id=sid)
    return batch.to_status_dict()


@router.post("/batch/{batch_id}/cancel")
async def photo_batch_cancel(request: Request, batch_id: str) -> dict[str, Any]:
    sid = _get_session_id(request)
    batch = _get_batch_manager(request).cancel_batch(batch_id, session_id=sid)
    return batch.to_status_dict()


@router.get("/batch/{batch_id}/download-zip")
async def photo_batch_download_zip(request: Request, batch_id: str) -> Response:
    sid = _get_session_id(request)
    batch = _get_batch_manager(request).get_batch(batch_id, session_id=sid)
    if not batch.zip_bytes:
        return error_response(409, "BATCH_ZIP_UNAVAILABLE", "Batch ZIP archive is not ready or has zero succeeded photos.")
    return Response(
        content=batch.zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="photo_studio_batch.zip"'},
    )
