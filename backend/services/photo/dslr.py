"""DSLR Look preset chain: pure sub-steps, skin-safe masks, depth-aware bokeh, grain-matched upscale."""

from __future__ import annotations

from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from services.photo.enhance import DEFAULT_MAX_OUTPUT_SIDE, upscale_photo
from services.photo.face import _feathered_ellipse_mask
from services.photo.models import PhotoStudioError
from services.photo.provider import ModelProvider
from services.photo.retouch import _build_skin_and_face_masks

DSLR_UPSCALE_EXPORT_NOTE = "Enhanced resolution, fine detail is AI-estimated"
DETAIL_CRISP_WARNING = "May look slightly processed at high strength"
LIMITED_SKY_NOTICE = "Limited sky detail in the original"
SKY_REPLACED_NOTE = "Sky replaced — not the original sky"

DETAIL_PRESETS: dict[str, float] = {
    "natural": 0.30,
    "natural_plus": 0.55,
    "crisp": 0.85,
}

DSLR_PRESETS: dict[str, dict[str, Any]] = {
    "natural": {
        "label": "Natural DSLR",
        "background_mode": "sharp",
        "enable_wb_exposure": True,
        "wb_strength": 0.45,
        "exposure_strength": 0.40,
        "enable_local_tone": True,
        "local_tone_strength": 0.35,
        "enable_bokeh": False,
        "bokeh_radius": 12.0,
        "bokeh_feather": 8.0,
        "enable_clarity": True,
        "clarity_strength": 0.30,
        "enable_denoise": True,
        "denoise_strength": 0.25,
        "enable_sharpen": True,
        "sharpen_strength": 0.35,
        "enable_upscale": False,
        "grain_match": 0.35,
        "enable_grade_vignette": False,
        "grade_preset": "natural",
        "grade_opacity": 0.35,
        "vignette_strength": 0.25,
    },
    "portrait": {
        "label": "Portrait DSLR",
        "background_mode": "portrait_blur",
        "enable_wb_exposure": True,
        "wb_strength": 0.50,
        "exposure_strength": 0.45,
        "enable_local_tone": True,
        "local_tone_strength": 0.30,
        "enable_bokeh": True,
        "bokeh_radius": 24.0,
        "bokeh_feather": 10.0,
        "enable_clarity": True,
        "clarity_strength": 0.45,
        "enable_denoise": True,
        "denoise_strength": 0.30,
        "enable_sharpen": True,
        "sharpen_strength": 0.40,
        "enable_upscale": False,
        "grain_match": 0.35,
        "enable_grade_vignette": False,
        "grade_preset": "natural",
        "grade_opacity": 0.35,
        "vignette_strength": 0.25,
    },
    "landscape": {
        "label": "Landscape DSLR",
        "background_mode": "sharp",
        "enable_wb_exposure": True,
        "wb_strength": 0.55,
        "exposure_strength": 0.50,
        "enable_local_tone": True,
        "local_tone_strength": 0.65,
        "enable_bokeh": False,
        "bokeh_radius": 0.0,
        "bokeh_feather": 8.0,
        "enable_clarity": True,
        "clarity_strength": 0.50,
        "enable_denoise": True,
        "denoise_strength": 0.20,
        "enable_sharpen": True,
        "sharpen_strength": 0.45,
        "enable_upscale": False,
        "grain_match": 0.35,
        "enable_grade_vignette": False,
        "grade_preset": "natural",
        "grade_opacity": 0.35,
        "vignette_strength": 0.25,
    },
}


def apply_dslr_white_balance_exposure(
    rgb: np.ndarray,
    *,
    wb_strength: float = 0.45,
    exposure_strength: float = 0.40,
    skin_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Step 1: Gray-world white balance + gentle CLAHE exposure, keeping skin tones natural."""
    wb_s = max(0.0, min(1.0, float(wb_strength)))
    exp_s = max(0.0, min(1.0, float(exposure_strength)))
    if wb_s <= 1e-4 and exp_s <= 1e-4:
        return rgb.copy()

    work = rgb.astype(np.float32)

    # Gray-world white balance computed primarily from non-skin pixels
    if wb_s > 1e-4:
        if skin_mask is not None and np.any(skin_mask < 0.25):
            ref_pixels = work[skin_mask < 0.25]
        else:
            ref_pixels = work.reshape(-1, 3)

        means = np.maximum(1.0, ref_pixels.mean(axis=0))
        gray_mean = float(means.mean())
        gains = np.clip(gray_mean / means, 0.72, 1.38)
        eff_gains = 1.0 + (gains - 1.0) * wb_s
        if skin_mask is not None:
            # Dampen white balance gain inside skin mask so skin tone & luminance do not shift
            skin_damp = 1.0 - np.clip(skin_mask * 0.92, 0.0, 1.0)[..., None]
            px_gains = 1.0 + (eff_gains[None, None, :] - 1.0) * skin_damp
            work = np.clip(work * px_gains, 0.0, 255.0)
        else:
            work = np.clip(work * eff_gains[None, None, :], 0.0, 255.0)

    # Gentle CLAHE exposure recovery on LAB L-channel
    if exp_s > 1e-4:
        u8 = np.clip(np.rint(work), 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.4 + exp_s * 1.1, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch).astype(np.float32)
        blend_l = np.clip(l_ch.astype(np.float32) * (1.0 - 0.45 * exp_s) + l_eq * (0.45 * exp_s), 0.0, 255.0)
        lab_out = cv2.merge((np.rint(blend_l).astype(np.uint8), a_ch, b_ch))
        return cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB)

    return np.clip(np.rint(work), 0, 255).astype(np.uint8)


def apply_dslr_local_tone(rgb: np.ndarray, *, strength: float = 0.35) -> np.ndarray:
    """Step 2: Local tone mapping / HDR-style shadow & highlight detail recovery without flat fake-HDR."""
    st = max(0.0, min(1.0, float(strength)))
    if st <= 1e-4:
        return rgb.copy()

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_norm = lab[..., 0] / 255.0

    # Bilateral base/detail decomposition preserves natural contrast without halos
    l_base = cv2.bilateralFilter((l_norm * 255.0).astype(np.float32), d=9, sigmaColor=28.0, sigmaSpace=28.0) / 255.0
    detail = l_norm - l_base

    # Subtle shadow lift + highlight roll-off + local detail boost
    shadow_lift = ((1.0 - l_norm) ** 2) * (0.20 * st)
    highlight_recover = (l_norm ** 2) * (0.14 * st)
    l_mapped = np.clip(l_base + shadow_lift - highlight_recover + detail * (1.0 + 0.65 * st), 0.0, 1.0)

    lab[..., 0] = l_mapped * 255.0
    out_u8 = np.clip(np.rint(lab), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_u8, cv2.COLOR_LAB2RGB)


def detect_dslr_subject_mask(
    rgb: np.ndarray,
    provider: ModelProvider,
) -> tuple[np.ndarray | None, bool, list[dict[str, Any]]]:
    """Detect face/person subject mask `(H, W)` float32 `[0, 1]` using MediaPipe / segmentation / face bbox."""
    h, w = rgb.shape[:2]
    faces = provider.detect_faces(rgb)

    # 1. Try MediaPipe SelfieSegmentation when solutions API is present
    seg_mask: np.ndarray | None = None
    try:
        import mediapipe as mp  # type: ignore

        solutions = getattr(mp, "solutions", None)
        if solutions is not None and hasattr(solutions, "selfie_segmentation"):
            with solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as seg:
                res = seg.process(rgb)
                if getattr(res, "segmentation_mask", None) is not None:
                    cand = np.clip(np.asarray(res.segmentation_mask, dtype=np.float32), 0.0, 1.0)
                    fg_ratio = float(np.mean(cand > 0.5))
                    if 0.03 <= fg_ratio <= 0.94:
                        seg_mask = cand
    except Exception:
        seg_mask = None

    # 2. Try local ONNX segmentation model if already downloaded (never fail if absent)
    if seg_mask is None:
        for mid in ("rembg_isnet", "birefnet_general"):
            if provider.model_manager.is_downloaded(mid) or getattr(provider, "name", "") == "fake":
                try:
                    cand = np.clip(provider.predict_bg_mask(rgb, mid), 0.0, 1.0)
                    fg_ratio = float(np.mean(cand > 0.5))
                    spread = float(np.percentile(cand, 92) - np.percentile(cand, 8))
                    if (faces and 0.03 <= fg_ratio <= 0.95) or (0.08 <= fg_ratio <= 0.72 and spread > 0.55):
                        seg_mask = cand
                    break
                except Exception:
                    pass

    # 3. Build head + shoulders subject mask from detected faces if needed
    face_subj_mask: np.ndarray | None = None
    if faces:
        face_subj_mask = np.zeros((h, w), dtype=np.float32)
        for face in faces:
            bx = face["bbox"]
            fx, fy = float(bx["x"]) * w, float(bx["y"]) * h
            fw, fh = max(16.0, float(bx["width"]) * w), max(16.0, float(bx["height"]) * h)
            cx, cy = fx + fw / 2.0, fy + fh / 2.0
            head_m = _feathered_ellipse_mask(h, w, cx, cy, fw * 0.68, fh * 0.78)
            torso_m = _feathered_ellipse_mask(h, w, cx, fy + fh * 1.65, fw * 1.45, fh * 1.25)
            face_subj_mask = np.maximum(face_subj_mask, np.maximum(head_m, torso_m))

    if seg_mask is not None and face_subj_mask is not None:
        # Ensure detected face region stays strictly sharp inside segmentation mask
        combined = np.maximum(seg_mask, np.where(face_subj_mask > 0.65, face_subj_mask, 0.0)).astype(np.float32)
        return np.clip(combined, 0.0, 1.0), True, faces
    if seg_mask is not None:
        return seg_mask, True, faces
    if face_subj_mask is not None:
        return face_subj_mask, True, faces
    return None, False, []


def apply_dslr_bokeh(
    rgb: np.ndarray,
    subject_mask: np.ndarray | None,
    *,
    blur_radius: float = 12.0,
    feather: float = 8.0,
    focus_x: float | None = None,
    focus_y: float | None = None,
) -> np.ndarray:
    """Step 3: Depth-aware background blur keeping subject & optional focus point sharp."""
    rad = max(0.0, min(60.0, float(blur_radius)))
    if subject_mask is None or rad <= 0.5:
        return rgb.copy()

    mask = np.clip(subject_mask.astype(np.float32), 0.0, 1.0)
    if focus_x is not None and focus_y is not None:
        h, w = rgb.shape[:2]
        fx_px = max(0.0, min(float(w - 1), float(focus_x) * w))
        fy_px = max(0.0, min(float(h - 1), float(focus_y) * h))
        focus_zone = _feathered_ellipse_mask(h, w, fx_px, fy_px, max(16.0, w * 0.16), max(16.0, h * 0.16))
        mask = np.maximum(mask, focus_zone * 0.96)
    ft = max(0.0, min(30.0, float(feather)))
    if ft > 0.5:
        k_ft = int(round(ft)) * 2 + 1
        blurred_m = cv2.GaussianBlur(mask, (k_ft, k_ft), sigmaX=max(0.8, ft * 0.45))
        # Preserve solid subject core strictly sharp
        mask = np.where(mask >= 0.95, 1.0, blurred_m)

    sigma = max(0.8, rad * 0.55)
    k_blur = max(3, int(round(sigma * 3.0)) | 1)
    bg_blur = cv2.GaussianBlur(rgb, (k_blur, k_blur), sigmaX=sigma)

    m3 = mask[..., None]
    out = rgb.astype(np.float32) * m3 + bg_blur.astype(np.float32) * (1.0 - m3)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def apply_dslr_micro_contrast(
    rgb: np.ndarray,
    *,
    strength: float = 0.30,
    skin_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Step 4: Subtle local contrast (clarity), attenuated inside skin_mask so skin stays smooth."""
    st = max(0.0, min(1.0, float(strength)))
    if st <= 1e-4:
        return rgb.copy()

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[..., 0]
    blur_l = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=14.0)
    detail = l_ch - blur_l

    weight = np.full(l_ch.shape, 0.48 * st, dtype=np.float32)
    if skin_mask is not None:
        weight *= 1.0 - 0.92 * np.clip(skin_mask, 0.0, 1.0)

    lab[..., 0] = np.clip(l_ch + detail * weight, 0.0, 255.0)
    return cv2.cvtColor(np.clip(np.rint(lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def apply_dslr_denoise(rgb: np.ndarray, *, strength: float = 0.25) -> np.ndarray:
    """Step 5 (pre-sharpen): Gentle NLMeans noise reduction before sharpening."""
    st = max(0.0, min(1.0, float(strength)))
    if st <= 1e-4:
        return rgb.copy()
    h_val = 1.5 + st * 6.5
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    denoised = cv2.fastNlMeansDenoisingColored(bgr, None, h_val, h_val, 7, 21)
    return cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)


def apply_dslr_sharpen(rgb: np.ndarray, *, strength: float = 0.35) -> np.ndarray:
    """Step 6: Edge-aware natural unsharp mask tuned to avoid halos and clipping."""
    st = max(0.0, min(1.0, float(strength)))
    if st <= 1e-4:
        return rgb.copy()

    f = rgb.astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    # Suppress sharpening on flat noise and high-contrast edges to prevent halos
    edge_w = np.clip(grad * 3.0, 0.12, 1.0) * np.clip(1.35 - grad * 0.85, 0.35, 1.0)

    blur = cv2.GaussianBlur(f, (0, 0), sigmaX=1.05)
    delta = np.clip((f - blur) * (0.95 * st) * edge_w[..., None], -28.0, 28.0)
    return np.clip(np.rint(f + delta), 0, 255).astype(np.uint8)


def apply_grain_match(rgb: np.ndarray, *, grain_match: float = 0.35) -> np.ndarray:
    """Add subtle natural film grain after upscaling so output never looks overly smooth/plastic."""
    gm = max(0.0, min(1.0, float(grain_match)))
    if gm <= 1e-4:
        return rgb.copy()
    rng = np.random.default_rng(1337)
    sigma = 1.8 + 6.5 * gm
    noise = rng.normal(0.0, sigma, size=(rgb.shape[0], rgb.shape[1], 1)).astype(np.float32)
    return np.clip(np.rint(rgb.astype(np.float32) + noise), 0, 255).astype(np.uint8)


def compute_texture_energy_mask(
    rgb: np.ndarray,
    *,
    face_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute high-frequency texture-energy map `(H, W)` in `[0, 1]`, excluding `face_mask`."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Mild edge-preserving filter avoids mistaking sensor noise for real texture
    smooth_gray = cv2.bilateralFilter(gray, d=5, sigmaColor=16.0, sigmaSpace=16.0)
    gx = cv2.Sobel(smooth_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    lap = np.abs(cv2.Laplacian(smooth_gray, cv2.CV_32F, ksize=3))
    energy = cv2.GaussianBlur(0.55 * lap + 0.45 * grad, (0, 0), sigmaX=3.5)
    mask = np.clip((energy - 3.5) / 28.0, 0.0, 1.0).astype(np.float32)
    if face_mask is not None:
        mask = mask * (1.0 - np.clip(face_mask.astype(np.float32), 0.0, 1.0))
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def apply_detail_texture_enhance(
    rgb: np.ndarray,
    *,
    strength: float = 0.30,
    preset: str = "natural",
    face_mask: np.ndarray | None = None,
    pre_denoise: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-scale edge-aware detail/texture enhance ('Natural+'), face-safe and halo-guarded."""
    st = max(0.0, min(1.0, float(strength)))
    if st <= 1e-4:
        empty_mask = compute_texture_energy_mask(rgb, face_mask=face_mask)
        return rgb.copy(), empty_mask

    # Noise reduction BEFORE detail enhance so grain is not amplified
    denoised = apply_dslr_denoise(rgb, strength=min(0.65, 0.25 + 0.40 * st)) if pre_denoise else rgb.copy()
    tex_mask = compute_texture_energy_mask(denoised, face_mask=face_mask)

    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[..., 0]

    # Multi-scale edge-preserving bilateral detail layers (prevents halo ringing on hard edges)
    base_fine = cv2.bilateralFilter(l_ch, d=5, sigmaColor=22.0, sigmaSpace=2.5)
    base_med = cv2.bilateralFilter(l_ch, d=11, sigmaColor=28.0, sigmaSpace=6.0)
    detail_fine = l_ch - base_fine
    detail_med = base_fine - base_med

    # Hard-edge halo guard: suppress boost right on steep step edges
    gx = cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_ch, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    halo_guard = np.clip(1.0 - (grad - 45.0) / 80.0, 0.08, 1.0)

    preset_gain = 1.25 if preset == "crisp" else (1.05 if preset == "natural_plus" else 0.85)
    boost = (detail_fine * 1.45 + detail_med * 0.75) * (st * preset_gain) * tex_mask * halo_guard
    boost = np.clip(boost, -24.0, 24.0)

    lab[..., 0] = np.clip(l_ch + boost, 0.0, 255.0)
    out_rgb = cv2.cvtColor(np.clip(np.rint(lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

    if face_mask is not None:
        fm = np.clip(face_mask.astype(np.float32), 0.0, 1.0)[..., None]
        blended = np.rint(out_rgb.astype(np.float32) * (1.0 - fm) + rgb.astype(np.float32) * fm).astype(np.uint8)
        out_rgb = np.where(fm >= 0.99, rgb, blended)

    return out_rgb, tex_mask


def render_texture_heatmap_overlay(rgb: np.ndarray, texture_mask: np.ndarray) -> np.ndarray:
    """Blend a readable heatmap over `rgb` showing where texture enhancement applies."""
    m_u8 = np.clip(np.rint(np.clip(texture_mask, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(m_u8, cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    alpha = (0.18 + 0.52 * np.clip(texture_mask, 0.0, 1.0))[..., None]
    out = rgb.astype(np.float32) * (1.0 - alpha) + heat_rgb * alpha
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def apply_dslr_grade_vignette(
    rgb: np.ndarray,
    *,
    grade_preset: str = "natural",
    grade_opacity: float = 0.35,
    vignette_strength: float = 0.25,
) -> np.ndarray:
    """Step 8: Optional subtle color grade (Natural / Warm / Cool / Studio) + radial vignette."""
    op = max(0.0, min(1.0, float(grade_opacity)))
    vig = max(0.0, min(1.0, float(vignette_strength)))
    if op <= 1e-4 and vig <= 1e-4:
        return rgb.copy()

    f = rgb.astype(np.float32)
    gp = (grade_preset or "natural").strip().lower()
    if op > 1e-4:
        graded = f.copy()
        if gp == "warm":
            graded[..., 0] = np.clip(graded[..., 0] * 1.06, 0, 255)
            graded[..., 2] = np.clip(graded[..., 2] * 0.94, 0, 255)
        elif gp == "cool":
            graded[..., 0] = np.clip(graded[..., 0] * 0.94, 0, 255)
            graded[..., 2] = np.clip(graded[..., 2] * 1.07, 0, 255)
        elif gp == "studio":
            # Crisp neutral contrast + slight highlight pop
            graded = np.clip((graded - 127.5) * 1.08 + 127.5, 0, 255)
        else:
            # Natural: gentle midtone richness
            graded = np.clip((graded - 127.5) * 1.04 + 127.5, 0, 255)
        f = f * (1.0 - op) + graded * op

    if vig > 1e-4:
        h, w = rgb.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - (w - 1) * 0.5) / max(1.0, w * 0.5)
        ny = (yy - (h - 1) * 0.5) / max(1.0, h * 0.5)
        r2 = np.clip((nx * nx + ny * ny) * 0.5, 0.0, 1.0)
        falloff = 1.0 - (0.42 * vig) * (r2 ** 1.35)
        f = f * falloff[..., None]

    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


def _detect_skin_protection_mask(
    rgb: np.ndarray,
    *,
    skin_mask: np.ndarray | None = None,
    face_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build a soft [0, 1] skin protection mask combining face/skin masks and YCrCb skin-tone detection."""
    h, w = rgb.shape[:2]
    protect = np.zeros((h, w), dtype=np.float32)
    if skin_mask is not None:
        protect = np.maximum(protect, skin_mask.astype(np.float32) / 255.0)
    if face_mask is not None:
        protect = np.maximum(protect, face_mask.astype(np.float32) / 255.0)

    # Color-based skin-tone detector (YCrCb + warm RGB) so unframed hands/arms/faces are also protected
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y_c, cr, cb = ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]
    r_c, g_c, b_c = rgb[..., 0].astype(np.int16), rgb[..., 1].astype(np.int16), rgb[..., 2].astype(np.int16)
    color_skin = (
        (y_c > 45)
        & (cr >= 133)
        & (cr <= 175)
        & (cb >= 77)
        & (cb <= 128)
        & (r_c > g_c)
        & (r_c > b_c)
        & ((r_c - g_c) >= 8)
    ).astype(np.float32)
    color_skin = cv2.GaussianBlur(color_skin, (0, 0), 2.5)
    return np.clip(np.maximum(protect, color_skin), 0.0, 1.0)


def apply_nature_vivid(
    rgb: np.ndarray,
    *,
    strength: float = 0.40,
    skin_mask: np.ndarray | None = None,
    face_mask: np.ndarray | None = None,
    protect_skin: bool = True,
) -> np.ndarray:
    """Nature Vivid color grading: selective green/yellow-green curve, glossy foliage contrast, subtle blue sky/water boost, skin protection & hard saturation cap."""
    st = max(0.0, min(1.0, float(strength)))
    if st <= 1e-4:
        return rgb.copy()

    protect = _detect_skin_protection_mask(rgb, skin_mask=skin_mask, face_mask=face_mask) if protect_skin else np.zeros(rgb.shape[:2], dtype=np.float32)
    non_skin = 1.0 - protect

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    h_ch = hsv[..., 0]  # 0..179 in OpenCV
    s_norm = hsv[..., 1] / 255.0
    v_norm = hsv[..., 2] / 255.0

    # 1. Selective green & yellow-green hue bell curve (OpenCV H ~ 24..86, centered ~52)
    w_green = np.exp(-0.5 * ((h_ch - 52.0) / 16.0) ** 2)
    w_green = np.where((h_ch >= 22.0) & (h_ch <= 88.0), w_green, 0.0)
    w_green *= np.clip((s_norm - 0.07) / 0.12, 0.0, 1.0) * non_skin

    # Curve boost with hard cap at 0.86 so greens stay rich and never clip to pure neon
    sat_room = np.maximum(0.0, 0.86 - s_norm)
    green_sat_delta = st * 0.46 * w_green * sat_room * (1.0 - 0.30 * s_norm)
    s_out = np.where(s_norm <= 0.86, np.minimum(0.86, s_norm + green_sat_delta), s_norm)

    # 2. Deepen greens with luminance-dependent contrast boost in shadow/mid foliage ("glossy" leaves)
    mid_foliage = np.clip(1.0 - np.abs(v_norm - 0.40) / 0.42, 0.0, 1.0) * w_green
    hi_foliage = np.clip((v_norm - 0.58) / 0.42, 0.0, 1.0) * w_green
    v_out = np.clip(v_norm - st * 0.07 * mid_foliage + st * 0.045 * hi_foliage, 0.0, 1.0)

    # 3. Sky & water separate, smaller blue-channel saturation boost (OpenCV H ~ 92..132)
    w_blue = np.exp(-0.5 * ((h_ch - 110.0) / 13.0) ** 2)
    w_blue = np.where((h_ch >= 90.0) & (h_ch <= 135.0), w_blue, 0.0)
    w_blue *= np.clip((s_norm - 0.06) / 0.12, 0.0, 1.0) * non_skin
    blue_room = np.maximum(0.0, 0.84 - s_norm)
    blue_sat_delta = st * 0.20 * w_blue * blue_room
    s_out = np.where(s_norm <= 0.84, np.minimum(0.84, s_out + blue_sat_delta), s_out)

    hsv[..., 1] = np.clip(s_out * 255.0, 0.0, 255.0)
    hsv[..., 2] = np.clip(v_out * 255.0, 0.0, 255.0)
    graded = cv2.cvtColor(np.rint(hsv).astype(np.uint8), cv2.COLOR_HSV2RGB)

    # 4. Natural+ level detail/texture enhance applied to foliage regions for crisp leaf edges
    foliage_tex_strength = 0.55 * min(1.0, st / 0.65)
    if foliage_tex_strength > 0.05 and float(np.max(w_green)) > 0.05:
        detailed, _ = apply_detail_texture_enhance(
            graded,
            strength=foliage_tex_strength,
            preset="natural_plus",
            face_mask=face_mask,
            pre_denoise=False,
        )
        alpha_f = np.clip(w_green, 0.0, 1.0)[..., None]
        graded = np.clip(
            np.rint(graded.astype(np.float32) * (1.0 - alpha_f) + detailed.astype(np.float32) * alpha_f),
            0,
            255,
        ).astype(np.uint8)

    if protect_skin:
        p3 = protect[..., None]
        graded = np.clip(
            np.rint(graded.astype(np.float32) * (1.0 - p3) + rgb.astype(np.float32) * p3),
            0,
            255,
        ).astype(np.uint8)
    return graded


def segment_sky_mask(rgb: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Semantic sky-region segmentation using top-connected smooth bright regions + chroma variance check."""
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    v_norm = hsv[..., 2] / 255.0
    s_norm = hsv[..., 1] / 255.0
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    # Sky candidate: upper 72% of frame, smooth gradient, bright or sky-blue/overcast
    cand = (yy <= 0.72) & (grad <= 0.14) & ((v_norm >= 0.42) | ((hsv[..., 0] >= 88) & (hsv[..., 0] <= 135) & (v_norm >= 0.30)))
    cand_u8 = (cand.astype(np.uint8) * 255)
    cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    # Keep connected components that touch the top 12% of the image
    num_labels, labels = cv2.connectedComponents(cand_u8)
    top_rows = max(1, int(h * 0.12))
    top_labels = set(np.unique(labels[:top_rows, :]).tolist()) - {0}
    sky_bin = np.isin(labels, list(top_labels)).astype(np.float32)

    if int(np.count_nonzero(sky_bin)) < max(32, int(h * w * 0.01)):
        # Fallback: bright smooth top band
        sky_bin = ((yy <= 0.38) & (grad <= 0.10) & (v_norm >= 0.55)).astype(np.float32)

    sky_mask = np.clip(cv2.GaussianBlur(sky_bin, (0, 0), 3.0), 0.0, 1.0)
    mask_bool = sky_mask >= 0.45
    n_sky = int(np.count_nonzero(mask_bool))
    coverage = float(n_sky / max(1, h * w))

    if n_sky >= 32:
        a_std = float(np.std(lab[..., 1][mask_bool]))
        b_std = float(np.std(lab[..., 2][mask_bool]))
        sat_mean = float(np.mean(hsv[..., 1][mask_bool]))
        chroma_var = a_std + b_std
        limited_sky_detail = bool(chroma_var < 6.0 and sat_mean < 24.0)
    else:
        chroma_var = 0.0
        limited_sky_detail = False

    return sky_mask, {
        "sky_coverage": round(coverage, 4),
        "sky_chroma_variance": round(chroma_var, 3),
        "limited_sky_detail": limited_sky_detail,
        "sky_notice": LIMITED_SKY_NOTICE if limited_sky_detail else None,
    }


def apply_dslr_dehaze(
    rgb: np.ndarray,
    *,
    strength: float = 0.35,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Classical Dark-Channel-Prior (DCP) dehaze + sky-tone-faithful contrast without faking blue."""
    st = max(0.0, min(1.0, float(strength)))
    sky_mask, sky_meta = segment_sky_mask(rgb)
    if st <= 1e-4:
        return rgb.copy(), sky_meta

    img_f = rgb.astype(np.float32) / 255.0
    kernel = np.ones((11, 11), np.uint8)
    dark = cv2.erode(np.min(img_f, axis=2), kernel)

    # Atmospheric light A from top 0.1% brightest dark-channel pixels
    flat_dark = dark.reshape(-1)
    n_top = max(1, int(flat_dark.size * 0.001))
    top_idx = np.argpartition(flat_dark, -n_top)[-n_top:]
    flat_img = img_f.reshape(-1, 3)
    atm = np.clip(np.mean(flat_img[top_idx], axis=0), 0.55, 0.98)

    # Transmission map + edge-preserving refinement
    norm_dark = cv2.erode(np.min(img_f / atm[None, None, :], axis=2), kernel)
    t_raw = np.clip(1.0 - 0.85 * norm_dark, 0.18, 1.0).astype(np.float32)
    t_refined = cv2.bilateralFilter(t_raw, 9, 0.12, 7.0)
    t_refined = np.clip(0.5 * t_refined + 0.5 * cv2.GaussianBlur(t_raw, (0, 0), 5.0), 0.18, 1.0)

    recovered = np.clip((img_f - atm[None, None, :]) / t_refined[..., None] + atm[None, None, :], 0.0, 1.0)
    dehazed = img_f * (1.0 - st) + recovered * st

    # Sky-region selective boost ONLY to existing tone; flat-white sky stays flat
    if sky_meta["sky_coverage"] > 0.02:
        dehazed_u8 = np.clip(np.rint(dehazed * 255.0), 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(dehazed_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
        if sky_meta["limited_sky_detail"]:
            # Do not inject artificial color into a flat-white sky; keep original neutral tone
            sky_blend = np.clip(sky_mask, 0.0, 1.0)[..., None] * 0.85
            dehazed = dehazed * (1.0 - sky_blend) + img_f * sky_blend
        else:
            # Boost only existing tone contrast/saturation gently inside sky
            s_norm = hsv[..., 1] / 255.0
            v_norm = hsv[..., 2] / 255.0
            has_tone = np.clip((s_norm - 0.08) / 0.12, 0.0, 1.0) * sky_mask
            hsv[..., 1] = np.clip((s_norm + st * 0.16 * has_tone * (1.0 - s_norm)) * 255.0, 0.0, 255.0)
            hsv[..., 2] = np.clip((v_norm - st * 0.04 * sky_mask * (1.0 - v_norm)) * 255.0, 0.0, 255.0)
            dehazed = cv2.cvtColor(np.rint(hsv).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0

    out_u8 = np.clip(np.rint(dehazed * 255.0), 0, 255).astype(np.uint8)
    return out_u8, sky_meta


def _generate_preset_sky(preset: str, w: int, h: int) -> np.ndarray:
    """Generate a smooth realistic preset sky texture (clear_blue, sunset, dramatic_clouds)."""
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    key = (preset or "clear_blue").strip().lower()
    if key == "sunset":
        top = np.array([48.0, 64.0, 138.0], dtype=np.float32)
        mid = np.array([218.0, 118.0, 92.0], dtype=np.float32)
        bot = np.array([252.0, 198.0, 128.0], dtype=np.float32)
        sky = np.where(yy[..., None] < 0.5, top * (1.0 - yy[..., None] * 2.0) + mid * (yy[..., None] * 2.0), mid * (1.0 - (yy[..., None] - 0.5) * 2.0) + bot * ((yy[..., None] - 0.5) * 2.0))
        glow = np.exp(-(((xx - 0.65) ** 2) / 0.08 + ((yy - 0.62) ** 2) / 0.05))[..., None]
        sky = np.clip(sky + glow * np.array([40.0, 28.0, 12.0], dtype=np.float32), 0, 255)
    elif key == "dramatic_clouds":
        top = np.array([58.0, 78.0, 112.0], dtype=np.float32)
        bot = np.array([175.0, 188.0, 205.0], dtype=np.float32)
        sky = top * (1.0 - yy[..., None]) + bot * yy[..., None]
        cloud = 0.5 + 0.5 * np.sin(xx * 9.0 + np.cos(yy * 7.0) * 1.4) * np.cos(yy * 11.0 - xx * 3.0)
        sky = np.clip(sky + (cloud[..., None] - 0.5) * 58.0, 0, 255)
    else:
        # clear_blue
        top = np.array([62.0, 126.0, 212.0], dtype=np.float32)
        bot = np.array([175.0, 214.0, 246.0], dtype=np.float32)
        sky = top * (1.0 - yy[..., None]) + bot * yy[..., None]
    return np.clip(np.rint(sky), 0, 255).astype(np.uint8)


def replace_sky_ai(
    img: Image.Image,
    provider: ModelProvider,
    *,
    sky_preset: str = "clear_blue",
    custom_sky_img: Image.Image | None = None,
    blend_strength: float = 0.92,
) -> tuple[Image.Image, dict[str, Any]]:
    """Optional AI Sky Replacement with edge matting, subject color-temp match (excluding faces), and required marker."""
    has_alpha = "A" in img.getbands()
    alpha_band = img.convert("RGBA").split()[3] if has_alpha else None
    rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]

    sky_mask, sky_meta = segment_sky_mask(rgb)
    subject_mask, _, faces = detect_dslr_subject_mask(rgb, provider)
    face_mask: np.ndarray | None = None
    if faces:
        _, face_mask = _build_skin_and_face_masks((h, w), faces)

    # Protect subjects & faces from sky replacement
    if subject_mask is not None:
        subj_f = subject_mask.astype(np.float32) / 255.0
        sky_mask = sky_mask * (1.0 - subj_f * 0.95)
    if face_mask is not None:
        sky_mask = sky_mask * (1.0 - face_mask.astype(np.float32) / 255.0)

    # Edge matting / feathering along silhouette boundaries
    sky_alpha = np.clip(cv2.bilateralFilter(sky_mask.astype(np.float32), 7, 0.15, 5.0), 0.0, 1.0)
    sky_alpha = np.clip(sky_alpha * max(0.0, min(1.0, float(blend_strength))), 0.0, 1.0)

    if custom_sky_img is not None:
        sky_rgb = np.array(custom_sky_img.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
    else:
        sky_rgb = _generate_preset_sky(sky_preset, w, h)

    # Adjust foreground subject color temperature slightly to match new sky lighting, NEVER changing faces
    fg = rgb.astype(np.float32)
    fg_weight = (1.0 - sky_alpha)
    if face_mask is not None:
        fg_weight = fg_weight * (1.0 - face_mask.astype(np.float32) / 255.0)
    key = (sky_preset or "clear_blue").strip().lower()
    if key == "sunset":
        temp_shifted = fg.copy()
        temp_shifted[..., 0] = np.clip(temp_shifted[..., 0] * 1.06, 0, 255)
        temp_shifted[..., 2] = np.clip(temp_shifted[..., 2] * 0.93, 0, 255)
    elif key == "dramatic_clouds":
        temp_shifted = fg.copy()
        temp_shifted[..., 0] = np.clip(temp_shifted[..., 0] * 0.96, 0, 255)
        temp_shifted[..., 2] = np.clip(temp_shifted[..., 2] * 1.05, 0, 255)
    else:
        temp_shifted = fg.copy()
        temp_shifted[..., 2] = np.clip(temp_shifted[..., 2] * 1.03, 0, 255)

    fg = fg * (1.0 - 0.35 * fg_weight[..., None]) + temp_shifted * (0.35 * fg_weight[..., None])
    comp = np.clip(np.rint(sky_rgb.astype(np.float32) * sky_alpha[..., None] + fg * (1.0 - sky_alpha[..., None])), 0, 255).astype(np.uint8)

    out_img: Image.Image = Image.fromarray(comp, mode="RGB")
    if alpha_band is not None:
        out_img = out_img.convert("RGBA")
        out_img.putalpha(alpha_band)

    return out_img, {
        "sky_replaced": True,
        "sky_preset": "custom" if custom_sky_img is not None else key,
        "sky_coverage": sky_meta["sky_coverage"],
        "sky_replaced_note": SKY_REPLACED_NOTE,
        "export_note": SKY_REPLACED_NOTE,
        "ai_note": SKY_REPLACED_NOTE,
        "ai_enhanced": True,
    }


def apply_dslr_look_chain(
    img: Image.Image,
    provider: ModelProvider,
    *,
    preset: str = "natural",
    background_mode: str | None = None,
    focus_x: float | None = None,
    focus_y: float | None = None,
    strength: float = 1.0,
    enable_wb_exposure: bool | None = None,
    wb_strength: float | None = None,
    exposure_strength: float | None = None,
    enable_local_tone: bool | None = None,
    local_tone_strength: float | None = None,
    enable_bokeh: bool | None = None,
    bokeh_radius: float | None = None,
    bokeh_feather: float | None = None,
    enable_clarity: bool | None = None,
    clarity_strength: float | None = None,
    enable_denoise: bool | None = None,
    denoise_strength: float | None = None,
    enable_sharpen: bool | None = None,
    sharpen_strength: float | None = None,
    enable_upscale: bool | None = None,
    grain_match: float | None = None,
    enable_grade_vignette: bool | None = None,
    grade_preset: str | None = None,
    grade_opacity: float | None = None,
    vignette_strength: float | None = None,
    detail_enhance_enabled: bool = False,
    detail_preset: str = "natural",
    detail_strength: float | None = None,
    show_texture_heatmap: bool = False,
    enable_dehaze: bool = False,
    dehaze_strength: float = 0.0,
    nature_vivid_enabled: bool = False,
    nature_vivid_strength: float = 0.40,
    protect_skin_tones: bool = True,
    tile_size: int = 256,
    max_longest_side: int = DEFAULT_MAX_OUTPUT_SIDE,
    cancel_check: Callable[[], bool] | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Run the 8-step DSLR Look preset chain with Background Mode & independent Natural+ Detail Enhance."""
    preset_key = preset.strip().lower() if preset and preset.strip().lower() in DSLR_PRESETS else "natural"
    cfg = dict(DSLR_PRESETS[preset_key])
    master = max(0.0, min(1.0, float(strength)))

    bg_mode = (background_mode or cfg["background_mode"]).strip().lower()
    if bg_mode not in ("sharp", "portrait_blur", "off"):
        bg_mode = str(cfg["background_mode"])
    if enable_bokeh is not None and background_mode is None:
        bg_mode = "portrait_blur" if enable_bokeh else "off"

    def _b(override: bool | None, key: str) -> bool:
        return bool(cfg[key]) if override is None else bool(override)

    def _f(override: float | None, key: str) -> float:
        base = float(cfg[key]) if override is None else float(override)
        return base * master

    use_wb = _b(enable_wb_exposure, "enable_wb_exposure")
    use_tone = _b(enable_local_tone, "enable_local_tone")
    use_bokeh = bg_mode == "portrait_blur"
    use_clarity = _b(enable_clarity, "enable_clarity")
    use_denoise = _b(enable_denoise, "enable_denoise")
    use_sharpen = _b(enable_sharpen, "enable_sharpen")
    use_upscale = _b(enable_upscale, "enable_upscale")
    use_grade = _b(enable_grade_vignette, "enable_grade_vignette")

    has_alpha = "A" in img.getbands()
    alpha_band = img.convert("RGBA").split()[3] if has_alpha else None
    rgb = np.array(img.convert("RGB"), dtype=np.uint8)

    if master <= 1e-4 and not detail_enhance_enabled and not show_texture_heatmap and not nature_vivid_enabled and not (enable_dehaze and dehaze_strength > 1e-4):
        return img.copy(), {
            "requested_preset": preset_key,
            "effective_preset": preset_key,
            "background_mode": bg_mode,
            "subject_detected": False,
            "steps_applied": [],
            "upscale_used": False,
            "ai_enhanced": False,
            "ai_note": None,
            "export_note": None,
            "detail_warning": None,
        }

    # Detect subject/face/skin masks upfront (pure spatial + optional segmentation)
    if progress_cb:
        progress_cb(10, "Analyzing subject & skin tones")
    subject_mask, subject_detected, faces = detect_dslr_subject_mask(rgb, provider)
    skin_mask: np.ndarray | None = None
    face_mask: np.ndarray | None = None
    if faces:
        skin_mask, face_mask = _build_skin_and_face_masks(rgb.shape[:2], faces)

    effective_preset = preset_key
    if preset_key == "portrait" and not subject_detected:
        effective_preset = "landscape"
        use_bokeh = False
        if bg_mode == "portrait_blur":
            bg_mode = "sharp"
    elif use_bokeh and not subject_detected:
        use_bokeh = False

    steps_applied: list[str] = []
    work = rgb

    if cancel_check and cancel_check():
        raise PhotoStudioError("Photo Studio job was cancelled.", code="JOB_CANCELLED", status_code=499)

    if master > 1e-4:
        # 1. Skin-safe Auto WB & Exposure
        if use_wb:
            if progress_cb:
                progress_cb(22, "Auto white balance & exposure")
            work = apply_dslr_white_balance_exposure(
                work,
                wb_strength=_f(wb_strength, "wb_strength"),
                exposure_strength=_f(exposure_strength, "exposure_strength"),
                skin_mask=skin_mask,
            )
            steps_applied.append("wb_exposure")

        # 2. Local Tone Mapping / HDR-style shadow & highlight recovery
        if use_tone:
            if progress_cb:
                progress_cb(35, "Local tone mapping")
            work = apply_dslr_local_tone(work, strength=_f(local_tone_strength, "local_tone_strength"))
            steps_applied.append("local_tone")

        # 3. Depth-aware Background Blur (only when background_mode == 'portrait_blur')
        if use_bokeh and subject_mask is not None:
            if progress_cb:
                progress_cb(48, "Depth-aware background bokeh")
            work = apply_dslr_bokeh(
                work,
                subject_mask,
                blur_radius=_f(bokeh_radius, "bokeh_radius"),
                feather=float(cfg["bokeh_feather"] if bokeh_feather is None else bokeh_feather),
                focus_x=focus_x,
                focus_y=focus_y,
            )
            steps_applied.append("bokeh")

        # 4. Skin-safe Micro-Contrast / Clarity
        if use_clarity:
            if progress_cb:
                progress_cb(58, "Skin-safe micro-contrast")
            work = apply_dslr_micro_contrast(
                work,
                strength=_f(clarity_strength, "clarity_strength"),
                skin_mask=skin_mask,
            )
            steps_applied.append("clarity")

        # 5. Noise Reduction BEFORE Sharpening
        if use_denoise:
            if progress_cb:
                progress_cb(68, "Pre-sharpen noise reduction")
            work = apply_dslr_denoise(work, strength=_f(denoise_strength, "denoise_strength"))
            steps_applied.append("denoise")

        # 6. Natural Edge-Aware Sharpening
        if use_sharpen:
            if progress_cb:
                progress_cb(76, "Natural sharpening")
            work = apply_dslr_sharpen(work, strength=_f(sharpen_strength, "sharpen_strength"))
            steps_applied.append("sharpen")

    # Independent Detail / Texture Enhance ("Natural+") — noise reduction runs before detail enhance
    detail_key = detail_preset.strip().lower() if detail_preset in DETAIL_PRESETS else "natural"
    eff_detail_strength = float(DETAIL_PRESETS[detail_key] if detail_strength is None else detail_strength)
    tex_mask: np.ndarray | None = None
    if detail_enhance_enabled and eff_detail_strength > 1e-4:
        if progress_cb:
            progress_cb(83, "Detail & texture enhance")
        work, tex_mask = apply_detail_texture_enhance(
            work,
            strength=eff_detail_strength,
            preset=detail_key,
            face_mask=face_mask,
            pre_denoise=not use_denoise,
        )
        steps_applied.append(f"detail_{detail_key}")
    elif show_texture_heatmap:
        tex_mask = compute_texture_energy_mask(work, face_mask=face_mask)

    if show_texture_heatmap and tex_mask is not None:
        work = render_texture_heatmap_overlay(work, tex_mask)
        steps_applied.append("texture_heatmap")

    sky_notice: str | None = None
    limited_sky_detail = False
    if enable_dehaze and float(dehaze_strength) > 1e-4:
        if progress_cb:
            progress_cb(85, "Dehaze / overcast fix")
        work, dehaze_meta = apply_dslr_dehaze(work, strength=float(dehaze_strength))
        limited_sky_detail = bool(dehaze_meta.get("limited_sky_detail", False))
        sky_notice = dehaze_meta.get("sky_notice")
        steps_applied.append("dehaze")

    if nature_vivid_enabled and float(nature_vivid_strength) > 1e-4:
        if progress_cb:
            progress_cb(87, "Nature Vivid color grading")
        work = apply_nature_vivid(
            work,
            strength=float(nature_vivid_strength),
            skin_mask=skin_mask,
            face_mask=face_mask,
            protect_skin=protect_skin_tones,
        )
        steps_applied.append("nature_vivid")

    out_img: Image.Image = Image.fromarray(work, mode="RGB")
    if alpha_band is not None:
        out_img = out_img.convert("RGBA")
        out_img.putalpha(alpha_band)

    # 7. Optional 2x Upscale (Real-ESRGAN) with Grain-Match
    ai_used = False
    upscale_used = False
    if master > 1e-4 and use_upscale:
        if progress_cb:
            progress_cb(90, "2x AI upscale + grain match")
        gm_val = float(cfg["grain_match"] if grain_match is None else grain_match) * master
        out_img, up_meta = upscale_photo(
            out_img,
            provider,
            scale=2,
            tile_size=tile_size,
            max_longest_side=max_longest_side,
            grain_match=gm_val,
            cancel_check=cancel_check,
        )
        ai_used = bool(up_meta.get("ai_enhanced", False))
        upscale_used = True
        steps_applied.append("upscale_2x_grain")

    # 8. Final Subtle Vignette & Color Grade Preset (default off)
    if master > 1e-4 and use_grade:
        if progress_cb:
            progress_cb(96, "Color grade & vignette")
        has_out_alpha = "A" in out_img.getbands()
        out_alpha = out_img.convert("RGBA").split()[3] if has_out_alpha else None
        graded_rgb = apply_dslr_grade_vignette(
            np.array(out_img.convert("RGB"), dtype=np.uint8),
            grade_preset=str(grade_preset or cfg["grade_preset"]),
            grade_opacity=_f(grade_opacity, "grade_opacity"),
            vignette_strength=_f(vignette_strength, "vignette_strength"),
        )
        out_img = Image.fromarray(graded_rgb, mode="RGB")
        if out_alpha is not None:
            out_img = out_img.convert("RGBA")
            out_img.putalpha(out_alpha)
        steps_applied.append("grade_vignette")

    if progress_cb:
        progress_cb(100, "DSLR Look complete")

    export_note = DSLR_UPSCALE_EXPORT_NOTE if upscale_used else None
    detail_warning = (
        DETAIL_CRISP_WARNING if (detail_enhance_enabled and (detail_key == "crisp" or eff_detail_strength > 0.7)) else None
    )
    return out_img, {
        "requested_preset": preset_key,
        "effective_preset": effective_preset,
        "background_mode": bg_mode,
        "subject_detected": subject_detected,
        "steps_applied": steps_applied,
        "upscale_used": upscale_used,
        "ai_enhanced": ai_used,
        "ai_note": export_note,
        "export_note": export_note,
        "detail_warning": detail_warning,
        "limited_sky_detail": limited_sky_detail,
        "sky_notice": sky_notice,
    }
