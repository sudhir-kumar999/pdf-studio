"""Pure whole-photo enhancement functions, tile processing with OOM CPU fallback, and ETA estimation."""

from __future__ import annotations

import math
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from services.photo.models import AI_ENHANCED_NOTE, PhotoStudioError
from services.photo.provider import ModelProvider

DEFAULT_MAX_OUTPUT_SIDE = 8000

SOURCE_QUALITY_PRESETS: dict[str, float] = {
    "clean": 0.20,
    "low_light": 0.62,
    "very_noisy": 0.90,
}


def estimate_noise_level(rgb: np.ndarray) -> dict[str, float]:
    """Estimate high-frequency noise energy in flat regions and low-light level."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    residual = gray - blur

    # Flat regions: pixels with lowest local gradient magnitude (avoids edges/textures)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    valid = (gray > 8.0) & (gray < 247.0)
    if int(np.count_nonzero(valid)) < 64:
        flat_mask = np.ones_like(gray, dtype=bool)
    else:
        thresh = float(np.percentile(grad[valid], 40.0))
        flat_mask = valid & (grad <= max(thresh, 1.5))
        if int(np.count_nonzero(flat_mask)) < 32:
            flat_mask = valid

    flat_res = residual[flat_mask]
    # Robust MAD sigma + RMS noise energy in flat regions
    mad_sigma = float(np.median(np.abs(flat_res)) / 0.6745) if flat_res.size else 0.0
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    noise_energy = float(np.mean(np.abs(lap[flat_mask]))) if flat_res.size else 0.0
    mean_lum = float(np.mean(gray))
    low_light_score = float(np.clip((95.0 - mean_lum) / 65.0, 0.0, 1.0))
    is_noisy = mad_sigma >= 4.5 or noise_energy >= 6.0 or (low_light_score >= 0.45 and mad_sigma >= 3.0)
    return {
        "noise_sigma": round(mad_sigma, 3),
        "noise_energy": round(noise_energy, 3),
        "mean_luminance": round(mean_lum, 2),
        "low_light_score": round(low_light_score, 3),
        "is_noisy": bool(is_noisy),
    }


def strong_denoise_rgb(rgb: np.ndarray, *, strength: float = 0.5) -> np.ndarray:
    """Strong NLMeans (+ edge-preserving bilateral at high strength) before face restore or sharpen."""
    dn = max(0.0, min(1.0, float(strength)))
    if dn <= 1e-4:
        return rgb.copy()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if dn <= 0.45:
        h_lum = 2.5 + dn * 12.0
        h_col = 3.0 + dn * 14.0
    else:
        h_lum = 4.0 + dn * 18.0
        h_col = 6.0 + dn * 22.0
    out_bgr = cv2.fastNlMeansDenoisingColored(bgr, None, h_lum, h_col, 7, 21)
    if dn >= 0.65:
        sigma_color = 14.0 + (dn - 0.65) * 35.0
        out_bgr = cv2.bilateralFilter(out_bgr, 5, sigma_color, 5.0)
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


def _is_oom_error(exc: Exception) -> bool:
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("out of memory", "oom", "cudamalloc", "mps", "allocate"))


def tile_process_with_oom_fallback(
    img_rgb: np.ndarray,
    tile_fn: Callable[[np.ndarray, bool], np.ndarray],
    *,
    scale: int = 1,
    tile_size: int = 256,
    overlap: int = 16,
    min_tile_size: int = 64,
    cancel_check: Callable[[], bool] | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run pixel transform via overlapping tiles, halving tile size & falling back to CPU on OOM."""
    h, w = img_rgb.shape[:2]
    cur_tile = max(min_tile_size, int(tile_size))
    force_cpu = False
    oom_retries = 0

    while True:
        try:
            # Whole-image shortcut when image already fits cleanly inside one tile
            if max(h, w) <= cur_tile:
                if cancel_check and cancel_check():
                    raise PhotoStudioError("Photo Studio job was cancelled.", code="JOB_CANCELLED", status_code=499)
                out = tile_fn(img_rgb, force_cpu)
                if progress_cb:
                    progress_cb(100, "Completed")
                return out, {
                    "tiles_processed": 1,
                    "final_tile_size": cur_tile,
                    "cpu_fallback_used": force_cpu,
                    "oom_retries": oom_retries,
                }

            out_h = h * scale
            out_w = w * scale
            out = np.empty((out_h, out_w, 3), dtype=np.uint8)

            ys = list(range(0, h, cur_tile))
            xs = list(range(0, w, cur_tile))
            total_tiles = max(1, len(ys) * len(xs))
            done = 0

            for y0 in ys:
                y1 = min(h, y0 + cur_tile)
                pad_y0 = max(0, y0 - overlap)
                pad_y1 = min(h, y1 + overlap)
                core_y0 = (y0 - pad_y0) * scale
                core_y1 = (y1 - pad_y0) * scale

                for x0 in xs:
                    if cancel_check and cancel_check():
                        raise PhotoStudioError(
                            "Photo Studio job was cancelled.", code="JOB_CANCELLED", status_code=499
                        )
                    x1 = min(w, x0 + cur_tile)
                    pad_x0 = max(0, x0 - overlap)
                    pad_x1 = min(w, x1 + overlap)
                    core_x0 = (x0 - pad_x0) * scale
                    core_x1 = (x1 - pad_x0) * scale

                    patch = img_rgb[pad_y0:pad_y1, pad_x0:pad_x1, :]
                    pred_patch = tile_fn(patch, force_cpu)
                    out[y0 * scale : y1 * scale, x0 * scale : x1 * scale, :] = pred_patch[
                        core_y0:core_y1, core_x0:core_x1, :
                    ]
                    done += 1
                    if progress_cb:
                        progress_cb(min(98, int((done / total_tiles) * 90) + 5), f"Tile {done}/{total_tiles}")

            return out, {
                "tiles_processed": done,
                "final_tile_size": cur_tile,
                "cpu_fallback_used": force_cpu,
                "oom_retries": oom_retries,
            }
        except Exception as exc:
            if not _is_oom_error(exc):
                raise
            oom_retries += 1
            if cur_tile > min_tile_size:
                cur_tile = max(min_tile_size, cur_tile // 2)
                force_cpu = True
            elif not force_cpu:
                force_cpu = True
            else:
                raise PhotoStudioError(
                    "Out of memory even at minimum tile size on CPU. Try a smaller input image.",
                    code="OUT_OF_MEMORY",
                    status_code=507,
                ) from exc


def estimate_enhance_time_sec(
    width: int,
    height: int,
    *,
    upscale_scale: int = 1,
    has_denoise: bool = False,
    device: str = "cpu",
) -> float:
    """Rough local wall-clock ETA shown in UI before running an enhancement job."""
    mp = (width * height) / 1_000_000.0
    base = 0.25 + mp * 0.35
    if has_denoise:
        base += mp * 0.45
    if upscale_scale > 1:
        factor = 1.4 if upscale_scale == 2 else 2.8
        base += mp * factor
    if device in ("cuda", "mps", "coreml"):
        base *= 0.45
    return round(max(0.2, min(180.0, base)), 1)


def upscale_photo(
    img: Image.Image,
    provider: ModelProvider,
    *,
    scale: int = 2,
    tile_size: int = 256,
    max_longest_side: int = DEFAULT_MAX_OUTPUT_SIDE,
    grain_match: float = 0.0,
    cancel_check: Callable[[], bool] | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """HD upscale 2x or 4x using tiled provider + optional film grain matching."""
    if scale not in (2, 4):
        raise PhotoStudioError("Upscale factor must be 2 or 4.", code="INVALID_SCALE", status_code=400)

    has_alpha = "A" in img.getbands()
    alpha_band = img.convert("RGBA").split()[3] if has_alpha else None
    rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    model_id = "realesrgan_x4plus" if scale == 4 else "realesrgan_x2plus"

    out_rgb, tile_meta = tile_process_with_oom_fallback(
        rgb,
        lambda patch, force_cpu: provider.upscale_tile(patch, scale, model_id, force_cpu=force_cpu),
        scale=scale,
        tile_size=tile_size,
        overlap=16,
        cancel_check=cancel_check,
        progress_cb=progress_cb,
    )

    # Optional subtle film grain match so AI upscaling avoids an overly smooth/plastic look
    gm = max(0.0, min(1.0, float(grain_match)))
    if gm > 0.0:
        seed_rng = np.random.default_rng(1337)
        sigma = 2.0 + 7.5 * gm
        noise = seed_rng.normal(0.0, sigma, size=(out_rgb.shape[0], out_rgb.shape[1], 1)).astype(np.float32)
        out_rgb = np.clip(out_rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    out_img: Image.Image = Image.fromarray(out_rgb, mode="RGB")
    if alpha_band is not None:
        up_alpha = alpha_band.resize(out_img.size, Image.Resampling.LANCZOS)
        out_img = out_img.convert("RGBA")
        out_img.putalpha(up_alpha)

    clamped = False
    if max_longest_side > 0 and max(out_img.size) > max_longest_side:
        clamped = True
        out_img.thumbnail((max_longest_side, max_longest_side), Image.Resampling.LANCZOS)

    tile_meta["clamped_to_max_side"] = clamped
    tile_meta["ai_enhanced"] = provider.is_ai_neural
    tile_meta["ai_note"] = AI_ENHANCED_NOTE if provider.is_ai_neural else None
    return out_img, tile_meta


def _apply_tone_and_color_rgb(
    rgb: np.ndarray,
    *,
    denoise: float = 0.0,
    deblur: float = 0.0,
    low_light: float = 0.0,
    dehaze: float = 0.0,
    auto_tone: bool = False,
    white_balance: float = 0.0,
    exposure: float = 0.0,
    shadows: float = 0.0,
    highlights: float = 0.0,
    vibrance: float = 0.0,
) -> np.ndarray:
    """Classical OpenCV denoise, deblur, dehaze, low-light recovery, CLAHE tone, WB & vibrance."""
    work = rgb.copy()

    # 1. Strong NLMeans Denoise
    dn = max(0.0, min(1.0, float(denoise)))
    if dn > 0.0:
        work = strong_denoise_rgb(work, strength=dn)

    # 2. Low-light boost (gamma lift in shadows + gentle luminance boost)
    ll = max(0.0, min(1.0, float(low_light)))
    if ll > 0.0:
        gamma = 1.0 / (1.0 + ll * 0.85)
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        work = cv2.LUT(work, lut)

    # 3. Dehaze (simple dark-channel-inspired local contrast + atmospheric veil lift)
    dh = max(0.0, min(1.0, float(dehaze)))
    if dh > 0.0:
        f = work.astype(np.float32) / 255.0
        dark = cv2.erode(np.min(f, axis=2), np.ones((9, 9), np.uint8))
        veil = dark * (0.45 * dh)
        f = np.clip((f - veil[..., None]) / max(0.35, 1.0 - float(veil.mean())), 0.0, 1.0)
        work = np.rint(f * 255.0).astype(np.uint8)

    # 4. Auto Color & Tone (CLAHE on LAB L-channel + mild gray-world balance)
    if auto_tone:
        lab = cv2.cvtColor(work, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        lab_eq = cv2.merge((l_eq, a_ch, b_ch))
        work = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)

    # 5. White Balance shift (-1.0 cool .. +1.0 warm)
    wb = max(-1.0, min(1.0, float(white_balance)))
    if abs(wb) > 1e-4:
        f = work.astype(np.float32)
        f[..., 0] = np.clip(f[..., 0] * (1.0 + 0.14 * wb), 0.0, 255.0)
        f[..., 2] = np.clip(f[..., 2] * (1.0 - 0.14 * wb), 0.0, 255.0)
        work = np.rint(f).astype(np.uint8)

    # 6. Exposure / Shadows / Highlights
    exp = max(-1.0, min(1.0, float(exposure)))
    sh = max(-1.0, min(1.0, float(shadows)))
    hi = max(-1.0, min(1.0, float(highlights)))
    if abs(exp) > 1e-4 or abs(sh) > 1e-4 or abs(hi) > 1e-4:
        f = work.astype(np.float32) / 255.0
        if abs(exp) > 1e-4:
            f = np.clip(f * (2.0 ** (exp * 1.1)), 0.0, 1.0)
        lum = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
        if abs(sh) > 1e-4:
            sh_mask = np.clip(1.0 - lum * 2.0, 0.0, 1.0)[..., None]
            f = np.clip(f + sh * 0.28 * sh_mask * (1.0 - f), 0.0, 1.0)
        if abs(hi) > 1e-4:
            hi_mask = np.clip((lum - 0.5) * 2.0, 0.0, 1.0)[..., None]
            f = np.clip(f - hi * 0.28 * hi_mask * f, 0.0, 1.0)
        work = np.rint(f * 255.0).astype(np.uint8)

    # 7. Vibrance (-1.0 .. +1.0)
    vib = max(-1.0, min(1.0, float(vibrance)))
    if abs(vib) > 1e-4:
        hsv = cv2.cvtColor(work, cv2.COLOR_RGB2HSV).astype(np.float32)
        sat = hsv[..., 1] / 255.0
        weight = 1.0 - sat if vib > 0 else 1.0
        hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + vib * 0.55 * weight), 0.0, 255.0)
        work = cv2.cvtColor(np.rint(hsv).astype(np.uint8), cv2.COLOR_HSV2RGB)

    # 8. Deblur / Unsharp Mask Sharpen
    db = max(0.0, min(1.0, float(deblur)))
    if db > 0.0:
        blur = cv2.GaussianBlur(work, (0, 0), sigmaX=1.2)
        alpha = 1.0 + db * 1.35
        work = cv2.addWeighted(work, alpha, blur, -(db * 1.35), 0)

    return work


def enhance_photo(
    img: Image.Image,
    provider: ModelProvider,
    *,
    denoise: float = 0.0,
    deblur: float = 0.0,
    low_light: float = 0.0,
    dehaze: float = 0.0,
    auto_tone: bool = False,
    white_balance: float = 0.0,
    exposure: float = 0.0,
    shadows: float = 0.0,
    highlights: float = 0.0,
    vibrance: float = 0.0,
    upscale_scale: int = 1,
    upscale_tile_size: int = 256,
    max_longest_side: int = DEFAULT_MAX_OUTPUT_SIDE,
    grain_match: float = 0.0,
    mask_alpha: np.ndarray | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Run requested whole-photo tone/denoise/deblur/low-light/dehaze + optional 2x/4x AI upscale."""
    meta: dict[str, Any] = {
        "ai_enhanced": False,
        "ai_note": None,
        "upscaled": False,
    }
    work_img = img

    if upscale_scale in (2, 4):
        work_img, up_meta = upscale_photo(
            work_img,
            provider,
            scale=upscale_scale,
            tile_size=upscale_tile_size,
            max_longest_side=max_longest_side,
            grain_match=grain_match,
            cancel_check=cancel_check,
            progress_cb=progress_cb,
        )
        meta.update(up_meta)
        meta["upscaled"] = True

    if cancel_check and cancel_check():
        raise PhotoStudioError("Photo Studio job was cancelled.", code="JOB_CANCELLED", status_code=499)

    has_alpha = "A" in work_img.getbands()
    alpha_band = work_img.convert("RGBA").split()[3] if has_alpha else None
    orig_rgb = np.array(work_img.convert("RGB"), dtype=np.uint8)
    proc_rgb = _apply_tone_and_color_rgb(
        orig_rgb,
        denoise=denoise,
        deblur=deblur,
        low_light=low_light,
        dehaze=dehaze,
        auto_tone=auto_tone,
        white_balance=white_balance,
        exposure=exposure,
        shadows=shadows,
        highlights=highlights,
        vibrance=vibrance,
    )

    if mask_alpha is not None:
        m = cv2.resize(mask_alpha.astype(np.float32), (proc_rgb.shape[1], proc_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        m3 = np.clip(m, 0.0, 1.0)[..., None]
        proc_rgb = np.rint(proc_rgb.astype(np.float32) * m3 + orig_rgb.astype(np.float32) * (1.0 - m3)).astype(np.uint8)

    out_img: Image.Image = Image.fromarray(proc_rgb, mode="RGB")
    if alpha_band is not None:
        out_img = out_img.convert("RGBA")
        out_img.putalpha(alpha_band)

    if progress_cb:
        progress_cb(100, "Enhancement complete")
    return out_img, meta


def auto_enhance_chain(
    img: Image.Image,
    provider: ModelProvider,
    *,
    enable_denoise: bool = True,
    source_quality: str = "auto",
    enable_face_restore: bool = True,
    enable_upscale: bool = False,
    enable_tone: bool = True,
    enable_sharpen: bool = True,
    upscale_scale: int = 2,
    restore_method: str = "codeformer",
    fidelity: float = 0.7,
    max_longest_side: int = DEFAULT_MAX_OUTPUT_SIDE,
    cancel_check: Callable[[], bool] | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """One-click Auto Enhance chain: auto-noise/source-quality denoise -> face restore -> upscale -> tone -> sharpen."""
    work = img
    steps_applied: list[str] = []
    ai_used = False

    sq_key = source_quality.strip().lower() if source_quality else "auto"
    if sq_key not in ("auto", *SOURCE_QUALITY_PRESETS.keys()):
        sq_key = "auto"

    rgb_in = np.array(work.convert("RGB"), dtype=np.uint8)
    noise_stats = estimate_noise_level(rgb_in)

    if sq_key == "auto":
        if noise_stats["noise_sigma"] >= 10.0 or (noise_stats["low_light_score"] >= 0.5 and noise_stats["noise_sigma"] >= 6.0):
            denoise_strength = SOURCE_QUALITY_PRESETS["very_noisy"]
        elif noise_stats["is_noisy"]:
            denoise_strength = SOURCE_QUALITY_PRESETS["low_light"]
        else:
            denoise_strength = 0.30
    else:
        denoise_strength = SOURCE_QUALITY_PRESETS[sq_key]
        # Even in clean mode, do not amplify; in low_light/very_noisy, auto-bump if noise is extreme
        if sq_key == "low_light" and noise_stats["noise_sigma"] >= 12.0:
            denoise_strength = max(denoise_strength, 0.80)

    if enable_denoise:
        if cancel_check and cancel_check():
            raise PhotoStudioError("Photo Studio job was cancelled.", code="JOB_CANCELLED", status_code=499)
        if progress_cb:
            progress_cb(15, "Denoising")
        work, _ = enhance_photo(work, provider, denoise=denoise_strength)
        steps_applied.append("denoise")

    if enable_face_restore:
        if cancel_check and cancel_check():
            raise PhotoStudioError("Photo Studio job was cancelled.", code="JOB_CANCELLED", status_code=499)
        if progress_cb:
            progress_cb(40, "Restoring faces")
        from services.photo.face import detect_faces_and_landmarks, restore_faces_pipeline

        faces = detect_faces_and_landmarks(work, provider)
        if faces:
            work, _ = restore_faces_pipeline(
                work,
                provider,
                method=restore_method,
                fidelity=fidelity,
                strength=0.65,
            )
            steps_applied.append("face_restore")
            ai_used = True

    if enable_upscale:
        if cancel_check and cancel_check():
            raise PhotoStudioError("Photo Studio job was cancelled.", code="JOB_CANCELLED", status_code=499)
        if progress_cb:
            progress_cb(65, f"Upscaling {upscale_scale}x")
        work, _ = upscale_photo(
            work,
            provider,
            scale=upscale_scale if upscale_scale in (2, 4) else 2,
            max_longest_side=max_longest_side,
            cancel_check=cancel_check,
        )
        steps_applied.append(f"upscale_{upscale_scale}x")
        ai_used = True

    if enable_tone or enable_sharpen:
        if cancel_check and cancel_check():
            raise PhotoStudioError("Photo Studio job was cancelled.", code="JOB_CANCELLED", status_code=499)
        if progress_cb:
            progress_cb(88, "Tone & sharpening")
        work, _ = enhance_photo(
            work,
            provider,
            auto_tone=enable_tone,
            vibrance=0.18 if enable_tone else 0.0,
            deblur=0.32 if enable_sharpen else 0.0,
        )
        if enable_tone:
            steps_applied.append("tone")
        if enable_sharpen:
            steps_applied.append("sharpen")

    if progress_cb:
        progress_cb(100, "Auto Enhance complete")
    return work, {
        "steps_applied": steps_applied,
        "source_quality": sq_key,
        "denoise_strength_used": round(denoise_strength, 3) if enable_denoise else 0.0,
        "noise_detected": noise_stats["is_noisy"],
        "noise_stats": noise_stats,
        "ai_enhanced": ai_used and provider.is_ai_neural,
        "ai_note": AI_ENHANCED_NOTE if (ai_used and provider.is_ai_neural) else None,
    }
