"""Local spatial face/landmark detection, Face HD restore (GFPGAN/CodeFormer), headshot crop & landmark polish."""

from __future__ import annotations

import base64
import io
import math
from typing import Any

import cv2
import numpy as np
from PIL import Image

from services.photo.models import AI_ENHANCED_NOTE, PhotoStudioError
from services.photo.provider import ModelProvider

STRONGER_WARNING = "AI may add details that were not in the original photo"


def _ensure_faces(
    img_rgb: np.ndarray,
    provider: ModelProvider,
    selected_indices: list[int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_faces = provider.detect_faces(img_rgb)
    if not all_faces:
        raise PhotoStudioError("No face found in this photo.", code="NO_FACE_FOUND", status_code=400)
    if selected_indices:
        sel_set = set(selected_indices)
        chosen = [f for f in all_faces if f["index"] in sel_set]
        if not chosen:
            chosen = all_faces
    else:
        chosen = all_faces
    return all_faces, chosen


def detect_faces_and_landmarks(img: Image.Image, provider: ModelProvider) -> list[dict[str, Any]]:
    """Detect face bounding boxes and spatial landmarks only (no identity or demographic analysis)."""
    rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    return provider.detect_faces(rgb)


def _feathered_ellipse_mask(h: int, w: int, cx: float, cy: float, rx: float, ry: float, angle_deg: float = 0.0) -> np.ndarray:
    """Create float32 `[0.0, 1.0]` mask strictly `0.0` outside the rotated ellipse and softly feathered inside."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    rad = math.radians(-angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    ux = (dx * ca - dy * sa) / max(1.0, rx)
    uy = (dx * sa + dy * ca) / max(1.0, ry)
    dist = np.sqrt(ux * ux + uy * uy)
    # 0 outside dist >= 1.0; linear feather smoothly over dist 0.72..1.0
    mask = np.clip((1.0 - dist) / 0.28, 0.0, 1.0)
    return mask.astype(np.float32)


def _match_color_lighting_lab(src_rgb: np.ndarray, ref_rgb: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Match mean and standard deviation in LAB space inside the mask for seamless paste-back."""
    src_lab = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    valid = (mask > 0.25) if mask is not None else np.ones(src_rgb.shape[:2], dtype=bool)
    if int(np.count_nonzero(valid)) < 16:
        return src_rgb
    out_lab = src_lab.copy()
    for ch in range(3):
        s_vals = src_lab[..., ch][valid]
        r_vals = ref_lab[..., ch][valid]
        s_mean, s_std = float(s_vals.mean()), max(1e-4, float(s_vals.std()))
        r_mean, r_std = float(r_vals.mean()), max(1e-4, float(r_vals.std()))
        ratio = np.clip(r_std / s_std, 0.5, 1.8)
        out_lab[..., ch] = np.clip((src_lab[..., ch] - s_mean) * ratio + r_mean, 0.0, 255.0)
    return cv2.cvtColor(np.rint(out_lab).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _encode_crop_data_url(rgb_crop: np.ndarray) -> str:
    im = Image.fromarray(rgb_crop, mode="RGB")
    im.thumbnail((256, 256), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


_FFHQ_DST_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)


def _compute_face_align_matrix(
    face: dict[str, Any],
    w: int,
    h: int,
) -> tuple[np.ndarray, float, float, float]:
    """Compute FFHQ 5-point similarity transform to 512x512, falling back to bbox alignment."""
    bx = face["bbox"]
    fx = float(bx["x"]) * w
    fy = float(bx["y"]) * h
    fw = max(16.0, float(bx["width"]) * w)
    fh = max(16.0, float(bx["height"]) * h)
    cx = fx + fw / 2.0
    cy = fy + fh / 2.0
    side = max(fw, fh) * 1.45

    lm = face["landmarks"]
    lx, ly = float(lm["left_eye"][0]) * w, float(lm["left_eye"][1]) * h
    rx, ry = float(lm["right_eye"][0]) * w, float(lm["right_eye"][1]) * h

    if rx > lx + 4.0 and all(k in lm for k in ("nose_tip", "mouth_left", "mouth_right")):
        src_pts = np.array(
            [
                [lx, ly],
                [rx, ry],
                [float(lm["nose_tip"][0]) * w, float(lm["nose_tip"][1]) * h],
                [float(lm["mouth_left"][0]) * w, float(lm["mouth_left"][1]) * h],
                [float(lm["mouth_right"][0]) * w, float(lm["mouth_right"][1]) * h],
            ],
            dtype=np.float32,
        )
        mat, _ = cv2.estimateAffinePartial2D(src_pts, _FFHQ_DST_512, method=cv2.LMEDS)
        if mat is not None:
            det = float(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0])
            if det > 1e-3:
                return mat, fx, fy, fw, fh

    angle_deg = math.degrees(math.atan2(ry - ly, max(1e-4, rx - lx)))
    if abs(angle_deg) > 45.0:
        angle_deg = 0.0
    scale_to_512 = 512.0 / max(1.0, side)
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale_to_512)
    mat[0, 2] += 256.0 - cx
    mat[1, 2] += 256.0 - cy
    return mat, fx, fy, fw, fh


def restore_faces_pipeline(
    img: Image.Image,
    provider: ModelProvider,
    *,
    selected_indices: list[int] | None = None,
    method: str = "codeformer",
    fidelity: float = 0.7,
    strength: float = 0.65,
    stronger_mode: bool = False,
    upscale_background: bool = False,
    upscale_scale: int = 2,
    include_face_compares: bool = False,
) -> tuple[Image.Image, dict[str, Any]]:
    """Detect & align faces -> restore (CodeFormer/GFPGAN) -> color match -> feathered paste-back."""
    if method not in ("codeformer", "gfpgan_v1_4"):
        method = "codeformer"

    has_alpha = "A" in img.getbands()
    alpha_band = img.convert("RGBA").split()[3] if has_alpha else None
    orig_rgb = np.array(img.convert("RGB"), dtype=np.uint8)

    _, chosen_faces = _ensure_faces(orig_rgb, provider, selected_indices)

    work_rgb = orig_rgb.copy()
    if upscale_background:
        from services.photo.enhance import upscale_photo

        up_bg, _ = upscale_photo(img, provider, scale=upscale_scale if upscale_scale in (2, 4) else 2)
        work_rgb = np.array(up_bg.convert("RGB"), dtype=np.uint8)
        if alpha_band is not None:
            alpha_band = up_bg.convert("RGBA").split()[3]

    h, w = work_rgb.shape[:2]
    face_compares: list[dict[str, Any]] = []

    for face in chosen_faces:
        mat, fx, fy, fw, fh = _compute_face_align_matrix(face, w, h)
        aligned_orig = cv2.warpAffine(
            work_rgb, mat, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
        )

        # Call AI face restorer
        eff_fidelity = max(0.0, min(1.0, float(fidelity)))
        eff_strength = max(0.0, min(1.0, float(strength if not stronger_mode else max(0.85, strength))))
        restored_512 = provider.restore_face(
            aligned_orig,
            method=method,
            fidelity=eff_fidelity,
            strength=eff_strength,
        )

        # Soft 512 elliptical mask strictly inside aligned head bounds
        m512 = _feathered_ellipse_mask(512, 512, 256.0, 256.0, 175.0, 210.0)
        restored_512 = _match_color_lighting_lab(restored_512, aligned_orig, m512)

        # Preserve natural dark iris/pupil contrast inside the eye bands so AI restoration never washes out dark eyes
        lm = face["landmarks"]
        eye_guard = np.zeros((512, 512), dtype=np.float32)
        for ek in ("left_eye", "right_eye"):
            ex, ey = float(lm[ek][0]) * w, float(lm[ek][1]) * h
            ex_512 = float(mat[0, 0] * ex + mat[0, 1] * ey + mat[0, 2])
            ey_512 = float(mat[1, 0] * ex + mat[1, 1] * ey + mat[1, 2])
            if 0.0 <= ex_512 <= 512.0 and 0.0 <= ey_512 <= 512.0:
                eye_guard = np.maximum(eye_guard, _feathered_ellipse_mask(512, 512, ex_512, ey_512, 34.0, 22.0))
        if np.any(eye_guard > 0.0):
            orig_lum = 0.299 * aligned_orig[..., 0] + 0.587 * aligned_orig[..., 1] + 0.114 * aligned_orig[..., 2]
            rest_lum = 0.299 * restored_512[..., 0] + 0.587 * restored_512[..., 1] + 0.114 * restored_512[..., 2]
            washed_dark = (eye_guard > 0.0) & (orig_lum < 80.0) & (rest_lum > orig_lum + 8.0)
            if np.any(washed_dark):
                anchor_w = (eye_guard * 0.65)[..., None]
                anchored = np.rint(
                    aligned_orig.astype(np.float32) * anchor_w + restored_512.astype(np.float32) * (1.0 - anchor_w)
                ).astype(np.uint8)
                restored_512 = np.where(washed_dark[..., None], anchored, restored_512)

        if stronger_mode:
            blur = cv2.GaussianBlur(restored_512, (0, 0), 1.0)
            restored_512 = cv2.addWeighted(restored_512, 1.25, blur, -0.25, 0)
        else:
            # Natural mode: preserve skin micro-texture from original while applying clean restoration
            blend_w = 0.72 * eff_strength + 0.18
            restored_512 = np.rint(
                restored_512.astype(np.float32) * blend_w + aligned_orig.astype(np.float32) * (1.0 - blend_w)
            ).astype(np.uint8)

        # Inverse warp crop & mask cleanly back onto full-res canvas (0 strictly outside face mask)
        inv_mat = cv2.invertAffineTransform(mat)
        warped_face = cv2.warpAffine(restored_512, inv_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        warped_mask = cv2.warpAffine(m512, inv_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        warped_mask = np.clip(warped_mask, 0.0, 1.0)

        m3 = warped_mask[..., None]
        blended = np.rint(
            warped_face.astype(np.float32) * m3 + work_rgb.astype(np.float32) * (1.0 - m3)
        ).astype(np.uint8)
        work_rgb = np.where(warped_mask[..., None] > 0.0, blended, work_rgb)

        if include_face_compares:
            x0, y0 = max(0, int(fx - fw * 0.15)), max(0, int(fy - fh * 0.15))
            x1, y1 = min(w, int(fx + fw * 1.15)), min(h, int(fy + fh * 1.15))
            before_crop = orig_rgb[y0:y1, x0:x1] if not upscale_background else aligned_orig[76:436, 76:436]
            after_crop = work_rgb[y0:y1, x0:x1] if not upscale_background else restored_512[76:436, 76:436]
            face_compares.append(
                {
                    "index": face["index"],
                    "before_data_url": _encode_crop_data_url(before_crop),
                    "after_data_url": _encode_crop_data_url(after_crop),
                }
            )

    out_img: Image.Image = Image.fromarray(work_rgb, mode="RGB")
    if alpha_band is not None:
        out_img = out_img.convert("RGBA")
        out_img.putalpha(alpha_band)

    return out_img, {
        "faces_restored": len(chosen_faces),
        "method": method,
        "stronger_mode": stronger_mode,
        "ai_enhanced": provider.is_ai_neural,
        "ai_note": AI_ENHANCED_NOTE,
        "warning": STRONGER_WARNING if stronger_mode else None,
        "face_compares": face_compares,
    }


def auto_crop_headshot(
    img: Image.Image,
    provider: ModelProvider,
    *,
    face_index: int = 1,
    preset: str = "square",
    headroom: float = 0.28,
    level_eyes: bool = True,
) -> tuple[Image.Image, dict[str, Any]]:
    """Auto-crop centered headshot (square, 4:5, profile/linkedin) with adjustable headroom and eye leveling."""
    has_alpha = "A" in img.getbands()
    rgb = np.array(img.convert("RGBA" if has_alpha else "RGB"), dtype=np.uint8)
    _, chosen = _ensure_faces(rgb[..., :3], provider, [face_index])
    face = chosen[0]

    h, w = rgb.shape[:2]
    lm = face["landmarks"]
    lx, ly = float(lm["left_eye"][0]) * w, float(lm["left_eye"][1]) * h
    rx, ry = float(lm["right_eye"][0]) * w, float(lm["right_eye"][1]) * h
    angle = math.degrees(math.atan2(ry - ly, max(1e-4, rx - lx))) if level_eyes else 0.0
    if abs(angle) > 35.0:
        angle = 0.0

    bx = face["bbox"]
    fcx = (float(bx["x"]) + float(bx["width"]) / 2.0) * w
    fcy = (float(bx["y"]) + float(bx["height"]) / 2.0) * h
    fw = float(bx["width"]) * w
    fh = float(bx["height"]) * h

    work = rgb
    if abs(angle) > 0.25:
        rot_mat = cv2.getRotationMatrix2D((fcx, fcy), angle, 1.0)
        work = cv2.warpAffine(rgb, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)

    aspect = 0.8 if preset == "4:5" else 1.0  # 4:5 portrait or 1:1 (square / profile / linkedin)
    hr = max(0.08, min(0.65, float(headroom)))
    crop_h = max(64.0, min(float(h), fh * (2.0 + hr * 1.6)))
    crop_w = max(64.0, min(float(w), crop_h * aspect))
    crop_h = max(64.0, min(float(h), crop_w / aspect))
    crop_w = max(64.0, min(float(w), crop_h * aspect))

    # Top placed above face top by headroom fraction
    face_top = fcy - fh * 0.5
    y0 = int(round(face_top - crop_h * hr * 0.85))
    y0 = max(0, min(h - int(round(crop_h)), y0))
    x0 = int(round(fcx - crop_w / 2.0))
    x0 = max(0, min(w - int(round(crop_w)), x0))
    x1 = min(w, max(x0 + 32, int(round(x0 + crop_w))))
    y1 = min(h, max(y0 + 32, int(round(y0 + crop_h))))

    cropped = work[y0:y1, x0:x1]
    out_im = Image.fromarray(cropped, mode="RGBA" if has_alpha else "RGB")
    if preset in ("profile", "linkedin") and max(out_im.size) > 800:
        out_im.thumbnail((800, 800), Image.Resampling.LANCZOS)

    return out_im, {
        "preset": preset,
        "headroom": hr,
        "eye_rotation_deg": round(angle, 2),
        "ai_enhanced": False,
        "ai_note": None,
    }


def polish_face_features(
    img: Image.Image,
    provider: ModelProvider,
    *,
    selected_indices: list[int] | None = None,
    red_eye: float = 0.0,
    eye_brighten: float = 0.0,
    teeth_whiten: float = 0.0,
    under_eye_soften: float = 0.0,
) -> tuple[Image.Image, dict[str, Any]]:
    """Apply red-eye fix, eye brighten, teeth whiten, and under-eye softening strictly inside landmark masks."""
    re_s = max(0.0, min(1.0, float(red_eye)))
    eb_s = max(0.0, min(1.0, float(eye_brighten)))
    tw_s = max(0.0, min(1.0, float(teeth_whiten)))
    ue_s = max(0.0, min(1.0, float(under_eye_soften)))

    if re_s == 0.0 and eb_s == 0.0 and tw_s == 0.0 and ue_s == 0.0:
        return img.copy(), {"faces_polished": 0, "ai_enhanced": False, "ai_note": None}

    has_alpha = "A" in img.getbands()
    alpha_band = img.convert("RGBA").split()[3] if has_alpha else None
    orig_rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    _, chosen = _ensure_faces(orig_rgb, provider, selected_indices)

    h, w = orig_rgb.shape[:2]
    work = orig_rgb.copy()

    for face in chosen:
        lm = face["landmarks"]
        bx = face["bbox"]
        fw = max(16.0, float(bx["width"]) * w)
        fh = max(16.0, float(bx["height"]) * h)

        # Eye masks
        if re_s > 0.0 or eb_s > 0.0:
            eye_mask = np.zeros((h, w), dtype=np.float32)
            for ek in ("left_eye", "right_eye"):
                ex, ey = float(lm[ek][0]) * w, float(lm[ek][1]) * h
                erx = max(5.0, float(lm.get(f"{ek}_radius", 0.09)) * fw)
                ery = max(4.0, erx * 0.72)
                eye_mask = np.maximum(eye_mask, _feathered_ellipse_mask(h, w, ex, ey, erx, ery))
            in_eye = eye_mask > 0.0
            if re_s > 0.0 and np.any(in_eye):
                r = work[..., 0].astype(np.float32)
                g = work[..., 1].astype(np.float32)
                b = work[..., 2].astype(np.float32)
                redness = r / np.maximum(1.0, (g + b) * 0.5)
                red_pupil = in_eye & (redness > 1.35)
                if np.any(red_pupil):
                    neutral = np.rint((g + b) * 0.48).astype(np.uint8)
                    new_r = np.rint(r * (1.0 - re_s * 0.9) + neutral * (re_s * 0.9)).astype(np.uint8)
                    work[..., 0] = np.where(red_pupil, np.clip(new_r, 0, 255), work[..., 0])
            if eb_s > 0.0 and np.any(in_eye):
                eye_lum = (
                    0.299 * work[..., 0].astype(np.float32)
                    + 0.587 * work[..., 1].astype(np.float32)
                    + 0.114 * work[..., 2].astype(np.float32)
                )
                # Only brighten the sclera (whites of eyes), never lift dark pupil/iris pixels
                sclera_w = np.clip((eye_lum - 85.0) / 55.0, 0.0, 1.0)
                bright = np.clip(work.astype(np.float32) * (1.0 + 0.22 * eb_s) + 6.0 * eb_s, 0.0, 255.0)
                m3 = (eye_mask * sclera_w * 0.75)[..., None]
                res = np.rint(bright * m3 + work.astype(np.float32) * (1.0 - m3)).astype(np.uint8)
                work = np.where(in_eye[..., None], res, work)

        # Mouth / teeth mask
        if tw_s > 0.0:
            mb = lm.get("mouth_box") or {
                "x": lm["mouth_left"][0],
                "y": min(lm["mouth_left"][1], lm["mouth_right"][1]) - 0.02,
                "width": max(0.08, abs(lm["mouth_right"][0] - lm["mouth_left"][0])),
                "height": 0.08,
            }
            mcx = (float(mb["x"]) + float(mb["width"]) / 2.0) * w
            mcy = (float(mb["y"]) + float(mb["height"]) / 2.0) * h
            mrx = max(6.0, float(mb["width"]) * w * 0.55)
            mry = max(4.0, float(mb["height"]) * h * 0.65)
            mouth_mask = _feathered_ellipse_mask(h, w, mcx, mcy, mrx, mry)
            in_mouth = mouth_mask > 0.0
            if np.any(in_mouth):
                lab = cv2.cvtColor(work, cv2.COLOR_RGB2LAB).astype(np.float32)
                # Reduce yellow cast (b* toward 128) and gently raise lightness L*
                lab[..., 0] = np.clip(lab[..., 0] + tw_s * 14.0 * mouth_mask, 0.0, 255.0)
                lab[..., 2] = np.clip(lab[..., 2] - tw_s * 10.0 * mouth_mask * np.where(lab[..., 2] > 128.0, 1.0, 0.0), 0.0, 255.0)
                whitened = cv2.cvtColor(np.rint(lab).astype(np.uint8), cv2.COLOR_LAB2RGB)
                work = np.where(in_mouth[..., None], whitened, work)

        # Under-eye masks
        if ue_s > 0.0:
            ue_mask = np.zeros((h, w), dtype=np.float32)
            for ek in ("left_eye", "right_eye"):
                ex = float(lm[ek][0]) * w
                ey = float(lm[ek][1]) * h + fh * 0.11
                ue_mask = np.maximum(ue_mask, _feathered_ellipse_mask(h, w, ex, ey, max(6.0, fw * 0.14), max(4.0, fh * 0.065)))
            in_ue = ue_mask > 0.0
            if np.any(in_ue):
                k = max(5, int(fw * 0.08) | 1)
                smooth = cv2.GaussianBlur(work, (k, k), sigmaX=max(1.2, ue_s * 3.5))
                lift = np.clip(smooth.astype(np.float32) * (1.0 + 0.08 * ue_s), 0.0, 255.0)
                m3 = (ue_mask * ue_s * 0.75)[..., None]
                blended = np.rint(lift * m3 + work.astype(np.float32) * (1.0 - m3)).astype(np.uint8)
                work = np.where(in_ue[..., None], blended, work)

    out_img: Image.Image = Image.fromarray(work, mode="RGB")
    if alpha_band is not None:
        out_img = out_img.convert("RGBA")
        out_img.putalpha(alpha_band)

    return out_img, {"faces_polished": len(chosen), "ai_enhanced": False, "ai_note": None}
