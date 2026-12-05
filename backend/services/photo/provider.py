"""ModelProvider abstraction: RealModelProvider (local ONNX / ncnn / PyTorch) & FakeModelProvider (CI/offline tests)."""

from __future__ import annotations

import logging
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from config import Settings
from services.photo.models import ModelManager, ModelNotDownloadedError, PhotoStudioError, detect_hardware

logger = logging.getLogger("pdf_studio.photo.provider")


class ModelProvider(ABC):
    """Abstract interface separating local neural weights from deterministic CI transforms."""

    name: str = "base"
    is_ai_neural: bool = True

    def __init__(self, model_manager: ModelManager) -> None:
        self.model_manager = model_manager

    @abstractmethod
    def upscale_tile(
        self,
        tile_rgb: np.ndarray,
        scale: int,
        model_id: str,
        *,
        force_cpu: bool = False,
    ) -> np.ndarray:
        """Upscale an RGB uint8 tile `(H, W, 3)` by `scale` (`2` or `4`)."""

    @abstractmethod
    def predict_bg_mask(
        self,
        img_rgb: np.ndarray,
        model_id: str,
        *,
        force_cpu: bool = False,
    ) -> np.ndarray:
        """Predict foreground alpha probability mask `(H, W)` float32 in `[0.0, 1.0]`."""

    @abstractmethod
    def inpaint_lama(
        self,
        img_rgb: np.ndarray,
        mask_u8: np.ndarray,
        *,
        force_cpu: bool = False,
    ) -> np.ndarray:
        """Inpaint masked object regions (`mask_u8 > 0`) cleanly on an RGB uint8 image."""

    @abstractmethod
    def detect_faces(self, img_rgb: np.ndarray) -> list[dict[str, Any]]:
        """Detect spatial face bounding boxes and landmarks only (no identity embeddings)."""

    @abstractmethod
    def restore_face(
        self,
        aligned_rgb: np.ndarray,
        method: str = "codeformer",
        *,
        fidelity: float = 0.7,
        strength: float = 0.65,
        force_cpu: bool = False,
    ) -> np.ndarray:
        """Restore a `512x512` aligned RGB face crop via CodeFormer or GFPGAN."""

    @abstractmethod
    def colorize_photo(self, img_rgb: np.ndarray, *, force_cpu: bool = False) -> np.ndarray:
        """Predict natural color chrominance for a grayscale/faded photo via DDColor."""


def _detect_faces_spatial(img_rgb: np.ndarray, *, allow_synthetic_oval: bool = False) -> list[dict[str, Any]]:
    """Locate spatial face bounding boxes & eye/mouth landmarks using OpenCV cascades + optional oval fallback."""
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gray_eq = cv2.equalizeHist(gray)

    boxes_px: list[tuple[int, int, int, int]] = []
    casc_dir = Path(getattr(getattr(cv2, "data", None), "haarcascades", "") or "")
    for fname in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
        cpath = casc_dir / fname
        if cpath.is_file():
            cascade = cv2.CascadeClassifier(str(cpath))
            found = cascade.detectMultiScale(
                gray_eq,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(max(24, int(min(h, w) * 0.06)), max(24, int(min(h, w) * 0.06))),
            )
            if len(found) > 0:
                boxes_px = [(int(x), int(y), int(bw), int(bh)) for (x, y, bw, bh) in found]
                break

    # Fallback detector for clean geometric face illustrations (oval head + symmetric paired dark eyes)
    custom_eyes_px: dict[int, tuple[float, float, float, float]] = {}
    if not boxes_px and allow_synthetic_oval:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 100)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < (h * w * 0.03) or area > (h * w * 0.80):
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bh / max(1.0, float(bw))
            if not (0.85 <= aspect <= 1.65):
                continue
            ix0 = x + int(bw * 0.14)
            ix1 = x + int(bw * 0.86)
            iy0 = y + int(bh * 0.16)
            iy1 = y + int(bh * 0.60)
            roi = gray[iy0:iy1, ix0:ix1]
            if roi.size == 0:
                continue
            mean_skin = float(np.median(roi))
            dark_thresh = max(60, min(130, int(mean_skin * 0.55)))
            _, eye_bw = cv2.threshold(roi, dark_thresh, 255, cv2.THRESH_BINARY_INV)
            num_l, _lbl, stats, cents = cv2.connectedComponentsWithStats(eye_bw, connectivity=8)
            rh, rw = roi.shape[:2]
            max_eye_area = max(40, int(roi.size * 0.15))
            eye_cands = []
            for i in range(1, num_l):
                ex, ey, ew_px, eh_px, e_area = [int(v) for v in stats[i]]
                if not (12 <= e_area <= max_eye_area):
                    continue
                # Reject thin border/arc fragments touching the ROI edges
                if ex <= 1 or ey <= 1 or (ex + ew_px) >= (rw - 1) or (ey + eh_px) >= (rh - 1):
                    continue
                eye_cands.append((float(cents[i][0]) + ix0, float(cents[i][1]) + iy0, e_area))
            # Find horizontal pair symmetric inside upper face box
            paired: tuple[float, float, float, float] | None = None
            for i in range(len(eye_cands)):
                for j in range(i + 1, len(eye_cands)):
                    c1, c2 = (eye_cands[i], eye_cands[j]) if eye_cands[i][0] <= eye_cands[j][0] else (eye_cands[j], eye_cands[i])
                    dx = c2[0] - c1[0]
                    dy = abs(c2[1] - c1[1])
                    if 0.18 * bw <= dx <= 0.72 * bw and dy <= 0.15 * bh:
                        paired = (c1[0], c1[1], c2[0], c2[1])
                        break
                if paired is not None:
                    break
            if paired is not None:
                custom_eyes_px[len(boxes_px)] = paired
                boxes_px.append((x, y, bw, bh))

    # Sort left-to-right preserving any detected custom eye centers
    indexed_boxes = sorted(enumerate(boxes_px), key=lambda pair: pair[1][0])
    eye_cascade = None
    eye_xml = casc_dir / "haarcascade_eye.xml"
    if eye_xml.is_file():
        eye_cascade = cv2.CascadeClassifier(str(eye_xml))

    detections: list[dict[str, Any]] = []
    for idx, (orig_i, (fx, fy, fw, fh)) in enumerate(indexed_boxes, start=1):
        # Default proportional anatomical landmarks inside detected face box
        lx_rel, ly_rel = 0.32, 0.38
        rx_rel, ry_rel = 0.68, 0.38

        if orig_i in custom_eyes_px:
            elx, ely, erx, ery = custom_eyes_px[orig_i]
            lx_rel = (elx - fx) / max(1.0, fw)
            ly_rel = (ely - fy) / max(1.0, fh)
            rx_rel = (erx - fx) / max(1.0, fw)
            ry_rel = (ery - fy) / max(1.0, fh)
        elif eye_cascade is not None:
            upper = gray[fy : min(h, fy + int(fh * 0.58)), fx : min(w, fx + fw)]
            if upper.size > 0:
                eyes = eye_cascade.detectMultiScale(upper, scaleFactor=1.1, minNeighbors=3, minSize=(8, 8))
                if len(eyes) >= 2:
                    eyes_sorted = sorted(eyes, key=lambda e: e[0])[:2]
                    (ex1, ey1, ew1, eh1), (ex2, ey2, ew2, eh2) = eyes_sorted
                    lx_rel = (ex1 + ew1 / 2.0) / max(1.0, fw)
                    ly_rel = (ey1 + eh1 / 2.0) / max(1.0, fh)
                    rx_rel = (ex2 + ew2 / 2.0) / max(1.0, fw)
                    ry_rel = (ey2 + eh2 / 2.0) / max(1.0, fh)

        lx_norm = round((fx + lx_rel * fw) / w, 4)
        ly_norm = round((fy + ly_rel * fh) / h, 4)
        rx_norm = round((fx + rx_rel * fw) / w, 4)
        ry_norm = round((fy + ry_rel * fh) / h, 4)
        mouth_y = round((fy + 0.74 * fh) / h, 4)

        detections.append(
            {
                "face_id": f"face-{idx}",
                "index": idx,
                "bbox": {
                    "x": round(fx / w, 4),
                    "y": round(fy / h, 4),
                    "width": round(fw / w, 4),
                    "height": round(fh / h, 4),
                },
                "landmarks": {
                    "left_eye": [lx_norm, ly_norm],
                    "right_eye": [rx_norm, ry_norm],
                    "left_eye_radius": 0.09,
                    "right_eye_radius": 0.09,
                    "nose_tip": [round((fx + 0.5 * fw) / w, 4), round((fy + 0.56 * fh) / h, 4)],
                    "mouth_left": [round((fx + 0.34 * fw) / w, 4), mouth_y],
                    "mouth_right": [round((fx + 0.66 * fw) / w, 4), mouth_y],
                    "chin": [round((fx + 0.5 * fw) / w, 4), round((fy + 0.94 * fh) / h, 4)],
                    "mouth_box": {
                        "x": round((fx + 0.32 * fw) / w, 4),
                        "y": round((fy + 0.69 * fh) / h, 4),
                        "width": round((0.36 * fw) / w, 4),
                        "height": round((0.11 * fh) / h, 4),
                    },
                },
            }
        )
    return detections


class FakeModelProvider(ModelProvider):
    """Zero-network deterministic provider for pytest and Playwright CI."""

    name = "fake"
    is_ai_neural = True

    def upscale_tile(
        self,
        tile_rgb: np.ndarray,
        scale: int,
        model_id: str,
        *,
        force_cpu: bool = False,
    ) -> np.ndarray:
        h, w = tile_rgb.shape[:2]
        out_w = max(1, int(w * scale))
        out_h = max(1, int(h * scale))
        upscaled = cv2.resize(tile_rgb, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
        # Subtle pixel-local crispness filter (shift-invariant 3x3 kernel so tiles match whole-image output)
        kernel = np.array([[0.0, -0.06, 0.0], [-0.06, 1.24, -0.06], [0.0, -0.06, 0.0]], dtype=np.float32)
        sharpened = cv2.filter2D(upscaled.astype(np.float32), -1, kernel, borderType=cv2.BORDER_REPLICATE)
        return np.clip(np.rint(sharpened), 0, 255).astype(np.uint8)

    def predict_bg_mask(
        self,
        img_rgb: np.ndarray,
        model_id: str,
        *,
        force_cpu: bool = False,
    ) -> np.ndarray:
        h, w = img_rgb.shape[:2]
        # Deterministic saliency + centered foreground silhouette mask for reliable offline/CI cutout tests
        border_pixels = np.concatenate(
            [
                img_rgb[0, :, :],
                img_rgb[-1, :, :],
                img_rgb[:, 0, :],
                img_rgb[:, -1, :],
            ],
            axis=0,
        ).astype(np.float32)
        bg_med = np.median(border_pixels, axis=0)
        color_dist = np.linalg.norm(img_rgb.astype(np.float32) - bg_med[None, None, :], axis=2)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w / 2.0, h / 2.0
        rx, ry = max(1.0, w * 0.34), max(1.0, h * 0.40)
        ell = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)

        # Combine border-color contrast with center ellipse prior
        saliency = np.clip((color_dist - 12.0) / 30.0, 0.0, 1.0)
        center_prior = np.clip(1.25 - ell, 0.0, 1.0)
        # Stronger weight to color difference so flat-background test shapes extract cleanly, while portraits stay centered
        mask = np.maximum(saliency * 0.85, center_prior * 0.92 * np.where(color_dist > 5.0, 1.0, 0.15))
        if float(mask.max()) < 0.3:
            mask = center_prior
        return np.clip(mask.astype(np.float32), 0.0, 1.0)

    def inpaint_lama(
        self,
        img_rgb: np.ndarray,
        mask_u8: np.ndarray,
        *,
        force_cpu: bool = False,
    ) -> np.ndarray:
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        bin_mask = np.where(mask_u8 > 10, np.uint8(255), np.uint8(0))
        if int(bin_mask.max()) == 0:
            return img_rgb.copy()
        res_bgr = cv2.inpaint(bgr, bin_mask, 5, cv2.INPAINT_TELEA)
        return cv2.cvtColor(res_bgr, cv2.COLOR_BGR2RGB)

    def detect_faces(self, img_rgb: np.ndarray) -> list[dict[str, Any]]:
        return _detect_faces_spatial(img_rgb, allow_synthetic_oval=True)

    def restore_face(
        self,
        aligned_rgb: np.ndarray,
        method: str = "codeformer",
        *,
        fidelity: float = 0.7,
        strength: float = 0.65,
        force_cpu: bool = False,
    ) -> np.ndarray:
        # Deterministic edge-preserving detail restoration for CI tests
        bgr = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR)
        bilat = cv2.bilateralFilter(bgr, d=7, sigmaColor=35, sigmaSpace=35)
        smooth_rgb = cv2.cvtColor(bilat, cv2.COLOR_BGR2RGB)
        blur = cv2.GaussianBlur(smooth_rgb, (0, 0), sigmaX=1.1)
        gain = 1.0 + 0.45 * max(0.1, min(1.0, strength))
        crisp = cv2.addWeighted(smooth_rgb, gain, blur, -(gain - 1.0), 0)
        # CodeFormer fidelity blends between smooth detail restoration and input identity closeness
        fid_mix = 0.35 + 0.45 * (1.0 - max(0.0, min(1.0, fidelity))) if method == "codeformer" else 0.75 * strength
        out = np.rint(crisp.astype(np.float32) * fid_mix + aligned_rgb.astype(np.float32) * (1.0 - fid_mix))
        return np.clip(out, 0, 255).astype(np.uint8)

    def colorize_photo(self, img_rgb: np.ndarray, *, force_cpu: bool = False) -> np.ndarray:
        # Deterministic LAB colorization for tests: preserve L luminance and synthesize plausible warm/cool chrominance
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_ch = lab[..., 0] / 255.0
        a_ch = 128.0 + 18.0 * np.exp(-((l_ch - 0.55) ** 2) / 0.08) - 5.0 * (l_ch > 0.78)
        b_ch = 128.0 + 22.0 * np.exp(-((l_ch - 0.52) ** 2) / 0.09) - 14.0 * np.clip((l_ch - 0.76) * 3.0, 0.0, 1.0)
        out_lab = np.stack([lab[..., 0], np.clip(a_ch, 0.0, 255.0), np.clip(b_ch, 0.0, 255.0)], axis=-1).astype(np.uint8)
        return cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)


class RealModelProvider(ModelProvider):
    """Local ONNX Runtime (+ optional ncnn binary) provider loading downloaded weights from `/models`."""

    name = "real"
    is_ai_neural = True

    def _run_ncnn_upscale(self, tile_rgb: np.ndarray, scale: int) -> np.ndarray | None:
        hw = detect_hardware()
        ncnn_bin = hw.get("ncnn_binary")
        if not ncnn_bin:
            return None
        with tempfile.TemporaryDirectory() as tmp:
            in_p = Path(tmp) / "in.png"
            out_p = Path(tmp) / "out.png"
            Image.fromarray(tile_rgb).save(in_p, format="PNG")
            proc = subprocess.run(
                [str(ncnn_bin), "-i", str(in_p), "-o", str(out_p), "-s", str(scale)],
                capture_output=True,
                timeout=60,
            )
            if proc.returncode == 0 and out_p.is_file():
                with Image.open(out_p) as out_im:
                    return np.array(out_im.convert("RGB"), dtype=np.uint8)
        return None

    def upscale_tile(
        self,
        tile_rgb: np.ndarray,
        scale: int,
        model_id: str,
        *,
        force_cpu: bool = False,
    ) -> np.ndarray:
        if not self.model_manager.is_downloaded(model_id):
            ncnn_out = self._run_ncnn_upscale(tile_rgb, scale)
            if ncnn_out is not None:
                return ncnn_out
            raise ModelNotDownloadedError(self.model_manager.get_spec(model_id))

        sess = self.model_manager.get_onnx_session(model_id, force_cpu=force_cpu)
        inp = sess.get_inputs()[0]
        arr = tile_rgb.astype(np.float32) / 255.0
        nchw = np.transpose(arr, (2, 0, 1))[None, ...]
        if "float16" in str(getattr(inp, "type", "")):
            nchw = nchw.astype(np.float16)
        pred = sess.run(None, {inp.name: nchw})[0]
        pred_hwc = np.transpose(np.clip(pred[0], 0.0, 1.0), (1, 2, 0))
        return np.rint(pred_hwc * 255.0).astype(np.uint8)

    def predict_bg_mask(
        self,
        img_rgb: np.ndarray,
        model_id: str,
        *,
        force_cpu: bool = False,
    ) -> np.ndarray:
        if not self.model_manager.is_downloaded(model_id):
            raise ModelNotDownloadedError(self.model_manager.get_spec(model_id))

        sess = self.model_manager.get_onnx_session(model_id, force_cpu=force_cpu)
        inp = sess.get_inputs()[0]
        h, w = img_rgb.shape[:2]
        target_h = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 1024
        target_w = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 1024
        resized = cv2.resize(img_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA).astype(np.float32)

        if model_id == "rembg_isnet":
            # rembg ISNet expects [-0.5, 0.5] normalization (img / max - 0.5)
            max_val = max(float(resized.max()), 1e-6)
            normed = (resized / max_val) - 0.5
        else:
            # BiRefNet expects ImageNet normalization
            resized_01 = resized / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            normed = (resized_01 - mean) / std

        nchw = np.transpose(normed, (2, 0, 1))[None, ...].astype(np.float32)
        if "float16" in str(getattr(inp, "type", "")):
            nchw = nchw.astype(np.float16)
        out = sess.run(None, {inp.name: nchw})[0]
        matte = np.squeeze(out).astype(np.float32)
        if matte.ndim == 3:
            matte = matte[0]
        if float(matte.min()) < -0.05 or float(matte.max()) > 1.05:
            # Raw logits (e.g. BiRefNet) -> sigmoid probability map
            matte = 1.0 / (1.0 + np.exp(-np.clip(matte, -30.0, 30.0)))
        else:
            matte = np.clip(matte, 0.0, 1.0)
        return cv2.resize(matte, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    def inpaint_lama(
        self,
        img_rgb: np.ndarray,
        mask_u8: np.ndarray,
        *,
        force_cpu: bool = False,
    ) -> np.ndarray:
        model_id = "lama_inpaint"
        if not self.model_manager.is_downloaded(model_id):
            raise ModelNotDownloadedError(self.model_manager.get_spec(model_id))

        sess = self.model_manager.get_onnx_session(model_id, force_cpu=force_cpu)
        h, w = img_rgb.shape[:2]
        # Pad multiple of 8 cleanly for LaMa FFC backbone
        pad_h = (8 - (h % 8)) % 8
        pad_w = (8 - (w % 8)) % 8
        img_pad = cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        m_pad = cv2.copyMakeBorder(mask_u8, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
        img_t = np.transpose(img_pad.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        mask_t = (m_pad > 10).astype(np.float32)[None, None, ...]
        inputs = {sess.get_inputs()[0].name: img_t, sess.get_inputs()[1].name: mask_t}
        out = sess.run(None, inputs)[0][0]
        out_hwc = np.transpose(np.clip(out, 0.0, 1.0), (1, 2, 0))[:h, :w, :]
        return np.rint(out_hwc * 255.0).astype(np.uint8)

    def detect_faces(self, img_rgb: np.ndarray) -> list[dict[str, Any]]:
        return _detect_faces_spatial(img_rgb, allow_synthetic_oval=True)

    def restore_face(
        self,
        aligned_rgb: np.ndarray,
        method: str = "codeformer",
        *,
        fidelity: float = 0.7,
        strength: float = 0.65,
        force_cpu: bool = False,
    ) -> np.ndarray:
        model_id = "codeformer" if method == "codeformer" else "gfpgan_v1_4"
        if not self.model_manager.is_downloaded(model_id):
            raise ModelNotDownloadedError(self.model_manager.get_spec(model_id))

        sess = self.model_manager.get_onnx_session(model_id, force_cpu=force_cpu)
        arr = (aligned_rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
        nchw = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
        inputs: dict[str, Any] = {sess.get_inputs()[0].name: nchw}
        if len(sess.get_inputs()) > 1:
            w_inp = sess.get_inputs()[1]
            w_dtype = np.float32 if "float)" in str(getattr(w_inp, "type", "")) else np.float64
            w_shape = getattr(w_inp, "shape", None) or [1]
            if len(w_shape) == 0:
                inputs[w_inp.name] = np.array(float(fidelity), dtype=w_dtype)
            else:
                inputs[w_inp.name] = np.array([float(fidelity)], dtype=w_dtype)
        pred = sess.run(None, inputs)[0][0]
        out_hwc = np.transpose(np.clip((pred * 0.5) + 0.5, 0.0, 1.0), (1, 2, 0))
        return np.rint(out_hwc * 255.0).astype(np.uint8)

    def colorize_photo(self, img_rgb: np.ndarray, *, force_cpu: bool = False) -> np.ndarray:
        if not self.model_manager.is_downloaded("ddcolor"):
            raise ModelNotDownloadedError(self.model_manager.get_spec("ddcolor"))

        sess = self.model_manager.get_onnx_session("ddcolor", force_cpu=force_cpu)
        h, w = img_rgb.shape[:2]
        orig_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
        l_orig = orig_lab[..., 0]
        l_512 = cv2.resize(l_orig, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) * (100.0 / 255.0)
        inp_meta = sess.get_inputs()[0]
        ch = 3 if (len(inp_meta.shape) >= 2 and inp_meta.shape[1] in (3, None, "3")) else 1
        if ch == 3:
            rgb_l = np.stack([l_512, l_512, l_512], axis=0)[None, ...].astype(np.float32)
            pred_ab = sess.run(None, {inp_meta.name: rgb_l})[0][0]
        else:
            pred_ab = sess.run(None, {inp_meta.name: l_512[None, None, ...].astype(np.float32)})[0][0]
        ab_hw = np.transpose(pred_ab, (1, 2, 0))
        ab_resized = cv2.resize(ab_hw, (w, h), interpolation=cv2.INTER_CUBIC)
        out_lab = np.zeros((h, w, 3), dtype=np.float32)
        out_lab[..., 0] = l_orig.astype(np.float32)
        out_lab[..., 1] = np.clip(ab_resized[..., 0] + 128.0, 0.0, 255.0)
        out_lab[..., 2] = np.clip(ab_resized[..., 1] + 128.0, 0.0, 255.0)
        return cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def resolve_photo_provider(
    settings: Settings,
    model_manager: ModelManager,
    override_provider: ModelProvider | None = None,
) -> ModelProvider:
    if override_provider is not None:
        return override_provider
    if settings.photo_provider == "fake":
        return FakeModelProvider(model_manager)
    if settings.photo_provider == "real":
        return RealModelProvider(model_manager)
    # Default local mode uses RealModelProvider (explicit downloads + clean MODEL_NOT_DOWNLOADED prompts)
    return RealModelProvider(model_manager)
