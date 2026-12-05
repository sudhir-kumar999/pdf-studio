"""Model registry, streaming checksum-verified downloader, hardware detection, and idle memory manager."""

from __future__ import annotations

import gc
import hashlib
import logging
import os
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import httpx

logger = logging.getLogger("pdf_studio.photo.models")

AI_ENHANCED_NOTE = "AI-enhanced, details may differ from the original."


class PhotoStudioError(Exception):
    """Structured Photo Studio error mapped cleanly to JSON API responses."""

    def __init__(
        self,
        message: str,
        code: str = "PHOTO_STUDIO_ERROR",
        status_code: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}


class ModelNotDownloadedError(PhotoStudioError):
    """Raised when a neural feature needs local model weights that are not yet cached."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(
            message=(
                f"Model '{spec.name}' ({spec.size_mb} MB, {spec.license_name}) is not downloaded yet. "
                "Open Hardware & Models to download it once for offline use."
            ),
            code="MODEL_NOT_DOWNLOADED",
            status_code=424,
            details={
                "model_id": spec.id,
                "model_name": spec.name,
                "size_mb": spec.size_mb,
                "license_name": spec.license_name,
                "commercial_ok": spec.commercial_ok,
                "license_note": spec.license_note,
            },
        )


class ModelChecksumError(PhotoStudioError):
    """Raised when a downloaded model fails SHA-256 verification."""

    def __init__(self, model_id: str, expected: str, actual: str) -> None:
        super().__init__(
            message=f"Model '{model_id}' failed SHA-256 verification and was discarded.",
            code="MODEL_CHECKSUM_MISMATCH",
            status_code=422,
            details={"model_id": model_id, "expected_sha256": expected[:12], "actual_sha256": actual[:12]},
        )


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    category: str  # upscale | background | inpaint | face | colorize
    part: str  # A | B | C
    version: str
    filename: str
    url: str
    sha256: str
    size_mb: int
    license_name: str
    commercial_ok: bool
    license_note: str
    scale: int = 1


# Pinned model catalog stored in `/models/` on first explicit user download.
# Verified checksums protect against corrupt/tampered downloads.
MODEL_REGISTRY: dict[str, ModelSpec] = {
    "realesrgan_x2plus": ModelSpec(
        id="realesrgan_x2plus",
        name="Real-ESRGAN x2plus (Light)",
        category="upscale",
        part="A",
        version="v0.2.1",
        filename="realesrgan-x2plus.onnx",
        url="https://huggingface.co/tamnvcc/RealESRGAN-onnx/resolve/main/onnx/RealESRGAN_x2plus.fp16.onnx",
        sha256="0b1770bcb31b3a9021d4251b538da4eb47c84f42706504d44a76d17e8c267606",
        size_mb=32,
        license_name="BSD-3-Clause",
        commercial_ok=True,
        license_note="Permissive open-source BSD-3-Clause license; commercial and personal use permitted.",
        scale=2,
    ),
    "realesrgan_x4plus": ModelSpec(
        id="realesrgan_x4plus",
        name="Real-ESRGAN x4plus (HD)",
        category="upscale",
        part="A",
        version="v0.2.5",
        filename="realesrgan-x4plus.onnx",
        url="https://huggingface.co/Meeperomi/RealESRGAN_x4-onnx/resolve/main/RealESRGAN_x4.onnx",
        sha256="4139cc1585d04851ccd41570b0f76e775c96e064ca292d5372b6031704dda0d3",
        size_mb=66,
        license_name="BSD-3-Clause",
        commercial_ok=True,
        license_note="Permissive open-source BSD-3-Clause license; commercial and personal use permitted.",
        scale=4,
    ),
    "rembg_isnet": ModelSpec(
        id="rembg_isnet",
        name="ISNet General Use (Background)",
        category="background",
        part="A",
        version="v1.0",
        filename="isnet-general-use.onnx",
        url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
        sha256="60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
        size_mb=176,
        license_name="Apache-2.0",
        commercial_ok=True,
        license_note="Apache 2.0 license (DIS / rembg); commercial and personal use permitted.",
    ),
    "birefnet_general": ModelSpec(
        id="birefnet_general",
        name="BiRefNet General Lite (Fine Hair)",
        category="background",
        part="A",
        version="v1.0",
        filename="birefnet-general-lite.onnx",
        url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        sha256="5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
        size_mb=224,
        license_name="MIT",
        commercial_ok=True,
        license_note="MIT license (ZhengPeng7/BiRefNet); commercial and personal use permitted.",
    ),
    "lama_inpaint": ModelSpec(
        id="lama_inpaint",
        name="LaMa Inpainting (Magic Eraser)",
        category="inpaint",
        part="A",
        version="v1.0",
        filename="lama_fp32.onnx",
        url="https://huggingface.co/chaitanyamogal/lama_fp32.onnx/resolve/main/lama_fp32.onnx",
        sha256="1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
        size_mb=198,
        license_name="Apache-2.0",
        commercial_ok=True,
        license_note="Apache 2.0 license (Samsung LaMa); commercial and personal use permitted.",
    ),
    # Listed cleanly in catalog & LICENSES-MODELS.md (activated in Parts B & C)
    "gfpgan_v1_4": ModelSpec(
        id="gfpgan_v1_4",
        name="GFPGAN v1.4 (Face Restore)",
        category="face",
        part="B",
        version="v1.4",
        filename="GFPGANv1.4.onnx",
        url="https://huggingface.co/Meeperomi/GFPGANv1.4-onnx/resolve/main/GFPGANv1.4.onnx",
        sha256="cd7311b8d9e13cdb1e208b12363182da58c7bf45e26d1aa67bbeac4751aae92e",
        size_mb=325,
        license_name="Apache-2.0",
        commercial_ok=True,
        license_note="Apache 2.0 license (TencentARC GFPGAN v1.4); unlocked in Part B.",
    ),
    "codeformer": ModelSpec(
        id="codeformer",
        name="CodeFormer (Face Fidelity Restore)",
        category="face",
        part="B",
        version="v0.1.0",
        filename="codeformer.onnx",
        url="https://huggingface.co/bluefoxcreation/Codeformer-ONNX/resolve/main/codeformer.onnx",
        sha256="91e7e881c5001fea4a535e8f96eaeaa672d30c963a678a3e27f0429a6620f57a",
        size_mb=359,
        license_name="S-Lab License 1.0 (Non-Commercial)",
        commercial_ok=False,
        license_note="NON-COMMERCIAL ONLY (S-Lab License 1.0): Personal, academic, or non-commercial evaluation use only.",
    ),
    "ddcolor": ModelSpec(
        id="ddcolor",
        name="DDColor (B&W Colorize)",
        category="colorize",
        part="C",
        version="v1.0",
        filename="ddcolor_modelscope.onnx",
        url="https://huggingface.co/ipsilondev/ddcolor-onnx/resolve/main/ddcolor_paper_tiny.onnx",
        sha256="324c626acebe624c3f10fcdf1ca85f3c1ba9e896f1457b2ad5072237e34b5c87",
        size_mb=116,
        license_name="Apache-2.0",
        commercial_ok=True,
        license_note="Apache 2.0 license (piddnad/DDColor); unlocked in Part C.",
    ),
}


def detect_hardware() -> dict[str, Any]:
    """Detect best available local compute backend (CUDA, Apple MPS, CoreML, ONNX CPU, ncnn)."""
    device = "cpu"
    device_label = "CPU"
    torch_device: str | None = None
    ort_providers: list[str] = []

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            device = "cuda"
            torch_device = "cuda"
            device_label = f"CUDA GPU ({torch.cuda.get_device_name(0)})"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
            torch_device = "mps"
            device_label = "Apple Silicon (MPS)"
        else:
            torch_device = "cpu"
    except Exception:
        torch_device = None

    try:
        import onnxruntime as ort  # type: ignore

        ort_providers = list(ort.get_available_providers())
        if device == "cpu":
            if "CUDAExecutionProvider" in ort_providers:
                device = "cuda"
                device_label = "CUDA GPU (ONNX Runtime)"
            elif "CoreMLExecutionProvider" in ort_providers:
                device = "coreml"
                device_label = "Apple Silicon (CoreML / ONNX)"
            else:
                device_label = "CPU (ONNX Runtime / OpenCV)"
    except Exception:
        ort_providers = []
        if device == "cpu":
            device_label = "CPU (OpenCV / Pillow)"

    ncnn_bin = shutil.which("realesrgan-ncnn-vulkan")
    return {
        "device": device,
        "device_label": device_label,
        "torch_device": torch_device,
        "onnx_providers": ort_providers,
        "ncnn_binary": ncnn_bin,
        "cpu_count": os.cpu_count() or 2,
    }


def verify_file_sha256(path: Path, expected_sha256: str) -> str:
    """Compute SHA-256 checksum cleanly in 1 MB chunks and verify match."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    actual = h.hexdigest().lower()
    if actual != expected_sha256.lower():
        raise ModelChecksumError(path.name, expected_sha256.lower(), actual)
    return actual


class ModelManager:
    """Manages pinned local weights under `/models`, checksum-verified downloads, and lazy session lifecycle."""

    def __init__(self, models_dir: Path, *, idle_unload_seconds: int = 180) -> None:
        self.models_dir = Path(models_dir)
        self.idle_unload_seconds = max(10, int(idle_unload_seconds))
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[Any, float]] = {}  # model_id -> (session, last_used_ts)
        self._downloads: dict[str, dict[str, Any]] = {}

    def get_spec(self, model_id: str) -> ModelSpec:
        spec = MODEL_REGISTRY.get(model_id)
        if spec is None:
            raise PhotoStudioError(
                f"Unknown Photo Studio model '{model_id}'.",
                code="UNKNOWN_MODEL",
                status_code=400,
            )
        return spec

    def model_path(self, model_id: str) -> Path:
        spec = self.get_spec(model_id)
        resolved_root = self.models_dir.resolve()
        candidate = (resolved_root / spec.filename).resolve()
        candidate.relative_to(resolved_root)
        return candidate

    @staticmethod
    def _is_valid_onnx_file(path: Path) -> bool:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        if path.suffix.lower() == ".onnx":
            try:
                with path.open("rb") as fh:
                    if fh.read(4) == b"PK\x03\x04":
                        # PyTorch .pth/.pt ZIP checkpoint saved with .onnx suffix
                        return False
            except OSError:
                return False
        return True

    def is_downloaded(self, model_id: str) -> bool:
        p = self.model_path(model_id)
        return self._is_valid_onnx_file(p)

    def list_models(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with self._lock:
            dl_copy = {k: dict(v) for k, v in self._downloads.items()}
            loaded_ids = set(self._sessions.keys())

        for spec in MODEL_REGISTRY.values():
            p = self.models_dir / spec.filename
            downloaded = self._is_valid_onnx_file(p)
            item = asdict(spec)
            item.update(
                {
                    "downloaded": downloaded,
                    "disk_bytes": p.stat().st_size if downloaded else 0,
                    "loaded_in_memory": spec.id in loaded_ids,
                    "download_status": dl_copy.get(
                        spec.id,
                        {"status": "downloaded" if downloaded else "not_downloaded", "percent": 100 if downloaded else 0},
                    ),
                }
            )
            out.append(item)
        return out

    def loaded_model_ids(self) -> list[str]:
        with self._lock:
            return list(self._sessions.keys())

    def get_download_status(self, model_id: str) -> dict[str, Any]:
        spec = self.get_spec(model_id)
        with self._lock:
            state = dict(self._downloads.get(spec.id) or {})
        if state:
            return state
        downloaded = self.is_downloaded(spec.id)
        return {
            "model_id": spec.id,
            "status": "downloaded" if downloaded else "not_downloaded",
            "downloaded_bytes": (self.models_dir / spec.filename).stat().st_size if downloaded else 0,
            "total_bytes": spec.size_mb * 1024 * 1024,
            "percent": 100 if downloaded else 0,
            "error": None,
        }

    def download_model(
        self,
        model_id: str,
        *,
        stream_fetcher: Callable[[ModelSpec], Iterable[bytes]] | None = None,
        expected_sha256_override: str | None = None,
    ) -> dict[str, Any]:
        """Download model to `.part`, verify pinned SHA-256, and atomically store in `/models/`."""
        spec = self.get_spec(model_id)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        dest = self.model_path(spec.id)
        part_path = self.models_dir / f".{spec.filename}.part"
        expected_sha = expected_sha256_override or spec.sha256

        with self._lock:
            self._downloads[spec.id] = {
                "model_id": spec.id,
                "status": "downloading",
                "downloaded_bytes": 0,
                "total_bytes": spec.size_mb * 1024 * 1024,
                "percent": 0,
                "error": None,
            }

        try:
            downloaded_bytes = 0
            if stream_fetcher is not None:
                with part_path.open("wb") as fh:
                    for chunk in stream_fetcher(spec):
                        fh.write(chunk)
                        downloaded_bytes += len(chunk)
                        with self._lock:
                            tot = max(downloaded_bytes, spec.size_mb * 1024 * 1024)
                            self._downloads[spec.id].update(
                                {
                                    "downloaded_bytes": downloaded_bytes,
                                    "percent": min(99, int((downloaded_bytes / max(1, tot)) * 100)),
                                }
                            )
            else:
                dl_timeout = httpx.Timeout(connect=30.0, read=300.0, write=30.0, pool=30.0)
                with httpx.stream("GET", spec.url, follow_redirects=True, timeout=dl_timeout) as resp:
                    resp.raise_for_status()
                    hdr_len = int(resp.headers.get("content-length") or (spec.size_mb * 1024 * 1024))
                    with self._lock:
                        self._downloads[spec.id]["total_bytes"] = hdr_len
                    with part_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                            fh.write(chunk)
                            downloaded_bytes += len(chunk)
                            with self._lock:
                                self._downloads[spec.id].update(
                                    {
                                        "downloaded_bytes": downloaded_bytes,
                                        "percent": min(99, int((downloaded_bytes / max(1, hdr_len)) * 100)),
                                    }
                                )

            verify_file_sha256(part_path, expected_sha)
            os.replace(part_path, dest)
            with self._lock:
                self._downloads[spec.id] = {
                    "model_id": spec.id,
                    "status": "downloaded",
                    "downloaded_bytes": downloaded_bytes,
                    "total_bytes": downloaded_bytes,
                    "percent": 100,
                    "error": None,
                }
            logger.info("Downloaded Photo Studio model %s (%d bytes).", spec.id, downloaded_bytes)
            return self.get_download_status(spec.id)
        except ModelChecksumError as exc:
            part_path.unlink(missing_ok=True)
            with self._lock:
                self._downloads[spec.id] = {
                    "model_id": spec.id,
                    "status": "error",
                    "downloaded_bytes": 0,
                    "total_bytes": spec.size_mb * 1024 * 1024,
                    "percent": 0,
                    "error": exc.message,
                }
            raise
        except Exception as exc:
            part_path.unlink(missing_ok=True)
            msg = f"Failed to download model '{spec.name}': {exc}"
            with self._lock:
                self._downloads[spec.id] = {
                    "model_id": spec.id,
                    "status": "error",
                    "downloaded_bytes": 0,
                    "total_bytes": spec.size_mb * 1024 * 1024,
                    "percent": 0,
                    "error": msg,
                }
            raise PhotoStudioError(msg, code="MODEL_DOWNLOAD_FAILED", status_code=502) from exc

    def start_download_async(self, model_id: str) -> dict[str, Any]:
        spec = self.get_spec(model_id)
        cur = self.get_download_status(spec.id)
        if cur.get("status") == "downloading":
            return cur
        if self.is_downloaded(spec.id):
            return cur

        def _bg() -> None:
            try:
                self.download_model(spec.id)
            except Exception:
                pass

        threading.Thread(target=_bg, daemon=True).start()
        return self.get_download_status(spec.id)

    def get_onnx_session(self, model_id: str, *, force_cpu: bool = False) -> Any:
        """Lazy-load an ONNX Runtime session from `/models/`, auto-cleaning idle sessions."""
        spec = self.get_spec(model_id)
        if not self.is_downloaded(spec.id):
            raise ModelNotDownloadedError(spec)

        self.cleanup_idle()
        cache_key = f"{spec.id}:{'cpu' if force_cpu else 'auto'}"
        with self._lock:
            existing = self._sessions.get(cache_key)
            if existing is not None:
                sess, _ = existing
                self._sessions[cache_key] = (sess, time.time())
                return sess

        import onnxruntime as ort  # type: ignore

        avail = ort.get_available_providers()
        if force_cpu:
            providers = ["CPUExecutionProvider"]
        else:
            providers = [
                p
                for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider")
                if p in avail
            ] or ["CPUExecutionProvider"]

        try:
            sess = ort.InferenceSession(str(self.model_path(spec.id)), providers=providers)
        except Exception as exc:
            raise PhotoStudioError(
                f"Model '{spec.name}' failed to load as ONNX ({exc}). Please re-download it in Hardware & Models.",
                code="MODEL_INVALID_FORMAT",
                status_code=422,
            ) from exc
        with self._lock:
            self._sessions[cache_key] = (sess, time.time())
        return sess

    def cleanup_idle(self) -> int:
        """Unload model sessions that have been idle longer than `idle_unload_seconds`."""
        now = time.time()
        removed = 0
        with self._lock:
            stale = [k for k, (_, ts) in self._sessions.items() if (now - ts) > self.idle_unload_seconds]
            for k in stale:
                self._sessions.pop(k, None)
                removed += 1
        if removed:
            gc.collect()
        return removed

    def free_memory(self) -> dict[str, Any]:
        """Explicitly unload all cached model sessions and reclaim accelerator/RAM caches."""
        with self._lock:
            count = len(self._sessions)
            self._sessions.clear()
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass
        logger.info("Freed %d Photo Studio loaded model session(s).", count)
        return {"unloaded_sessions": count, "loaded_models": []}
