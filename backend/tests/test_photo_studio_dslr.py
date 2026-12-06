"""Unit and API tests for Photo Studio DSLR Look preset chain and pure sub-steps."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from config import Settings
from main import create_app
from services.image_ops import compute_ssim_psnr
from services.photo.dslr import (
    DSLR_UPSCALE_EXPORT_NOTE,
    LIMITED_SKY_NOTICE,
    SKY_REPLACED_NOTE,
    apply_detail_texture_enhance,
    apply_dslr_bokeh,
    apply_dslr_dehaze,
    apply_dslr_denoise,
    apply_dslr_grade_vignette,
    apply_dslr_local_tone,
    apply_dslr_look_chain,
    apply_dslr_micro_contrast,
    apply_dslr_sharpen,
    apply_dslr_white_balance_exposure,
    apply_grain_match,
    apply_nature_vivid,
)
from services.photo.enhance import auto_enhance_chain, estimate_noise_level
from services.photo.models import ModelManager
from services.photo.provider import FakeModelProvider

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "e2e" / "fixtures"


def _make_portrait_fixture_rgb(w: int = 240, h: int = 240) -> np.ndarray:
    """Create a synthetic portrait image with a warm skin-tone face/eyes and textured blue background."""
    rng = np.random.default_rng(42)
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[..., 0] = 70
    bg[..., 1] = 130
    bg[..., 2] = 210
    # Add background texture so blur has measurable effect
    checker = (((np.arange(h)[:, None] // 8) + (np.arange(w)[None, :] // 8)) % 2) * 45
    bg = np.clip(bg.astype(np.int32) + checker[..., None], 0, 255).astype(np.uint8)

    im = Image.fromarray(bg, mode="RGB")
    from PIL import ImageDraw

    draw = ImageDraw.Draw(im)
    # Oval skin-tone head & shoulders
    draw.ellipse([72, 42, 168, 162], fill=(215, 168, 138), outline=(120, 85, 65), width=2)
    draw.ellipse([50, 158, 190, 238], fill=(60, 95, 150))
    # Paired dark eyes + mouth so oval detector locates face cleanly
    draw.ellipse([96, 86, 110, 98], fill=(30, 24, 22))
    draw.ellipse([130, 86, 144, 98], fill=(30, 24, 22))
    draw.arc([104, 118, 136, 138], start=10, end=170, fill=(140, 60, 60), width=3)
    arr = np.array(im, dtype=np.uint8)
    # Mild sensor noise
    arr = np.clip(arr.astype(np.int32) + rng.integers(-3, 4, size=arr.shape), 0, 255).astype(np.uint8)
    return arr


def _make_landscape_fixture_rgb(w: int = 240, h: int = 180) -> np.ndarray:
    """Create a synthetic landscape gradient image with zero faces/subjects."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.clip(50 + (yy / h) * 120, 0, 255)
    g = np.clip(110 + (xx / w) * 80, 0, 255)
    b = np.clip(190 - (yy / h) * 90, 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def test_dslr_white_balance_skin_safe_and_other_pure_steps(tmp_path: Path) -> None:
    # 1. White balance shifts non-skin cast while keeping skin-tone pixel within a small delta
    h, w = 120, 120
    rgb = np.full((h, w, 3), [130, 165, 220], dtype=np.uint8)  # strong cool blue cast
    skin_patch = np.array([216, 168, 138], dtype=np.uint8)
    rgb[40:80, 40:80] = skin_patch
    skin_mask = np.zeros((h, w), dtype=np.float32)
    skin_mask[40:80, 40:80] = 1.0

    wb_out = apply_dslr_white_balance_exposure(rgb, wb_strength=0.8, exposure_strength=0.0, skin_mask=skin_mask)
    bg_delta = float(np.abs(wb_out[10, 10].astype(np.float32) - rgb[10, 10].astype(np.float32)).mean())
    skin_delta = float(np.abs(wb_out[60, 60].astype(np.float32) - skin_patch.astype(np.float32)).mean())
    assert bg_delta > 8.0
    assert skin_delta < 4.5

    # 2. Bokeh changes only pixels outside the subject mask
    portrait = _make_portrait_fixture_rgb()
    subj_mask = np.zeros(portrait.shape[:2], dtype=np.float32)
    subj_mask[50:170, 75:165] = 1.0
    bokeh_out = apply_dslr_bokeh(portrait, subj_mask, blur_radius=18.0, feather=4.0)
    assert np.array_equal(bokeh_out[70:150, 90:150], portrait[70:150, 90:150])
    assert float(np.abs(bokeh_out[5:35, 5:35].astype(np.float32) - portrait[5:35, 5:35].astype(np.float32)).mean()) > 3.0

    # 3. Sharpening never clips/wraps out of [0, 255]
    extreme = portrait.copy()
    extreme[0:20, 0:20] = 255
    extreme[20:40, 0:20] = 0
    sharp = apply_dslr_sharpen(extreme, strength=1.0)
    assert sharp.dtype == np.uint8
    assert int(sharp.min()) >= 0 and int(sharp.max()) <= 255

    # 4. Grain-match adds measurable noise std-dev after upscale vs plain upscale
    provider = FakeModelProvider(ModelManager(tmp_path / "models"))
    plain_up = cv2.resize(portrait, (portrait.shape[1] * 2, portrait.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    grain_up = apply_grain_match(plain_up, grain_match=0.5)
    diff_std = float(np.std(grain_up.astype(np.float32) - plain_up.astype(np.float32)))
    assert diff_std > 2.0

    # 5. Local tone, micro-contrast, denoise, and grade/vignette run cleanly
    assert apply_dslr_local_tone(portrait, strength=0.4).shape == portrait.shape
    assert apply_dslr_micro_contrast(portrait, strength=0.4).shape == portrait.shape
    assert apply_dslr_denoise(portrait, strength=0.3).shape == portrait.shape
    assert apply_dslr_grade_vignette(portrait, grade_preset="warm", grade_opacity=0.4, vignette_strength=0.3).shape == portrait.shape

    # 6. Natural DSLR at strength 0 is visually closer to original (SSIM > 0.95) than Portrait DSLR at full strength
    im_port = Image.fromarray(portrait, mode="RGB")
    nat_zero, _ = apply_dslr_look_chain(im_port, provider, preset="natural", strength=0.0)
    port_full, port_meta = apply_dslr_look_chain(im_port, provider, preset="portrait", strength=1.0)
    ssim_zero, _ = compute_ssim_psnr(im_port, nat_zero)
    ssim_full, _ = compute_ssim_psnr(im_port, port_full)
    assert ssim_zero > 0.95
    assert ssim_zero > ssim_full
    assert port_meta["subject_detected"] is True
    assert port_meta["effective_preset"] == "portrait"


def test_dslr_portrait_falls_back_to_landscape_without_subject_and_api_upscale_note(tmp_path: Path) -> None:
    provider = FakeModelProvider(ModelManager(tmp_path / "models"))
    land_rgb = _make_landscape_fixture_rgb()
    land_im = Image.fromarray(land_rgb, mode="RGB")

    out_im, meta = apply_dslr_look_chain(land_im, provider, preset="portrait", strength=1.0)
    assert meta["subject_detected"] is False
    assert meta["effective_preset"] == "landscape"
    assert "bokeh" not in meta["steps_applied"]
    assert out_im.size == land_im.size

    # API test with FakeModelProvider
    settings = Settings(temp_dir=tmp_path / "store", models_dir=tmp_path / "models", photo_provider="fake")
    app = create_app(custom_settings=settings)
    with TestClient(app) as client:
        buf = io.BytesIO()
        land_im.save(buf, format="JPEG", quality=90)
        up = client.post(
            "/api/photo-studio/upload",
            files={"files": ("landscape.jpg", buf.getvalue(), "image/jpeg")},
        )
        assert up.status_code == 200
        csrf = up.cookies.get("pdf_studio_csrf", "")
        img_id = up.json()["items"][0]["image_id"]

        prev = client.post(
            "/api/photo-studio/preview",
            headers={"X-CSRF-Token": csrf},
            json={"image_id": img_id, "mode": "dslr_look", "dslr_look": {"preset": "portrait", "strength": 0.8}},
        )
        assert prev.status_code == 200
        assert prev.json()["meta"]["effective_preset"] == "landscape"

        applied = client.post(
            "/api/photo-studio/apply",
            headers={"X-CSRF-Token": csrf},
            json={
                "image_id": img_id,
                "mode": "dslr_look",
                "dslr_look": {"preset": "natural", "strength": 1.0, "enable_upscale": True, "grain_match": 0.4},
            },
        )
        assert applied.status_code == 200
        body = applied.json()
        assert body["width"] == land_im.width * 2
        assert body["meta"]["upscale_used"] is True
        assert body["meta"]["export_note"] == DSLR_UPSCALE_EXPORT_NOTE


def _laplacian_var(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def test_dslr_background_mode_sharp_preserves_background_sharpness(tmp_path: Path) -> None:
    provider = FakeModelProvider(ModelManager(tmp_path / "models"))
    # Build a 192x192 image with a textured background grid and a center subject region
    rgb = np.full((192, 192, 3), 140, dtype=np.uint8)
    rgb[::4, :, :] = 95
    rgb[:, ::4, :] = 95
    rgb[56:136, 64:128] = (200, 160, 140)
    im = Image.fromarray(rgb, mode="RGB")

    sharp_im, sharp_meta = apply_dslr_look_chain(
        im,
        provider,
        preset="portrait",
        background_mode="sharp",
        strength=1.0,
        enable_denoise=False,
    )
    blur_im, blur_meta = apply_dslr_look_chain(
        im,
        provider,
        preset="portrait",
        background_mode="portrait_blur",
        bokeh_radius=24,
        strength=1.0,
    )

    sharp_arr = np.asarray(sharp_im, dtype=np.uint8)
    blur_arr = np.asarray(blur_im, dtype=np.uint8)
    # Compare background corner patch (0:48, 0:48)
    in_var = _laplacian_var(rgb[:48, :48])
    sharp_var = _laplacian_var(sharp_arr[:48, :48])
    blur_var = _laplacian_var(blur_arr[:48, :48])

    assert sharp_meta["background_mode"] == "sharp"
    assert "bokeh" not in sharp_meta["steps_applied"]
    assert blur_meta["background_mode"] == "portrait_blur"
    assert sharp_var >= in_var * 0.8
    assert sharp_var > blur_var * 2.0


def test_detail_texture_enhance_natural_plus_increases_texture_not_flat() -> None:
    rgb = np.full((160, 160, 3), 128, dtype=np.uint8)
    # Top half: flat color; bottom half: synthetic leaf/grid texture
    for y in range(80, 160):
        for x in range(160):
            val = 128 + int(28 * np.sin(x * 0.55) * np.cos(y * 0.55))
            rgb[y, x] = (val - 10, min(255, val + 15), val - 20)

    out_low, _ = apply_detail_texture_enhance(rgb, strength=0.30, preset="natural", pre_denoise=False)
    out_high, _ = apply_detail_texture_enhance(rgb, strength=0.85, preset="crisp", pre_denoise=False)

    tex_in = _laplacian_var(rgb[84:156, 4:156])
    tex_low = _laplacian_var(out_low[84:156, 4:156])
    tex_high = _laplacian_var(out_high[84:156, 4:156])
    assert tex_high > tex_low > tex_in

    # Flat region remains near-zero change
    flat_diff = float(np.max(np.abs(out_high[:70, :70].astype(np.int16) - rgb[:70, :70].astype(np.int16))))
    assert flat_diff <= 1.0


def test_detail_texture_enhance_excludes_face_mask_at_crisp() -> None:
    rng = np.random.default_rng(7)
    rgb = np.clip(120 + rng.integers(-20, 21, size=(128, 128, 3)), 0, 255).astype(np.uint8)
    face_mask = np.zeros((128, 128), dtype=np.uint8)
    face_mask[32:96, 32:96] = 255

    out, _ = apply_detail_texture_enhance(rgb, strength=1.0, preset="crisp", face_mask=face_mask, pre_denoise=True)
    # Inside face mask must be strictly unchanged
    assert np.array_equal(out[32:96, 32:96], rgb[32:96, 32:96])


def test_detail_texture_enhance_halo_guard_vs_plain_unsharp() -> None:
    # Hard synthetic step edge: 40 on left, 220 on right
    rgb = np.full((96, 96, 3), 40, dtype=np.uint8)
    rgb[:, 48:] = 220

    # Plain unsharp mask
    blur = cv2.GaussianBlur(rgb, (0, 0), 2.0)
    plain_usm = np.clip(rgb.astype(np.float32) + 1.5 * (rgb.astype(np.float32) - blur.astype(np.float32)), 0, 255).astype(np.uint8)

    guarded, _ = apply_detail_texture_enhance(rgb, strength=0.85, preset="crisp", pre_denoise=False)

    # Check pixels adjacent to the step edge (columns 45..47 and 48..50)
    # Plain USM overshoots below 40 on left and above 220 on right
    assert int(plain_usm[:, 47, 0].min()) < 35
    assert int(plain_usm[:, 48, 0].max()) > 225
    assert int(guarded[:, 47, 0].min()) >= 38
    assert int(guarded[:, 48, 0].max()) <= 222


def test_detail_texture_enhance_noise_before_detail_order() -> None:
    rng = np.random.default_rng(123)
    base = np.full((128, 128, 3), 130, dtype=np.float32)
    noisy = np.clip(base + rng.normal(0, 8.0, size=(128, 128, 3)), 0, 255).astype(np.uint8)

    out, _ = apply_detail_texture_enhance(noisy, strength=0.85, preset="crisp", pre_denoise=True)
    in_std = float(np.std(noisy.astype(np.float32)))
    out_std = float(np.std(out.astype(np.float32)))
    assert out_std <= in_std


def test_strong_denoise_auto_enhance_pipeline_and_source_quality(tmp_path: Path) -> None:
    provider = FakeModelProvider(ModelManager(tmp_path / "models"))
    rng = np.random.default_rng(2026)
    base = np.full((160, 160, 3), 70, dtype=np.float32)  # low-light background
    base[40:120, 40:120] = (140, 115, 100)
    noisy = np.clip(base + rng.normal(0, 14.0, size=(160, 160, 3)), 0, 255).astype(np.uint8)
    noisy_im = Image.fromarray(noisy, mode="RGB")

    in_stats = estimate_noise_level(noisy)
    assert in_stats["is_noisy"] is True

    # Run Auto Enhance with auto source quality
    auto_out, auto_meta = auto_enhance_chain(
        noisy_im,
        provider,
        source_quality="auto",
        enable_denoise=True,
        enable_face_restore=False,
        enable_tone=False,
        enable_sharpen=True,
    )
    out_stats = estimate_noise_level(np.asarray(auto_out, dtype=np.uint8))
    assert out_stats["noise_energy"] < in_stats["noise_energy"]
    assert auto_meta["noise_detected"] is True
    assert auto_meta["steps_applied"].index("denoise") < auto_meta["steps_applied"].index("sharpen")

    # Low-quality preset ("very_noisy" / "low_light") must leave measurably less residual grain than "clean"
    clean_out, _ = auto_enhance_chain(
        noisy_im,
        provider,
        source_quality="clean",
        enable_denoise=True,
        enable_face_restore=False,
        enable_tone=False,
        enable_sharpen=False,
    )
    low_q_out, _ = auto_enhance_chain(
        noisy_im,
        provider,
        source_quality="very_noisy",
        enable_denoise=True,
        enable_face_restore=False,
        enable_tone=False,
        enable_sharpen=False,
    )
    clean_res = estimate_noise_level(np.asarray(clean_out, dtype=np.uint8))["noise_energy"]
    low_q_res = estimate_noise_level(np.asarray(low_q_out, dtype=np.uint8))["noise_energy"]
    assert low_q_res < clean_res


def test_nature_vivid_foliage_sky_skin_protection_and_caps() -> None:
    # Build fixture with foliage (green), sky (blue), and skin-tone patch
    rgb = np.zeros((150, 150, 3), dtype=np.uint8)
    rgb[:50, :] = (110, 165, 220)   # sky blue
    rgb[50:110, :] = (85, 145, 70)  # foliage green
    rgb[110:, :] = (210, 160, 130)  # skin tone patch

    # Strength 0% returns exact unchanged image
    out_zero = apply_nature_vivid(rgb, strength=0.0, protect_skin=True)
    assert np.array_equal(out_zero, rgb)

    # Strength 40% (default) boosts green & sky gently while protecting skin
    out_40 = apply_nature_vivid(rgb, strength=0.40, protect_skin=True)
    hsv_in = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv_40 = cv2.cvtColor(out_40, cv2.COLOR_RGB2HSV).astype(np.float32)

    green_sat_in = float(np.mean(hsv_in[55:105, :, 1]))
    green_sat_40 = float(np.mean(hsv_40[55:105, :, 1]))
    sky_sat_in = float(np.mean(hsv_in[:45, :, 1]))
    sky_sat_40 = float(np.mean(hsv_40[:45, :, 1]))

    green_gain = green_sat_40 - green_sat_in
    sky_gain = sky_sat_40 - sky_sat_in
    assert green_gain > 5.0
    assert 0.5 < sky_gain < green_gain  # sky gets a smaller separate boost

    skin_delta = float(np.max(np.abs(out_40[115:, :].astype(np.int16) - rgb[115:, :].astype(np.int16))))
    assert skin_delta <= 2.0

    # Strength 100% does not clip green channel saturation to pure 255 neon
    out_100 = apply_nature_vivid(rgb, strength=1.0, protect_skin=True)
    hsv_100 = cv2.cvtColor(out_100, cv2.COLOR_RGB2HSV)
    assert int(np.max(hsv_100[55:105, :, 1])) <= 225


def test_dehaze_increases_contrast_and_honest_flat_sky_notice() -> None:
    # Synthetic hazy fixture with a flat-white overcast sky on top and hazy landscape below
    hazy = np.zeros((160, 160, 3), dtype=np.uint8)
    hazy[:60, :] = (232, 232, 232)  # near-zero color variance flat-white sky
    # Hazy low-contrast ground (blend toward atmospheric veil 220)
    for y in range(60, 160):
        for x in range(160):
            base_g = 90 + int(30 * np.sin(x * 0.25))
            hazy[y, x] = (
                int(0.45 * (base_g - 20) + 0.55 * 220),
                int(0.45 * base_g + 0.55 * 220),
                int(0.45 * (base_g - 30) + 0.55 * 220),
            )

    out, meta = apply_dslr_dehaze(hazy, strength=0.75)
    assert meta["limited_sky_detail"] is True
    assert meta["sky_notice"] == LIMITED_SKY_NOTICE

    # Ground local contrast / std increases measurably
    in_ground_std = float(np.std(hazy[70:, :].astype(np.float32)))
    out_ground_std = float(np.std(out[70:, :].astype(np.float32)))
    assert out_ground_std > in_ground_std * 1.25

    # Flat-white sky remains neutral (no artificial blue injected)
    sky_b_minus_r = float(np.mean(out[:50, :, 2].astype(np.float32) - out[:50, :, 0].astype(np.float32)))
    assert abs(sky_b_minus_r) < 6.0


def test_sky_replacement_marker_confirmation_and_zoom_safe_export(tmp_path: Path) -> None:
    settings = Settings(temp_dir=tmp_path / "store", models_dir=tmp_path / "models", photo_provider="fake")
    app = create_app(custom_settings=settings)
    with TestClient(app) as client:
        # Create an outdoor fixture with flat overcast sky + green ground
        rgb = np.zeros((160, 160, 3), dtype=np.uint8)
        rgb[:70, :] = (230, 230, 230)
        rgb[70:, :] = (75, 130, 65)
        im = Image.fromarray(rgb, mode="RGB")
        buf = io.BytesIO()
        im.save(buf, format="PNG")

        up = client.post(
            "/api/photo-studio/upload",
            files={"files": ("outdoor.png", buf.getvalue(), "image/png")},
        )
        assert up.status_code == 200
        csrf = up.cookies.get("pdf_studio_csrf", "")
        img_id = up.json()["items"][0]["image_id"]

        # Must require explicit confirmation before applying sky replace
        unconf = client.post(
            "/api/photo-studio/apply",
            headers={"X-CSRF-Token": csrf},
            json={
                "image_id": img_id,
                "mode": "sky_replace",
                "sky_replace": {"sky_preset": "sunset", "confirmed": False},
            },
        )
        assert unconf.status_code == 400

        # Confirmed sky replacement embeds marker in API meta and PNG file metadata
        conf = client.post(
            "/api/photo-studio/apply",
            headers={"X-CSRF-Token": csrf},
            json={
                "image_id": img_id,
                "mode": "sky_replace",
                "sky_replace": {"sky_preset": "sunset", "confirmed": True},
            },
        )
        assert conf.status_code == 200
        sr_body = conf.json()
        assert sr_body["meta"]["sky_replaced_note"] == SKY_REPLACED_NOTE
        assert sr_body["meta"]["export_note"] == SKY_REPLACED_NOTE

        dl_png = client.get(f"/api/photo-studio/download/{sr_body['image_id']}?format=png")
        assert dl_png.status_code == 200
        with Image.open(io.BytesIO(dl_png.content)) as dl_im:
            assert dl_im.size == (160, 160)
            assert dl_im.info.get("Description") == SKY_REPLACED_NOTE

        # Zoom-safe export: 2x upscaled image downloads at exact 320x320 processed resolution
        up2x = client.post(
            "/api/photo-studio/apply",
            headers={"X-CSRF-Token": csrf},
            json={
                "image_id": img_id,
                "mode": "dslr_look",
                "dslr_look": {"preset": "natural", "strength": 1.0, "enable_upscale": True},
            },
        )
        assert up2x.status_code == 200
        up_body = up2x.json()
        assert up_body["width"] == 320 and up_body["height"] == 320

        dl_up = client.get(f"/api/photo-studio/download/{up_body['image_id']}?format=auto")
        assert dl_up.status_code == 200
        with Image.open(io.BytesIO(dl_up.content)) as dl_up_im:
            assert dl_up_im.size == (320, 320)
