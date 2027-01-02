"""Tests for multi-frame fusion, cosmetic optical metrics, and photometric stereo normals."""

from __future__ import annotations

import numpy as np
import pytest

from loupe_core.fusion import (
    DEFAULT_PS_LIGHT_VECTORS,
    compute_photometric_stereo_normals,
    fuse_frames,
    linear_rgb_to_srgb_uint8,
)
from loupe_core.pipeline import FrameReconstruction


def _make_rec(h: int, w: int, r: float, g: float, b: float, ir: float) -> FrameReconstruction:
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[:, :, 0] = r
    rgb[:, :, 1] = g
    rgb[:, :, 2] = b
    ir_arr = np.full((h, w), ir, dtype=np.float32)
    rgbir = np.concatenate([rgb, ir_arr[:, :, None]], axis=2)
    return FrameReconstruction(rgb_linear=rgb, ir_linear=ir_arr, rgbir_demosaiced=rgbir)


def test_photometric_stereo_recovers_tilted_normal() -> None:
    h, w = 16, 16
    n_true = np.array([0.25, -0.3, np.sqrt(1.0 - 0.25**2 - 0.3**2)], dtype=np.float32)
    albedo_true = 420.0
    dirs = ["north", "east", "south", "west"]
    ps_frames = {}
    for idx, d in enumerate(dirs):
        intensity = float(albedo_true * np.dot(DEFAULT_PS_LIGHT_VECTORS[idx], n_true))
        ps_frames[d] = np.full((h, w), intensity, dtype=np.float32)

    res = compute_photometric_stereo_normals(ps_frames, DEFAULT_PS_LIGHT_VECTORS)
    assert res.normals.shape == (h, w, 3)
    np.testing.assert_allclose(res.normals[8, 8], n_true, atol=1e-4)
    assert res.albedo[8, 8] == pytest.approx(albedo_true, rel=1e-4)
    assert res.roughness_index == pytest.approx(np.hypot(0.25, -0.3), rel=1e-4)


def test_fuse_frames_computes_metrics_and_previews() -> None:
    frames = {
        "frames/frame_00_dark.raw10": _make_rec(16, 16, 2, 2, 2, 2),
        "frames/frame_01_xpol_white.raw10": _make_rec(16, 16, 400, 300, 200, 150),
        "frames/frame_02_ppol_white.raw10": _make_rec(16, 16, 500, 400, 300, 160),
        "frames/frame_03_405nm.raw10": _make_rec(16, 16, 80, 120, 180, 20),
        "frames/frame_07_850nm.raw10": _make_rec(16, 16, 30, 30, 30, 600),
        "frames/frame_08a_ps_north.raw10": _make_rec(16, 16, 300, 300, 300, 20),
        "frames/frame_08b_ps_east.raw10": _make_rec(16, 16, 320, 320, 320, 20),
        "frames/frame_08c_ps_south.raw10": _make_rec(16, 16, 280, 280, 280, 20),
        "frames/frame_08d_ps_west.raw10": _make_rec(16, 16, 290, 290, 290, 20),
    }
    res = fuse_frames(frames)
    assert res.metrics["frame_count"] == 9
    assert res.metrics["specular_mean"] == pytest.approx(100.0 / 1023.0, rel=1e-4)
    assert res.metrics["melanin_index"] > 0
    assert res.metrics["erythema_index"] > 0
    assert res.metrics["nir_mean"] == pytest.approx(600.0 / 1023.0, rel=1e-4)
    assert res.metrics["fluorescence_405nm_mean"] > 0
    assert "normal_map" in res.previews
    assert set(res.previews.keys()) >= {
        "xpol_rgb",
        "ppol_rgb",
        "specular",
        "nir",
        "fluorescence_405nm",
        "normal_map",
    }


def test_linear_rgb_to_srgb_uint8_bounds() -> None:
    lin = np.array([[[0.0, 511.5, 1023.0]]], dtype=np.float32)
    srgb = linear_rgb_to_srgb_uint8(lin)
    assert srgb.dtype == np.uint8
    assert srgb[0, 0, 0] == 0
    assert 180 <= srgb[0, 0, 1] <= 195  # 0.5 linear -> ~188 sRGB
    assert srgb[0, 0, 2] == 255


def test_fuse_frames_12_frame_firmware_recipe() -> None:
    h, w = 64, 64
    frames = {
        "frames/00_DARK_REF.raw10": _make_rec(h, w, 64, 64, 64, 64),
        "frames/01_WHITE_N.raw10": _make_rec(h, w, 520, 500, 480, 120),
        "frames/02_WHITE_E.raw10": _make_rec(h, w, 540, 520, 490, 120),
        "frames/03_WHITE_S.raw10": _make_rec(h, w, 500, 480, 460, 120),
        "frames/04_WHITE_W.raw10": _make_rec(h, w, 510, 490, 470, 120),
        "frames/05_CROSS_POL.raw10": _make_rec(h, w, 460, 380, 310, 180),
        "frames/06_UV_405NM.raw10": _make_rec(h, w, 240, 150, 90, 70),
        "frames/07_BLUE_450NM.raw10": _make_rec(h, w, 120, 150, 320, 70),
        "frames/08_GREEN_525NM.raw10": _make_rec(h, w, 120, 420, 130, 70),
        "frames/09_DEEP_RED_660NM.raw10": _make_rec(h, w, 560, 110, 100, 90),
        "frames/10_NIR_850NM.raw10": _make_rec(h, w, 110, 110, 110, 720),
        "frames/11_AMBER_590NM.raw10": _make_rec(h, w, 490, 430, 100, 70),
    }
    res = fuse_frames(frames, telemetry={"tof_distance_mm": 38.0, "hydration_pf": 14.5})
    assert res.metrics["frame_count"] == 12
    assert res.metrics["dark_seal_ok"] is True
    assert "mexameter_melanin_index" in res.metrics
    assert "superficial_pigment_ratio" in res.metrics
    assert "ita_angle_deg" in res.metrics
    assert "tone_uniformity" in res.metrics
    assert "hb_oxy_index" in res.metrics
    assert "hb_deoxy_index" in res.metrics
    assert "narrowband_erythema_index" in res.metrics
    assert "porphyrin_area_pct" in res.metrics
    assert "roughness_ra_um" in res.metrics
    assert "roughness_rq_um" in res.metrics
    assert "pore_area_pct" in res.metrics
    assert res.metrics["blanching_warning"] is True
    assert "hydration_index" in res.metrics
    assert set(res.previews.keys()) >= {
        "xpol_rgb",
        "ppol_rgb",
        "specular",
        "nir",
        "fluorescence_405nm",
        "normal_map",
        "melanin_map",
        "erythema_map",
        "relief_map",
    }
