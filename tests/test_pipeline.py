"""Unit tests for the pure-Python/NumPy 4x4 RGB-IR linear reconstruction pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from loupe_core.pipeline import (
    CH_B,
    CH_G,
    CH_IR,
    CH_R,
    PipelineConfig,
    apply_blc,
    apply_bpc,
    apply_ccm,
    apply_lsc,
    build_cfa_map,
    demosaic_rgbir_4x4,
    pack_raw10,
    reconstruct_frame,
    undistort_brown_conrady,
    unpack_raw10,
    upsample_lsc_mesh,
)
from conftest import make_synthetic_rgbir_raw10


def test_raw10_pack_unpack_roundtrip() -> None:
    rng = np.random.default_rng(42)
    img = rng.integers(0, 1024, size=(16, 20), dtype=np.uint16)
    packed = pack_raw10(img)
    assert len(packed) == 16 * 20 * 5 // 4
    unpacked = unpack_raw10(packed, width=20, height=16)
    assert unpacked.dtype == np.uint16
    np.testing.assert_array_equal(unpacked, img)


def test_raw10_unpack_invalid_size() -> None:
    with pytest.raises(ValueError, match="Unexpected RAW10 byte length"):
        unpack_raw10(b"\x00" * 10, width=16, height=16)


def test_apply_blc_per_channel() -> None:
    blc = (40.0, 32.0, 28.0, 48.0)
    packed = make_synthetic_rgbir_raw10(16, 16, 100, 200, 300, 400, blc=(40, 32, 28, 48))
    raw = unpack_raw10(packed, 16, 16)
    corr = apply_blc(raw, blc)
    cfa = build_cfa_map(16, 16)
    np.testing.assert_allclose(corr[cfa == CH_R], 100.0)
    np.testing.assert_allclose(corr[cfa == CH_G], 200.0)
    np.testing.assert_allclose(corr[cfa == CH_B], 300.0)
    np.testing.assert_allclose(corr[cfa == CH_IR], 400.0)


def test_apply_bpc_uses_same_channel_4x4_neighbors() -> None:
    packed = make_synthetic_rgbir_raw10(
        16, 16, r_val=150, g_val=400, b_val=250, ir_val=600, blc=(0, 0, 0, 0),
        bad_pixels={(6, 5): 1023, (5, 4): 0},  # (6,5) is R, (5,4) is IR under VD16GZ CFA
    )
    raw = unpack_raw10(packed, 16, 16).astype(np.float32)
    fixed = apply_bpc(raw, [(6, 5), (5, 4)])
    assert fixed[5, 6] == pytest.approx(150.0)  # R neighbor median
    assert fixed[4, 5] == pytest.approx(600.0)  # IR neighbor median


def test_upsample_lsc_mesh_q1_15_and_apply() -> None:
    # 2x2 Q1.15 mesh: top-left=1.0, top-right=1.5, bottom-left=1.5, bottom-right=2.0
    mesh_q15 = np.array([[32768, 49152], [49152, 65535]], dtype=np.uint16)
    gain = upsample_lsc_mesh(mesh_q15, height=5, width=5)
    assert gain.shape == (5, 5)
    assert gain[0, 0] == pytest.approx(1.0, abs=1e-4)
    assert gain[0, -1] == pytest.approx(1.5, abs=1e-4)
    assert gain[2, 2] == pytest.approx(1.5, abs=1e-3)

    ones = np.ones((5, 5), dtype=np.float32)
    corrected = apply_lsc(ones, mesh_q15)
    np.testing.assert_allclose(corrected, gain)


def test_demosaic_rgbir_4x4_reconstructs_uniform_field() -> None:
    packed = make_synthetic_rgbir_raw10(
        32, 32, r_val=500, g_val=350, b_val=200, ir_val=700, blc=(0, 0, 0, 0)
    )
    raw = unpack_raw10(packed, 32, 32).astype(np.float32)
    rgbir = demosaic_rgbir_4x4(raw)
    assert rgbir.shape == (32, 32, 4)
    np.testing.assert_allclose(rgbir[:, :, CH_R], 500.0, atol=1e-3)
    np.testing.assert_allclose(rgbir[:, :, CH_G], 350.0, atol=1e-3)
    np.testing.assert_allclose(rgbir[:, :, CH_B], 200.0, atol=1e-3)
    np.testing.assert_allclose(rgbir[:, :, CH_IR], 700.0, atol=1e-3)


def test_apply_ccm_removes_ir_crosstalk() -> None:
    rgbir = np.zeros((8, 8, 4), dtype=np.float32)
    rgbir[:, :, CH_R] = 200.0
    rgbir[:, :, CH_G] = 300.0
    rgbir[:, :, CH_B] = 100.0
    rgbir[:, :, CH_IR] = 500.0

    ccm = np.array(
        [
            [1.0, 0.0, 0.0, -0.1],
            [0.0, 1.0, 0.0, -0.1],
            [0.0, 0.0, 1.0, -0.1],
        ],
        dtype=np.float32,
    )
    rgb = apply_ccm(rgbir, ccm)
    assert rgb.shape == (8, 8, 3)
    np.testing.assert_allclose(rgb[:, :, 0], 150.0, atol=1e-4)
    np.testing.assert_allclose(rgb[:, :, 1], 250.0, atol=1e-4)
    np.testing.assert_allclose(rgb[:, :, 2], 50.0, atol=1e-4)


def test_undistort_brown_conrady_identity_and_radial() -> None:
    img = np.arange(32 * 32, dtype=np.float32).reshape((32, 32))
    out_id = undistort_brown_conrady(img, 30.0, 30.0, 16.0, 16.0, (0.0, 0.0, 0.0, 0.0, 0.0))
    np.testing.assert_array_equal(out_id, img)

    # Constant image remains constant in interior under small barrel distortion
    const = np.full((32, 32, 3), 123.0, dtype=np.float32)
    undist = undistort_brown_conrady(const, 40.0, 40.0, 16.0, 16.0, (-0.05, 0.01, 0.0, 0.0, 0.0))
    np.testing.assert_allclose(undist[6:26, 6:26], 123.0, atol=1e-3)


def test_reconstruct_frame_end_to_end() -> None:
    raw = make_synthetic_rgbir_raw10(
        32, 32, r_val=400, g_val=300, b_val=200, ir_val=100, blc=(20, 20, 20, 20),
        bad_pixels={(12, 12): 1023},
    )
    cfg = PipelineConfig(
        width=32,
        height=32,
        blc=(20.0, 20.0, 20.0, 20.0),
        bpc_coords=[(12, 12)],
        lsc_mesh=np.full((4, 4), 32768, dtype=np.uint16),
        fx=40.0,
        fy=40.0,
        cx=16.0,
        cy=16.0,
        dist_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    rec = reconstruct_frame(raw, cfg)
    assert rec.rgb_linear.shape == (32, 32, 3)
    assert rec.ir_linear.shape == (32, 32)
    np.testing.assert_allclose(rec.rgb_linear[:, :, 0], 400.0, atol=1e-2)
    np.testing.assert_allclose(rec.rgb_linear[:, :, 1], 300.0, atol=1e-2)
    np.testing.assert_allclose(rec.rgb_linear[:, :, 2], 200.0, atol=1e-2)
    np.testing.assert_allclose(rec.ir_linear, 100.0, atol=1e-2)
