"""Shared pytest fixtures for synthetic 4x4 RGB-IR RAW10 frames and signed .loupe archives."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519

from loupe_core.archive import build_loupe_archive_bytes, canonical_cert_payload
from loupe_core.fusion import DEFAULT_PS_LIGHT_VECTORS
from loupe_core.lcal import LCALData, lcal_payload_sha256, serialize_lcal
from loupe_core.pipeline import (
    CH_B,
    CH_G,
    CH_IR,
    CH_R,
    build_cfa_map,
    pack_raw10,
)


def make_synthetic_rgbir_raw10(
    width: int,
    height: int,
    r_val: float,
    g_val: float,
    b_val: float,
    ir_val: float,
    blc: tuple[int, int, int, int] = (32, 32, 32, 32),
    bad_pixels: dict[tuple[int, int], int] | None = None,
) -> bytes:
    """Create a synthetic MIPI RAW10 4x4 RGB-IR frame with known channel values + BLC."""
    cfa = build_cfa_map(height, width)
    img = np.zeros((height, width), dtype=np.float32)
    vals = {CH_R: r_val, CH_G: g_val, CH_B: b_val, CH_IR: ir_val}
    for ch, v in vals.items():
        img[cfa == ch] = v + blc[ch]
    if bad_pixels:
        for (x, y), val in bad_pixels.items():
            img[y, x] = val
    return pack_raw10(np.clip(np.round(img), 0, 1023).astype(np.uint16))


@pytest.fixture()
def synthetic_keys() -> dict[str, Any]:
    """Generate fresh Factory CA Ed25519 + Device ECDSA P-256 keypairs."""
    ca_priv = ed25519.Ed25519PrivateKey.generate()
    ca_pub = ca_priv.public_key()
    ca_pub_pem = ca_pub.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    dev_priv = ec.generate_private_key(ec.SECP256R1())
    dev_pub_der = dev_priv.public_key().public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    dev_pub_b64 = base64.b64encode(dev_pub_der).decode("ascii")

    return {
        "ca_priv": ca_priv,
        "ca_pub": ca_pub,
        "ca_pub_pem": ca_pub_pem,
        "dev_priv": dev_priv,
        "dev_pub_b64": dev_pub_b64,
    }


@pytest.fixture()
def synthetic_lcal() -> LCALData:
    """Create a small 64x64 synthetic LCAL v1 calibration object."""
    width, height = 64, 64
    ccm = np.array(
        [
            [1.05, -0.02, -0.01, -0.05],
            [-0.01, 1.02, -0.01, -0.03],
            [-0.01, -0.02, 1.04, -0.02],
        ],
        dtype=np.float32,
    )
    lsc_mesh = np.full((1, 8, 8), 32768, dtype=np.uint16)  # unity 1.0 gain
    return LCALData(
        version=1,
        timestamp=1766484000,
        t_cal=28.5,
        device_id=b"STM32N6UID01",
        blc=(32, 30, 28, 34),
        bpc_coords=[(8, 8), (21, 17)],
        width=width,
        height=height,
        fx=60.0,
        fy=60.0,
        cx=32.0,
        cy=32.0,
        dist_coeffs=(-0.02, 0.005, 0.0, 0.0, 0.0),
        um_per_px=30.0,
        reproj_err_px=0.18,
        ptfe_roi=(2, 2, 8, 8),
        fref_roi=(54, 54, 8, 8),
        f_ref=120.0,
        vl53l4cd_xtalk=1.25,
        fdc1004_c_air=1.1,
        fdc1004_c_ptfe=3.4,
        ccm=ccm,
        l_vec=DEFAULT_PS_LIGHT_VECTORS.copy(),
        lsc_meshes=lsc_mesh,
    )


@pytest.fixture()
def synthetic_loupe_bundle(
    tmp_path: Path,
    synthetic_keys: dict[str, Any],
    synthetic_lcal: LCALData,
) -> dict[str, Any]:
    """Build a complete signed `.loupe` archive with multi-spectral + PS RAW10 frames."""
    w, h = synthetic_lcal.width, synthetic_lcal.height
    blc = synthetic_lcal.blc
    lcal_raw = serialize_lcal(synthetic_lcal)
    lcal_sha256 = lcal_payload_sha256(lcal_raw)

    # Known tilted surface normal for PS frames
    n_true = np.array([0.2, -0.15, np.sqrt(1.0 - 0.04 - 0.0225)], dtype=np.float32)
    albedo = 500.0
    ps_intensities = [
        float(albedo * np.dot(DEFAULT_PS_LIGHT_VECTORS[i], n_true)) for i in range(4)
    ]

    frames: dict[str, bytes] = {
        "frames/frame_00_dark.raw10": make_synthetic_rgbir_raw10(w, h, 2, 2, 2, 2, blc=blc),
        "frames/frame_01_xpol_white.raw10": make_synthetic_rgbir_raw10(
            w, h, 420, 310, 220, 180, blc=blc, bad_pixels={(8, 8): 1020, (21, 17): 0}
        ),
        "frames/frame_02_ppol_white.raw10": make_synthetic_rgbir_raw10(
            w, h, 500, 390, 300, 190, blc=blc
        ),
        "frames/frame_03_405nm.raw10": make_synthetic_rgbir_raw10(
            w, h, 90, 140, 200, 30, blc=blc
        ),
        "frames/frame_07_850nm.raw10": make_synthetic_rgbir_raw10(
            w, h, 40, 35, 30, 620, blc=blc
        ),
        "frames/frame_08a_ps_north.raw10": make_synthetic_rgbir_raw10(
            w, h, ps_intensities[0], ps_intensities[0], ps_intensities[0], 50, blc=blc
        ),
        "frames/frame_08b_ps_east.raw10": make_synthetic_rgbir_raw10(
            w, h, ps_intensities[1], ps_intensities[1], ps_intensities[1], 50, blc=blc
        ),
        "frames/frame_08c_ps_south.raw10": make_synthetic_rgbir_raw10(
            w, h, ps_intensities[2], ps_intensities[2], ps_intensities[2], 50, blc=blc
        ),
        "frames/frame_08d_ps_west.raw10": make_synthetic_rgbir_raw10(
            w, h, ps_intensities[3], ps_intensities[3], ps_intensities[3], 50, blc=blc
        ),
    }

    device_cert: dict[str, Any] = {
        "version": 1,
        "serial": "LOUPE-D2-000142",
        "hw_rev": "Loupe-Main-RevD.2",
        "mcu_uid_sha256": hashlib.sha256(synthetic_lcal.device_id).hexdigest(),
        "pubkey_alg": "ES256",
        "pubkey_b64": synthetic_keys["dev_pub_b64"],
        "lcal_version": 1,
        "lcal_sha256": lcal_sha256,
        "provisioned_at": "2026-12-23T10:00:00Z",
        "ca_key_id": "loupe-factory-ca-v1",
    }
    ca_sig = synthetic_keys["ca_priv"].sign(canonical_cert_payload(device_cert))
    device_cert["ca_sig_b64"] = base64.b64encode(ca_sig).decode("ascii")

    manifest: dict[str, Any] = {
        "format_version": 1,
        "device_serial": "LOUPE-D2-000142",
        "capture_counter": 42,
        "captured_at_utc": "2026-12-23T10:15:00Z",
        "firmware_version": "1.0.0",
        "lcal_sha256": lcal_sha256,
        "telemetry": {
            "temp_led_c": 29.4,
            "temp_sensor_c": 31.1,
            "tof_distance_mm": 38.2,
            "hydration_pf": 14.8,
            "battery_mv": 3980,
        },
        "frames": [
            {
                "path": path,
                "exposure_us": 4200,
                "gain": 1.0,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            for path, data in sorted(frames.items())
        ],
    }

    archive_bytes = build_loupe_archive_bytes(
        manifest=manifest,
        device_cert=device_cert,
        device_privkey=synthetic_keys["dev_priv"],
        frames=frames,
        lcal_raw=lcal_raw,
        compress_zstd=False,
    )
    archive_path = tmp_path / "capture_20261223T101500Z_000042.loupe"
    archive_path.write_bytes(archive_bytes)

    ca_pub_path = tmp_path / "loupe-factory-ca-v1.pub"
    ca_pub_path.write_bytes(synthetic_keys["ca_pub_pem"])

    return {
        "archive_path": archive_path,
        "archive_bytes": archive_bytes,
        "ca_pub_path": ca_pub_path,
        "keys": synthetic_keys,
        "manifest": manifest,
        "device_cert": device_cert,
        "frames": frames,
        "lcal_raw": lcal_raw,
        "lcal": synthetic_lcal,
        "n_true": n_true,
    }
