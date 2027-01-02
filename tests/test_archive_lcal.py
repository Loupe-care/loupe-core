"""Tests for LCAL v1 binary serialization/parsing and `.loupe` offline verification."""

from __future__ import annotations

import base64
from typing import Any

import numpy as np
import pytest
import zstandard as zstd
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from loupe_core.archive import (
    MAX_DECOMPRESSED_BYTES,
    VerificationError,
    build_loupe_archive_bytes,
    load_archive,
    verify_archive,
)
from loupe_core.lcal import LCALData, LCALError, parse_lcal, serialize_lcal


def test_lcal_roundtrip(synthetic_lcal: LCALData) -> None:
    blob = serialize_lcal(synthetic_lcal)
    assert blob[:4] == b"LCAL"
    parsed = parse_lcal(blob)
    assert parsed.version == 1
    assert parsed.blc == synthetic_lcal.blc
    assert parsed.bpc_coords == synthetic_lcal.bpc_coords
    assert parsed.width == synthetic_lcal.width
    assert parsed.height == synthetic_lcal.height
    assert parsed.fx == pytest.approx(synthetic_lcal.fx)
    assert parsed.dist_coeffs == pytest.approx(synthetic_lcal.dist_coeffs)
    np.testing.assert_allclose(parsed.ccm, synthetic_lcal.ccm)
    np.testing.assert_allclose(parsed.l_vec, synthetic_lcal.l_vec)
    np.testing.assert_array_equal(parsed.lsc_meshes, synthetic_lcal.lsc_meshes)


def test_lcal_detects_corruption(synthetic_lcal: LCALData) -> None:
    blob = bytearray(serialize_lcal(synthetic_lcal))
    blob[40] ^= 0xFF
    with pytest.raises(LCALError, match="CRC32"):
        parse_lcal(bytes(blob))


def test_verify_loupe_archive_happy_path(synthetic_loupe_bundle: dict[str, Any]) -> None:
    res = verify_archive(
        synthetic_loupe_bundle["archive_path"],
        factory_ca_pub=synthetic_loupe_bundle["ca_pub_path"],
    )
    assert res.valid is True
    assert res.device_serial == "LOUPE-D2-000142"
    assert res.capture_counter == 42
    assert res.lcal_present is True
    assert res.frame_count == len(synthetic_loupe_bundle["frames"])


def test_verify_loupe_archive_zstd_and_raw_ca_key(synthetic_loupe_bundle: dict[str, Any]) -> None:
    zstd_bytes = build_loupe_archive_bytes(
        manifest=synthetic_loupe_bundle["manifest"],
        device_cert=synthetic_loupe_bundle["device_cert"],
        device_privkey=synthetic_loupe_bundle["keys"]["dev_priv"],
        frames=synthetic_loupe_bundle["frames"],
        lcal_raw=synthetic_loupe_bundle["lcal_raw"],
        compress_zstd=True,
    )
    raw_ca_pub = synthetic_loupe_bundle["keys"]["ca_pub"].public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    res = verify_archive(zstd_bytes, factory_ca_pub=base64.b64encode(raw_ca_pub).decode("ascii"))
    assert res.valid is True


def test_verify_rejects_wrong_factory_ca(synthetic_loupe_bundle: dict[str, Any]) -> None:
    wrong_ca = ed25519.Ed25519PrivateKey.generate().public_key()
    with pytest.raises(VerificationError, match="Factory CA Ed25519"):
        verify_archive(synthetic_loupe_bundle["archive_path"], factory_ca_pub=wrong_ca)


def test_verify_rejects_tampered_manifest(synthetic_loupe_bundle: dict[str, Any]) -> None:
    arc = load_archive(synthetic_loupe_bundle["archive_bytes"])
    arc.manifest_raw = arc.manifest_raw + b" "
    with pytest.raises(VerificationError, match="capture.sig"):
        verify_archive(arc, factory_ca_pub=synthetic_loupe_bundle["keys"]["ca_pub"])


def test_verify_rejects_tampered_frame(synthetic_loupe_bundle: dict[str, Any]) -> None:
    arc = load_archive(synthetic_loupe_bundle["archive_bytes"])
    first_key = next(iter(arc.frames))
    corrupted = bytearray(arc.frames[first_key])
    corrupted[0] ^= 0x01
    arc.frames[first_key] = bytes(corrupted)
    with pytest.raises(VerificationError, match="Frame SHA-256 mismatch"):
        verify_archive(arc, factory_ca_pub=synthetic_loupe_bundle["keys"]["ca_pub"])


def test_load_archive_rejects_oversized_zstd_bomb() -> None:
    # 10 MiB of zeros compresses to a tiny zstd payload (~1 KiB)
    bomb = zstd.ZstdCompressor(level=3).compress(b"\x00" * (10 * 1024 * 1024))
    assert len(bomb) < 4096
    assert MAX_DECOMPRESSED_BYTES == 256 * 1024 * 1024

    with pytest.raises(VerificationError, match="exceeds maximum allowed size"):
        load_archive(bomb, max_decompressed_bytes=64 * 1024)


def test_load_archive_zstd_exact_boundary(synthetic_loupe_bundle: dict[str, Any]) -> None:
    uncompressed = build_loupe_archive_bytes(
        manifest=synthetic_loupe_bundle["manifest"],
        device_cert=synthetic_loupe_bundle["device_cert"],
        device_privkey=synthetic_loupe_bundle["keys"]["dev_priv"],
        frames=synthetic_loupe_bundle["frames"],
        lcal_raw=synthetic_loupe_bundle["lcal_raw"],
        compress_zstd=False,
    )
    compressed = zstd.ZstdCompressor(level=3).compress(uncompressed)

    # Exact size succeeds
    arc = load_archive(compressed, max_decompressed_bytes=len(uncompressed))
    assert arc.manifest["capture_counter"] == 42

    # 1 byte below decompressed size fails
    with pytest.raises(VerificationError, match="exceeds maximum allowed size"):
        load_archive(compressed, max_decompressed_bytes=len(uncompressed) - 1)
