"""Signed `.loupe` capture archive loader and offline cryptographic verifier.

Implements `02_Device_Identity_and_Loupe_Archive_Spec.md` Section 4:
  - Uncompressed or zstd-compressed tar archive containing:
      manifest.json
      device_cert.json
      capture.sig
      lcal.bin (optional)
      frames/*.raw10
  - Offline 3-step verification:
      1. Verify `device_cert.json` Ed25519 signature (`ca_sig_b64`) against Factory CA public key.
      2. Verify `capture.sig` ECDSA P-256 (SHA-256) signature over raw `manifest.json` bytes
         using `device_cert.pubkey_b64`.
      3. Verify SHA-256 of every frame in `manifest.json` matches archive bytes, and
         `manifest.lcal_sha256 == device_cert.lcal_sha256` (and matches `lcal.bin` if present).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import zstandard as zstd
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

from loupe_core.lcal import LCALData, parse_lcal

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
MAX_DECOMPRESSED_BYTES = 256 * 1024 * 1024  # 256 MiB hard cap against zstd bombs

# Official Loupe Factory Root CA Ed25519 public key (raw 32 bytes, base64),
# matching `00_Production_Factory_CA_DO_NOT_COMMIT/loupe-factory-ca-v1.pub`,
# `loupe-server/api/loupe_api/crypto.py`, and `loupe-client-core/src/crypto.rs`.
DEFAULT_FACTORY_CA_KEY_ID = "loupe-factory-ca-v1"
DEFAULT_FACTORY_CA_PUBKEY_B64 = "LvsbMP+58mOH06X7A70qv+819h1HtV5egekQmfKST6A="


class VerificationError(ValueError):
    """Raised when `.loupe` offline cryptographic or integrity verification fails."""


@dataclass
class VerificationResult:
    """Summary of offline `.loupe` archive verification."""

    valid: bool
    device_serial: str
    capture_counter: int
    ca_key_id: str
    lcal_sha256: str
    frame_count: int
    lcal_present: bool


@dataclass
class LoupeArchive:
    """In-memory representation of a `.loupe` capture archive."""

    manifest_raw: bytes
    manifest: dict[str, Any]
    device_cert: dict[str, Any]
    capture_sig: bytes
    frames: dict[str, bytes] = field(default_factory=dict)
    lcal_raw: bytes | None = None
    lcal: LCALData | None = None


def canonical_cert_payload(device_cert: dict[str, Any]) -> bytes:
    """Return canonical UTF-8 JSON bytes of `device_cert` excluding `ca_sig_b64`."""
    unsigned = {k: v for k, v in device_cert.items() if k != "ca_sig_b64"}
    return json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")


def load_ed25519_public_key(
    key_material: ed25519.Ed25519PublicKey | bytes | str | Path,
) -> ed25519.Ed25519PublicKey:
    """Load an Ed25519 Factory CA public key from key object, Path, PEM, raw 32B, base64, or hex."""
    if isinstance(key_material, ed25519.Ed25519PublicKey):
        return key_material

    if isinstance(key_material, Path):
        raw: bytes | str = key_material.read_bytes()
    elif isinstance(key_material, str):
        p = Path(key_material)
        raw = p.read_bytes() if p.is_file() else key_material.strip()
    else:
        raw = key_material

    if isinstance(raw, bytes):
        if raw.startswith(b"-----BEGIN"):
            pub = serialization.load_pem_public_key(raw)
            if not isinstance(pub, ed25519.Ed25519PublicKey):
                raise VerificationError("PEM key is not an Ed25519 public key")
            return pub
        if len(raw) == 32:
            return ed25519.Ed25519PublicKey.from_public_bytes(raw)
        try:
            text = raw.decode("ascii").strip()
        except UnicodeDecodeError as exc:
            raise VerificationError("Unsupported binary Ed25519 public key format") from exc
    else:
        text = raw.strip()

    if text.startswith("-----BEGIN"):
        pub = serialization.load_pem_public_key(text.encode("utf-8"))
        if not isinstance(pub, ed25519.Ed25519PublicKey):
            raise VerificationError("PEM key is not an Ed25519 public key")
        return pub

    # Try hex (64 chars -> 32 bytes)
    if len(text) == 64:
        try:
            return ed25519.Ed25519PublicKey.from_public_bytes(bytes.fromhex(text))
        except ValueError:
            pass

    # Try base64 (either 32-byte raw or DER SPKI)
    decoded = base64.b64decode(text)
    if len(decoded) == 32:
        return ed25519.Ed25519PublicKey.from_public_bytes(decoded)
    pub = serialization.load_der_public_key(decoded)
    if not isinstance(pub, ed25519.Ed25519PublicKey):
        raise VerificationError("Decoded key is not an Ed25519 public key")
    return pub


def load_p256_public_key_b64(pubkey_b64: str) -> ec.EllipticCurvePublicKey:
    """Load an ECDSA P-256 public key from base64-encoded X.509 SPKI DER (or uncompressed point)."""
    der = base64.b64decode(pubkey_b64.strip())
    if len(der) == 65 and der[0] == 0x04:
        return ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), der)
    pub = serialization.load_der_public_key(der)
    if not isinstance(pub, ec.EllipticCurvePublicKey):
        raise VerificationError("Device public key is not an EC key")
    return pub


def _normalize_ecdsa_sig_to_der(sig_bytes: bytes) -> bytes:
    """Accept raw ASN.1 DER, 64-byte IEEE P1363 (r||s), or base64-wrapped DER/P1363."""
    if not sig_bytes:
        raise VerificationError("Empty capture.sig")
    # If 64 bytes raw r||s (IEEE P1363)
    if len(sig_bytes) == 64 and sig_bytes[0] != 0x30:
        r = int.from_bytes(sig_bytes[:32], "big")
        s = int.from_bytes(sig_bytes[32:], "big")
        return encode_dss_signature(r, s)
    # If ASN.1 DER sequence
    if sig_bytes[0] == 0x30:
        return sig_bytes
    # Try base64-encoded signature
    try:
        decoded = base64.b64decode(sig_bytes.strip(), validate=True)
        if len(decoded) == 64 and decoded[0] != 0x30:
            r = int.from_bytes(decoded[:32], "big")
            s = int.from_bytes(decoded[32:], "big")
            return encode_dss_signature(r, s)
        if decoded and decoded[0] == 0x30:
            return decoded
    except Exception:
        pass
    return sig_bytes


def _open_tar_bytes(
    raw_bytes: bytes,
    max_decompressed_bytes: int = MAX_DECOMPRESSED_BYTES,
) -> tarfile.TarFile:
    """Open an uncompressed or zstd-compressed tar archive from raw bytes."""
    if max_decompressed_bytes <= 0:
        raise ValueError("max_decompressed_bytes must be positive")
    if raw_bytes[:4] == ZSTD_MAGIC:
        dctx = zstd.ZstdDecompressor()
        chunks: list[bytes] = []
        total = 0
        chunk_size = min(1024 * 1024, max_decompressed_bytes)
        with dctx.stream_reader(io.BytesIO(raw_bytes)) as reader:
            while True:
                remaining = max_decompressed_bytes - total
                to_read = min(chunk_size, remaining + 1)
                chunk = reader.read(to_read)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_decompressed_bytes:
                    raise VerificationError(
                        f"Decompressed zstd archive exceeds maximum allowed size "
                        f"of {max_decompressed_bytes} bytes"
                    )
                chunks.append(chunk)
        tar_bytes = b"".join(chunks)
        return tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:")
    if len(raw_bytes) > max_decompressed_bytes:
        raise VerificationError(
            f"Archive exceeds maximum allowed size of {max_decompressed_bytes} bytes"
        )
    return tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*")


def load_archive(
    source: str | Path | bytes | bytearray,
    max_decompressed_bytes: int = MAX_DECOMPRESSED_BYTES,
) -> LoupeArchive:
    """Load a `.loupe` tar (or tar.zst) archive from disk path or raw bytes."""
    if isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        raw_bytes = Path(source).read_bytes()

    members_data: dict[str, bytes] = {}
    with _open_tar_bytes(raw_bytes, max_decompressed_bytes=max_decompressed_bytes) as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = member.name.lstrip("./")
            f = tf.extractfile(member)
            if f is not None:
                members_data[name] = f.read()

    for required in ("manifest.json", "device_cert.json", "capture.sig"):
        if required not in members_data:
            raise VerificationError(f"Archive missing required member: {required}")

    manifest_raw = members_data["manifest.json"]
    manifest = json.loads(manifest_raw.decode("utf-8"))
    device_cert = json.loads(members_data["device_cert.json"].decode("utf-8"))
    capture_sig = members_data["capture.sig"]

    lcal_raw = members_data.get("lcal.bin")
    lcal_parsed = parse_lcal(lcal_raw) if lcal_raw is not None else None

    frames = {
        name: data
        for name, data in members_data.items()
        if name.startswith("frames/")
    }

    return LoupeArchive(
        manifest_raw=manifest_raw,
        manifest=manifest,
        device_cert=device_cert,
        capture_sig=capture_sig,
        frames=frames,
        lcal_raw=lcal_raw,
        lcal=lcal_parsed,
    )


def verify_device_cert(
    device_cert: dict[str, Any],
    factory_ca_pub: ed25519.Ed25519PublicKey | bytes | str | Path,
) -> None:
    """Verify `device_cert.json` Ed25519 signature against the Factory CA public key."""
    ca_pub = load_ed25519_public_key(factory_ca_pub)
    sig_b64 = device_cert.get("ca_sig_b64")
    if not sig_b64 or not isinstance(sig_b64, str):
        raise VerificationError("device_cert.json missing ca_sig_b64")

    try:
        sig = base64.b64decode(sig_b64)
        ca_pub.verify(sig, canonical_cert_payload(device_cert))
    except (InvalidSignature, ValueError) as exc:
        raise VerificationError("Factory CA Ed25519 signature verification failed") from exc


def verify_archive(
    archive: LoupeArchive | str | Path | bytes,
    factory_ca_pub: ed25519.Ed25519PublicKey | bytes | str | Path | None = None,
) -> VerificationResult:
    """Run the 3-step offline verification on a `.loupe` capture archive.

    If `factory_ca_pub` is provided, step 1 verifies `device_cert.json` against it.
    Steps 2 (ECDSA P-256 `capture.sig`) and 3 (frame SHA-256 + `lcal_sha256` binding)
    always run.
    """
    arc = archive if isinstance(archive, LoupeArchive) else load_archive(archive)

    # Step 1: Verify device_cert.json against Factory CA Ed25519 public key
    if factory_ca_pub is not None:
        verify_device_cert(arc.device_cert, factory_ca_pub)

    # Step 2: Verify capture.sig over raw manifest.json using device_cert.pubkey_b64
    pubkey_b64 = arc.device_cert.get("pubkey_b64")
    if not pubkey_b64 or not isinstance(pubkey_b64, str):
        raise VerificationError("device_cert.json missing pubkey_b64")

    device_pub = load_p256_public_key_b64(pubkey_b64)
    sig_der = _normalize_ecdsa_sig_to_der(arc.capture_sig)
    try:
        device_pub.verify(sig_der, arc.manifest_raw, ec.ECDSA(hashes.SHA256()))
    except InvalidSignature as exc:
        raise VerificationError("capture.sig ECDSA P-256 signature verification failed") from exc

    # Verify serial binding between manifest and device_cert
    cert_serial = arc.device_cert.get("serial")
    manifest_serial = arc.manifest.get("device_serial")
    if cert_serial and manifest_serial and cert_serial != manifest_serial:
        raise VerificationError(
            f"Device serial mismatch: cert={cert_serial!r}, manifest={manifest_serial!r}"
        )

    # Step 3: Verify lcal_sha256 binding and every frame's SHA-256
    cert_lcal = arc.device_cert.get("lcal_sha256")
    manifest_lcal = arc.manifest.get("lcal_sha256")
    if not cert_lcal or not manifest_lcal or cert_lcal != manifest_lcal:
        raise VerificationError(
            f"lcal_sha256 mismatch: cert={cert_lcal!r}, manifest={manifest_lcal!r}"
        )

    if arc.lcal_raw is not None:
        # Per LCAL v1 spec (#11), lcal_sha256 equals trailer.sha256 (SHA-256 of payload[:-36]).
        # Also accept full-blob SHA-256 for resilience.
        payload_lcal_sha = (
            arc.lcal.payload_sha256
            if arc.lcal is not None and arc.lcal.payload_sha256
            else hashlib.sha256(arc.lcal_raw[:-36]).hexdigest()
        )
        full_lcal_sha = hashlib.sha256(arc.lcal_raw).hexdigest()
        if manifest_lcal not in (payload_lcal_sha, full_lcal_sha):
            raise VerificationError(
                f"lcal.bin SHA-256 mismatch: expected {manifest_lcal}, got payload={payload_lcal_sha}"
            )

    manifest_frames = arc.manifest.get("frames")
    if not isinstance(manifest_frames, list) or not manifest_frames:
        raise VerificationError("manifest.json contains no frames")

    for entry in manifest_frames:
        fpath = entry.get("path", "").lstrip("./")
        expected_sha = entry.get("sha256", "")
        if fpath not in arc.frames:
            raise VerificationError(f"Frame listed in manifest missing from archive: {fpath}")
        actual_sha = hashlib.sha256(arc.frames[fpath]).hexdigest()
        if actual_sha != expected_sha:
            raise VerificationError(
                f"Frame SHA-256 mismatch for {fpath}: expected {expected_sha}, got {actual_sha}"
            )

    return VerificationResult(
        valid=True,
        device_serial=str(manifest_serial or cert_serial or ""),
        capture_counter=int(arc.manifest.get("capture_counter", 0)),
        ca_key_id=str(arc.device_cert.get("ca_key_id", "")),
        lcal_sha256=str(manifest_lcal),
        frame_count=len(manifest_frames),
        lcal_present=arc.lcal_raw is not None,
    )


def build_loupe_archive_bytes(
    manifest: dict[str, Any],
    device_cert: dict[str, Any],
    device_privkey: ec.EllipticCurvePrivateKey,
    frames: dict[str, bytes],
    lcal_raw: bytes | None = None,
    compress_zstd: bool = False,
) -> bytes:
    """Pack and sign a `.loupe` tar (or tar.zst) archive in memory."""
    manifest_raw = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    cert_raw = json.dumps(device_cert, indent=2, sort_keys=True).encode("utf-8")
    capture_sig = device_privkey.sign(manifest_raw, ec.ECDSA(hashes.SHA256()))

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tf:
        def _add(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

        _add("manifest.json", manifest_raw)
        _add("device_cert.json", cert_raw)
        _add("capture.sig", capture_sig)
        if lcal_raw is not None:
            _add("lcal.bin", lcal_raw)
        for path, data in sorted(frames.items()):
            _add(path.lstrip("./"), data)

    tar_bytes = buf.getvalue()
    if compress_zstd:
        cctx = zstd.ZstdCompressor(level=3)
        return cctx.compress(tar_bytes)
    return tar_bytes
