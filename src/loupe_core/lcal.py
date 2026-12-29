"""LCAL v1 binary calibration blob parser and serializer.

Matches `08_Factory_Camera_Calibration_Spec.md` Section 3.2 and cross-component
wire format (#11):
  1. Header (32 B): <4sHHIIf12s
       magic='LCAL', version=1, flags=0, payload_size=len(blob)-36,
       cal_timestamp (u32), t_cal_c (f32), device_id (12 B MCU UID)
  2. Sensor & Defect Block (10 + 4*N B): <4HH + <{2N}H
       BLC[4] (uint16), BPC_count (uint16), BPC_coords[N] (uint16 x, y)
  3. Geometric Intrinsics & Distortion Block (64 B): <2I11f12x
       width, height, fx, fy, cx, cy, k1, k2, p1, p2, k3, um_per_px, reproj_err_px, pad[12]
  4. ROI, ToF, Hydration & Photometric Stereo Block (132 B): <4H4H5f12f12f
       PTFE_ROI[4], FREF_ROI[4], F_ref, VL53L4CD_xtalk, FDC1004_C_air,
       FDC1004_C_ptfe, FDC1004_C_contact_min, CCM[3][4], L_vec[4][3]
  5. Lens Shading Block: <4H (group_count, mesh_w, mesh_h, reserved=0),
       then per group: <H{mesh_w*mesh_h}H (group_id, Q1.15 mesh)
  6. Trailer (36 B): <I32s
       CRC32 (uint32) + SHA-256 (32 B), both computed over payload = blob[:-36]
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

from loupe_core.fusion import DEFAULT_PS_LIGHT_VECTORS
from loupe_core.pipeline import DEFAULT_CCM, PipelineConfig

LCAL_MAGIC = b"LCAL"
LCAL_VERSION = 1

_HEADER_STRUCT = struct.Struct("<4sHHIIf12s")  # 32 B
_INTRINSICS_STRUCT = struct.Struct("<2I11f12x")  # 64 B
_ROI_PS_STRUCT = struct.Struct("<4H4H5f12f12f")  # 132 B
_LSC_HDR_STRUCT = struct.Struct("<4H")  # 8 B
_TRAILER_STRUCT = struct.Struct("<I32s")  # 36 B


class LCALError(ValueError):
    """Raised when an LCAL v1 binary blob is malformed or fails integrity checks."""


@dataclass
class LCALData:
    """Parsed representation of an LCAL v1 factory calibration blob."""

    version: int = LCAL_VERSION
    flags: int = 0
    timestamp: int = 0
    t_cal: float = 25.0
    device_id: bytes = b"\x00" * 12
    blc: tuple[int, int, int, int] = (64, 64, 64, 64)
    bpc_coords: list[tuple[int, int]] = field(default_factory=list)
    width: int = 1124
    height: int = 1364
    fx: float = 1266.0
    fy: float = 1266.0
    cx: float = 562.0
    cy: float = 682.0
    dist_coeffs: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    um_per_px: float = 30.0
    reproj_err_px: float = 0.2
    ptfe_roi: tuple[int, int, int, int] = (0, 0, 32, 32)
    fref_roi: tuple[int, int, int, int] = (0, 0, 32, 32)
    f_ref: float = 1.0
    vl53l4cd_xtalk: float = 0.0
    fdc1004_c_air: float = 0.0
    fdc1004_c_ptfe: float = 0.0
    fdc1004_c_contact_min: float = 0.0
    ccm: np.ndarray = field(default_factory=lambda: DEFAULT_CCM.copy())
    l_vec: np.ndarray = field(default_factory=lambda: DEFAULT_PS_LIGHT_VECTORS.copy())
    lsc_meshes: np.ndarray = field(
        default_factory=lambda: np.full((1, 38, 32), 32768, dtype=np.uint16)
    )
    lsc_group_ids: list[int] = field(default_factory=lambda: [0])
    payload_sha256: str = ""

    def to_pipeline_config(self, lsc_group_idx: int = 0) -> PipelineConfig:
        """Convert this calibration record into a PipelineConfig for reconstruction."""
        mesh: np.ndarray | None = None
        if self.lsc_meshes.ndim == 3 and self.lsc_meshes.shape[0] > 0:
            idx = min(max(lsc_group_idx, 0), self.lsc_meshes.shape[0] - 1)
            mesh = self.lsc_meshes[idx]
        return PipelineConfig(
            width=self.width,
            height=self.height,
            blc=tuple(float(v) for v in self.blc),  # type: ignore[arg-type]
            bpc_coords=list(self.bpc_coords),
            lsc_mesh=mesh,
            ccm=self.ccm.astype(np.float32, copy=True),
            fx=self.fx,
            fy=self.fy,
            cx=self.cx,
            cy=self.cy,
            dist_coeffs=self.dist_coeffs,
        )


def lcal_payload_sha256(blob: bytes | bytearray | memoryview) -> str:
    """Return hex SHA-256 of the LCAL payload (`blob[:-36]`, matching trailer.sha256)."""
    raw = bytes(blob)
    if len(raw) < _HEADER_STRUCT.size + _TRAILER_STRUCT.size:
        raise LCALError(f"LCAL blob too short ({len(raw)} bytes)")
    return hashlib.sha256(raw[:-_TRAILER_STRUCT.size]).hexdigest()


def serialize_lcal(data: LCALData) -> bytes:
    """Serialize LCALData into an LCAL v1 binary blob with CRC32 + SHA-256 trailer."""
    dev_id = data.device_id[:12].ljust(12, b"\x00")
    lsc = np.asarray(data.lsc_meshes, dtype=np.uint16)
    if lsc.ndim == 2:
        lsc = lsc[None, :, :]
    if lsc.ndim != 3:
        raise LCALError(f"lsc_meshes must be 2D or 3D, got shape {lsc.shape}")
    groups, mesh_h, mesh_w = lsc.shape

    group_ids = (
        list(data.lsc_group_ids)
        if len(data.lsc_group_ids) == groups
        else list(range(groups))
    )

    ccm = np.asarray(data.ccm, dtype=np.float32)
    if ccm.shape != (3, 4):
        raise LCALError(f"CCM must have shape (3, 4), got {ccm.shape}")
    l_vec = np.asarray(data.l_vec, dtype=np.float32)
    if l_vec.shape != (4, 3):
        raise LCALError(f"l_vec must have shape (4, 3), got {l_vec.shape}")

    bpc_count = len(data.bpc_coords)
    defect_parts = [struct.pack("<4HH", *data.blc, bpc_count)]
    for x, y in data.bpc_coords:
        defect_parts.append(struct.pack("<HH", int(x), int(y)))
    defect_block = b"".join(defect_parts)

    k1, k2, p1, p2, k3 = data.dist_coeffs
    intrinsics_block = _INTRINSICS_STRUCT.pack(
        int(data.width),
        int(data.height),
        float(data.fx),
        float(data.fy),
        float(data.cx),
        float(data.cy),
        float(k1),
        float(k2),
        float(p1),
        float(p2),
        float(k3),
        float(data.um_per_px),
        float(data.reproj_err_px),
    )

    roi_ps_block = _ROI_PS_STRUCT.pack(
        *(int(v) for v in data.ptfe_roi),
        *(int(v) for v in data.fref_roi),
        float(data.f_ref),
        float(data.vl53l4cd_xtalk),
        float(data.fdc1004_c_air),
        float(data.fdc1004_c_ptfe),
        float(data.fdc1004_c_contact_min),
        *(float(v) for v in ccm.reshape(-1)),
        *(float(v) for v in l_vec.reshape(-1)),
    )

    lsc_parts = [_LSC_HDR_STRUCT.pack(groups, mesh_w, mesh_h, 0)]
    for g_idx in range(groups):
        lsc_parts.append(struct.pack("<H", int(group_ids[g_idx])))
        lsc_parts.append(lsc[g_idx].astype("<u2").tobytes())
    lsc_block = b"".join(lsc_parts)

    body = defect_block + intrinsics_block + roi_ps_block + lsc_block
    payload_size = _HEADER_STRUCT.size + len(body)

    header = _HEADER_STRUCT.pack(
        LCAL_MAGIC,
        int(data.version),
        int(data.flags),
        int(payload_size),
        int(data.timestamp),
        float(data.t_cal),
        dev_id,
    )
    payload = header + body
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    digest = hashlib.sha256(payload).digest()
    trailer = _TRAILER_STRUCT.pack(crc, digest)
    return payload + trailer


def parse_lcal(blob: bytes | bytearray | memoryview) -> LCALData:
    """Parse and integrity-verify an LCAL v1 binary calibration blob."""
    raw = bytes(blob)
    min_size = _HEADER_STRUCT.size + _TRAILER_STRUCT.size
    if len(raw) < min_size:
        raise LCALError(f"LCAL blob too short ({len(raw)} bytes)")

    payload = raw[:-_TRAILER_STRUCT.size]
    crc_stored, sha_stored = _TRAILER_STRUCT.unpack(raw[-_TRAILER_STRUCT.size :])

    crc_calc = zlib.crc32(payload) & 0xFFFFFFFF
    if crc_calc != crc_stored:
        raise LCALError(
            f"LCAL CRC32 mismatch: expected 0x{crc_stored:08x}, computed 0x{crc_calc:08x}"
        )

    sha_payload = hashlib.sha256(payload).digest()
    if sha_stored != sha_payload:
        raise LCALError("LCAL SHA-256 integrity check failed")

    magic, version, flags, payload_size, timestamp, t_cal, device_id = (
        _HEADER_STRUCT.unpack_from(payload, 0)
    )
    if magic != LCAL_MAGIC:
        raise LCALError(f"Invalid LCAL magic: {magic!r}")
    if version != LCAL_VERSION:
        raise LCALError(f"Unsupported LCAL version: {version}")
    if payload_size != len(payload):
        raise LCALError(
            f"LCAL payload size mismatch: header says {payload_size}, actual payload is {len(payload)}"
        )

    offset = _HEADER_STRUCT.size
    if offset + 10 > len(payload):
        raise LCALError("LCAL truncated in sensor/defect header")
    blc0, blc1, blc2, blc3, bpc_count = struct.unpack_from("<4HH", payload, offset)
    offset += 10

    bpc_bytes = bpc_count * 4
    if offset + bpc_bytes > len(payload):
        raise LCALError("LCAL truncated in BPC coordinate list")
    bpc_coords: list[tuple[int, int]] = []
    for _ in range(bpc_count):
        bx, by = struct.unpack_from("<HH", payload, offset)
        bpc_coords.append((bx, by))
        offset += 4

    if offset + _INTRINSICS_STRUCT.size > len(payload):
        raise LCALError("LCAL truncated in intrinsics block")
    (
        width,
        height,
        fx,
        fy,
        cx,
        cy,
        k1,
        k2,
        p1,
        p2,
        k3,
        um_per_px,
        reproj_err_px,
    ) = _INTRINSICS_STRUCT.unpack_from(payload, offset)
    offset += _INTRINSICS_STRUCT.size

    if offset + _ROI_PS_STRUCT.size > len(payload):
        raise LCALError("LCAL truncated in ROI/PS block")
    roi_ps = _ROI_PS_STRUCT.unpack_from(payload, offset)
    offset += _ROI_PS_STRUCT.size

    ptfe_roi = (roi_ps[0], roi_ps[1], roi_ps[2], roi_ps[3])
    fref_roi = (roi_ps[4], roi_ps[5], roi_ps[6], roi_ps[7])
    f_ref, vl53_xtalk, fdc_air, fdc_ptfe, fdc_contact_min = roi_ps[8:13]
    ccm = np.array(roi_ps[13:25], dtype=np.float32).reshape((3, 4))
    l_vec = np.array(roi_ps[25:37], dtype=np.float32).reshape((4, 3))

    if offset + _LSC_HDR_STRUCT.size > len(payload):
        raise LCALError("LCAL truncated in LSC header")
    group_count, mesh_w, mesh_h, _reserved = _LSC_HDR_STRUCT.unpack_from(payload, offset)
    offset += _LSC_HDR_STRUCT.size

    per_group_bytes = 2 + mesh_w * mesh_h * 2
    if offset + group_count * per_group_bytes > len(payload):
        raise LCALError("LCAL truncated in LSC mesh data")

    lsc_group_ids: list[int] = []
    meshes = np.empty((group_count, mesh_h, mesh_w), dtype=np.uint16)
    for g_idx in range(group_count):
        (gid,) = struct.unpack_from("<H", payload, offset)
        offset += 2
        lsc_group_ids.append(gid)
        meshes[g_idx] = np.frombuffer(
            payload, dtype="<u2", count=mesh_w * mesh_h, offset=offset
        ).reshape((mesh_h, mesh_w))
        offset += mesh_w * mesh_h * 2

    return LCALData(
        version=version,
        flags=flags,
        timestamp=timestamp,
        t_cal=t_cal,
        device_id=device_id,
        blc=(blc0, blc1, blc2, blc3),
        bpc_coords=bpc_coords,
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        dist_coeffs=(k1, k2, p1, p2, k3),
        um_per_px=um_per_px,
        reproj_err_px=reproj_err_px,
        ptfe_roi=ptfe_roi,
        fref_roi=fref_roi,
        f_ref=f_ref,
        vl53l4cd_xtalk=vl53_xtalk,
        fdc1004_c_air=fdc_air,
        fdc1004_c_ptfe=fdc_ptfe,
        fdc1004_c_contact_min=fdc_contact_min,
        ccm=ccm,
        l_vec=l_vec,
        lsc_meshes=meshes,
        lsc_group_ids=lsc_group_ids,
        payload_sha256=sha_payload.hex(),
    )
