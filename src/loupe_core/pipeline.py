"""Pure-Python / NumPy linear 4x4 RGB-IR reconstruction pipeline.

Implements the reconstruction sequence specified in
`08_Factory_Camera_Calibration_Spec.md`:

    RAW10 Unpack -> BLC -> 4x4 BPC -> LSC Mesh (Bilinear) ->
    4x4 RGB-IR Demosaic -> CCM (3x4) -> Brown-Conrady Undistort (K, D)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# Channel indices matching BLC[4] = [BLC_R, BLC_G, BLC_B, BLC_IR]
CH_R = 0
CH_G = 1
CH_B = 2
CH_IR = 3

# Default VD16GZ 4x4 RGB-IR CFA pattern (DS14163 Fig. 22, live-verified on STM32N6570-DK):
#   Row 0: G   IR  G   IR
#   Row 1: B   G   R   G
#   Row 2: G   IR  G   IR
#   Row 3: R   G   B   G
DEFAULT_RGBIR_4X4_PATTERN = np.array(
    [
        [CH_G, CH_IR, CH_G, CH_IR],
        [CH_B, CH_G, CH_R, CH_G],
        [CH_G, CH_IR, CH_G, CH_IR],
        [CH_R, CH_G, CH_B, CH_G],
    ],
    dtype=np.uint8,
)

# Default identity-like 3x4 CCM (maps R, G, B directly and ignores IR)
DEFAULT_CCM = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)


@dataclass
class PipelineConfig:
    """Calibration parameters for single-frame linear reconstruction."""

    width: int = 1124
    height: int = 1364
    blc: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    bpc_coords: list[tuple[int, int]] = field(default_factory=list)
    lsc_mesh: np.ndarray | None = None  # shape (H_m, W_m), uint16 Q1.15 or float32
    ccm: np.ndarray = field(default_factory=lambda: DEFAULT_CCM.copy())
    fx: float = 1266.0
    fy: float = 1266.0
    cx: float = 562.0
    cy: float = 682.0
    dist_coeffs: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    cfa_pattern: np.ndarray = field(
        default_factory=lambda: DEFAULT_RGBIR_4X4_PATTERN.copy()
    )


@dataclass
class FrameReconstruction:
    """Outputs of reconstructing a single RAW10 RGB-IR frame."""

    rgb_linear: np.ndarray  # (H, W, 3) float32 linear RGB in [0, 1023+]
    ir_linear: np.ndarray  # (H, W) float32 linear IR in [0, 1023+]
    rgbir_demosaiced: np.ndarray  # (H, W, 4) float32 before CCM/undistort


def unpack_raw10(data: bytes | bytearray | memoryview, width: int, height: int) -> np.ndarray:
    """Unpack MIPI CSI-2 packed RAW10 (or fallback uint16 LE) into (H, W) uint16.

    MIPI RAW10 packs 4 consecutive 10-bit pixels into 5 bytes:
      byte 0: P0[9:2]
      byte 1: P1[9:2]
      byte 2: P2[9:2]
      byte 3: P3[9:2]
      byte 4: (P3[1:0] << 6) | (P2[1:0] << 4) | (P1[1:0] << 2) | P0[1:0]
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid frame dimensions: {width}x{height}")

    expected_packed = (width * height * 5) // 4
    expected_u16 = width * height * 2

    if len(data) == expected_u16 and (width * height * 5) % 4 != 0:
        return np.frombuffer(data, dtype="<u2").reshape((height, width)).copy()

    if len(data) == expected_packed and width % 4 == 0:
        raw = np.frombuffer(data, dtype=np.uint8).reshape((-1, 5)).astype(np.uint16)
        b0, b1, b2, b3, b4 = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3], raw[:, 4]
        out = np.empty((raw.shape[0], 4), dtype=np.uint16)
        out[:, 0] = (b0 << 2) | (b4 & 0x03)
        out[:, 1] = (b1 << 2) | ((b4 >> 2) & 0x03)
        out[:, 2] = (b2 << 2) | ((b4 >> 4) & 0x03)
        out[:, 3] = (b3 << 2) | ((b4 >> 6) & 0x03)
        return out.reshape((height, width))

    if len(data) == expected_u16:
        return (np.frombuffer(data, dtype="<u2").reshape((height, width)) & 0x03FF).copy()

    raise ValueError(
        f"Unexpected RAW10 byte length {len(data)} for {width}x{height} "
        f"(expected {expected_packed} packed RAW10 or {expected_u16} uint16)"
    )


def pack_raw10(image: np.ndarray) -> bytes:
    """Pack a (H, W) uint16 image (values 0..1023) into MIPI CSI-2 RAW10 bytes."""
    if image.ndim != 2:
        raise ValueError("pack_raw10 expects a 2D (H, W) array")
    height, width = image.shape
    if width % 4 != 0:
        raise ValueError(f"MIPI RAW10 requires width divisible by 4, got {width}")
    clipped = np.clip(image, 0, 1023).astype(np.uint16).reshape((-1, 4))
    p0, p1, p2, p3 = clipped[:, 0], clipped[:, 1], clipped[:, 2], clipped[:, 3]
    out = np.empty((clipped.shape[0], 5), dtype=np.uint8)
    out[:, 0] = (p0 >> 2).astype(np.uint8)
    out[:, 1] = (p1 >> 2).astype(np.uint8)
    out[:, 2] = (p2 >> 2).astype(np.uint8)
    out[:, 3] = (p3 >> 2).astype(np.uint8)
    out[:, 4] = (
        (p0 & 0x03)
        | ((p1 & 0x03) << 2)
        | ((p2 & 0x03) << 4)
        | ((p3 & 0x03) << 6)
    ).astype(np.uint8)
    return out.tobytes()


def build_cfa_map(
    height: int,
    width: int,
    pattern: np.ndarray = DEFAULT_RGBIR_4X4_PATTERN,
) -> np.ndarray:
    """Tile the 4x4 RGB-IR CFA pattern to (height, width)."""
    ph, pw = pattern.shape
    tiles_y = (height + ph - 1) // ph
    tiles_x = (width + pw - 1) // pw
    return np.tile(pattern, (tiles_y, tiles_x))[:height, :width]


def apply_blc(
    raw: np.ndarray,
    blc: Sequence[float],
    pattern: np.ndarray = DEFAULT_RGBIR_4X4_PATTERN,
) -> np.ndarray:
    """Subtract per-channel Black Level Correction [BLC_R, BLC_G, BLC_B, BLC_IR]."""
    if len(blc) != 4:
        raise ValueError(f"BLC must have 4 channel values [R, G, B, IR], got {len(blc)}")
    h, w = raw.shape
    cfa = build_cfa_map(h, w, pattern)
    blc_lut = np.asarray(blc, dtype=np.float32)
    corrected = raw.astype(np.float32) - blc_lut[cfa]
    return np.maximum(corrected, 0.0)


def apply_bpc(
    image: np.ndarray,
    bpc_coords: Sequence[tuple[int, int]],
    pattern: np.ndarray = DEFAULT_RGBIR_4X4_PATTERN,
) -> np.ndarray:
    """Correct static bad pixels using same-channel neighbors in a 4x4-aware window.

    For each bad pixel (x, y), replaces it with the median of valid same-channel
    neighbors in the surrounding [-4, +4] window (excluding other bad pixels).
    """
    out = image.astype(np.float32, copy=True)
    if not bpc_coords:
        return out

    h, w = out.shape
    cfa = build_cfa_map(h, w, pattern)
    bad_set = {(int(x), int(y)) for x, y in bpc_coords if 0 <= x < w and 0 <= y < h}

    for x, y in bad_set:
        ch = cfa[y, x]
        y0, y1 = max(0, y - 4), min(h, y + 5)
        x0, x1 = max(0, x - 4), min(w, x + 5)
        neighbors: list[float] = []
        for ny in range(y0, y1):
            for nx in range(x0, x1):
                if (nx, ny) in bad_set:
                    continue
                if cfa[ny, nx] == ch:
                    neighbors.append(float(image[ny, nx]))
        if neighbors:
            out[y, x] = float(np.median(neighbors))
    return out


def upsample_lsc_mesh(
    mesh: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """Bilinearly upsample a coarse LSC mesh (e.g. 38x32) to (height, width).

    If `mesh` has uint16 dtype, it is interpreted as Q1.15 fixed-point
    (32768 == 1.0) per 08_Factory_Camera_Calibration_Spec.md.
    """
    if mesh.ndim != 2:
        raise ValueError(f"LSC mesh must be 2D, got shape {mesh.shape}")
    if np.issubdtype(mesh.dtype, np.unsignedinteger):
        gain = mesh.astype(np.float32) / 32768.0
    else:
        gain = mesh.astype(np.float32)

    mh, mw = gain.shape
    if mh == height and mw == width:
        return gain.copy()
    if mh == 1 and mw == 1:
        return np.full((height, width), gain[0, 0], dtype=np.float32)

    ys = np.linspace(0.0, max(mh - 1, 0), height, dtype=np.float32)
    xs = np.linspace(0.0, max(mw - 1, 0), width, dtype=np.float32)

    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, mh - 1)
    x1 = np.minimum(x0 + 1, mw - 1)

    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]

    top_left = gain[y0[:, None], x0[None, :]]
    top_right = gain[y0[:, None], x1[None, :]]
    bot_left = gain[y1[:, None], x0[None, :]]
    bot_right = gain[y1[:, None], x1[None, :]]

    top = top_left * (1.0 - wx) + top_right * wx
    bot = bot_left * (1.0 - wx) + bot_right * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def apply_lsc(image: np.ndarray, lsc_mesh: np.ndarray | None) -> np.ndarray:
    """Apply Lens Shading Correction by multiplying with the upsampled LSC gain map."""
    img = image.astype(np.float32, copy=False)
    if lsc_mesh is None:
        return img.copy()
    gain_map = upsample_lsc_mesh(lsc_mesh, img.shape[0], img.shape[1])
    return img * gain_map


def _convolve2d_separable(img: np.ndarray, k1d: np.ndarray) -> np.ndarray:
    """Pure-NumPy separable 2D convolution with edge-replicated padding."""
    r = len(k1d) // 2
    # Horizontal pass
    padded_x = np.pad(img, ((0, 0), (r, r)), mode="edge")
    tmp = np.zeros_like(img, dtype=np.float32)
    w = img.shape[1]
    for i, coeff in enumerate(k1d):
        tmp += coeff * padded_x[:, i : i + w]
    # Vertical pass
    padded_y = np.pad(tmp, ((r, r), (0, 0)), mode="edge")
    out = np.zeros_like(img, dtype=np.float32)
    h = img.shape[0]
    for i, coeff in enumerate(k1d):
        out += coeff * padded_y[i : i + h, :]
    return out


def demosaic_rgbir_4x4(
    mosaic: np.ndarray,
    pattern: np.ndarray = DEFAULT_RGBIR_4X4_PATTERN,
) -> np.ndarray:
    """Demosaic a 4x4 RGB-IR mosaic into a full-resolution (H, W, 4) [R, G, B, IR] cube.

    Uses normalized separable bilinear convolution per channel:
    - G and IR (dense: 50% / 25% sampling) use a 3x3 tent kernel [1, 2, 1].
    - R and B (sparse: 12.5% sampling, max Chebyshev distance 2) use a 5x5 tent
      kernel [1, 2, 3, 2, 1].
    Known CFA pixels retain their exact measured linear values.
    """
    img = mosaic.astype(np.float32, copy=False)
    h, w = img.shape
    cfa = build_cfa_map(h, w, pattern)
    out = np.empty((h, w, 4), dtype=np.float32)

    k3 = np.array([1.0, 2.0, 1.0], dtype=np.float32)
    k7 = np.array([1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32)
    kernels = {CH_R: k7, CH_G: k3, CH_B: k7, CH_IR: k3}

    for ch in (CH_R, CH_G, CH_B, CH_IR):
        mask = (cfa == ch).astype(np.float32)
        k = kernels[ch]
        num = _convolve2d_separable(img * mask, k)
        den = _convolve2d_separable(mask, k)
        interp = np.divide(num, np.maximum(den, 1e-6))
        # Preserve exact measured values at native CFA sites
        out[:, :, ch] = np.where(mask > 0.5, img, interp)

    return out


def apply_ccm(rgbir: np.ndarray, ccm: np.ndarray) -> np.ndarray:
    """Apply 3x4 Color Correction Matrix (linear RGB-IR -> linear sRGB/D65)."""
    ccm_arr = np.asarray(ccm, dtype=np.float32)
    if ccm_arr.shape != (3, 4):
        raise ValueError(f"CCM must have shape (3, 4), got {ccm_arr.shape}")
    if rgbir.ndim != 3 or rgbir.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) RGB-IR array, got {rgbir.shape}")
    rgb = np.einsum("ij,hwj->hwi", ccm_arr, rgbir.astype(np.float32, copy=False))
    return np.maximum(rgb, 0.0)


def undistort_brown_conrady(
    image: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    dist_coeffs: Sequence[float],
) -> np.ndarray:
    """Undistort an image (H, W) or (H, W, C) using the Brown-Conrady model.

    dist_coeffs = (k1, k2, p1, p2, k3).
    """
    if len(dist_coeffs) != 5:
        raise ValueError(
            f"Brown-Conrady distortion expects 5 coefficients (k1, k2, p1, p2, k3), got {len(dist_coeffs)}"
        )
    k1, k2, p1, p2, k3 = (float(c) for c in dist_coeffs)
    if k1 == 0.0 and k2 == 0.0 and p1 == 0.0 and p2 == 0.0 and k3 == 0.0:
        return image.astype(np.float32, copy=True)

    is_2d = image.ndim == 2
    img = image[:, :, None].astype(np.float32, copy=False) if is_2d else image.astype(np.float32, copy=False)
    h, w, c = img.shape

    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]

    x = (u - cx) / fx
    y = (v - cy) / fy
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6

    xy = x * y
    xd = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy

    ud = fx * xd + cx
    vd = fy * yd + cy

    x0 = np.floor(ud).astype(np.int32)
    y0 = np.floor(vd).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    valid = (x0 >= 0) & (x1 < w) & (y0 >= 0) & (y1 < h)

    x0_c = np.clip(x0, 0, w - 1)
    x1_c = np.clip(x1, 0, w - 1)
    y0_c = np.clip(y0, 0, h - 1)
    y1_c = np.clip(y1, 0, h - 1)

    wx = (ud - x0)[:, :, None]
    wy = (vd - y0)[:, :, None]

    tl = img[y0_c, x0_c]
    tr = img[y0_c, x1_c]
    bl = img[y1_c, x0_c]
    br = img[y1_c, x1_c]

    sampled = (
        tl * (1.0 - wx) * (1.0 - wy)
        + tr * wx * (1.0 - wy)
        + bl * (1.0 - wx) * wy
        + br * wx * wy
    )
    out = np.where(valid[:, :, None], sampled, 0.0).astype(np.float32)
    return out[:, :, 0] if is_2d else out


def reconstruct_frame(
    raw_bytes: bytes | np.ndarray,
    config: PipelineConfig,
) -> FrameReconstruction:
    """Run the full single-frame linear reconstruction pipeline."""
    if isinstance(raw_bytes, np.ndarray):
        raw = raw_bytes
    else:
        raw = unpack_raw10(raw_bytes, config.width, config.height)

    blc_img = apply_blc(raw, config.blc, config.cfa_pattern)
    bpc_img = apply_bpc(blc_img, config.bpc_coords, config.cfa_pattern)
    lsc_img = apply_lsc(bpc_img, config.lsc_mesh)
    rgbir = demosaic_rgbir_4x4(lsc_img, config.cfa_pattern)
    rgb_ccm = apply_ccm(rgbir, config.ccm)

    rgb_undist = undistort_brown_conrady(
        rgb_ccm, config.fx, config.fy, config.cx, config.cy, config.dist_coeffs
    )
    ir_undist = undistort_brown_conrady(
        rgbir[:, :, CH_IR], config.fx, config.fy, config.cx, config.cy, config.dist_coeffs
    )
    return FrameReconstruction(
        rgb_linear=rgb_undist,
        ir_linear=ir_undist,
        rgbir_demosaiced=rgbir,
    )
