"""Multi-frame fusion, radiometric calibration, skin optical metrics, and near-field PS.

Supports both legacy capture filenames (`xpol`, `ppol`, `ps_north..west`) and the
12-frame STM32N657 firmware recipe (`00_DARK_REF`, `01_WHITE_N..04_WHITE_W`,
`05_CROSS_POL`, `06_UV_405NM`, `07_BLUE_450NM`, `08_GREEN_525NM`,
`09_DEEP_RED_660NM`, `10_NIR_850NM`, `11_AMBER_590NM`).

All reported metrics are strictly cosmetic appearance indices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from loupe_core.pipeline import FrameReconstruction

# Canonical unit light vectors for N, E, S, W directional LEDs at 45° elevation
DEFAULT_PS_LIGHT_VECTORS = np.array(
    [
        [0.0, -0.70710678, 0.70710678],  # North (-Y, +Z)
        [0.70710678, 0.0, 0.70710678],   # East (+X, +Z)
        [0.0, 0.70710678, 0.70710678],   # South (+Y, +Z)
        [-0.70710678, 0.0, 0.70710678],  # West (-X, +Z)
    ],
    dtype=np.float32,
)

# 3-band Modified Beer-Lambert extinction matrix for [Melanin, HbO2, Hb]
# across [525 nm Green, 590 nm Amber, 660 nm Deep Red] (relative normalized coefficients).
_MBL_EXTINCTION = np.array(
    [
        [0.52, 0.92, 0.85],  # 525 nm: strong HbO2 & Hb absorption
        [0.34, 0.24, 0.62],  # 590 nm: steep HbO2 drop-off vs elevated Hb
        [0.20, 0.03, 0.14],  # 660 nm: melanin baseline, minimal HbO2
    ],
    dtype=np.float32,
)
_MBL_INV = np.linalg.inv(_MBL_EXTINCTION).astype(np.float32)


@dataclass
class PhotometricStereoResult:
    """Surface normals, albedo, and optional calibrated height map (µm)."""

    normals: np.ndarray  # (H, W, 3) float32 unit vectors in [-1, 1]
    albedo: np.ndarray  # (H, W) float32
    roughness_index: float  # RMS deviation from flat normal (0, 0, 1)
    height_um: np.ndarray | None = None
    roughness_ra_um: float | None = None
    roughness_rq_um: float | None = None


@dataclass
class FusionResult:
    """Fused multi-frame imagery and computed cosmetic appearance metrics."""

    metrics: dict[str, float | int | str | bool | None] = field(default_factory=dict)
    previews: dict[str, np.ndarray] = field(default_factory=dict)  # name -> uint8 RGB/gray
    photometric_stereo: PhotometricStereoResult | None = None


def linear_rgb_to_srgb_uint8(
    rgb_linear: np.ndarray,
    white_point: float = 1023.0,
) -> np.ndarray:
    """Convert linear float32 RGB image to display-ready sRGB uint8 [0..255]."""
    scale = max(float(white_point), 1e-6)
    lin = np.clip(rgb_linear.astype(np.float32) / scale, 0.0, 1.0)
    srgb = np.where(
        lin <= 0.0031308,
        12.92 * lin,
        1.055 * np.power(np.maximum(lin, 1e-12), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def linear_gray_to_uint8(gray: np.ndarray, white_point: float = 1023.0) -> np.ndarray:
    """Convert linear float32 single-channel map to uint8 [0..255]."""
    scale = max(float(white_point), 1e-6)
    norm = np.clip(gray.astype(np.float32) / scale, 0.0, 1.0)
    return np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)


def normals_to_rgb_uint8(normals: np.ndarray) -> np.ndarray:
    """Encode unit normals in [-1, 1] as tangent-space RGB normal map [0..255]."""
    vis = np.clip((normals + 1.0) * 0.5, 0.0, 1.0)
    return np.clip(np.round(vis * 255.0), 0, 255).astype(np.uint8)


def _scalar_to_heatmap_rgb(
    arr: np.ndarray,
    low: float,
    high: float,
    palette: str = "amber",
) -> np.ndarray:
    """Map scalar array into a clean, high-contrast uint8 RGB heatmap."""
    t = np.clip((arr - low) / max(high - low, 1e-6), 0.0, 1.0).astype(np.float32)
    if palette == "red":
        # Charcoal-cream -> coral -> crimson
        r = 0.94 * np.power(t, 0.65) + 0.06
        g = 0.90 * (1.0 - 0.78 * t)
        b = 0.86 * (1.0 - 0.85 * t)
    elif palette == "relief":
        # Deep slate -> warm porcelain -> bronze highlight
        r = 0.14 + 0.82 * t
        g = 0.16 + 0.74 * t
        b = 0.20 + 0.58 * t
    else:
        # Melanin warm amber/sepia palette
        r = 0.96 - 0.42 * t
        g = 0.91 - 0.64 * t
        b = 0.82 - 0.72 * t
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _gaussian_blur_2d_fft(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast separable-equivalent 2D Gaussian low-pass filter using FFT."""
    if sigma <= 0.1 or min(img.shape) < 4:
        return img.astype(np.float32, copy=True)
    h, w = img.shape
    fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
    g = np.exp(-2.0 * (np.pi**2) * (sigma**2) * (fx * fx + fy * fy))
    spec = np.fft.rfft2(img.astype(np.float32))
    return np.fft.irfft2(spec * g, s=(h, w)).astype(np.float32)


def _build_inner_skin_mask(
    h: int,
    w: int,
    ptfe_roi: tuple[int, int, int, int] | None = None,
    fref_roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Circular skin ROI excluding the cone rim and optional calibration chip ROIs."""
    if min(h, w) < 32:
        return np.ones((h, w), dtype=bool)
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h * 0.5, w * 0.5
    rad = min(h, w) * 0.44
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (rad * rad)
    for roi in (ptfe_roi, fref_roi):
        if roi is not None and roi[2] >= 4 and roi[3] >= 4:
            x0, y0, rw, rh = roi
            mask[max(0, y0) : min(h, y0 + rh), max(0, x0) : min(w, x0 + rw)] = False
    return mask if np.any(mask) else np.ones((h, w), dtype=bool)


def _detect_hair_mask(luma: np.ndarray, skin_mask: np.ndarray) -> np.ndarray:
    """Fast local-darkness ridge detector masking terminal/vellus hairs."""
    if min(luma.shape) < 32:
        return np.zeros(luma.shape, dtype=bool)
    smooth = _gaussian_blur_2d_fft(luma, 3.0)
    dark_diff = smooth - luma
    vals = dark_diff[skin_mask]
    if vals.size == 0:
        return np.zeros(luma.shape, dtype=bool)
    thresh = max(float(np.percentile(vals, 96)), float(np.mean(luma[skin_mask]) * 0.22))
    return skin_mask & (dark_diff > thresh)


def _rgb_to_ita_deg(rgb_norm: np.ndarray, mask: np.ndarray) -> float:
    """Estimate Individual Typology Angle (ITA°) via sRGB -> CIE L*a*b*."""
    r = np.clip(rgb_norm[:, :, 0], 0.0, 1.0)
    g = np.clip(rgb_norm[:, :, 1], 0.0, 1.0)
    b = np.clip(rgb_norm[:, :, 2], 0.0, 1.0)
    # Linear RGB -> XYZ (D65)
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.008856, np.cbrt(np.maximum(t, 1e-12)), 7.787 * t + 16.0 / 116.0)

    fx = _f(x / 0.95047)
    fy = _f(y / 1.00000)
    fz = _f(z / 1.08883)
    l_star = 116.0 * fy - 16.0
    b_star = 200.0 * (fy - fz)
    # Prevent divide-by-zero
    l_m = float(np.mean(l_star[mask]))
    b_m = float(np.mean(b_star[mask]))
    return float(np.degrees(np.arctan2(l_m - 50.0, max(b_m, 1e-3))))


def compute_photometric_stereo_normals(
    directional_frames: Mapping[str, np.ndarray],
    light_vectors: np.ndarray | None = None,
) -> PhotometricStereoResult:
    """Estimate per-pixel surface normals and albedo via Lambertian photometric stereo.

    Expects at least 3 directional luminance/RGB frames keyed by direction names
    containing 'north'/'n', 'east'/'e', 'south'/'s', 'west'/'w'.
    """
    order = ["north", "east", "south", "west"]
    l_mat = (
        np.asarray(light_vectors, dtype=np.float32)
        if light_vectors is not None
        else DEFAULT_PS_LIGHT_VECTORS
    )
    if l_mat.shape != (4, 3):
        raise ValueError(f"Expected light_vectors shape (4, 3), got {l_mat.shape}")

    imgs: list[np.ndarray] = []
    vecs: list[np.ndarray] = []

    for idx, direction in enumerate(order):
        matched_arr: np.ndarray | None = None
        for key, arr in directional_frames.items():
            k = key.lower()
            if direction in k or k == direction[0]:
                matched_arr = arr
                break
        if matched_arr is not None:
            lum = (
                matched_arr.mean(axis=2).astype(np.float32)
                if matched_arr.ndim == 3
                else matched_arr.astype(np.float32)
            )
            imgs.append(lum)
            vecs.append(l_mat[idx])

    if len(imgs) < 3:
        raise ValueError(
            f"Photometric stereo requires at least 3 directional frames, got {len(imgs)}"
        )

    l_used = np.stack(vecs, axis=0)
    l_norms = np.linalg.norm(l_used, axis=1, keepdims=True)
    l_used = l_used / np.maximum(l_norms, 1e-6)

    pinv = np.linalg.pinv(l_used).astype(np.float32)
    stack = np.stack(imgs, axis=0)
    g = np.tensordot(pinv, stack, axes=([1], [0])).transpose(1, 2, 0)

    albedo = np.linalg.norm(g, axis=2).astype(np.float32)
    normals = np.zeros_like(g, dtype=np.float32)
    valid = albedo > 1e-6
    normals[valid] = g[valid] / albedo[valid, None]
    normals[~valid] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    flip = normals[:, :, 2] < 0
    normals[flip] *= -1.0

    lateral_sq = normals[:, :, 0] ** 2 + normals[:, :, 1] ** 2
    roughness_index = float(np.sqrt(np.mean(lateral_sq)))

    return PhotometricStereoResult(
        normals=normals,
        albedo=albedo,
        roughness_index=roughness_index,
    )


def _frankot_chellappa_height_um(
    normals: np.ndarray,
    um_per_px: float = 30.0,
) -> np.ndarray:
    """Integrate surface normal slopes `(p, q) = (-nx/nz, -ny/nz)` via 2D FFT Poisson solver."""
    h, w, _ = normals.shape
    nz = np.maximum(normals[:, :, 2], 0.25)
    p = (-normals[:, :, 0] / nz) * um_per_px
    q = (-normals[:, :, 1] / nz) * um_per_px

    fp = np.fft.rfft2(p)
    fq = np.fft.rfft2(q)
    wy = (2.0 * np.pi * np.fft.fftfreq(h).astype(np.float32))[:, None]
    wx = (2.0 * np.pi * np.fft.rfftfreq(w).astype(np.float32))[None, :]
    denom = wx * wx + wy * wy
    denom[0, 0] = 1.0

    fz = (-1j * wx * fp - 1j * wy * fq) / denom
    fz[0, 0] = 0.0
    z_raw = np.fft.irfft2(fz, s=(h, w)).astype(np.float32)

    # Remove macro cheek curvature with Gaussian low-pass (~1.5 mm = 50 px at 30 um/px)
    sigma = max(min(h, w) * 0.045, 4.0)
    z_hp = z_raw - _gaussian_blur_2d_fft(z_raw, sigma)
    return z_hp


def _compute_near_field_ps(
    ps_frames: Mapping[str, np.ndarray],
    um_per_px: float = 30.0,
    ring_radius_mm: float = 16.8,
    ring_z_mm: float = 36.0,
) -> PhotometricStereoResult:
    """4-triplet robust near-field photometric stereo with FFT Poisson height map."""
    base = compute_photometric_stereo_normals(ps_frames, DEFAULT_PS_LIGHT_VECTORS)
    order = ("north", "east", "south", "west")
    if not all(d in ps_frames for d in order):
        return base

    lums = [
        (
            ps_frames[d].mean(axis=2).astype(np.float32)
            if ps_frames[d].ndim == 3
            else ps_frames[d].astype(np.float32)
        )
        for d in order
    ]
    h, w = lums[0].shape

    # Per-pixel near-field light directions accounting for ±22° cone parallax
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    px_mm = (xx - w * 0.5) * (um_per_px * 1e-3)
    py_mm = (yy - h * 0.5) * (um_per_px * 1e-3)
    led_pos = [
        (0.0, -ring_radius_mm, ring_z_mm),
        (ring_radius_mm, 0.0, ring_z_mm),
        (0.0, ring_radius_mm, ring_z_mm),
        (-ring_radius_mm, 0.0, ring_z_mm),
    ]
    l_field = np.empty((4, h, w, 3), dtype=np.float32)
    for i, (lx, ly, lz) in enumerate(led_pos):
        vx = lx - px_mm
        vy = ly - py_mm
        vz = np.full_like(vx, lz)
        nrm = np.sqrt(vx * vx + vy * vy + vz * vz) + 1e-6
        l_field[i, :, :, 0] = vx / nrm
        l_field[i, :, :, 1] = vy / nrm
        l_field[i, :, :, 2] = vz / nrm

    # Robust 4-triplet median (suppresses single-LED parallel-pol specular glare)
    triplets = ((0, 1, 2), (1, 2, 3), (2, 3, 0), (3, 0, 1))
    norm_stack = np.empty((4, h, w, 3), dtype=np.float32)
    alb_stack = np.empty((4, h, w), dtype=np.float32)
    for ti, (a, b, c) in enumerate(triplets):
        l_sub = np.stack([l_field[a], l_field[b], l_field[c]], axis=-2)  # (H,W,3,3)
        i_sub = np.stack([lums[a], lums[b], lums[c]], axis=-1)  # (H,W,3)
        g = np.linalg.solve(l_sub + 1e-6 * np.eye(3, dtype=np.float32), i_sub[..., None])[..., 0]
        alb = np.linalg.norm(g, axis=-1)
        nrm = np.where(alb[..., None] > 1e-6, g / np.maximum(alb[..., None], 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
        nrm[nrm[:, :, 2] < 0] *= -1.0
        norm_stack[ti] = nrm
        alb_stack[ti] = alb

    normals = np.median(norm_stack, axis=0).astype(np.float32)
    n_len = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.maximum(n_len, 1e-6)
    albedo = np.median(alb_stack, axis=0).astype(np.float32)
    roughness_index = float(np.sqrt(np.mean(normals[:, :, 0] ** 2 + normals[:, :, 1] ** 2)))

    height_um = _frankot_chellappa_height_um(normals, um_per_px=um_per_px)
    ra_um = float(np.mean(np.abs(height_um)))
    rq_um = float(np.sqrt(np.mean(height_um * height_um)))
    return PhotometricStereoResult(
        normals=normals,
        albedo=albedo,
        roughness_index=roughness_index,
        height_um=height_um,
        roughness_ra_um=ra_um,
        roughness_rq_um=rq_um,
    )


def _find_frame(
    frames: Mapping[str, FrameReconstruction],
    *substrings: str,
) -> FrameReconstruction | None:
    for name, rec in frames.items():
        low = name.lower()
        if any(sub in low for sub in substrings):
            return rec
    return None


def _extract_ps_frames(frames: Mapping[str, FrameReconstruction]) -> dict[str, np.ndarray]:
    """Match both legacy `ps_north..west` and firmware `01_WHITE_N..04_WHITE_W` names."""
    ps_frames: dict[str, np.ndarray] = {}
    for name, rec in frames.items():
        low = name.lower()
        if "ps_" in low or "photometric" in low:
            for d in ("north", "east", "south", "west"):
                if d in low:
                    ps_frames[d] = rec.rgb_linear
                    break
        elif "white_n" in low or low.endswith("_n.raw10"):
            ps_frames["north"] = rec.rgb_linear
        elif "white_e" in low or low.endswith("_e.raw10"):
            ps_frames["east"] = rec.rgb_linear
        elif "white_s" in low or low.endswith("_s.raw10"):
            ps_frames["south"] = rec.rgb_linear
        elif "white_w" in low or low.endswith("_w.raw10"):
            ps_frames["west"] = rec.rgb_linear
    return ps_frames


def _subtract_dark(rec: FrameReconstruction, dark: FrameReconstruction | None) -> FrameReconstruction:
    if dark is None or float(np.mean(dark.rgb_linear)) < 8.0:
        return rec
    rgb = np.maximum(rec.rgb_linear - dark.rgb_linear, 0.0)
    ir = np.maximum(rec.ir_linear - dark.ir_linear, 0.0)
    rgbir = np.maximum(rec.rgbir_demosaiced - dark.rgbir_demosaiced, 0.0)
    return FrameReconstruction(rgb_linear=rgb, ir_linear=ir, rgbir_demosaiced=rgbir)


def fuse_frames(
    reconstructed_frames: Mapping[str, FrameReconstruction],
    light_vectors: np.ndarray | None = None,
    white_point: float = 1023.0,
    lcal: Any | None = None,
    telemetry: Mapping[str, Any] | None = None,
) -> FusionResult:
    """Fuse reconstructed multi-spectral/polarized frames into metrics and previews."""
    metrics: dict[str, float | int | str | bool | None] = {
        "frame_count": len(reconstructed_frames),
    }
    previews: dict[str, np.ndarray] = {}

    dark_frame = _find_frame(reconstructed_frames, "dark")
    if dark_frame is not None:
        dark_mean_rgb = float(np.mean(dark_frame.rgb_linear))
        dark_mean_ir = float(np.mean(dark_frame.ir_linear))
        metrics["dark_mean_rgb"] = dark_mean_rgb
        metrics["dark_mean_ir"] = dark_mean_ir
        metrics["dark_seal_ok"] = dark_mean_rgb < 120.0

    def _clean(rec: FrameReconstruction | None) -> FrameReconstruction | None:
        return _subtract_dark(rec, dark_frame) if rec is not None else None

    xpol = _clean(_find_frame(reconstructed_frames, "xpol", "cross_pol", "cross"))
    ppol = _clean(_find_frame(reconstructed_frames, "ppol", "parallel"))
    uv_frame = _clean(_find_frame(reconstructed_frames, "405", "uv", "fluor"))
    blue_frame = _clean(_find_frame(reconstructed_frames, "450", "blue"))
    green_frame = _clean(_find_frame(reconstructed_frames, "525", "green"))
    amber_frame = _clean(_find_frame(reconstructed_frames, "590", "amber"))
    red_frame = _clean(_find_frame(reconstructed_frames, "660", "deep_red", "red"))
    nir_frame = _clean(_find_frame(reconstructed_frames, "850", "nir"))

    ps_raw = _extract_ps_frames(reconstructed_frames)
    ps_frames: dict[str, np.ndarray] = {}
    for d, arr in ps_raw.items():
        if dark_frame is not None and float(np.mean(dark_frame.rgb_linear)) >= 8.0:
            ps_frames[d] = np.maximum(arr - dark_frame.rgb_linear, 0.0)
        else:
            ps_frames[d] = arr

    # Synthesize Parallel-Pol white as mean of N/E/S/W directional white frames when not explicit
    if ppol is None and len(ps_frames) >= 4:
        ppol_rgb = sum(ps_frames[d] for d in ("north", "east", "south", "west")) / 4.0
        ppol_ir = np.zeros(ppol_rgb.shape[:2], dtype=np.float32)
        ppol_rgbir = np.concatenate([ppol_rgb, ppol_ir[..., None]], axis=-1)
        ppol = FrameReconstruction(rgb_linear=ppol_rgb, ir_linear=ppol_ir, rgbir_demosaiced=ppol_rgbir)

    ref_rec = xpol or ppol or red_frame or nir_frame
    if ref_rec is None:
        return FusionResult(metrics=metrics, previews=previews, photometric_stereo=None)

    h, w = ref_rec.rgb_linear.shape[:2]
    ptfe_roi = tuple(lcal.ptfe_roi) if (lcal is not None and hasattr(lcal, "ptfe_roi")) else None
    fref_roi = tuple(lcal.fref_roi) if (lcal is not None and hasattr(lcal, "fref_roi")) else None
    um_per_px = float(lcal.um_per_px) if (lcal is not None and hasattr(lcal, "um_per_px")) else 30.0

    # Inner circular skin mask & automatic hair mask
    skin_mask = _build_inner_skin_mask(h, w, ptfe_roi=ptfe_roi, fref_roi=fref_roi)
    xpol_luma = (xpol.rgb_linear[:, :, 1] / white_point) if xpol is not None else (ref_rec.rgb_linear.mean(axis=2) / white_point)
    hair_mask = _detect_hair_mask(xpol_luma, skin_mask)
    analysis_mask = skin_mask & (~hair_mask)
    if not np.any(analysis_mask):
        analysis_mask = skin_mask
    metrics["hair_fraction_pct"] = float(100.0 * np.sum(hair_mask) / max(int(np.sum(skin_mask)), 1))

    # Optional PTFE / Ruby radiometric normalization factors
    def _ptfe_norm(rec: FrameReconstruction) -> float:
        if ptfe_roi is None or ptfe_roi[2] < 8 or ptfe_roi[3] < 8:
            return white_point
        x0, y0, rw, rh = ptfe_roi
        patch = rec.rgb_linear[max(0, y0) : min(h, y0 + rh), max(0, x0) : min(w, x0 + rw)]
        if patch.size == 0:
            return white_point
        med = float(np.median(patch))
        p95 = float(np.percentile(rec.rgb_linear, 95))
        return med if (med > 20.0 and med >= p95 * 0.85) else white_point

    # 1. Cross-Polarized RGB, ITA°, Melanin & Tone Uniformity
    if xpol is not None:
        wp_x = _ptfe_norm(xpol)
        r = np.maximum(xpol.rgb_linear[:, :, 0] / wp_x, 1e-4)
        g = np.maximum(xpol.rgb_linear[:, :, 1] / wp_x, 1e-4)
        b = np.maximum(xpol.rgb_linear[:, :, 2] / wp_x, 1e-4)

        metrics["xpol_mean_r"] = float(np.mean(r[analysis_mask]))
        metrics["xpol_mean_g"] = float(np.mean(g[analysis_mask]))
        metrics["xpol_mean_b"] = float(np.mean(b[analysis_mask]))
        metrics["melanin_index"] = float(np.mean(np.log10(1.0 / r[analysis_mask])))
        metrics["erythema_index"] = float(np.mean(np.log10(r[analysis_mask] / g[analysis_mask])))
        metrics["ita_angle_deg"] = _rgb_to_ita_deg(np.stack([r, g, b], axis=-1), analysis_mask)

        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        lum_mean = max(float(np.mean(lum[analysis_mask])), 1e-5)
        lum_std = float(np.std(lum[analysis_mask]))
        metrics["tone_uniformity"] = float(np.clip(1.0 - lum_std / lum_mean, 0.0, 1.0))

        # Local pigment spot segmentation
        mel_map = np.log10(1.0 / r)
        mel_bg = _gaussian_blur_2d_fft(mel_map, max(min(h, w) * 0.03, 3.0))
        mel_diff = mel_map - mel_bg
        spots = analysis_mask & (mel_diff > 0.06)
        metrics["pigment_spot_area_pct"] = float(100.0 * np.sum(spots) / max(int(np.sum(analysis_mask)), 1))
        previews["xpol_rgb"] = linear_rgb_to_srgb_uint8(xpol.rgb_linear, wp_x)
        previews["melanin_map"] = _scalar_to_heatmap_rgb(mel_map, 0.15, 0.95, palette="amber")

    # 2. Mexameter 850/660 Melanin & 450/660 Superficial Pigment Ratio
    if nir_frame is not None and red_frame is not None:
        r_850 = np.maximum(nir_frame.ir_linear / _ptfe_norm(nir_frame), 1e-4)
        r_660 = np.maximum(red_frame.rgb_linear[:, :, 0] / _ptfe_norm(red_frame), 1e-4)
        mi_map = 1000.0 * np.log10(r_850 / r_660)
        metrics["mexameter_melanin_index"] = float(np.mean(mi_map[analysis_mask]))
        previews["melanin_map"] = _scalar_to_heatmap_rgb(mi_map, -50.0, 500.0, palette="amber")

    if blue_frame is not None and red_frame is not None:
        r_450 = np.maximum(blue_frame.rgb_linear[:, :, 2] / _ptfe_norm(blue_frame), 1e-4)
        r_660 = np.maximum(red_frame.rgb_linear[:, :, 0] / _ptfe_norm(red_frame), 1e-4)
        metrics["superficial_pigment_ratio"] = float(np.mean(np.log10(r_660[analysis_mask] / r_450[analysis_mask])))

    # 3. 3-Band Modified Beer-Lambert Redness / Hemoglobin Unmixing (525 / 590 / 660 nm)
    if green_frame is not None and amber_frame is not None and red_frame is not None:
        r_525 = np.maximum(green_frame.rgb_linear[:, :, 1] / _ptfe_norm(green_frame), 1e-4)
        r_590 = np.maximum(0.5 * (amber_frame.rgb_linear[:, :, 0] + amber_frame.rgb_linear[:, :, 1]) / _ptfe_norm(amber_frame), 1e-4)
        r_660 = np.maximum(red_frame.rgb_linear[:, :, 0] / _ptfe_norm(red_frame), 1e-4)
        od = np.stack([-np.log(r_525), -np.log(r_590), -np.log(r_660)], axis=-1)
        conc = np.tensordot(od, _MBL_INV.T, axes=([2], [0]))  # [mel, hb_oxy, hb_deoxy]
        hb_oxy = conc[:, :, 1]
        hb_deoxy = conc[:, :, 2]
        metrics["hb_oxy_index"] = float(np.mean(hb_oxy[analysis_mask]))
        metrics["hb_deoxy_index"] = float(np.mean(hb_deoxy[analysis_mask]))
        metrics["narrowband_erythema_index"] = float(np.mean(1000.0 * np.log10(r_660[analysis_mask] / r_525[analysis_mask])))
        high_red = analysis_mask & (hb_oxy > float(np.mean(hb_oxy[analysis_mask]) + 0.15))
        metrics["redness_area_pct"] = float(100.0 * np.sum(high_red) / max(int(np.sum(analysis_mask)), 1))
        previews["erythema_map"] = _scalar_to_heatmap_rgb(hb_oxy, -0.2, 1.2, palette="red")
    elif xpol is not None:
        r = np.maximum(xpol.rgb_linear[:, :, 0] / white_point, 1e-4)
        g = np.maximum(xpol.rgb_linear[:, :, 1] / white_point, 1e-4)
        ei = np.log10(r / g)
        previews["erythema_map"] = _scalar_to_heatmap_rgb(ei, -0.1, 0.5, palette="red")

    # 4. Parallel-Pol & Specular Gloss Separation
    if ppol is not None:
        metrics["ppol_mean_luminance"] = float(np.mean(ppol.rgb_linear) / white_point)
        previews["ppol_rgb"] = linear_rgb_to_srgb_uint8(ppol.rgb_linear, white_point)

    if xpol is not None and ppol is not None:
        specular = np.maximum(ppol.rgb_linear - xpol.rgb_linear, 0.0)
        spec_mean = float(np.mean(specular) / white_point)
        ppol_mean = max(float(np.mean(ppol.rgb_linear) / white_point), 1e-6)
        metrics["specular_mean"] = spec_mean
        metrics["specular_ratio"] = spec_mean / ppol_mean
        spec_lum = specular.mean(axis=2) / white_point
        metrics["high_shine_area_pct"] = float(100.0 * np.sum(analysis_mask & (spec_lum > 0.12)) / max(int(np.sum(analysis_mask)), 1))
        previews["specular"] = linear_rgb_to_srgb_uint8(specular * 2.0, white_point)

    # 5. NIR Metrics
    ir_source = nir_frame if nir_frame is not None else xpol
    if ir_source is not None:
        ir_norm = np.maximum(ir_source.ir_linear / white_point, 1e-4)
        metrics["nir_mean"] = float(np.mean(ir_norm))
        metrics["nir_std"] = float(np.std(ir_norm))
        if xpol is not None:
            r_mean = max(float(np.mean(xpol.rgb_linear[:, :, 0]) / white_point), 1e-4)
            metrics["nir_to_red_ratio"] = float(np.mean(ir_norm)) / r_mean
        previews["nir"] = linear_gray_to_uint8(ir_source.ir_linear, white_point)

    # 6. 405 nm Porphyrin Fluorescence & Cosmetic Residue Screen
    porph_mask: np.ndarray | None = None
    if uv_frame is not None:
        f_ruby = 1.0
        if fref_roi is not None and fref_roi[2] >= 8 and fref_roi[3] >= 8:
            x0, y0, rw, rh = fref_roi
            fp = uv_frame.rgb_linear[max(0, y0) : min(h, y0 + rh), max(0, x0) : min(w, x0 + rw), 0]
            if fp.size > 0 and float(np.median(fp)) > 5.0:
                f_ruby = float(np.median(fp)) / white_point
        if ptfe_roi is not None and ptfe_roi[2] >= 8 and ptfe_roi[3] >= 8:
            x0, y0, rw, rh = ptfe_roi
            pp = uv_frame.rgb_linear[max(0, y0) : min(h, y0 + rh), max(0, x0) : min(w, x0 + rw)]
            if pp.size > 0:
                metrics["uv405_ptfe_bleed_pct"] = float(100.0 * np.median(pp) / white_point)

        uv_r = uv_frame.rgb_linear[:, :, 0] / white_point
        uv_g = uv_frame.rgb_linear[:, :, 1] / white_point
        f_porph = np.maximum(0.0, uv_r - 0.65 * uv_g) / max(f_ruby, 0.05)
        porph_mask = analysis_mask & (f_porph > 0.12)
        metrics["fluorescence_405nm_mean"] = float(np.mean(uv_frame.rgb_linear) / white_point)
        metrics["porphyrin_area_pct"] = float(100.0 * np.sum(porph_mask) / max(int(np.sum(analysis_mask)), 1))
        metrics["cosmetic_residue_flag"] = bool(float(np.mean(uv_g[analysis_mask])) > 0.35)
        previews["fluorescence_405nm"] = linear_rgb_to_srgb_uint8(uv_frame.rgb_linear, white_point)

    # 7. Near-Field Photometric Stereo, 3D Height Map, Pores & Fine Lines
    ps_result: PhotometricStereoResult | None = None
    if len(ps_frames) >= 3:
        ps_result = (
            _compute_near_field_ps(ps_frames, um_per_px=um_per_px)
            if len(ps_frames) == 4 and min(h, w) >= 32
            else compute_photometric_stereo_normals(ps_frames, light_vectors)
        )
        metrics["ps_roughness_index"] = ps_result.roughness_index
        metrics["ps_albedo_mean"] = float(np.mean(ps_result.albedo) / white_point)
        previews["normal_map"] = normals_to_rgb_uint8(ps_result.normals)

        if ps_result.height_um is not None:
            z = ps_result.height_um
            metrics["roughness_ra_um"] = ps_result.roughness_ra_um
            metrics["roughness_rq_um"] = ps_result.roughness_rq_um
            previews["relief_map"] = _scalar_to_heatmap_rgb(z, -40.0, 40.0, palette="relief")

            # Pore pit detection (concave depressions > 12 µm below local mean)
            z_local = _gaussian_blur_2d_fft(z, 6.0)
            pit = analysis_mask & ((z_local - z) > 12.0)
            pore_area_pct = float(100.0 * np.sum(pit) / max(int(np.sum(analysis_mask)), 1))
            metrics["pore_area_pct"] = pore_area_pct
            if porph_mask is not None and np.any(pit):
                metrics["congested_pore_pct"] = float(100.0 * np.sum(pit & porph_mask) / np.sum(pit))

            # Fine-line furrow metric (high negative curvature density)
            gy, gx = np.gradient(z)
            grad_mag = np.sqrt(gx * gx + gy * gy)
            metrics["fine_line_density"] = float(np.mean(grad_mag[analysis_mask]) / max(um_per_px, 1.0))

    # 8. Telemetry Flags & Capacitive Hydration Index
    if telemetry is not None:
        tof_mm = telemetry.get("tof_distance_mm")
        if tof_mm is not None:
            metrics["blanching_warning"] = bool(float(tof_mm) < 38.5)
        hydr_pf = telemetry.get("hydration_pf")
        if hydr_pf is not None:
            c_air = float(getattr(lcal, "fdc1004_c_air", 0.0) or 0.0)
            c_ptfe = float(getattr(lcal, "fdc1004_c_ptfe", 0.0) or 0.0)
            if c_ptfe > c_air + 0.1:
                idx = 100.0 * (float(hydr_pf) - c_air) / (c_ptfe - c_air)
            else:
                idx = float(hydr_pf) * 4.0
            metrics["hydration_index"] = float(np.clip(idx, 0.0, 100.0))

    return FusionResult(
        metrics=metrics,
        previews=previews,
        photometric_stereo=ps_result,
    )


def save_preview_images(previews: Mapping[str, np.ndarray], out_dir: Path) -> dict[str, str]:
    """Write preview PNG images to `out_dir` and return mapping of name -> filename."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for name, arr in previews.items():
        filename = f"{name}.png"
        Image.fromarray(arr).save(out_dir / filename)
        written[name] = filename
    return written
