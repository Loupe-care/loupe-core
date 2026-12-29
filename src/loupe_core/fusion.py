"""Multi-frame fusion, skin optical metrics, and photometric stereo helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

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


@dataclass
class PhotometricStereoResult:
    """Surface normals and albedo estimated from directional PS frames."""

    normals: np.ndarray  # (H, W, 3) float32 unit vectors in [-1, 1]
    albedo: np.ndarray  # (H, W) float32
    roughness_index: float  # RMS deviation from flat normal (0, 0, 1)


@dataclass
class FusionResult:
    """Fused multi-frame imagery and computed optical dermatology metrics."""

    metrics: dict[str, float | int | str | None] = field(default_factory=dict)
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

    l_used = np.stack(vecs, axis=0)  # (M, 3)
    # Normalize each light vector to unit length
    l_norms = np.linalg.norm(l_used, axis=1, keepdims=True)
    l_used = l_used / np.maximum(l_norms, 1e-6)

    pinv = np.linalg.pinv(l_used).astype(np.float32)  # (3, M)
    stack = np.stack(imgs, axis=0)  # (M, H, W)
    # Solve G = L^+ I -> shape (3, H, W) -> transpose to (H, W, 3)
    g = np.tensordot(pinv, stack, axes=([1], [0])).transpose(1, 2, 0)

    albedo = np.linalg.norm(g, axis=2).astype(np.float32)
    normals = np.zeros_like(g, dtype=np.float32)
    valid = albedo > 1e-6
    normals[valid] = g[valid] / albedo[valid, None]
    normals[~valid] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    # Ensure normals point toward the camera (+Z)
    flip = normals[:, :, 2] < 0
    normals[flip] *= -1.0

    # Surface roughness index: RMS lateral slope sqrt(nx^2 + ny^2)
    lateral_sq = normals[:, :, 0] ** 2 + normals[:, :, 1] ** 2
    roughness_index = float(np.sqrt(np.mean(lateral_sq)))

    return PhotometricStereoResult(
        normals=normals,
        albedo=albedo,
        roughness_index=roughness_index,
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


def fuse_frames(
    reconstructed_frames: Mapping[str, FrameReconstruction],
    light_vectors: np.ndarray | None = None,
    white_point: float = 1023.0,
) -> FusionResult:
    """Fuse reconstructed multi-spectral/polarized frames into metrics and previews."""
    metrics: dict[str, float | int | str | None] = {
        "frame_count": len(reconstructed_frames),
    }
    previews: dict[str, np.ndarray] = {}

    xpol = _find_frame(reconstructed_frames, "xpol", "cross")
    ppol = _find_frame(reconstructed_frames, "ppol", "parallel")
    nir_frame = _find_frame(reconstructed_frames, "850", "nir")
    uv_frame = _find_frame(reconstructed_frames, "405", "uv", "fluor")
    dark_frame = _find_frame(reconstructed_frames, "dark")

    if dark_frame is not None:
        metrics["dark_mean_rgb"] = float(np.mean(dark_frame.rgb_linear))
        metrics["dark_mean_ir"] = float(np.mean(dark_frame.ir_linear))

    if xpol is not None:
        r = np.maximum(xpol.rgb_linear[:, :, 0] / white_point, 1e-4)
        g = np.maximum(xpol.rgb_linear[:, :, 1] / white_point, 1e-4)
        b = np.maximum(xpol.rgb_linear[:, :, 2] / white_point, 1e-4)

        metrics["xpol_mean_r"] = float(np.mean(r))
        metrics["xpol_mean_g"] = float(np.mean(g))
        metrics["xpol_mean_b"] = float(np.mean(b))
        # Optical dermatology indices (linear cross-polarized reflectance)
        metrics["melanin_index"] = float(np.mean(np.log10(1.0 / r)))
        metrics["erythema_index"] = float(np.mean(np.log10(r / g)))
        previews["xpol_rgb"] = linear_rgb_to_srgb_uint8(xpol.rgb_linear, white_point)

    if ppol is not None:
        metrics["ppol_mean_luminance"] = float(np.mean(ppol.rgb_linear) / white_point)
        previews["ppol_rgb"] = linear_rgb_to_srgb_uint8(ppol.rgb_linear, white_point)

    if xpol is not None and ppol is not None:
        specular = np.maximum(ppol.rgb_linear - xpol.rgb_linear, 0.0)
        spec_mean = float(np.mean(specular) / white_point)
        ppol_mean = max(float(np.mean(ppol.rgb_linear) / white_point), 1e-6)
        metrics["specular_mean"] = spec_mean
        metrics["specular_ratio"] = spec_mean / ppol_mean
        previews["specular"] = linear_rgb_to_srgb_uint8(specular * 2.0, white_point)

    # NIR metrics from dedicated 850nm frame or fallback to xpol IR channel
    ir_source = nir_frame if nir_frame is not None else xpol
    if ir_source is not None:
        ir_norm = np.maximum(ir_source.ir_linear / white_point, 1e-4)
        metrics["nir_mean"] = float(np.mean(ir_norm))
        metrics["nir_std"] = float(np.std(ir_norm))
        if xpol is not None:
            r_mean = max(float(np.mean(xpol.rgb_linear[:, :, 0]) / white_point), 1e-4)
            metrics["nir_to_red_ratio"] = float(np.mean(ir_norm)) / r_mean
        previews["nir"] = linear_gray_to_uint8(ir_source.ir_linear, white_point)

    if uv_frame is not None:
        metrics["fluorescence_405nm_mean"] = float(
            np.mean(uv_frame.rgb_linear) / white_point
        )
        previews["fluorescence_405nm"] = linear_rgb_to_srgb_uint8(
            uv_frame.rgb_linear, white_point
        )

    # Photometric stereo directional frames (N, E, S, W)
    ps_frames: dict[str, np.ndarray] = {}
    for name, rec in reconstructed_frames.items():
        low = name.lower()
        if "ps_" in low or "photometric" in low:
            for d in ("north", "east", "south", "west"):
                if d in low:
                    ps_frames[d] = rec.rgb_linear
                    break

    ps_result: PhotometricStereoResult | None = None
    if len(ps_frames) >= 3:
        ps_result = compute_photometric_stereo_normals(ps_frames, light_vectors)
        metrics["ps_roughness_index"] = ps_result.roughness_index
        metrics["ps_albedo_mean"] = float(np.mean(ps_result.albedo) / white_point)
        previews["normal_map"] = normals_to_rgb_uint8(ps_result.normals)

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
