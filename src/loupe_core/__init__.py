"""Loupe open-source linear 4x4 RGB-IR imaging pipeline and worker."""

__version__ = "0.1.0"

from loupe_core.archive import (
    LoupeArchive,
    VerificationError,
    VerificationResult,
    load_archive,
    verify_archive,
)
from loupe_core.fusion import (
    FusionResult,
    compute_photometric_stereo_normals,
    fuse_frames,
    linear_rgb_to_srgb_uint8,
)
from loupe_core.lcal import LCALData, parse_lcal, serialize_lcal
from loupe_core.pipeline import (
    DEFAULT_RGBIR_4X4_PATTERN,
    FrameReconstruction,
    PipelineConfig,
    apply_blc,
    apply_bpc,
    apply_ccm,
    apply_lsc,
    demosaic_rgbir_4x4,
    pack_raw10,
    reconstruct_frame,
    undistort_brown_conrady,
    unpack_raw10,
    upsample_lsc_mesh,
)

__all__ = [
    "__version__",
    "DEFAULT_RGBIR_4X4_PATTERN",
    "FrameReconstruction",
    "FusionResult",
    "LCALData",
    "LoupeArchive",
    "PipelineConfig",
    "VerificationError",
    "VerificationResult",
    "apply_blc",
    "apply_bpc",
    "apply_ccm",
    "apply_lsc",
    "compute_photometric_stereo_normals",
    "demosaic_rgbir_4x4",
    "fuse_frames",
    "linear_rgb_to_srgb_uint8",
    "load_archive",
    "pack_raw10",
    "parse_lcal",
    "reconstruct_frame",
    "serialize_lcal",
    "undistort_brown_conrady",
    "unpack_raw10",
    "upsample_lsc_mesh",
    "verify_archive",
]
