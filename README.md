# loupe-core

Open-source linear 4×4 RGB-IR imaging pipeline, offline `.loupe` cryptographic verifier, and PostgreSQL background worker for the **Loupe**.

## Pipeline Stages

Implements the linear reconstruction pipeline specified in `08_Factory_Camera_Calibration_Spec.md`:

```text
RAW10 Unpack → BLC → 4×4 BPC → LSC Mesh (Bilinear) → 4×4 RGB-IR Demosaic → CCM (3×4) → Brown-Conrady Undistort (K, D) → Multi-Frame Fusion & Photometric Stereo
```

## CLI Usage

```bash
# Process a .loupe capture archive locally
loupe-core process capture.loupe --out ./out_dir [--ca-pub loupe-factory-ca-v1.pub] [--skip-verify]

# Verify a .loupe capture archive offline
loupe-core verify capture.loupe --ca-pub loupe-factory-ca-v1.pub

# Run the PostgreSQL background worker (reads DATABASE_URL, STORAGE_DRIVER, AI_BASE_URL, etc.)
loupe-core worker
```
