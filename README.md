# loupe-core

Open-source linear 4×4 RGB-IR imaging pipeline, offline `.loupe` cryptographic verifier, `LCAL` v1 calibration parser, and PostgreSQL background worker for **Artaria Loupe** (`AGPL-3.0`).

`loupe-core` runs identically on local workstations (CLI), self-hosted [`loupe-server`](https://github.com/Loupe-care/loupe-server) instances, and Loupe Cloud so every optical reconstruction is transparent and reproducible.

---

## Key Capabilities

- **Linear 4×4 RGB-IR Reconstruction (`pipeline.py`):**
  ```text
  RAW10 Unpack → BLC → 4×4 BPC → LSC Mesh (Bilinear) → 4×4 RGB-IR Demosaic → CCM (3×4) → Brown-Conrady Undistort (K, D) → Multi-Frame Fusion & Photometric Stereo
  ```
- **Multi-Frame Fusion & Preview Export (`fusion.py`):** Combines calibrated multi-illumination frames into analysis metrics and preview artifacts (`metrics.json` + images).
- **Offline Cryptographic Verification (`archive.py`):** Verifies `.loupe` capture archives offline using the Ed25519 Factory Root CA certificate chain, ECDSA P-256 device signature, and SHA-256 frame digests.
- **Factory Calibration Parsing (`lcal.py`):** Decodes `LCAL` v1 binary calibration blobs embedded in `.loupe` archives (black-level, bad-pixel, intrinsics/distortion, CCM, light vectors, and LSC meshes).
- **PostgreSQL Background Worker (`worker.py`):** Polls the `jobs` table using `SELECT ... FOR UPDATE SKIP LOCKED` for `process_capture` and `ai_feedback` jobs, with pluggable local disk or S3-compatible object storage (`storage.py`) and optional stateless OpenAI-compatible AI feedback (`ai_gateway.py`).

---

## Requirements & Installation

- Python **3.11+**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the test suite:

```bash
pytest -v
```

### Docker

The included `Dockerfile` builds a `python:3.12-slim` container that runs `loupe-core worker` by default:

```bash
docker build -t loupe-core:local .
```

---

## CLI Reference

```text
loupe-core [--version] {process,verify,worker} ...
```

### Process a `.loupe` Archive Locally

Runs verification (unless `--skip-verify` is passed), linear reconstruction, and multi-frame fusion, writing preview images and `metrics.json` into `--out`:

```bash
loupe-core process capture.loupe --out ./out_dir [--ca-pub loupe-factory-ca-v1.pub] [--skip-verify]
```

### Verify a `.loupe` Archive Offline

Validates the archive's certificate chain, device signature, and frame hashes, printing a JSON report (`valid`, `device_serial`, `capture_counter`, `ca_key_id`, `lcal_sha256`, `frame_count`, `lcal_present`):

```bash
loupe-core verify capture.loupe [--ca-pub loupe-factory-ca-v1.pub]
```

### Run the Background Worker

Starts the PostgreSQL job polling loop used by [`loupe-server`](https://github.com/Loupe-care/loupe-server):

```bash
loupe-core worker
```

---

## Worker Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DATABASE_URL` | *(required)* | PostgreSQL connection string for polling `jobs` and writing `analysis_results`. |
| `WORKER_POLL_INTERVAL_S` | `2.0` | Polling interval in seconds when the queue is empty. |
| `FACTORY_CA_PUB_PATH` | *(unset)* | Optional path to a Factory CA Ed25519 public key file override. |
| `STORAGE_DRIVER` | `local` | Object storage backend: `local` (filesystem) or `s3` (S3 / MinIO / Garage / R2). |
| `LOCAL_STORAGE_DIR` | `/data/captures` | Base directory when `STORAGE_DRIVER=local`. |
| `S3_BUCKET` | `loupe-captures` | Target bucket name when `STORAGE_DRIVER=s3`. |
| `S3_ENDPOINT` | *(unset)* | Custom S3 endpoint URL (e.g., `http://minio:9000`). |
| `S3_ACCESS_KEY` | *(unset)* | S3 access key ID. |
| `S3_SECRET_KEY` | *(unset)* | S3 secret access key. |
| `S3_REGION` | `us-east-1` | AWS/S3 signing region. |
| `AI_BASE_URL` | *(unset)* | Optional OpenAI-compatible base URL (e.g., Loupe AI gateway, Ollama, vLLM). Leave blank for 100% offline operation. |
| `AI_API_KEY` | *(unset)* | Bearer token sent to `AI_BASE_URL`. |
| `AI_MODEL` | `loupe-skin-vision-v1` | Model identifier sent in `/chat/completions` requests. |

---

## Repository Layout

```text
loupe-core/
├── Dockerfile                # Production worker image (python:3.12-slim)
├── pyproject.toml            # Packaging, dependencies, and pytest config
├── src/loupe_core/
│   ├── ai_gateway.py         # Optional stateless OpenAI-compatible feedback client
│   ├── archive.py            # .loupe archive loader & offline cryptographic verifier
│   ├── cli.py                # `loupe-core` CLI entry point (process / verify / worker)
│   ├── fusion.py             # Multi-frame fusion, photometric stereo & preview export
│   ├── lcal.py               # LCAL v1 binary calibration parser
│   ├── pipeline.py           # Linear 4×4 RGB-IR RAW10 reconstruction pipeline
│   ├── storage.py            # Local filesystem & S3-compatible storage backends
│   └── worker.py             # PostgreSQL SKIP LOCKED background worker
└── tests/                    # Unit & integration test suite
```

---

## Related Repositories

| Repository | Description |
| :--- | :--- |
| [`Loupe-care/loupe-server`](https://github.com/Loupe-care/loupe-server) | Open-source self-hostable FastAPI backend + Docker Compose stack |
| [`Loupe-care/loupe-app`](https://github.com/Loupe-care/loupe-app) | Cross-platform Desktop + Mobile client (Tauri v2 + `loupe-client-core`) |
| [loupe.care](https://loupe.care) | Product overview, documentation, and downloads |

## License & Trademarks

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [`LICENSE`](LICENSE). Use of the **Artaria** and **Artaria Loupe** names and logos is governed by [`TRADEMARKS.md`](TRADEMARKS.md).
