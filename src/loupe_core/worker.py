"""PostgreSQL background worker polling `jobs` via `SELECT ... FOR UPDATE SKIP LOCKED`."""

from __future__ import annotations

import io
import json
import logging
import os
import socket
import time
from dataclasses import dataclass
from typing import Any

from PIL import Image

from loupe_core.ai_gateway import AIFeedbackGateway
from loupe_core.archive import (
    DEFAULT_FACTORY_CA_PUBKEY_B64,
    LoupeArchive,
    VerificationError,
    load_archive,
    verify_archive,
)
from loupe_core.fusion import FusionResult, fuse_frames
from loupe_core.pipeline import PipelineConfig, reconstruct_frame
from loupe_core.storage import StorageBackend, create_storage_backend_from_env

logger = logging.getLogger(__name__)

PIPELINE_VERSION = "0.1.0"

CLAIM_JOB_SQL = """
SELECT id, job_type, payload_json, attempts, max_attempts
FROM jobs
WHERE status = 'queued'
  AND job_type IN ('process_capture', 'ai_feedback')
  AND run_after <= now()
ORDER BY id ASC
FOR UPDATE SKIP LOCKED
LIMIT 1
"""


@dataclass
class JobRecord:
    """Single row claimed from the PostgreSQL `jobs` table."""

    id: int
    job_type: str
    payload: dict[str, Any]
    attempts: int
    max_attempts: int


def process_loupe_archive(
    archive: LoupeArchive,
    factory_ca_pub: str | bytes | None = None,
    skip_verify: bool = False,
) -> tuple[FusionResult, dict[str, Any]]:
    """Run verification + full linear reconstruction + multi-frame fusion on a loaded archive."""
    verification_info: dict[str, Any] = {"skipped": skip_verify, "valid": None}
    if not skip_verify:
        vres = verify_archive(archive, factory_ca_pub=factory_ca_pub)
        verification_info = {
            "skipped": False,
            "valid": vres.valid,
            "device_serial": vres.device_serial,
            "capture_counter": vres.capture_counter,
            "ca_key_id": vres.ca_key_id,
            "lcal_sha256": vres.lcal_sha256,
        }

    # Build PipelineConfig from embedded LCAL v1 if present, else fallback defaults
    if archive.lcal is not None:
        config = archive.lcal.to_pipeline_config(lsc_group_idx=0)
        light_vectors = archive.lcal.l_vec
    else:
        width = int(archive.manifest.get("frame_width", 1124))
        height = int(archive.manifest.get("frame_height", 1364))
        config = PipelineConfig(width=width, height=height)
        light_vectors = None

    reconstructed = {}
    for frame_path, frame_bytes in sorted(archive.frames.items()):
        reconstructed[frame_path] = reconstruct_frame(frame_bytes, config)

    fusion = fuse_frames(
        reconstructed,
        light_vectors=light_vectors,
        lcal=archive.lcal,
        telemetry=archive.manifest.get("telemetry"),
    )
    fusion.metrics["device_serial"] = archive.manifest.get("device_serial")
    fusion.metrics["capture_counter"] = archive.manifest.get("capture_counter")
    fusion.metrics["signature_verified"] = verification_info["valid"]
    return fusion, verification_info


class LoupeWorker:
    """Polls PostgreSQL `jobs`, processes `.loupe` captures, and writes `analysis_results`."""

    def __init__(
        self,
        conn: Any,
        storage: StorageBackend,
        ai_gateway: AIFeedbackGateway | None = None,
        factory_ca_pub: str | bytes | None = None,
        worker_id: str | None = None,
        poll_interval_s: float = 2.0,
    ) -> None:
        self.conn = conn
        self.storage = storage
        self.ai_gateway = ai_gateway or AIFeedbackGateway.from_env()
        self.factory_ca_pub = (
            factory_ca_pub
            or os.environ.get("FACTORY_CA_PUBKEY_B64")
            or os.environ.get("FACTORY_CA_PUBKEY_PEM")
            or os.environ.get("FACTORY_CA_PUB_PATH")
            or DEFAULT_FACTORY_CA_PUBKEY_B64
        )
        self.worker_id = worker_id or f"loupe-worker-{socket.gethostname()}-{os.getpid()}"
        self.poll_interval_s = poll_interval_s

    def claim_next_job(self) -> JobRecord | None:
        """Atomically claim one queued job using `SELECT ... FOR UPDATE SKIP LOCKED`."""
        with self.conn.cursor() as cur:
            cur.execute(CLAIM_JOB_SQL)
            row = cur.fetchone()
            if row is None:
                self.conn.commit()
                return None

            job_id, job_type, payload_raw, attempts, max_attempts = row
            payload = (
                json.loads(payload_raw)
                if isinstance(payload_raw, str)
                else dict(payload_raw or {})
            )
            cur.execute(
                """
                UPDATE jobs
                SET status = 'running',
                    attempts = attempts + 1,
                    locked_at = now(),
                    locked_by = %s
                WHERE id = %s
                """,
                (self.worker_id, job_id),
            )
        self.conn.commit()
        return JobRecord(
            id=int(job_id),
            job_type=str(job_type),
            payload=payload,
            attempts=int(attempts) + 1,
            max_attempts=int(max_attempts),
        )

    def _resolve_archive_key(self, capture_id: str, payload: dict[str, Any]) -> str:
        key = payload.get("archive_storage_key")
        if key:
            return str(key)
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT archive_storage_key FROM captures WHERE id = %s",
                (capture_id,),
            )
            row = cur.fetchone()
        if not row or not row[0]:
            raise FileNotFoundError(f"No archive_storage_key found for capture {capture_id}")
        return str(row[0])

    def _upload_previews(self, capture_id: str, fusion: FusionResult) -> dict[str, str]:
        artifacts: dict[str, str] = {}
        for name, arr in fusion.previews.items():
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            key = f"results/{capture_id}/{name}.png"
            stored_key = self.storage.put_bytes(key, buf.getvalue(), content_type="image/png")
            artifacts[name] = stored_key
        return artifacts

    def _handle_process_capture(self, job: JobRecord) -> None:
        capture_id = str(job.payload["capture_id"])
        archive_key = self._resolve_archive_key(capture_id, job.payload)

        archive_bytes = self.storage.get_bytes(archive_key)
        archive = load_archive(archive_bytes)
        fusion, _ver = process_loupe_archive(
            archive,
            factory_ca_pub=self.factory_ca_pub,
            skip_verify=False,
        )
        artifacts = self._upload_previews(capture_id, fusion)

        ai_md: str | None = None
        if self.ai_gateway.enabled:
            ai_md = self.ai_gateway.generate_feedback(
                metrics=fusion.metrics,
                telemetry=archive.manifest.get("telemetry"),
            )

        analysis_result_id = job.payload.get("analysis_result_id")
        with self.conn.cursor() as cur:
            if analysis_result_id:
                cur.execute(
                    """
                    UPDATE analysis_results
                    SET pipeline_version = %s,
                        status = 'succeeded',
                        metrics_json = %s::jsonb,
                        artifacts_json = %s::jsonb,
                        ai_feedback_md = %s,
                        error_message = NULL,
                        completed_at = now()
                    WHERE id = %s
                    """,
                    (
                        PIPELINE_VERSION,
                        json.dumps(fusion.metrics),
                        json.dumps(artifacts),
                        ai_md,
                        str(analysis_result_id),
                    ),
                )
            else:
                cur.execute(
                    """
                    INSERT INTO analysis_results (
                        capture_id, pipeline_kind, pipeline_version, status,
                        metrics_json, artifacts_json, ai_feedback_md, completed_at
                    )
                    VALUES (%s, 'loupe_core_server', %s, 'succeeded', %s::jsonb, %s::jsonb, %s, now())
                    """,
                    (
                        capture_id,
                        PIPELINE_VERSION,
                        json.dumps(fusion.metrics),
                        json.dumps(artifacts),
                        ai_md,
                    ),
                )
            cur.execute("UPDATE jobs SET status = 'done', last_error = NULL WHERE id = %s", (job.id,))
        self.conn.commit()

    def _handle_ai_feedback(self, job: JobRecord) -> None:
        capture_id = str(job.payload["capture_id"])
        metrics = job.payload.get("metrics") or {}
        telemetry = job.payload.get("telemetry") or {}
        ai_md = self.ai_gateway.generate_feedback(metrics=metrics, telemetry=telemetry)
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO analysis_results (
                    capture_id, pipeline_kind, pipeline_version, status,
                    metrics_json, ai_feedback_md, completed_at
                )
                VALUES (%s, 'ai_feedback', %s, 'succeeded', %s::jsonb, %s, now())
                """,
                (capture_id, PIPELINE_VERSION, json.dumps(metrics), ai_md),
            )
            cur.execute("UPDATE jobs SET status = 'done', last_error = NULL WHERE id = %s", (job.id,))
        self.conn.commit()

    def _mark_job_failed(self, job: JobRecord, exc: Exception) -> None:
        err_msg = f"{type(exc).__name__}: {exc}"
        should_retry = job.attempts < job.max_attempts and not isinstance(exc, VerificationError)
        next_status = "queued" if should_retry else "failed"
        backoff_s = min(60 * (2 ** max(job.attempts - 1, 0)), 3600)

        with self.conn.cursor() as cur:
            cur.execute(
                """
                UPDATE jobs
                SET status = %s,
                    last_error = %s,
                    run_after = now() + (%s || ' seconds')::interval
                WHERE id = %s
                """,
                (next_status, err_msg, str(backoff_s), job.id),
            )
            if not should_retry and "capture_id" in job.payload:
                cur.execute(
                    """
                    INSERT INTO analysis_results (
                        capture_id, pipeline_kind, pipeline_version, status, error_message, completed_at
                    )
                    VALUES (%s, 'loupe_core_server', %s, 'failed', %s, now())
                    """,
                    (str(job.payload["capture_id"]), PIPELINE_VERSION, err_msg),
                )
        self.conn.commit()

    def run_once(self) -> bool:
        """Claim and execute at most one job. Returns True if a job was processed."""
        job = self.claim_next_job()
        if job is None:
            return False

        logger.info("Processing job %s (%s)", job.id, job.job_type)
        try:
            if job.job_type == "process_capture":
                self._handle_process_capture(job)
            elif job.job_type == "ai_feedback":
                self._handle_ai_feedback(job)
            else:
                raise ValueError(f"Unsupported job_type: {job.job_type}")
        except Exception as exc:
            logger.exception("Job %s failed: %s", job.id, exc)
            self.conn.rollback()
            self._mark_job_failed(job, exc)
        return True

    def run_forever(self) -> None:
        """Continuously poll for jobs until interrupted."""
        logger.info("Starting loupe-core worker %s", self.worker_id)
        while True:
            did_work = self.run_once()
            if not did_work:
                time.sleep(self.poll_interval_s)


def run_worker_from_env() -> None:
    """Connect to PostgreSQL using DATABASE_URL and start the worker loop."""
    import psycopg

    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL environment variable is required for loupe-core worker")

    storage = create_storage_backend_from_env()
    ai_gateway = AIFeedbackGateway.from_env()
    poll_interval = float(os.environ.get("WORKER_POLL_INTERVAL_S", "2.0"))

    with psycopg.connect(database_url) as conn:
        worker = LoupeWorker(
            conn=conn,
            storage=storage,
            ai_gateway=ai_gateway,
            poll_interval_s=poll_interval,
        )
        worker.run_forever()
