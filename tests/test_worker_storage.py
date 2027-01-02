"""Tests for storage backends, optional AI Feedback Gateway, and PostgreSQL worker."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import psycopg
import pytest

from loupe_core.ai_gateway import AIFeedbackGateway
from loupe_core.archive import VerificationError
from loupe_core.storage import (
    LocalStorageBackend,
    S3StorageBackend,
    create_storage_backend_from_env,
)
from loupe_core.worker import JobRecord, LoupeWorker


def test_local_storage_backend_and_traversal_guard(tmp_path: Path) -> None:
    store = LocalStorageBackend(tmp_path)
    key = store.put_bytes("captures/test.loupe", b"hello-loupe")
    assert key == "captures/test.loupe"
    assert store.exists(key) is True
    assert store.get_bytes(key) == b"hello-loupe"

    with pytest.raises(ValueError, match="escapes base directory"):
        store.put_bytes("../escape.txt", b"nope")


def test_s3_storage_backend_mocked() -> None:
    mock_client = MagicMock()
    mock_client.get_object.return_value = {"Body": io.BytesIO(b"s3-data")}
    store = S3StorageBackend(bucket="loupe-captures", client=mock_client)

    assert store.put_bytes("a/b.loupe", b"s3-data") == "a/b.loupe"
    mock_client.put_object.assert_called_once()
    assert store.get_bytes("a/b.loupe") == b"s3-data"
    assert store.exists("a/b.loupe") is True


def test_create_storage_from_env(tmp_path: Path) -> None:
    local = create_storage_backend_from_env(
        {"STORAGE_DRIVER": "local", "LOCAL_STORAGE_DIR": str(tmp_path)}
    )
    assert isinstance(local, LocalStorageBackend)


def test_ai_gateway_disabled_and_enabled() -> None:
    disabled = AIFeedbackGateway(base_url="")
    assert disabled.enabled is False
    assert disabled.generate_feedback({"melanin_index": 0.4}) is None

    enabled = AIFeedbackGateway(base_url="https://ai.loupe.care/v1", api_key="sk-test")
    assert enabled.enabled is True

    fake_resp = MagicMock()
    fake_resp.read.return_value = json.dumps(
        {"choices": [{"message": {"content": "Even melanin distribution observed."}}]}
    ).encode("utf-8")
    fake_resp.__enter__.return_value = fake_resp

    with patch("urllib.request.urlopen", return_value=fake_resp) as mock_open:
        md = enabled.generate_feedback({"melanin_index": 0.42})
        assert md == "Even melanin distribution observed."
        req = mock_open.call_args[0][0]
        assert req.full_url == "https://ai.loupe.care/v1/chat/completions"
        assert req.headers["Authorization"] == "Bearer sk-test"


class _FakeCursor:
    def __init__(
        self,
        jobs: list[tuple[Any, ...]],
        *,
        update_rowcount: int = 1,
        reap_requeued_count: int = 0,
        reap_failed_rows: list[tuple[Any, ...]] | None = None,
    ) -> None:
        self._jobs = jobs
        self.executed: list[tuple[str, Any]] = []
        self._last_row: tuple[Any, ...] | None = None
        self._last_rows: list[tuple[Any, ...]] = []
        self.rowcount: int = 0
        self._update_rowcount = update_rowcount
        self._reap_requeued_count = reap_requeued_count
        self._reap_failed_rows = list(reap_failed_rows or [])

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self.executed.append((sql, params))
        if "FOR UPDATE SKIP LOCKED" in sql:
            self._last_row = self._jobs.pop(0) if self._jobs else None
            self.rowcount = 1 if self._last_row is not None else 0
        elif "Stale lock reaped; requeued" in sql:
            self._last_row = None
            self.rowcount = self._reap_requeued_count
        elif "Stale lock reaped; max attempts exceeded" in sql and "RETURNING" in sql:
            self._last_rows = list(self._reap_failed_rows)
            self._reap_failed_rows.clear()
            self.rowcount = len(self._last_rows)
        elif "UPDATE analysis_results" in sql:
            self._last_row = None
            self.rowcount = self._update_rowcount
        else:
            self._last_row = None
            self.rowcount = 1

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._last_row

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._last_rows


class _FakeConn:
    def __init__(
        self,
        jobs: list[tuple[Any, ...]],
        *,
        update_rowcount: int = 1,
        reap_requeued_count: int = 0,
        reap_failed_rows: list[tuple[Any, ...]] | None = None,
    ) -> None:
        self.cursor_obj = _FakeCursor(
            jobs,
            update_rowcount=update_rowcount,
            reap_requeued_count=reap_requeued_count,
            reap_failed_rows=reap_failed_rows,
        )
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def cursor(self) -> _FakeCursor:
        return self.cursor_obj

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1

    def close(self) -> None:
        self.closed = True


def test_worker_processes_capture_job_and_writes_results(
    tmp_path: Path,
    synthetic_loupe_bundle: dict[str, Any],
) -> None:
    store = LocalStorageBackend(tmp_path / "store")
    archive_key = store.put_bytes(
        "captures/cap-123.loupe", synthetic_loupe_bundle["archive_bytes"]
    )

    jobs = [
        (
            1,
            "process_capture",
            {"capture_id": "cap-123", "archive_storage_key": archive_key},
            0,
            3,
        )
    ]
    conn = _FakeConn(jobs)

    ai_gateway = MagicMock(spec=AIFeedbackGateway)
    ai_gateway.enabled = True
    ai_gateway.generate_feedback.return_value = "Mock AI summary."

    worker = LoupeWorker(
        conn=conn,
        storage=store,
        ai_gateway=ai_gateway,
        factory_ca_pub=str(synthetic_loupe_bundle["ca_pub_path"]),
        worker_id="test-worker",
    )

    assert worker.run_once() is True
    assert worker.run_once() is False  # queue is now empty

    # Verify FOR UPDATE SKIP LOCKED was executed
    sqls = [sql for sql, _ in conn.cursor_obj.executed]
    assert any("FOR UPDATE SKIP LOCKED" in s for s in sqls)
    assert any("INSERT INTO analysis_results" in s for s in sqls)
    assert any("UPDATE jobs SET status = 'done'" in s for s in sqls)

    # Verify preview PNGs were uploaded to storage
    assert store.exists("results/cap-123/xpol_rgb.png")
    assert store.exists("results/cap-123/normal_map.png")
    ai_gateway.generate_feedback.assert_called_once()


def test_mark_job_failed_updates_existing_analysis_result(tmp_path: Path) -> None:
    store = LocalStorageBackend(tmp_path / "store")
    conn = _FakeConn([], update_rowcount=1)
    worker = LoupeWorker(conn=conn, storage=store, worker_id="test-worker")

    job = JobRecord(
        id=42,
        job_type="process_capture",
        payload={"capture_id": "cap-1", "analysis_result_id": "res-99"},
        attempts=3,
        max_attempts=3,
    )
    worker._mark_job_failed(job, RuntimeError("boom"))

    sqls = [sql for sql, _ in conn.cursor_obj.executed]
    assert any("UPDATE analysis_results" in s and "status = 'failed'" in s for s in sqls)
    assert not any("INSERT INTO analysis_results" in s for s in sqls)

    update_call = next(
        params for sql, params in conn.cursor_obj.executed if "UPDATE analysis_results" in sql
    )
    assert update_call[-1] == "res-99"
    assert "RuntimeError: boom" in update_call[1]
    assert conn.commits == 1


def test_mark_job_failed_falls_back_to_insert_when_update_misses(tmp_path: Path) -> None:
    store = LocalStorageBackend(tmp_path / "store")
    conn = _FakeConn([], update_rowcount=0)
    worker = LoupeWorker(conn=conn, storage=store, worker_id="test-worker")

    job = JobRecord(
        id=43,
        job_type="process_capture",
        payload={"capture_id": "cap-2", "analysis_result_id": "missing-res"},
        attempts=1,
        max_attempts=3,
    )
    # VerificationError does not retry even when attempts < max_attempts
    worker._mark_job_failed(job, VerificationError("bad sig"))

    sqls = [sql for sql, _ in conn.cursor_obj.executed]
    assert any("UPDATE analysis_results" in s for s in sqls)
    assert any("INSERT INTO analysis_results" in s for s in sqls)


def test_mark_job_failed_inserts_when_no_analysis_result_id(tmp_path: Path) -> None:
    store = LocalStorageBackend(tmp_path / "store")
    conn = _FakeConn([])
    worker = LoupeWorker(conn=conn, storage=store, worker_id="test-worker")

    job = JobRecord(
        id=44,
        job_type="process_capture",
        payload={"capture_id": "cap-3"},
        attempts=3,
        max_attempts=3,
    )
    worker._mark_job_failed(job, RuntimeError("disk full"))

    sqls = [sql for sql, _ in conn.cursor_obj.executed]
    assert not any("UPDATE analysis_results" in s for s in sqls)
    assert any("INSERT INTO analysis_results" in s for s in sqls)


def test_reap_stale_locks_requeues_and_fails_exhausted(tmp_path: Path) -> None:
    store = LocalStorageBackend(tmp_path / "store")
    conn = _FakeConn(
        [],
        update_rowcount=1,
        reap_requeued_count=2,
        reap_failed_rows=[
            (10, {"capture_id": "cap-stale-1", "analysis_result_id": "res-stale-1"}),
            (11, json.dumps({"capture_id": "cap-stale-2"})),
        ],
    )
    worker = LoupeWorker(
        conn=conn,
        storage=store,
        worker_id="test-worker",
        stale_lock_seconds=300.0,
    )

    requeued, failed = worker.reap_stale_locks()
    assert (requeued, failed) == (2, 2)
    assert conn.commits == 1

    sqls = [sql for sql, _ in conn.cursor_obj.executed]
    assert any("Stale lock reaped; requeued" in s for s in sqls)
    assert any("Stale lock reaped; max attempts exceeded" in s for s in sqls)
    assert any("UPDATE analysis_results" in s and "status = 'failed'" in s for s in sqls)
    assert any("INSERT INTO analysis_results" in s for s in sqls)


def test_run_forever_reconnects_on_operational_error_with_bounded_backoff(
    tmp_path: Path,
) -> None:
    store = LocalStorageBackend(tmp_path / "store")

    class _FailingConn(_FakeConn):
        def cursor(self) -> Any:
            raise psycopg.OperationalError("server closed the connection unexpectedly")

    failing_conn = _FailingConn([])
    healthy_conn = _FakeConn([])

    connect_attempts = 0

    def fake_connect() -> _FakeConn:
        nonlocal connect_attempts
        connect_attempts += 1
        if connect_attempts <= 3:
            raise psycopg.OperationalError("connection refused")
        return healthy_conn

    worker = LoupeWorker(
        conn=failing_conn,
        storage=store,
        worker_id="test-worker",
        poll_interval_s=0.01,
        stale_lock_seconds=60.0,
        connect_fn=fake_connect,
        reconnect_base_delay_s=1.0,
        reconnect_max_delay_s=2.5,
    )

    sleep_calls: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)
        # Stop the loop on the first idle poll after healthy reconnect
        if seconds == worker.poll_interval_s:
            raise KeyboardInterrupt

    with patch("loupe_core.worker.time.sleep", side_effect=fake_sleep):
        with pytest.raises(KeyboardInterrupt):
            worker.run_forever()

    assert failing_conn.closed is True
    assert worker.conn is healthy_conn
    assert connect_attempts == 4
    # Backoff sequence: 1.0 -> 2.0 -> 2.5 (capped at reconnect_max_delay_s), then idle poll 0.01
    assert sleep_calls == [1.0, 2.0, 2.5, 0.01]
    # Stale locks reaped and queue polled on the new healthy connection
    healthy_sqls = [sql for sql, _ in healthy_conn.cursor_obj.executed]
    assert any("Stale lock reaped; requeued" in s for s in healthy_sqls)
    assert any("FOR UPDATE SKIP LOCKED" in s for s in healthy_sqls)


def test_run_forever_reconnects_when_connection_is_closed(tmp_path: Path) -> None:
    store = LocalStorageBackend(tmp_path / "store")
    closed_conn = _FakeConn([])
    closed_conn.closed = True
    fresh_conn = _FakeConn([])

    worker = LoupeWorker(
        conn=closed_conn,
        storage=store,
        worker_id="test-worker",
        poll_interval_s=0.05,
        connect_fn=lambda: fresh_conn,
    )

    with patch("loupe_core.worker.time.sleep", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            worker.run_forever()

    assert worker.conn is fresh_conn
    assert any("FOR UPDATE SKIP LOCKED" in sql for sql, _ in fresh_conn.cursor_obj.executed)
