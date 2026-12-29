"""Tests for storage backends, optional AI Feedback Gateway, and PostgreSQL worker."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from loupe_core.ai_gateway import AIFeedbackGateway
from loupe_core.storage import (
    LocalStorageBackend,
    S3StorageBackend,
    create_storage_backend_from_env,
)
from loupe_core.worker import LoupeWorker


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
    def __init__(self, jobs: list[tuple[Any, ...]]) -> None:
        self._jobs = jobs
        self.executed: list[tuple[str, Any]] = []
        self._last_row: tuple[Any, ...] | None = None

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self.executed.append((sql, params))
        if "FOR UPDATE SKIP LOCKED" in sql:
            self._last_row = self._jobs.pop(0) if self._jobs else None
        else:
            self._last_row = None

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._last_row


class _FakeConn:
    def __init__(self, jobs: list[tuple[Any, ...]]) -> None:
        self.cursor_obj = _FakeCursor(jobs)
        self.commits = 0
        self.rollbacks = 0

    def cursor(self) -> _FakeCursor:
        return self.cursor_obj

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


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
