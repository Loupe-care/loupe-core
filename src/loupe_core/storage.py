"""Pluggable object storage adapter (local filesystem or S3 / MinIO)."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class StorageBackend(ABC):
    """Minimal object storage interface shared by local disk and S3/MinIO."""

    @abstractmethod
    def get_bytes(self, key: str) -> bytes:
        """Read an object's bytes by storage key."""

    @abstractmethod
    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        """Write an object's bytes and return its normalized storage key."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Return True if an object exists at `key`."""


class LocalStorageBackend(StorageBackend):
    """Plain filesystem storage backend for single-node self-hosting."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        cleaned = key.lstrip("/")
        target = (self.base_dir / cleaned).resolve()
        if target != self.base_dir and self.base_dir not in target.parents:
            raise ValueError(f"Storage key escapes base directory: {key!r}")
        return target

    def get_bytes(self, key: str) -> bytes:
        path = self._resolve(key)
        if not path.is_file():
            raise FileNotFoundError(f"Object not found in local storage: {key}")
        return path.read_bytes()

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key.lstrip("/")

    def exists(self, key: str) -> bool:
        return self._resolve(key).is_file()


class S3StorageBackend(StorageBackend):
    """S3-compatible object storage backend (MinIO, Garage, R2, AWS S3)."""

    def __init__(
        self,
        bucket: str,
        endpoint_url: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        region_name: str = "us-east-1",
        client: Any | None = None,
    ) -> None:
        self.bucket = bucket
        if client is not None:
            self._client = client
        else:
            import boto3

            self._client = boto3.client(
                "s3",
                endpoint_url=endpoint_url or None,
                aws_access_key_id=access_key or None,
                aws_secret_access_key=secret_key or None,
                region_name=region_name,
            )

    def get_bytes(self, key: str) -> bytes:
        resp = self._client.get_object(Bucket=self.bucket, Key=key.lstrip("/"))
        return resp["Body"].read()

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        norm_key = key.lstrip("/")
        self._client.put_object(
            Bucket=self.bucket,
            Key=norm_key,
            Body=data,
            ContentType=content_type,
        )
        return norm_key

    def exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self.bucket, Key=key.lstrip("/"))
            return True
        except Exception:
            return False


def create_storage_backend_from_env(env: dict[str, str] | None = None) -> StorageBackend:
    """Instantiate LocalStorageBackend or S3StorageBackend from environment variables."""
    cfg = os.environ if env is None else env
    driver = cfg.get("STORAGE_DRIVER", "local").strip().lower()
    if driver == "local":
        base_dir = cfg.get("LOCAL_STORAGE_DIR", "/data/captures")
        return LocalStorageBackend(base_dir)
    if driver == "s3":
        bucket = cfg.get("S3_BUCKET", "loupe-captures")
        return S3StorageBackend(
            bucket=bucket,
            endpoint_url=cfg.get("S3_ENDPOINT") or None,
            access_key=cfg.get("S3_ACCESS_KEY") or None,
            secret_key=cfg.get("S3_SECRET_KEY") or None,
            region_name=cfg.get("S3_REGION", "us-east-1"),
        )
    raise ValueError(f"Unsupported STORAGE_DRIVER: {driver!r} (expected 'local' or 's3')")
