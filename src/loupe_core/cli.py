"""Command-line interface for `loupe-core`."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from loupe_core import __version__
from loupe_core.archive import load_archive, verify_archive
from loupe_core.fusion import save_preview_images
from loupe_core.worker import process_loupe_archive, run_worker_from_env


def _cmd_process(args: argparse.Namespace) -> int:
    archive_path = Path(args.archive)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    archive = load_archive(archive_path)
    fusion, verification = process_loupe_archive(
        archive,
        factory_ca_pub=args.ca_pub,
        skip_verify=args.skip_verify,
    )
    written_images = save_preview_images(fusion.previews, out_dir)

    metrics_payload = {
        "loupe_core_version": __version__,
        "source_archive": archive_path.name,
        "verification": verification,
        "telemetry": archive.manifest.get("telemetry", {}),
        "metrics": fusion.metrics,
        "artifacts": written_images,
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, sort_keys=True), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "ok",
                "metrics_path": str(metrics_path),
                "artifacts": written_images,
            },
            indent=2,
        )
    )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    res = verify_archive(Path(args.archive), factory_ca_pub=args.ca_pub)
    print(
        json.dumps(
            {
                "valid": res.valid,
                "device_serial": res.device_serial,
                "capture_counter": res.capture_counter,
                "ca_key_id": res.ca_key_id,
                "lcal_sha256": res.lcal_sha256,
                "frame_count": res.frame_count,
                "lcal_present": res.lcal_present,
            },
            indent=2,
        )
    )
    return 0


def _cmd_worker(_args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run_worker_from_env()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="loupe-core",
        description="Loupe linear RGB-IR imaging pipeline and background worker",
    )
    parser.add_argument("--version", action="version", version=f"loupe-core {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_proc = sub.add_parser("process", help="Reconstruct and fuse a .loupe capture archive")
    p_proc.add_argument("archive", help="Path to input .loupe archive")
    p_proc.add_argument("--out", required=True, help="Output directory for previews and metrics.json")
    p_proc.add_argument(
        "--ca-pub",
        default=None,
        help="Optional path to Factory CA Ed25519 public key for full cert chain verification",
    )
    p_proc.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip offline signature/hash verification (debug only)",
    )
    p_proc.set_defaults(func=_cmd_process)

    p_ver = sub.add_parser("verify", help="Verify a .loupe capture archive offline")
    p_ver.add_argument("archive", help="Path to input .loupe archive")
    p_ver.add_argument(
        "--ca-pub",
        default=None,
        help="Path to Factory CA Ed25519 public key",
    )
    p_ver.set_defaults(func=_cmd_verify)

    p_work = sub.add_parser("worker", help="Run the PostgreSQL background capture worker")
    p_work.set_defaults(func=_cmd_worker)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
