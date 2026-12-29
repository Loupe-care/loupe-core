"""Tests for the `loupe-core` CLI (`process` and `verify`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loupe_core.cli import main


def test_cli_verify_and_process(
    tmp_path: Path,
    synthetic_loupe_bundle: dict[str, Any],
    capsys: Any,
) -> None:
    archive_path = synthetic_loupe_bundle["archive_path"]
    ca_pub_path = synthetic_loupe_bundle["ca_pub_path"]

    rc_ver = main(["verify", str(archive_path), "--ca-pub", str(ca_pub_path)])
    assert rc_ver == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["valid"] is True
    assert ver_out["device_serial"] == "LOUPE-D2-000142"

    out_dir = tmp_path / "processed"
    rc_proc = main(
        ["process", str(archive_path), "--out", str(out_dir), "--ca-pub", str(ca_pub_path)]
    )
    assert rc_proc == 0
    proc_out = json.loads(capsys.readouterr().out)
    assert proc_out["status"] == "ok"

    metrics_file = out_dir / "metrics.json"
    assert metrics_file.is_file()
    metrics_doc = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert metrics_doc["verification"]["valid"] is True
    assert metrics_doc["metrics"]["melanin_index"] > 0
    assert metrics_doc["metrics"]["ps_roughness_index"] > 0

    for expected_png in (
        "xpol_rgb.png",
        "ppol_rgb.png",
        "specular.png",
        "nir.png",
        "normal_map.png",
        "fluorescence_405nm.png",
    ):
        assert (out_dir / expected_png).is_file()
