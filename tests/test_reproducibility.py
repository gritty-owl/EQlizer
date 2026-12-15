"""Tests for model manifest, archive/HTTP fetching, packaging, and judge reproducibility."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tarfile
import threading
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts.fetch_models import (
    DEFAULT_MANIFEST_PATH,
    fetch_models,
    inspect_models_dir,
    install_from_archive,
    install_from_dir,
    load_manifest,
    package_release_bundle,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_manifest(tmp_path: Path) -> tuple[Path, Path, dict[str, bytes]]:
    payloads = {
        "a.onnx": b"onnx-binary-a-" * 16,
        "b.npz": b"npz-priors-payload",
        "ensemble_config.json": b'{"model_version": "eqlizer-v7.0", "dsp_schema": "pcen_v2_8k"}',
    }
    src_dir = tmp_path / "src_models"
    src_dir.mkdir(parents=True, exist_ok=True)
    artifacts = []
    for name, data in payloads.items():
        (src_dir / name).write_bytes(data)
        artifacts.append(
            {
                "name": name,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "required": True,
                "role": "test",
            }
        )
    manifest_p = tmp_path / "models_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_version": "eqlizer-v7.0-test",
                "dsp_schema": "pcen_v2_8k",
                "license_tier": "research_nc",
                "release_tag": "v7.0-test",
                "archive_name": "eqlizer-v7.0-test.tar.gz",
                "sources": {},
                "artifacts": artifacts,
            }
        ),
        encoding="utf-8",
    )
    return manifest_p, src_dir, payloads


def test_repo_manifest_matches_local_models_when_present() -> None:
    manifest = load_manifest(DEFAULT_MANIFEST_PATH)
    assert manifest.model_version == "eqlizer-v7.0"
    assert len(manifest.artifacts) == 8
    models_dir = ROOT / "models"
    if not models_dir.is_dir():
        pytest.skip("models/ directory not present")
    verified, missing, invalid = inspect_models_dir(models_dir, manifest)
    assert not missing, f"Missing models: {[m.name for m in missing]}"
    assert not invalid, f"Invalid models: {[(s.name, r) for s, r in invalid]}"
    assert len(verified) == 8


def test_install_from_dir_nested_and_tamper_rejected(tmp_path: Path) -> None:
    manifest_p, src_dir, _ = _write_synthetic_manifest(tmp_path)
    manifest = load_manifest(manifest_p)

    nested = tmp_path / "drive_download" / "EQlizer_v7.0_Models"
    nested.mkdir(parents=True)
    for f in src_dir.iterdir():
        (nested / f.name).write_bytes(f.read_bytes())

    dst_dir = tmp_path / "models_out"
    install_from_dir(tmp_path / "drive_download", dst_dir, manifest)
    verified, missing, invalid = inspect_models_dir(dst_dir, manifest)
    assert len(verified) == 3 and not missing and not invalid

    # Tampered file must fail fast before overwriting target
    (nested / "a.onnx").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="verification failed"):
        install_from_dir(nested, tmp_path / "models_bad", manifest)


def test_package_and_install_from_tar_and_zip_archives(tmp_path: Path) -> None:
    manifest_p, src_dir, payloads = _write_synthetic_manifest(tmp_path)
    manifest = load_manifest(manifest_p)

    # 1. Deterministic tar.gz packaging + extraction
    tar_path, sums_path, tar_sha = package_release_bundle(
        src_dir, manifest, out_dir=tmp_path / "dist", archive_format="tar.gz"
    )
    assert tar_path.exists() and sums_path.exists() and len(tar_sha) == 64

    dst_tar = tmp_path / "from_tar"
    install_from_archive(tar_path, dst_tar, manifest)
    assert all((dst_tar / k).read_bytes() == v for k, v in payloads.items())

    # 2. Nested zip packaging + extraction
    nested_zip = tmp_path / "nested.zip"
    with zipfile.ZipFile(nested_zip, "w") as zf:
        for k, v in payloads.items():
            zf.writestr(f"EQlizer_v7.0_Models/{k}", v)
        zf.writestr("__MACOSX/._a.onnx", b"junk")

    dst_zip = tmp_path / "from_zip"
    install_from_archive(nested_zip, dst_zip, manifest)
    assert all((dst_zip / k).read_bytes() == v for k, v in payloads.items())

    # 3. Zip-Slip path traversal must be blocked
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../outside.onnx", b"bad")
    with pytest.raises(ValueError, match="Unsafe archive member"):
        install_from_archive(evil_zip, tmp_path / "evil_out", manifest)


def test_fetch_models_over_http_archive_base_url_and_html_guard(tmp_path: Path) -> None:
    manifest_p, src_dir, payloads = _write_synthetic_manifest(tmp_path)
    manifest = load_manifest(manifest_p)
    serve_root = tmp_path / "http_root"
    serve_root.mkdir()
    for f in src_dir.iterdir():
        (serve_root / f.name).write_bytes(f.read_bytes())
    tar_path, _, _ = package_release_bundle(src_dir, manifest, out_dir=serve_root, archive_format="tar.gz")
    (serve_root / "gdrive_page.bin").write_bytes(b"<html><body>Virus scan warning</body></html>")
    (serve_root / "gdrive_page.html").write_text("<html>Drive</html>", encoding="utf-8")

    class _QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    handler = partial(_QuietHandler, directory=str(serve_root))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    try:
        # 1. Fetch from archive URL
        dst_arc = tmp_path / "http_arc_models"
        rc = fetch_models(
            models_dir=dst_arc,
            manifest_path=manifest_p,
            url=f"http://127.0.0.1:{port}/{tar_path.name}",
            skip_runtime_check=True,
        )
        assert rc == 0
        assert all((dst_arc / k).read_bytes() == v for k, v in payloads.items())

        # 2. Fetch from per-file base URL
        dst_base = tmp_path / "http_base_models"
        rc2 = fetch_models(
            models_dir=dst_base,
            manifest_path=manifest_p,
            url=f"http://127.0.0.1:{port}",
            skip_runtime_check=True,
        )
        assert rc2 == 0
        assert all((dst_base / k).read_bytes() == v for k, v in payloads.items())

        # 3. Verify-only catches missing/corrupt files cleanly
        assert (
            fetch_models(models_dir=dst_base, manifest_path=manifest_p, verify_only=True, skip_runtime_check=True)
            == 0
        )
        (dst_base / "b.npz").write_bytes(b"tampered")
        assert (
            fetch_models(models_dir=dst_base, manifest_path=manifest_p, verify_only=True, skip_runtime_check=True)
            == 1
        )

        # 4. HTML interstitial guard refuses browser HTML page
        rc_html = fetch_models(
            models_dir=tmp_path / "html_models",
            manifest_path=manifest_p,
            url=f"http://127.0.0.1:{port}/gdrive_page.html",
            skip_runtime_check=True,
        )
        assert rc_html == 2
    finally:
        srv.shutdown()
        srv.server_close()


def test_reproduce_all_summary_only_and_verify_reproducibility() -> None:
    res = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "reproduce_all.py"), "--summary-only"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert (ROOT / "report" / "results_summary_table.md").exists()

    if not (ROOT / "models" / "ssl_pstn_6l_v7_fp32.onnx").exists():
        pytest.skip("Real v7.0 ONNX ensemble not present")

    from scripts.verify_reproducibility import verify_reproducibility

    assert verify_reproducibility(full=False) == 0
