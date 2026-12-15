"""Download, extract, package, and SHA-256-verify EQlizer ONNX runtime models.

Designed for zero-friction hackathon & evaluation reproducibility:
- Uses only Python standard library modules (runs before/without heavy ML deps, and keeps
  `runtime/` free of network imports per `tests/test_no_asr.py`).
- Supports GitHub Releases (single archive or per-file assets), Hugging Face Hub URLs,
  local `.tar.gz`/`.zip` archives (`--from-archive`), extracted folders (`--from-dir`),
  verification (`--verify-only`), and author release bundling (`--package`).

Usage:
    python scripts/fetch_models.py
    python scripts/fetch_models.py --verify-only
    python scripts/fetch_models.py --from-archive path/to/eqlizer-v7.0-models.tar.gz
    python scripts/fetch_models.py --from-dir path/to/EQlizer_v7.0_Models
    python scripts/fetch_models.py --package
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MANIFEST_PATH = ROOT / "models_manifest.json"
DEFAULT_MODELS_DIR = ROOT / "models"
DEFAULT_DIST_DIR = ROOT / "dist"
ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".tar", ".zip")


@dataclass(frozen=True)
class ModelArtifactSpec:
    name: str
    size_bytes: int
    sha256: str
    required: bool = True
    role: str = ""


@dataclass(frozen=True)
class ModelManifest:
    schema_version: int
    model_version: str
    dsp_schema: str
    license_tier: str
    release_tag: str
    archive_name: str
    sources: dict[str, str]
    artifacts: tuple[ModelArtifactSpec, ...]

    @property
    def by_name(self) -> dict[str, ModelArtifactSpec]:
        return {a.name: a for a in self.artifacts}


def load_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> ModelManifest:
    """Load and validate `models_manifest.json`."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    artifacts = tuple(
        ModelArtifactSpec(
            name=str(item["name"]),
            size_bytes=int(item["bytes"]),
            sha256=str(item["sha256"]).strip().lower(),
            required=bool(item.get("required", True)),
            role=str(item.get("role", "")),
        )
        for item in raw["artifacts"]
    )
    if not artifacts:
        raise ValueError(f"Manifest {path} defines no artifacts")
    return ModelManifest(
        schema_version=int(raw.get("schema_version", 1)),
        model_version=str(raw["model_version"]),
        dsp_schema=str(raw["dsp_schema"]),
        license_tier=str(raw.get("license_tier", "research_nc")),
        release_tag=str(raw.get("release_tag", "v7.0-models")),
        archive_name=str(raw.get("archive_name", "eqlizer-v7.0-models.tar.gz")),
        sources={str(k): str(v) for k, v in (raw.get("sources") or {}).items()},
        artifacts=artifacts,
    )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(chunk_size)
            if not blk:
                break
            digest.update(blk)
    return digest.hexdigest()


def verify_single_artifact(path: Path, spec: ModelArtifactSpec) -> tuple[bool, str]:
    """Check existence, byte size, and SHA-256 digest of a single model artifact."""
    if not path.exists():
        return False, "missing"
    actual_size = path.stat().st_size
    if actual_size != spec.size_bytes:
        return False, f"size mismatch (expected {spec.size_bytes} B, got {actual_size} B)"
    actual_hash = sha256_file(path)
    if actual_hash != spec.sha256:
        return False, f"sha256 mismatch (expected {spec.sha256[:12]}..., got {actual_hash[:12]}...)"
    return True, "ok"


def inspect_models_dir(
    models_dir: Path, manifest: ModelManifest
) -> tuple[list[ModelArtifactSpec], list[ModelArtifactSpec], list[tuple[ModelArtifactSpec, str]]]:
    """Return `(verified, missing, invalid)` lists for `models_dir` against `manifest`."""
    verified: list[ModelArtifactSpec] = []
    missing: list[ModelArtifactSpec] = []
    invalid: list[tuple[ModelArtifactSpec, str]] = []
    for spec in manifest.artifacts:
        ok, reason = verify_single_artifact(models_dir / spec.name, spec)
        if ok:
            verified.append(spec)
        elif reason == "missing":
            missing.append(spec)
        else:
            invalid.append((spec, reason))
    return verified, missing, invalid


def _atomic_copy_verified(src: Path, dst: Path, spec: ModelArtifactSpec) -> None:
    ok, reason = verify_single_artifact(src, spec)
    if not ok:
        raise ValueError(f"Refusing to install {spec.name} from {src}: {reason}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{spec.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        shutil.copyfile(src, tmp_path)
        ok_dst, reason_dst = verify_single_artifact(tmp_path, spec)
        if not ok_dst:
            raise ValueError(f"Post-copy verification failed for {spec.name}: {reason_dst}")
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def install_from_dir(source_dir: Path, models_dir: Path, manifest: ModelManifest) -> list[Path]:
    """Locate and SHA-256-verify all manifest artifacts inside `source_dir` (including nested subfolders)."""
    src_root = Path(source_dir)
    if not src_root.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {src_root}")

    candidates_by_name: dict[str, list[Path]] = {spec.name: [] for spec in manifest.artifacts}
    for p in sorted(src_root.rglob("*")):
        if p.is_file() and p.name in candidates_by_name:
            candidates_by_name[p.name].append(p)

    installed: list[Path] = []
    for spec in manifest.artifacts:
        matches = candidates_by_name[spec.name]
        if not matches:
            raise FileNotFoundError(f"Artifact {spec.name!r} not found anywhere inside {src_root}")
        chosen = next((m for m in matches if verify_single_artifact(m, spec)[0]), None)
        if chosen is None:
            _, reason = verify_single_artifact(matches[0], spec)
            raise ValueError(f"Found {matches[0]} for {spec.name}, but verification failed: {reason}")
        dst = models_dir / spec.name
        if dst.resolve() != chosen.resolve():
            _atomic_copy_verified(chosen, dst, spec)
        installed.append(dst)
    return installed


def _safe_member_basename(member_name: str) -> str | None:
    norm = member_name.replace("\\", "/").strip("/")
    if not norm or norm.startswith("__MACOSX/"):
        return None
    parts = [p for p in norm.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Unsafe archive member path blocked: {member_name!r}")
    return parts[-1]


def install_from_archive(archive_path: Path, models_dir: Path, manifest: ModelManifest) -> list[Path]:
    """Safely extract manifest artifacts from a `.tar.gz`, `.tgz`, `.tar`, or `.zip` into `models_dir`."""
    arc = Path(archive_path)
    if not arc.is_file():
        raise FileNotFoundError(f"Archive not found: {arc}")
    wanted = manifest.by_name
    models_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="eqlizer_extract_") as td:
        stage_dir = Path(td)
        lower_name = arc.name.lower()
        if lower_name.endswith(".zip") or zipfile.is_zipfile(arc):
            with zipfile.ZipFile(arc, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    bname = _safe_member_basename(info.filename)
                    if bname is None or bname not in wanted:
                        continue
                    out_p = stage_dir / bname
                    with zf.open(info, "r") as src_f, out_p.open("wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
        elif tarfile.is_tarfile(arc) or lower_name.endswith((".tar.gz", ".tgz", ".tar")):
            with tarfile.open(arc, "r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    bname = _safe_member_basename(member.name)
                    if bname is None or bname not in wanted:
                        continue
                    src_f = tf.extractfile(member)
                    if src_f is None:
                        continue
                    out_p = stage_dir / bname
                    with src_f, out_p.open("wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
        else:
            raise ValueError(f"Unsupported archive format (expected .tar.gz, .tgz, .tar, or .zip): {arc}")

        return install_from_dir(stage_dir, models_dir, manifest)


def _download_url_to_file(url: str, dst: Path, label: str, timeout_sec: float = 120.0) -> None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "EQlizer-Model-Fetcher/1.0"},
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".dl_", suffix=".part", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            content_type = str(resp.headers.get("Content-Type", "")).lower()
            if "text/html" in content_type:
                raise ValueError(
                    f"URL returned HTML instead of binary model data ({url}). "
                    "Pass a direct archive/file URL or download manually and use --from-archive."
                )
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else 0
            downloaded = 0
            last_pct = -1
            with tmp_path.open("wb") as out_f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes > 0:
                        pct = int((downloaded * 100) / total_bytes)
                        if pct != last_pct and (pct % 10 == 0 or pct == 100):
                            print(
                                f"  [{label}] {pct:3d}% ({downloaded / (1024 * 1024):.1f} / "
                                f"{total_bytes / (1024 * 1024):.1f} MiB)",
                                flush=True,
                            )
                            last_pct = pct
            if total_bytes == 0:
                print(f"  [{label}] downloaded {downloaded / (1024 * 1024):.1f} MiB", flush=True)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _looks_like_archive_url(url: str) -> bool:
    clean = url.split("?", 1)[0].split("#", 1)[0].lower()
    return clean.endswith(ARCHIVE_SUFFIXES)


def download_from_base_url(
    base_url: str,
    models_dir: Path,
    manifest: ModelManifest,
    timeout_sec: float = 120.0,
) -> list[Path]:
    """Download missing/invalid manifest artifacts individually from `base_url`."""
    base = base_url.rstrip("/")
    models_dir.mkdir(parents=True, exist_ok=True)
    installed: list[Path] = []
    for spec in manifest.artifacts:
        dst = models_dir / spec.name
        ok, _ = verify_single_artifact(dst, spec)
        if ok:
            installed.append(dst)
            continue
        url = f"{base}/{spec.name}"
        with tempfile.TemporaryDirectory(prefix="eqlizer_dl_") as td:
            tmp_file = Path(td) / spec.name
            _download_url_to_file(url, tmp_file, spec.name, timeout_sec=timeout_sec)
            _atomic_copy_verified(tmp_file, dst, spec)
        installed.append(dst)
    return installed


def download_from_archive_url(
    archive_url: str,
    models_dir: Path,
    manifest: ModelManifest,
    timeout_sec: float = 300.0,
) -> list[Path]:
    """Download a single `.tar.gz`/`.zip` archive URL and extract + verify into `models_dir`."""
    clean_name = Path(archive_url.split("?", 1)[0].split("#", 1)[0]).name or manifest.archive_name
    with tempfile.TemporaryDirectory(prefix="eqlizer_arc_") as td:
        tmp_arc = Path(td) / clean_name
        _download_url_to_file(archive_url, tmp_arc, clean_name, timeout_sec=timeout_sec)
        return install_from_archive(tmp_arc, models_dir, manifest)


def verify_runtime_load(models_dir: Path) -> tuple[bool, str]:
    """Verify canonical `runtime.loader.load_runtime_stack` succeeds with downloaded artifacts."""
    try:
        import numpy as np
        from runtime.loader import load_runtime_stack
    except ImportError as exc:
        return False, f"runtime verification skipped (missing dependency: {exc})"

    stack = load_runtime_stack(models_dir, n_threads=1)
    try:
        out = stack.predictor.predict(
            np.zeros(32_000, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.zeros(93, dtype=np.float32),
        )
        msg = (
            f"version={stack.model_version} schema={stack.dsp_schema} "
            f"av=({out[0]:.3f}, {out[1]:.3f}) p_distress_bin={out[3]:.4f}"
        )
        return True, msg
    finally:
        stack.predictor.close()


def package_release_bundle(
    models_dir: Path,
    manifest: ModelManifest,
    out_dir: Path = DEFAULT_DIST_DIR,
    archive_format: str = "tar.gz",
) -> tuple[Path, Path, str]:
    """Package verified `models_dir` into a deterministic release archive + `SHA256SUMS.txt`."""
    verified, missing, invalid = inspect_models_dir(models_dir, manifest)
    if missing or invalid:
        problems = [f"{s.name}: missing" for s in missing] + [f"{s.name}: {r}" for s, r in invalid]
        raise RuntimeError(
            "Cannot package models/ because one or more artifacts failed manifest verification:\n  - "
            + "\n  - ".join(problems)
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    sums_lines = [f"{spec.sha256}  {spec.name}\n" for spec in manifest.artifacts]
    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("".join(sums_lines), encoding="utf-8")

    stem = manifest.archive_name
    for suf in (".tar.gz", ".tgz", ".zip"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break

    if archive_format == "zip":
        arc_path = out_dir / f"{stem}.zip"
        with zipfile.ZipFile(arc_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for spec in sorted(manifest.artifacts, key=lambda s: s.name):
                zf.write(models_dir / spec.name, arcname=spec.name)
            zf.write(sums_path, arcname="SHA256SUMS.txt")
    elif archive_format == "tar.gz":
        arc_path = out_dir / f"{stem}.tar.gz"
        with arc_path.open("wb") as raw_f, gzip.GzipFile(
            filename="", mode="wb", fileobj=raw_f, mtime=0
        ) as gz_f, tarfile.open(fileobj=gz_f, mode="w") as tf:
            def _norm_info(ti: tarfile.TarInfo) -> tarfile.TarInfo:
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                ti.mtime = 0
                ti.mode = 0o644
                return ti

            for spec in sorted(manifest.artifacts, key=lambda s: s.name):
                tf.add(models_dir / spec.name, arcname=spec.name, filter=_norm_info)
            tf.add(sums_path, arcname="SHA256SUMS.txt", filter=_norm_info)
    else:
        raise ValueError(f"Unsupported package format: {archive_format!r}")

    return arc_path, sums_path, sha256_file(arc_path)


def fetch_models(
    *,
    models_dir: Path = DEFAULT_MODELS_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    url: str | None = None,
    from_archive: Path | None = None,
    from_dir: Path | None = None,
    verify_only: bool = False,
    skip_runtime_check: bool = False,
    timeout_sec: float = 180.0,
) -> int:
    """Resolve, verify, or install EQlizer runtime models cleanly."""
    manifest = load_manifest(manifest_path)
    verified, missing, invalid = inspect_models_dir(models_dir, manifest)

    if verify_only:
        for spec in verified:
            print(f"[OK] {spec.name} ({spec.size_bytes:,} B, sha256:{spec.sha256[:12]})")
        for spec in missing:
            print(f"[MISSING] {spec.name}")
        for spec, reason in invalid:
            print(f"[INVALID] {spec.name}: {reason}")
        if missing or invalid:
            return 1
        if not skip_runtime_check:
            ok, msg = verify_runtime_load(models_dir)
            print(f"[RUNTIME] {msg}")
            if not ok and "skipped" not in msg:
                return 1
        return 0

    if not missing and not invalid and from_archive is None and from_dir is None and url is None:
        print(
            f"[OK] All {len(manifest.artifacts)} {manifest.model_version} artifacts already verified in {models_dir}."
        )
        if not skip_runtime_check:
            ok, msg = verify_runtime_load(models_dir)
            print(f"[RUNTIME] {msg}")
        return 0

    if from_archive is not None:
        print(f"Installing {manifest.model_version} models from archive: {from_archive}")
        install_from_archive(from_archive, models_dir, manifest)
    elif from_dir is not None:
        print(f"Installing {manifest.model_version} models from directory: {from_dir}")
        install_from_dir(from_dir, models_dir, manifest)
    else:
        explicit_url = url or os.environ.get("EQLIZER_MODELS_URL", "").strip()
        candidate_urls: list[str] = []
        if explicit_url:
            candidate_urls.append(explicit_url)
        else:
            for key in (
                "github_release_archive",
                "github_release_base_url",
                "huggingface_resolve_base_url",
            ):
                val = manifest.sources.get(key, "").strip()
                if val:
                    candidate_urls.append(val)

        last_err: Exception | None = None
        installed = False
        for cand in candidate_urls:
            try:
                print(f"Fetching {manifest.model_version} models from: {cand}")
                if _looks_like_archive_url(cand):
                    download_from_archive_url(cand, models_dir, manifest, timeout_sec=timeout_sec)
                else:
                    download_from_base_url(cand, models_dir, manifest, timeout_sec=timeout_sec)
                installed = True
                break
            except Exception as exc:
                last_err = exc
                print(f"[WARN] Source unavailable ({cand}): {exc}", file=sys.stderr)

        if not installed:
            release_page = manifest.sources.get("github_release_page", "")
            print(
                "\n[ERROR] Could not download model weights automatically.\n"
                f"  Last error: {last_err}\n"
                "  Options:\n"
                f"    1. Download '{manifest.archive_name}' manually from GitHub Releases:\n       {release_page}\n"
                "       Then install & verify in one command:\n"
                f"       python scripts/fetch_models.py --from-archive <path_to_{manifest.archive_name}>\n"
                "       # or if already extracted:\n"
                "       python scripts/fetch_models.py --from-dir <extracted_folder>\n"
                "    2. Or pass a direct mirror URL via --url <URL> / EQLIZER_MODELS_URL.\n"
                "    3. Or launch the zero-CPU cached demo (no weights needed):\n"
                "       python -m demo.web_server --port 8080 --cached",
                file=sys.stderr,
            )
            return 2

    verified_after, missing_after, invalid_after = inspect_models_dir(models_dir, manifest)
    if missing_after or invalid_after:
        print("[ERROR] Post-install verification failed.", file=sys.stderr)
        return 1

    total_mb = sum(a.size_bytes for a in verified_after) / (1024 * 1024)
    print(f"[OK] Installed and SHA-256 verified {len(verified_after)} artifacts ({total_mb:.1f} MiB) into {models_dir}.")
    if not skip_runtime_check:
        ok, msg = verify_runtime_load(models_dir)
        print(f"[RUNTIME] {msg}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fetch, verify, or package EQlizer v7.0 model artifacts.")
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Target models/ directory")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Path to models_manifest.json")
    ap.add_argument("--url", default=None, help="Direct archive URL or base directory URL for model files")
    ap.add_argument("--from-archive", type=Path, default=None, help="Install & verify from local .tar.gz or .zip")
    ap.add_argument("--from-dir", type=Path, default=None, help="Install & verify from an extracted local folder")
    ap.add_argument("--verify-only", action="store_true", help="Verify existing models/ SHA-256 & ONNX load only")
    ap.add_argument("--skip-runtime-check", action="store_true", help="Skip ONNX Runtime load smoke check")
    ap.add_argument("--timeout", type=float, default=180.0, help="HTTP download timeout in seconds")
    ap.add_argument(
        "--package",
        action="store_true",
        help="Author helper: bundle verified models/ into dist/ for GitHub Release upload",
    )
    ap.add_argument(
        "--package-format",
        choices=("tar.gz", "zip"),
        default="tar.gz",
        help="Archive format for --package",
    )
    ap.add_argument("--dist-dir", type=Path, default=DEFAULT_DIST_DIR, help="Output directory for --package")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.package:
        manifest = load_manifest(args.manifest)
        arc_p, sums_p, arc_sha = package_release_bundle(
            args.models_dir, manifest, out_dir=args.dist_dir, archive_format=args.package_format
        )
        size_mib = arc_p.stat().st_size / (1024 * 1024)
        print(f"[OK] Built release bundle: {arc_p} ({size_mib:.2f} MiB)")
        print(f"[OK] Checksum manifest  : {sums_p}")
        print(f"[OK] Archive SHA-256    : {arc_sha}")
        print(
            "\nUpload to GitHub Releases (example with GitHub CLI):\n"
            f"  gh release create {manifest.release_tag} \"{arc_p}\" \"{sums_p}\" "
            f"--title \"EQlizer {manifest.model_version} Pretrained Models\" "
            f"--notes \"SHA-256 verified ONNX runtime bundle for {manifest.model_version}\""
        )
        return 0

    return fetch_models(
        models_dir=args.models_dir,
        manifest_path=args.manifest,
        url=args.url,
        from_archive=args.from_archive,
        from_dir=args.from_dir,
        verify_only=args.verify_only,
        skip_runtime_check=args.skip_runtime_check,
        timeout_sec=args.timeout,
    )


if __name__ == "__main__":
    raise SystemExit(main())
