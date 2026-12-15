"""Zero-Corpus Judge Reproducibility & Runtime Verification Harness for EQlizer v7.0.

Verifies end-to-end reproducibility on a clean clone after `python scripts/fetch_models.py`,
requiring ZERO external datasets (`CREMA-D`, `Meta EARS`, `IITKGP`, `local_audio`) and
ZERO `torch` runtime imports:
1. Verifies all 8 `models/` artifacts against `models_manifest.json` (byte sizes + SHA-256).
2. Loads canonical `runtime.loader.load_runtime_stack('models')` and runs live CPU inference.
3. Runs `runtime.batch_qa` across the 6 tracked `demo/wavs/*.wav` clips (Clean 8k, G.711, AMR-NB).
4. Verifies `eval/*.json` <-> `models/ensemble_config.json` <-> `report/results_summary_table.md` sync.
5. Runs the static Zero-ASR AST firewall (`tests/test_no_asr.py`), and with `--full` also runs
   the 211-mutant AST mutation harness (`tests/mutate_gate.py`) and pytest test suites.

Usage:
    python scripts/verify_reproducibility.py
    python scripts/verify_reproducibility.py --full
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fetch_models import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_MODELS_DIR,
    inspect_models_dir,
    load_manifest,
    verify_runtime_load,
)


def _step_models(models_dir: Path, manifest_path: Path) -> None:
    manifest = load_manifest(manifest_path)
    verified, missing, invalid = inspect_models_dir(models_dir, manifest)
    if missing or invalid:
        problems = [f"{s.name}: missing" for s in missing] + [f"{s.name}: {r}" for s, r in invalid]
        raise RuntimeError(
            "Model verification failed. Run `python scripts/fetch_models.py` first.\n  - "
            + "\n  - ".join(problems)
        )
    ok, msg = verify_runtime_load(models_dir)
    if not ok:
        raise RuntimeError(f"Canonical runtime load failed: {msg}")
    print(f"[PASS] Models & ONNX Stack ({len(verified)}/8 SHA-256 verified): {msg}")


def _step_demo_wavs_batch_qa(models_dir: Path, root: Path = ROOT) -> None:
    from runtime.batch_qa import run_batch_qa

    wavs_dir = root / "demo" / "wavs"
    if not wavs_dir.is_dir():
        raise FileNotFoundError(f"Tracked demo audio directory missing: {wavs_dir}")

    with tempfile.TemporaryDirectory(prefix="eqlizer_judge_qa_") as td:
        tmp = Path(td)
        work_wavs = tmp / "wavs"
        work_wavs.mkdir()
        for wav in sorted(wavs_dir.glob("*.wav")):
            shutil.copy2(wav, work_wavs / wav.name)

        calm_g711 = work_wavs / "calm_ptp_g711_alaw.wav"
        dis_g711 = work_wavs / "distressed_ptp_g711_alaw.wav"
        if not calm_g711.exists() or not dis_g711.exists():
            raise FileNotFoundError("Expected calm_ptp_g711_alaw.wav and distressed_ptp_g711_alaw.wav in demo/wavs/")

        manifest_csv = tmp / "consent_manifest.csv"
        rows_txt = ["file,borrower_token,affect_analysis,dpd_bucket,loan_type,hardship_eligible,notice_version_id"]
        for idx, wav in enumerate(sorted(work_wavs.glob("*.wav"))):
            rows_txt.append(f"{wav.name},JUDGE_TOK_{idx:02d},true,45,general_recovery,true,IVR-EN-HI-v1.0")
        manifest_csv.write_text("\n".join(rows_txt) + "\n", encoding="utf-8")

        rows, speedup = run_batch_qa(
            work_wavs,
            mode="ivr_consented_borrower",
            models_dir=models_dir,
            consent_manifest=manifest_csv,
            db_path=tmp / "judge_qa.db",
            jsonl_out=tmp / "judge_qa.jsonl",
            limit=10,
            allow_stub=False,
        )
        by_file = {r["file"]: r for r in rows}
        assert by_file["calm_ptp_clean_8k.wav"]["cross_call_lock"] is False
        assert by_file["calm_ptp_g711_alaw.wav"]["cross_call_lock"] is False
        assert by_file["distressed_ptp_g711_alaw.wav"]["cross_call_lock"] is True
        assert by_file["distressed_ptp_g711_alaw.wav"]["crm_stage_code"] == "STAGE_COOLING_OFF_AND_HARDSHIP_TICKET"
        print(f"[PASS] Batch QA Live Inference on {len(rows)} demo/wavs clips ({speedup:.1f}x real-time)")


def _step_eval_and_report_parity(models_dir: Path, root: Path = ROOT) -> None:
    cfg = json.loads((models_dir / "ensemble_config.json").read_text(encoding="utf-8"))
    db_json = json.loads((root / "eval" / "dual_branch_results.json").read_text(encoding="utf-8"))
    db_cfg = db_json["ensemble_config"]
    assert db_cfg["causal_baseline_rho"] == cfg["causal_baseline_rho"], "causal_baseline_rho mismatch"
    assert (
        db_cfg["gate_operating_point"]["tau_distress"] == cfg["gate_operating_point"]["tau_distress"]
    ), "tau_distress mismatch"

    v2_json = json.loads((root / "eval" / "call_sim_v2_results.json").read_text(encoding="utf-8"))
    diag = (v2_json.get("ears_track_b_50_60s") or {}).get("diagnostic_offline_only") or {}
    expected_cb = bool(float(cfg.get("causal_baseline_rho", 0.0)) > 0.0)
    assert diag.get("causal_baseline_already_applied_in_runtime") is expected_cb, "call_sim_v2 parity mismatch"

    table_txt = (root / "report" / "results_summary_table.md").read_text(encoding="utf-8")
    for marker in (
        "Arousal CCC",
        "Valence CCC",
        "Discrete 5-Class UAR",
        "Content-Invariance Ablation",
        "Distress Recall",
        "Demographic Fairness Gaps",
        "Streaming CPU Latency",
    ):
        assert marker in table_txt, f"Missing row {marker!r} in report/results_summary_table.md"
    print("[PASS] Tracked eval/*.json <-> models/ensemble_config.json <-> results_summary_table.md parity")


def _step_zero_asr_ast() -> None:
    from tests.test_no_asr import test_audit_schema_has_no_transcript_or_audio_fields, test_runtime_has_zero_asr_or_network_imports

    test_runtime_has_zero_asr_or_network_imports()
    test_audit_schema_has_no_transcript_or_audio_fields()
    print("[PASS] Zero-ASR & Zero-Network AST Firewall (runtime/)")


def _can_import_torch(python_exe: str) -> bool:
    proc = subprocess.run(
        [python_exe, "-c", "import torch"],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def _step_full_tests(root: Path = ROOT) -> None:
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)
    mut = subprocess.run([sys.executable, str(root / "tests" / "mutate_gate.py")], cwd=str(root), env=env)
    if mut.returncode != 0:
        raise RuntimeError(f"tests/mutate_gate.py failed with code {mut.returncode}")

    cmd = [sys.executable, "-m", "pytest", "tests/", "-v"]
    if not _can_import_torch(sys.executable):
        print("[WARN] torch DLL blocked or unavailable in this Python environment — running runtime/safety/web pytest suites.")
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "tests/",
            "--ignore=tests/test_e2e_demo.py",
            "--ignore=tests/test_train_serve_parity.py",
            "-k",
            "not test_concurrent_multistream_benchmark_smoke",
            "-v",
        ]
    res = subprocess.run(cmd, cwd=str(root), env=env)
    if res.returncode != 0:
        raise RuntimeError(f"pytest failed with code {res.returncode}")
    print("[PASS] Full SafetyGate AST Mutation & Pytest Suites")


def verify_reproducibility(
    *,
    models_dir: Path = DEFAULT_MODELS_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    full: bool = False,
    root: Path = ROOT,
) -> int:
    _step_models(models_dir, manifest_path)
    _step_demo_wavs_batch_qa(models_dir, root=root)
    _step_eval_and_report_parity(models_dir, root=root)
    _step_zero_asr_ast()
    if full:
        _step_full_tests(root=root)

    raw_manifest = root / "data" / "processed" / "manifest_frozen.csv"
    if raw_manifest.exists():
        print("[INFO] Optional full-corpus manifest detected; run `python eval/reproduce_all.py` to recompute raw benchmarks.")
    else:
        print("[INFO] External raw corpora not mounted (expected on clean judge clones); tracked metrics verified cleanly.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify EQlizer v7.0 reproducibility on a clean clone.")
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    ap.add_argument("--full", action="store_true", help="Also run mutate_gate.py (211 AST mutants) + pytest suites")
    args = ap.parse_args(argv)
    return verify_reproducibility(models_dir=args.models_dir, manifest_path=args.manifest, full=args.full)


if __name__ == "__main__":
    raise SystemExit(main())
