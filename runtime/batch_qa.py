"""DPDP-Clean Post-Call Batch QA CLI for EQlizer v3.3.2 (Phase-1 Bank/NBFC Production Wedge).

DPDP Compliance Rules:
- `mode="ivr_consented_borrower"`: scores borrower channel (ch 0) ONLY on calls with a
  verified per-call `--consent-manifest` where `affect_analysis=True` (fail-closed if omitted
  unless `allow_demo_unmanifested=True` is passed explicitly for synthetic dry-run tests).
- `mode="agent_conduct_only"`: scores isolated agent channel (ch 1 on stereo calls) under
  employer QA authority on legacy/unconsented recordings using dedicated agent-conduct
  scoring — never running borrower distress SafetyGate or writing borrower cross-call locks.

Usage:
    python -m runtime.batch_qa <wav_folder> --mode ivr_consented_borrower --consent-manifest consent.csv --limit 10
    python -m runtime.batch_qa <wav_folder> --mode agent_conduct_only --limit 10
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.signal as sig
import soundfile as sf

from runtime.audio_dsp import (
    RingBuffer8k,
    SR_8K,
    SobbingSafeVADTracker,
    WIN_SAMPLES_8K,
    apply_telephony_bandpass_8k,
    sanitize_headroom_8k,
)
from runtime.audit_store import DPDPAuditStore
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig
from runtime.schemas import ConsentFlags, GateContext
from runtime.stream_engine import StreamingSession, StubAcousticPredictor

VALID_BATCH_QA_MODES: tuple[str, ...] = ("ivr_consented_borrower", "agent_conduct_only")


def _load_consent_manifest(manifest_csv: Path) -> dict[str, dict]:
    """Load per-call IVR consent metadata keyed by WAV filename."""
    out: dict[str, dict] = {}
    with manifest_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fname = (r.get("file") or r.get("clip_name") or "").strip()
            if fname:
                out[fname] = r
    return out


def _load_tuned_gate_cfg(root: Path) -> GateConfig:
    sweep_p = root / "eval" / "operating_point_sweep.json"
    if sweep_p.exists():
        data = json.loads(sweep_p.read_text(encoding="utf-8"))
        sel = data.get("selected_val_operating_point", {})
        if sel:
            tau_val = float(sel.get("tau", 0.325))
            return GateConfig(
                tau_distress=tau_val,
                tau_hi=float(sel.get("tau_hi", 0.55)),
                k_hits=int(sel.get("k", 3)),
                n_window=int(sel.get("n", 5)),
                quad_min_p_distress=float(sel.get("quad_min_p_distress", max(tau_val, 0.25))),
                max_norm_entropy=float(sel.get("max_norm_entropy", data.get("max_norm_entropy", 0.90))),
                entropy_abstain_floor=float(sel.get("entropy_abstain_floor", data.get("entropy_abstain_floor", 0.03))),
            )
    return GateConfig()


def _read_channel_8k(wav_path: Path, channel_idx: int, require_stereo: bool = False) -> np.ndarray:
    x, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if require_stereo and (x.ndim != 2 or x.shape[1] <= channel_idx):
        raise ValueError(
            f"DPDP compliance guard: {wav_path.name} is not stereo with channel {channel_idx}; "
            "refusing to run `agent_conduct_only` on mono mixed audio containing unconsented borrower speech."
        )
    if x.ndim == 2:
        ch = min(channel_idx, x.shape[1] - 1)
        x = x[:, ch]
    if sr != SR_8K:
        g = np.gcd(sr, SR_8K)
        x = sig.resample_poly(x, SR_8K // g, sr // g).astype(np.float32)
    return apply_telephony_bandpass_8k(sanitize_headroom_8k(x))


def _decision_severity(dec) -> int:
    if dec.account_locked_sqlite:
        return 7
    if dec.latched_in_call:
        return 6
    if dec.action == "offer a restructuring option":
        return 5
    if "R-DISTRESS-CANDIDATE" in dec.reason_codes:
        return 4
    if "R-ELEVATED" in dec.reason_codes:
        return 3
    if dec.reason_codes == ("R-NORMAL",):
        return 2
    if "R-UNCERTAIN-AUDIO" in dec.reason_codes:
        return 1
    return 0


def _evaluate_agent_conduct_stream(
    pcm: np.ndarray,
    wav_name: str,
    n_sec: int,
    predictor,
    eg_ext: OpenSmileEGemapsExtractor | None,
    priors: NormaliserPriors | None,
    gate_cfg: GateConfig,
    ema_alpha: float = 0.45,
) -> dict:
    """Evaluate isolated agent stereo channel purely for conduct QA (never runs borrower SafetyGate or locks)."""
    ring = RingBuffer8k()
    vad = SobbingSafeVADTracker(sr=SR_8K)
    normaliser = PriorClampedNormaliser(priors=priors)
    active_pred = predictor or StubAcousticPredictor()
    needs_16k = hasattr(active_pred, "wavlm_sess")

    ema_a: float | None = None
    ema_p: np.ndarray | None = None
    voiced_windows = 0
    low_snr_windows = 0
    elevated_hostility_windows = 0
    high_hostility_windows = 0
    peak_p_angry = 0.0
    peak_arousal = -1.0

    for s in range(n_sec):
        chunk = pcm[s * SR_8K : (s + 1) * SR_8K]
        ring.push(chunk)
        if needs_16k:
            win_8k, win_16k = ring.get_window()
        else:
            win_8k = ring.get_window_8k()
            win_16k = np.empty(0, dtype=np.float32)

        vad_m = vad.analyze_window(win_8k)
        is_voiced = vad_m.voiced_ratio >= gate_cfg.min_voiced_ratio
        if eg_ext is not None:
            eg_win = (
                ring.get_active_filled_8k()
                if (SR_8K // 2 <= ring._filled < WIN_SAMPLES_8K)
                else win_8k
            )
            raw_88 = eg_ext.extract(eg_win)
        else:
            raw_88 = np.zeros(88, dtype=np.float32)
        norm_93 = normaliser.transform(raw_88, is_voiced=is_voiced)

        pred_out = active_pred.predict(win_8k, win_16k, norm_93)
        a_raw = float(pred_out[0])
        p_arr = np.asarray(pred_out[2], dtype=np.float64)
        if not (math.isfinite(a_raw) and p_arr.shape == (5,) and bool(np.all(np.isfinite(p_arr)))):
            continue
        if not is_voiced:
            continue

        voiced_windows += 1
        if vad_m.snr_db < gate_cfg.min_snr_db:
            low_snr_windows += 1

        if ema_a is None or ema_p is None:
            ema_a, ema_p = a_raw, p_arr
        else:
            ema_a = ema_alpha * a_raw + (1.0 - ema_alpha) * ema_a
            ema_p = ema_alpha * p_arr + (1.0 - ema_alpha) * ema_p
            ema_p = ema_p / max(float(np.sum(ema_p)), 1e-9)

        p_stressed = float(ema_p[1])
        p_angry = float(ema_p[2])
        peak_p_angry = max(peak_p_angry, p_angry)
        peak_arousal = max(peak_arousal, float(ema_a))

        if p_angry >= gate_cfg.t_angry or (p_stressed >= gate_cfg.t_stressed and ema_a >= 0.40):
            elevated_hostility_windows += 1
        if p_angry >= 0.70:
            high_hostility_windows += 1

    if elevated_hostility_windows >= 3 or high_hostility_windows >= 2:
        final_action = "AGENT_CONDUCT_SUPERVISOR_REVIEW"
        reason = "R-AGENT-HOSTILITY"
        queue_tier = "QA_AGENT_CONDUCT_HIGH"
    elif elevated_hostility_windows >= 1:
        final_action = "AGENT_CONDUCT_COACHING_FLAG"
        reason = "R-AGENT-ELEVATED"
        queue_tier = "QA_AGENT_CONDUCT_REVIEW"
    elif voiced_windows > 0 and low_snr_windows == voiced_windows:
        final_action = "AGENT_AUDIO_LOW_CLARITY"
        reason = "R-AGENT-LOW-SNR"
        queue_tier = "TIER2_LOW_SNR_QA"
    else:
        final_action = "AGENT_CONDUCT_OK"
        reason = "R-AGENT-NORMAL"
        queue_tier = "NONE"

    return {
        "file": wav_name,
        "duration_s": n_sec,
        "final_action": final_action,
        "reason": reason,
        "queue_tier": queue_tier,
        "cross_call_lock": False,
        "elevated_hostility_windows": elevated_hostility_windows,
        "peak_p_angry": round(peak_p_angry, 4),
    }


def run_batch_qa(
    wav_dir: Path,
    mode: str = "ivr_consented_borrower",
    models_dir: Path | None = None,
    limit: int = 20,
    allow_stub: bool = False,
    consent_manifest: Path | None = None,
    allow_demo_unmanifested: bool = False,
) -> tuple[list[dict], float]:
    if mode not in VALID_BATCH_QA_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {VALID_BATCH_QA_MODES}")

    root = Path(__file__).resolve().parents[1]
    mdir = models_dir or (root / "models")
    dual_onnx = mdir / "dual_branch_fp32.onnx"
    tier0_onnx = mdir / "tier0_egemaps_fp32.onnx"
    priors_npz = mdir / "priors_egemaps_8k.npz"

    if not dual_onnx.exists() and not tier0_onnx.exists() and not allow_stub:
        raise FileNotFoundError(
            f"Production ONNX model missing at {dual_onnx} / {tier0_onnx}. Refusing silent fallback to toy StubAcousticPredictor "
            "(pass allow_stub=True only for synthetic dry-run tests)."
        )

    is_agent_mode = mode == "agent_conduct_only"
    if not is_agent_mode:
        if consent_manifest is None and not allow_demo_unmanifested:
            raise ValueError(
                "DPDP compliance guard: --consent-manifest is required in `ivr_consented_borrower` mode "
                "(pass allow_demo_unmanifested=True only for synthetic dry-run tests)."
            )
        if consent_manifest is not None and not consent_manifest.exists():
            raise FileNotFoundError(f"Consent manifest not found: {consent_manifest}")

    priors = None
    if priors_npz.exists():
        d = np.load(priors_npz)
        priors = NormaliserPriors(mu_pop=d["mu_pop"], sigma_pop=d["sigma_pop"])
    if dual_onnx.exists():
        predictor = OnnxDualBranchPredictor(dual_onnx, n_threads=2)
    elif tier0_onnx.exists():
        predictor = OnnxTier0Predictor(tier0_onnx, n_threads=2)
    else:
        predictor = None
    eg_ext = OpenSmileEGemapsExtractor(SR_8K) if predictor is not None else None
    gate_cfg = _load_tuned_gate_cfg(root)
    manifest_map = _load_consent_manifest(consent_manifest) if consent_manifest is not None else None

    wavs = sorted(wav_dir.rglob("*.wav"))[:limit]
    store = DPDPAuditStore(":memory:")
    rows: list[dict] = []
    total_audio_sec = 0.0
    t_start = time.perf_counter()

    ch_idx = 1 if is_agent_mode else 0

    for i, wav_path in enumerate(wavs):
        pcm = _read_channel_8k(wav_path, channel_idx=ch_idx, require_stereo=is_agent_mode)
        n_sec = max(1, len(pcm) // SR_8K)
        total_audio_sec += n_sec

        if is_agent_mode:
            rows.append(
                _evaluate_agent_conduct_stream(
                    pcm=pcm,
                    wav_name=wav_path.name,
                    n_sec=n_sec,
                    predictor=predictor,
                    eg_ext=eg_ext,
                    priors=priors,
                    gate_cfg=gate_cfg,
                )
            )
            continue

        if manifest_map is not None:
            # Fail-closed DPDP consent verification: missing or false entry -> NO_INFERENCE_HUMAN_QUEUE
            rec = manifest_map.get(wav_path.name)
            if rec is None:
                affect_ok = False
                token = f"TOK_{i + 1:03d}"
                dpd = 45
                loan_t = "general_recovery"
                notice_v = "MISSING-CONSENT-MANIFEST"
            else:
                affect_ok = str(rec.get("affect_analysis", "false")).strip().lower() in ("1", "true", "yes")
                token = str(rec.get("borrower_token", f"TOK_{i + 1:03d}")).strip() or f"TOK_{i + 1:03d}"
                dpd = int(rec.get("dpd_bucket", 45))
                raw_lt = str(rec.get("loan_type", "general_recovery")).strip()
                loan_t = raw_lt if raw_lt in ("general_recovery", "microfinance_loan") else "general_recovery"
                notice_v = str(rec.get("notice_version_id", "IVR-EN-HI-v1.0")).strip() or "IVR-EN-HI-v1.0"
        else:
            affect_ok = True
            token = f"TOK_{i + 1:03d}"
            dpd = 45
            loan_t = "general_recovery"
            notice_v = "DEMO-UNMANIFESTED"

        ctx = GateContext(
            call_id=f"BATCH-{i + 1:03d}",
            borrower_token=token,
            loan_type=loan_t,
            dpd_bucket=dpd,
            consent=ConsentFlags(recording=True, affect_analysis=affect_ok, notice_version_id=notice_v),
        )
        sess = StreamingSession(
            ctx=ctx,
            audit_store=store,
            predictor=predictor,
            egemaps_extractor=eg_ext,
            normaliser_priors=priors,
            gate_cfg=gate_cfg,
            apply_dsp=False,  # _read_channel_8k already applied headroom + telephony bandpass once
        )
        peak_dec = None
        peak_sev = -1
        for s in range(n_sec):
            chunk = pcm[s * SR_8K : (s + 1) * SR_8K]
            out = sess.step_1s(chunk)
            sev = _decision_severity(out.decision)
            if sev >= peak_sev:
                peak_sev = sev
                peak_dec = out.decision

        dec = peak_dec
        rows.append(
            {
                "file": wav_path.name,
                "duration_s": n_sec,
                "final_action": dec.action,
                "reason": ",".join(dec.reason_codes),
                "queue_tier": dec.queue_tier,
                "cross_call_lock": dec.account_locked_sqlite,
            }
        )

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    rtf_speedup = total_audio_sec / elapsed
    store.close()
    return rows, rtf_speedup


def format_markdown_table(rows: list[dict], speedup_x: float) -> str:
    lines = [
        f"### EQlizer Batch QA Compliance Report ({len(rows)} calls | {speedup_x:.1f}x real-time CPU throughput)",
        "",
        "| File | Dur (s) | Final Action | Reason | Queue Tier | Cross-Call Lock |",
        "|---|---:|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['file']}` | {r['duration_s']} | {r['final_action']} | `{r['reason']}` | `{r['queue_tier']}` | {r['cross_call_lock']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EQlizer v3.3.2 Post-Call Batch QA CLI")
    ap.add_argument("wav_dir", type=Path)
    ap.add_argument("--mode", choices=VALID_BATCH_QA_MODES, default="ivr_consented_borrower")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument(
        "--consent-manifest",
        type=Path,
        default=None,
        help="Required CSV for ivr_consented_borrower mapping WAV filename -> affect_analysis consent flag",
    )
    ap.add_argument(
        "--allow-demo-unmanifested",
        action="store_true",
        help="Explicit opt-in to bypass --consent-manifest requirement (synthetic dry-run demos only)",
    )
    ap.add_argument("--allow-stub", action="store_true", help="Allow toy StubAcousticPredictor when ONNX is absent (dry-run only)")
    args = ap.parse_args()
    out_rows, sp = run_batch_qa(
        args.wav_dir,
        mode=args.mode,
        limit=args.limit,
        allow_stub=args.allow_stub,
        consent_manifest=args.consent_manifest,
        allow_demo_unmanifested=args.allow_demo_unmanifested,
    )
    print(format_markdown_table(out_rows, sp))
