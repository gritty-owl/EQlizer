"""Canonical Zero-ASR Runtime Loader for EQlizer v7.0.

Single source of truth for loading the frozen `v7.0` ONNX ensemble, priors,
openSMILE eGeMAPS extractor, and calibrated SafetyGate operating point from
`models/ensemble_config.json`. Deliberately keeps NBFC CRM policy (`CrmPolicyConfig`)
decoupled from model artifacts.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from runtime.audio_dsp import SR_8K
from runtime.crm_policy import CrmPolicyConfig
from runtime.model_onnx import (
    DEFAULT_MODEL_VERSION,
    EXPECTED_DSP_SCHEMA,
    OnnxDualBranchPredictor,
    _verify_manifest_hash,
    resolve_sibling_artifact,
)
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig

REQUIRED_RUNTIME_ARTIFACTS: tuple[str, ...] = (
    "ensemble_config.json",
    "priors_egemaps_8k.npz",
    "dual_branch_fp32.onnx",
)
REQUIRED_V52_ARTIFACTS: tuple[str, ...] = REQUIRED_RUNTIME_ARTIFACTS


@dataclass(frozen=True)
class RuntimeStack:
    predictor: OnnxDualBranchPredictor
    egemaps_extractor: OpenSmileEGemapsExtractor
    priors: NormaliserPriors
    gate_cfg: GateConfig
    model_version: str
    dsp_schema: str
    model_label: str
    license_tier: str = "research_nc"


def _gate_cfg_from_operating_point(
    op: dict,
    *,
    fallback_max_ent: float = 0.90,
    fallback_ent_floor: float = 0.03,
    crm_policy: CrmPolicyConfig | None = None,
) -> GateConfig:
    tau_val = float(op.get("tau_distress", op.get("tau", 0.325)))
    defaults = GateConfig()
    return GateConfig(
        tau_distress=tau_val,
        tau_hi=float(op.get("tau_hi", 0.55)),
        k_hits=int(op.get("k_hits", op.get("k", 3))),
        n_window=int(op.get("n_window", op.get("n", 5))),
        hi_streak_req=int(op.get("hi_streak_req", defaults.hi_streak_req)),
        quad_streak_req=int(op.get("quad_streak_req", defaults.quad_streak_req)),
        valence_hi_arousal_thr=float(op.get("valence_hi_arousal_thr", defaults.valence_hi_arousal_thr)),
        arousal_hi_thr=float(op.get("arousal_hi_thr", defaults.arousal_hi_thr)),
        quiet_distress_valence_thr=float(
            op.get("quiet_distress_valence_thr", defaults.quiet_distress_valence_thr)
        ),
        quad_min_p_distress=float(op.get("quad_min_p_distress", max(tau_val, 0.25))),
        max_norm_entropy=float(op.get("max_norm_entropy", fallback_max_ent)),
        entropy_abstain_floor=float(op.get("entropy_abstain_floor", fallback_ent_floor)),
        max_abstain_streak=int(op.get("max_abstain_streak", defaults.max_abstain_streak)),
        silence_decay_windows=int(op.get("silence_decay_windows", defaults.silence_decay_windows)),
        cusum_threshold=float(op.get("cusum_threshold", 0.0)),
        cusum_drift=float(op.get("cusum_drift", 0.35)),
        cusum_prior=float(op.get("cusum_prior", 0.12)),
        crm_policy=crm_policy,
    )


def load_runtime_gate_config(
    models_dir: Path | str,
    crm_policy: CrmPolicyConfig | None = None,
    fallback_sweep_json: Path | str | None = None,
) -> GateConfig:
    """Load calibrated GateConfig from `models/ensemble_config.json` first, then optional sweep fallback."""
    mdir = Path(models_dir)
    cfg_p = mdir / "ensemble_config.json"
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        op = cfg.get("gate_operating_point")
        if isinstance(op, dict) and op:
            return _gate_cfg_from_operating_point(
                op,
                fallback_max_ent=float(cfg.get("stage1_calibrated_max_norm_entropy", 0.90)),
                fallback_ent_floor=float(cfg.get("stage1_calibrated_entropy_abstain_floor", 0.03)),
                crm_policy=crm_policy,
            )

    if fallback_sweep_json is not None:
        sweep_p = Path(fallback_sweep_json)
        if sweep_p.exists():
            data = json.loads(sweep_p.read_text(encoding="utf-8"))
            sel = data.get("selected_val_operating_point")
            if isinstance(sel, dict) and sel:
                return _gate_cfg_from_operating_point(
                    sel,
                    fallback_max_ent=float(data.get("max_norm_entropy", 0.90)),
                    fallback_ent_floor=float(data.get("entropy_abstain_floor", 0.03)),
                    crm_policy=crm_policy,
                )

    return GateConfig(crm_policy=crm_policy)


def load_runtime_stack(
    models_dir: Path | str,
    crm_policy: CrmPolicyConfig | None = None,
    n_threads: int = 2,
    ssl_intra_op_threads: int | None = None,
    ssl_pool_workers: int = 2,
    require_artifact_hashes: bool = False,
    require_commercial_license: bool = False,
) -> RuntimeStack:
    """Load and validate the canonical locked runtime stack from `models_dir`."""
    mdir = Path(models_dir)
    for fname in REQUIRED_RUNTIME_ARTIFACTS:
        art_p = mdir / fname
        if not art_p.exists():
            raise FileNotFoundError(f"Required EQlizer runtime artifact missing: {art_p}")

    cfg = json.loads((mdir / "ensemble_config.json").read_text(encoding="utf-8"))
    license_tier = str(cfg.get("license_tier") or "research_nc")
    if require_commercial_license and license_tier != "commercial_clean":
        raise RuntimeError(
            f"Commercial license firewall: bundle in {mdir} has license_tier={license_tier!r}, "
            "expected 'commercial_clean'"
        )
    dsp_schema = cfg.get("dsp_schema")
    if dsp_schema != EXPECTED_DSP_SCHEMA:
        raise RuntimeError(
            f"DSP schema mismatch or missing in {mdir / 'ensemble_config.json'}: "
            f"got {dsp_schema!r}, expected {EXPECTED_DSP_SCHEMA!r}"
        )
    art_hashes = cfg.get("artifact_sha256")
    priors_p = mdir / "priors_egemaps_8k.npz"
    _verify_manifest_hash(
        priors_p, art_hashes, priors_p.name, "priors_egemaps_8k.npz", require_artifact_hashes
    )
    if float(cfg.get("w_gbdt_cls", 0.45)) > 0.0 and not (mdir / "egemaps_gbdt_5cls.onnx").exists():
        raise FileNotFoundError(
            f"Required EQlizer runtime artifact missing for w_gbdt_cls>0: {mdir / 'egemaps_gbdt_5cls.onnx'}"
        )
    if float(cfg.get("w_gbdt_bin", 0.45)) > 0.0 and not (mdir / "egemaps_gbdt_bin.onnx").exists():
        raise FileNotFoundError(
            f"Required EQlizer runtime artifact missing for w_gbdt_bin>0: {mdir / 'egemaps_gbdt_bin.onnx'}"
        )
    ssl_rel = cfg.get("ssl_specialist_onnx")
    if ssl_rel:
        resolve_sibling_artifact(mdir, str(ssl_rel), "ssl_specialist_onnx")

    priors_d = np.load(priors_p)
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    pred = OnnxDualBranchPredictor(
        mdir / "dual_branch_fp32.onnx",
        n_threads=n_threads,
        use_ensemble=True,
        ssl_intra_op_threads=ssl_intra_op_threads,
        ssl_pool_workers=ssl_pool_workers,
        require_artifact_hashes=require_artifact_hashes,
    )
    ext = OpenSmileEGemapsExtractor(SR_8K)
    gate_cfg = load_runtime_gate_config(mdir, crm_policy=crm_policy)
    model_version = str(cfg.get("model_version") or DEFAULT_MODEL_VERSION)

    ver_short = model_version.replace("eqlizer-", "")
    if pred.has_ssl_specialist and pred.has_gbdt_ensemble:
        model_label = f"Hybrid {ver_short} 6L-SSL + Dual-Branch + <1 ms HistGBDT ONNX Ensemble"
    elif pred.has_ssl_specialist:
        model_label = f"Hybrid {ver_short} 6L-SSL + Dual-Branch ONNX FP32"
    elif pred.has_aux_dual_branch and pred.has_gbdt_ensemble:
        model_label = f"Dual-Branch {ver_short} Dual-Specialist + <1 ms HistGBDT ONNX Ensemble (eGeMAPS + 3-ch 8kHz PCEN)"
    elif pred.has_gbdt_ensemble:
        model_label = f"Dual-Branch {ver_short} + <1 ms HistGBDT ONNX Ensemble (eGeMAPS + 3-ch 8kHz PCEN)"
    else:
        model_label = f"Dual-Branch {ver_short} ONNX FP32 (eGeMAPS + 3-ch 8kHz PCEN)"

    return RuntimeStack(
        predictor=pred,
        egemaps_extractor=ext,
        priors=priors,
        gate_cfg=gate_cfg,
        model_version=model_version,
        dsp_schema=str(dsp_schema),
        model_label=model_label,
        license_tier=license_tier,
    )
