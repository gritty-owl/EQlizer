"""Zero-ASR ONNX Runtime FP32 Predictor for EQlizer v7.0 (Tier-0, Dual-Branch, GBDT, 6L-SSL).

Runs strictly on CPU via onnxruntime (zero PyTorch/Transformers/ASR imports in runtime/).
"""
from __future__ import annotations

import hashlib
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort

from runtime.schemas import DEFAULT_MODEL_VERSION

EXPECTED_DSP_SCHEMA = "pcen_v2_8k"


def resolve_sibling_artifact(parent: Path, configured_rel: str, field_name: str) -> Path:
    """Resolve an artifact strictly inside `parent` (or explicit absolute path), blocking CWD escapes."""
    raw = Path(str(configured_rel))
    if raw.is_absolute():
        if raw.exists():
            return raw
        raise FileNotFoundError(f"Configured {field_name} not found: {configured_rel!r}")

    cand = parent / raw.name
    if cand.exists():
        return cand

    parent_res = parent.resolve()
    sub = (parent / raw).resolve()
    try:
        within_parent = sub.is_relative_to(parent_res)
    except AttributeError:  # pragma: no cover
        within_parent = str(sub).startswith(str(parent_res))
    if within_parent and sub.exists():
        return sub

    raise FileNotFoundError(
        f"Configured {field_name} not found in {parent}: {configured_rel!r} (checked {cand})"
    )


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file via chunked streaming read."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def verify_artifact_sha256(path: Path, expected_hex: str, field_name: str) -> None:
    """Fail fast if a model/priors artifact SHA-256 digest mismatches expected_hex."""
    if not isinstance(expected_hex, str) or not expected_hex.strip():
        raise ValueError(f"Expected non-empty SHA-256 hex digest for {field_name}")
    actual = compute_file_sha256(path)
    if actual.lower() != expected_hex.strip().lower():
        raise ValueError(
            f"SHA-256 mismatch for {field_name} ({path}): expected {expected_hex!r}, got {actual!r}"
        )


def _verify_manifest_hash(
    path: Path,
    hashes: dict | None,
    rel_key: str | None,
    field_name: str,
    require_hashes: bool,
) -> None:
    if hashes is None or not isinstance(hashes, dict):
        if require_hashes:
            raise ValueError(
                f"require_artifact_hashes=True but artifact_sha256 manifest is missing for {field_name}"
            )
        return
    exp = hashes.get(path.name)
    if exp is None and rel_key:
        exp = hashes.get(str(rel_key))
    if exp is None:
        if require_hashes:
            raise ValueError(
                f"Missing SHA-256 digest in artifact_sha256 for {field_name} ({path.name})"
            )
        return
    verify_artifact_sha256(path, str(exp), field_name)


class OnnxTier0Predictor:
    """CPU ONNX Runtime predictor for Tier-0 (93-d eGeMAPS MLP)."""

    def __init__(self, onnx_path: str | Path, n_threads: int = 2) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = n_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._n_outputs = len(self.sess.get_outputs())

    def predict(
        self,
        win_8k: np.ndarray,
        win_16k: np.ndarray,
        norm_feat_93: np.ndarray,
    ):
        eg = np.asarray(norm_feat_93, dtype=np.float32).reshape(1, 93)
        outs = self.sess.run(None, {"egemaps_93": eg})
        av, probs = outs[0], outs[1]
        a, v = float(av[0, 0]), float(av[0, 1])
        p_tuple = tuple(float(x) for x in probs[0])
        if self._n_outputs >= 3:
            return a, v, p_tuple, float(outs[2][0, 0])
        return a, v, p_tuple


class OnnxDualBranchPredictor:
    """CPU ONNX Runtime predictor for Native 8 kHz Dual-Branch Model + Optional <1 ms GBDT Ensemble."""

    def __init__(
        self,
        onnx_path: str | Path,
        n_threads: int = 2,
        use_ensemble: bool = True,
        ssl_intra_op_threads: int | None = None,
        ssl_pool_workers: int = 2,
        require_artifact_hashes: bool = False,
    ) -> None:
        import json
        from runtime.audio_dsp import extract_logmel_8k, extract_logmel_deltas_8k

        self.onnx_path = Path(onnx_path)
        parent = self.onnx_path.parent
        cfg_p = parent / "ensemble_config.json"
        cfg: dict | None = None
        if use_ensemble and cfg_p.exists():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            raw_schema = cfg.get("dsp_schema")
            parsed_schema = str(raw_schema) if raw_schema else None
            if parsed_schema != EXPECTED_DSP_SCHEMA:
                raise RuntimeError(
                    f"DSP schema mismatch or missing in {cfg_p}: "
                    f"got {parsed_schema!r}, expected {EXPECTED_DSP_SCHEMA!r}"
                )

        art_hashes = cfg.get("artifact_sha256") if cfg is not None else None
        if require_artifact_hashes and cfg is None:
            raise FileNotFoundError(
                f"require_artifact_hashes=True requires {cfg_p} with artifact_sha256 manifest"
            )
        if cfg is not None:
            _verify_manifest_hash(
                self.onnx_path,
                art_hashes,
                self.onnx_path.name,
                "dual_branch_fp32.onnx",
                require_artifact_hashes,
            )

        has_ssl_cfg = bool(cfg and cfg.get("ssl_specialist_onnx"))
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if has_ssl_cfg:
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
        else:
            opts.intra_op_num_threads = n_threads
        self.sess = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        mel_shape = self.sess.get_inputs()[1].shape
        self.mel_channels = int(mel_shape[1]) if len(mel_shape) >= 2 and isinstance(mel_shape[1], int) else 1
        self._extract_mel = extract_logmel_deltas_8k if self.mel_channels == 3 else extract_logmel_8k
        self._n_outputs = len(self.sess.get_outputs())

        # Optional sibling <1 ms tabular GBDT ONNX ensemble (auto-loaded when co-located in models/)
        self._aux_db_sess: ort.InferenceSession | None = None
        self.w_aux_db_cls: float = 0.0
        self.w_aux_db_bin: float = 0.0
        self.w_aux_db_av: float = 0.0
        self._gbdt5_sess: ort.InferenceSession | None = None
        self._gbdt_bin_sess: ort.InferenceSession | None = None
        self.w_gbdt_cls: float = 0.0
        self.w_gbdt_bin: float = 0.0
        self.blend_mode: str = "log_poe"
        self.bin_blend_mode: str = "log_poe"
        self.gbdt5_runtime_temp_scale: float = 1.0
        self.feature_sanitizer: str | None = None
        self.cls_logit_adj_bias: np.ndarray | None = None
        self.f0_cal_slope: float = 0.0
        self.f0_cal_intercept: float = 0.0
        self.bin_post_temp: float = 1.0
        self.bin_post_bias: float = 0.0
        self._has_ensemble_cfg: bool = False
        self.has_gbdt_ensemble: bool = False
        self.has_aux_dual_branch: bool = False
        self.aux_db_onnx_name: str | None = None
        self._ssl_sess: ort.InferenceSession | None = None
        self.has_ssl_specialist: bool = False
        self.ssl_onnx_name: str | None = None
        self.uses_wav16k: bool = False
        self.ssl_window_samples: int = 32_000
        self.w_ssl_av: float = 0.0
        self.w_ssl_cls: float = 0.0
        self.w_ssl_bin: float = 0.0
        self.ssl_cls_blend_mode: str = "linear"
        self.ssl_bin_blend_mode: str = "log_poe"
        self.model_version: str = DEFAULT_MODEL_VERSION
        self.dsp_schema: str | None = None
        self.ema_alpha_distress: float | None = None
        self.causal_baseline_rho: float = 0.0
        self.causal_baseline_mu_pop: float = -3.5
        self.causal_baseline_gate_p: float = 0.25
        self.causal_baseline_clip: float = 0.80
        self.causal_baseline_one_sided: bool = True
        self.causal_baseline_max_window: int = 30
        self.causal_baseline_warmup_full_window: bool = True
        self._ssl_executor: ThreadPoolExecutor | None = None
        self._ssl_exec_lock = threading.Lock()
        self._ssl_pool_workers = max(int(ssl_pool_workers), 1)
        self._ssl_finalizer: weakref.finalize | None = None

        if cfg is not None:
            g5_p = parent / "egemaps_gbdt_5cls.onnx"
            gb_p = parent / "egemaps_gbdt_bin.onnx"
            if cfg.get("model_version"):
                self.model_version = str(cfg["model_version"])
            if cfg.get("ema_alpha_distress") is not None:
                alpha_d = float(cfg["ema_alpha_distress"])
                if not (0.0 < alpha_d <= 1.0):
                    raise ValueError(f"ema_alpha_distress must be in (0, 1], got {alpha_d!r}")
                self.ema_alpha_distress = alpha_d
            if cfg.get("causal_baseline_rho") is not None:
                cb_rho = float(cfg["causal_baseline_rho"])
                if not (0.0 <= cb_rho < 1.0):
                    raise ValueError(f"causal_baseline_rho must be in [0, 1), got {cb_rho!r}")
                self.causal_baseline_rho = cb_rho
            if cfg.get("causal_baseline_mu_pop") is not None:
                self.causal_baseline_mu_pop = float(cfg["causal_baseline_mu_pop"])
            if cfg.get("causal_baseline_gate_p") is not None:
                cb_gp = float(cfg["causal_baseline_gate_p"])
                if not (0.0 < cb_gp <= 1.0):
                    raise ValueError(f"causal_baseline_gate_p must be in (0, 1], got {cb_gp!r}")
                self.causal_baseline_gate_p = cb_gp
            if cfg.get("causal_baseline_clip") is not None:
                cb_cl = float(cfg["causal_baseline_clip"])
                if cb_cl < 0.0:
                    raise ValueError(f"causal_baseline_clip must be >= 0.0, got {cb_cl!r}")
                self.causal_baseline_clip = cb_cl
            if cfg.get("causal_baseline_one_sided") is not None:
                self.causal_baseline_one_sided = bool(cfg["causal_baseline_one_sided"])
            if cfg.get("causal_baseline_max_window") is not None:
                cb_mw = int(cfg["causal_baseline_max_window"])
                if cb_mw < 1:
                    raise ValueError(f"causal_baseline_max_window must be >= 1, got {cb_mw!r}")
                self.causal_baseline_max_window = cb_mw
            if cfg.get("causal_baseline_warmup_full_window") is not None:
                self.causal_baseline_warmup_full_window = bool(cfg["causal_baseline_warmup_full_window"])
            self.dsp_schema = str(cfg.get("dsp_schema"))
            aux_rel = cfg.get("aux_dual_branch_onnx")
            if aux_rel:
                aux_p = resolve_sibling_artifact(parent, str(aux_rel), "aux_dual_branch_onnx")
                _verify_manifest_hash(
                    aux_p, art_hashes, str(aux_rel), "aux_dual_branch_onnx", require_artifact_hashes
                )
                self._aux_db_sess = ort.InferenceSession(
                    str(aux_p), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self.w_aux_db_cls = float(cfg.get("w_aux_db_cls", 0.0))
                self.w_aux_db_bin = float(cfg.get("w_aux_db_bin", 0.0))
                self.w_aux_db_av = float(cfg.get("w_aux_db_av", 0.0))
                self.has_aux_dual_branch = True
                self.aux_db_onnx_name = aux_p.name

            self.w_gbdt_cls = float(cfg.get("w_gbdt_cls", 0.45))
            self.w_gbdt_bin = float(cfg.get("w_gbdt_bin", 0.45))
            self.blend_mode = str(cfg.get("blend_mode", "log_poe")).lower()
            self.bin_blend_mode = str(cfg.get("bin_blend_mode", "log_poe")).lower()
            self.gbdt5_runtime_temp_scale = max(float(cfg.get("gbdt5_runtime_temp_scale", 1.0)), 0.1)
            fs_cfg = cfg.get("feature_sanitizer")
            self.feature_sanitizer = str(fs_cfg) if fs_cfg else None
            adj_cfg = cfg.get("cls_logit_adj_bias")
            if adj_cfg is not None and len(adj_cfg) == 5:
                self.cls_logit_adj_bias = np.asarray(adj_cfg, dtype=np.float64)
            self.f0_cal_slope = float(cfg.get("f0_cal_slope", 0.0))
            self.f0_cal_intercept = float(cfg.get("f0_cal_intercept", 0.0))
            self.bin_post_temp = max(float(cfg.get("bin_post_temp", 1.0)), 0.1)
            self.bin_post_bias = float(cfg.get("bin_post_bias", 0.0))
            self._has_ensemble_cfg = True

            g_opts = ort.SessionOptions()
            g_opts.intra_op_num_threads = 1
            g_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if self.w_gbdt_cls > 0.0:
                if not g5_p.exists():
                    raise FileNotFoundError(
                        f"Configured w_gbdt_cls={self.w_gbdt_cls} but missing {g5_p}"
                    )
                _verify_manifest_hash(
                    g5_p, art_hashes, g5_p.name, "egemaps_gbdt_5cls.onnx", require_artifact_hashes
                )
                self._gbdt5_sess = ort.InferenceSession(
                    str(g5_p), sess_options=g_opts, providers=["CPUExecutionProvider"]
                )
            if self.w_gbdt_bin > 0.0:
                if not gb_p.exists():
                    raise FileNotFoundError(
                        f"Configured w_gbdt_bin={self.w_gbdt_bin} but missing {gb_p}"
                    )
                _verify_manifest_hash(
                    gb_p, art_hashes, gb_p.name, "egemaps_gbdt_bin.onnx", require_artifact_hashes
                )
                self._gbdt_bin_sess = ort.InferenceSession(
                    str(gb_p), sess_options=g_opts, providers=["CPUExecutionProvider"]
                )
            self.has_gbdt_ensemble = (self._gbdt5_sess is not None) or (self._gbdt_bin_sess is not None)

            ssl_rel = cfg.get("ssl_specialist_onnx")
            if ssl_rel:
                ssl_p = resolve_sibling_artifact(parent, str(ssl_rel), "ssl_specialist_onnx")
                _verify_manifest_hash(
                    ssl_p, art_hashes, str(ssl_rel), "ssl_specialist_onnx", require_artifact_hashes
                )
                ssl_opts = ort.SessionOptions()
                eff_ssl_threads = (
                    int(ssl_intra_op_threads)
                    if ssl_intra_op_threads is not None
                    else int(cfg.get("ssl_intra_op_threads", 4))
                )
                ssl_opts.intra_op_num_threads = max(eff_ssl_threads, 1)
                ssl_opts.inter_op_num_threads = 1
                ssl_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._ssl_sess = ort.InferenceSession(
                    str(ssl_p), sess_options=ssl_opts, providers=["CPUExecutionProvider"]
                )
                self.w_ssl_av = float(cfg.get("w_ssl_av", 0.0))
                self.w_ssl_cls = float(cfg.get("w_ssl_cls", 0.0))
                self.w_ssl_bin = float(cfg.get("w_ssl_bin", 0.0))
                self.ssl_cls_blend_mode = str(cfg.get("ssl_cls_blend_mode", "linear")).lower()
                self.ssl_bin_blend_mode = str(cfg.get("ssl_bin_blend_mode", "log_poe")).lower()
                self.ssl_window_samples = max(int(cfg.get("ssl_window_samples", 32_000)), 16_000)
                self.has_ssl_specialist = True
                self.ssl_onnx_name = ssl_p.name
                self.uses_wav16k = True

    def get_ssl_executor(self) -> ThreadPoolExecutor | None:
        """Return shared bounded SSL ThreadPoolExecutor across sessions (no per-call thread sprawl)."""
        if self._ssl_sess is None:
            return None
        with self._ssl_exec_lock:
            if self._ssl_executor is None:
                pool = ThreadPoolExecutor(
                    max_workers=self._ssl_pool_workers,
                    thread_name_prefix="eqlizer-ssl",
                )
                self._ssl_executor = pool
                self._ssl_finalizer = weakref.finalize(self, pool.shutdown, False)
            return self._ssl_executor

    def close(self) -> None:
        """Shut down shared SSL executor if initialized."""
        with self._ssl_exec_lock:
            pool = self._ssl_executor
            self._ssl_executor = None
            fin = self._ssl_finalizer
            self._ssl_finalizer = None
        if fin is not None:
            fin.detach()
        if pool is not None:
            pool.shutdown(wait=True)

    def run_ssl_only(
        self,
        win_16k: np.ndarray | None,
        win_8k: np.ndarray | None = None,
    ) -> tuple[float, float, np.ndarray, float] | None:
        """Run optional contiguous 6L PSTN SSL specialist ONNX on trailing 2.0 s 16 kHz PCM."""
        if self._ssl_sess is None:
            return None
        n_req = int(self.ssl_window_samples)
        if win_16k is not None and len(win_16k) > 0:
            arr = np.asarray(win_16k, dtype=np.float32).reshape(-1)
            x16 = arr[-n_req:] if len(arr) >= n_req else np.pad(arr, (n_req - len(arr), 0))
        elif win_8k is not None and len(win_8k) > 0:
            import scipy.signal as sig

            n8_req = max(n_req // 2, 1)
            arr8 = np.asarray(win_8k, dtype=np.float32).reshape(-1)
            seg8 = arr8[-n8_req:] if len(arr8) >= n8_req else np.pad(arr8, (n8_req - len(arr8), 0))
            x16 = sig.resample_poly(seg8, 2, 1).astype(np.float32)[-n_req:]
        else:
            x16 = np.zeros(n_req, dtype=np.float32)

        outs = self._ssl_sess.run(None, {"wav_16k": x16.astype(np.float32).reshape(1, n_req)})
        av_s = outs[0]
        p_s = outs[1][0].astype(np.float64)
        b_s = float(outs[2][0, 0]) if len(outs) >= 3 else float(p_s[4])
        return float(av_s[0, 0]), float(av_s[0, 1]), p_s, b_s

    def predict_from_features(
        self,
        norm_feat_93: np.ndarray,
        mel_tensor: np.ndarray,
        win_16k: np.ndarray | None = None,
        precomputed_ssl: tuple[float, float, np.ndarray, float] | None = None,
    ):
        """Run inference directly from pre-extracted (93-d eGeMAPS, [C, 64, 251] or [1, C, 64, 251] Log-Mel)."""
        from runtime.normaliser import sanitize_egemaps_93_np

        eg = np.asarray(norm_feat_93, dtype=np.float32).reshape(1, 93)
        z_f0_global = float(eg[0, 88])
        mel = np.asarray(mel_tensor, dtype=np.float32)
        if mel.ndim == 3:
            mel = mel[None, :, :, :]
        outs = self.sess.run(None, {"egemaps_93": eg, "logmel_8k": mel})
        av, probs = outs[0], outs[1][0].astype(np.float64)
        a, v = float(av[0, 0]), float(av[0, 1])
        p_bin_nn = float(outs[2][0, 0]) if self._n_outputs >= 3 else float(probs[4])

        if self._aux_db_sess is not None:
            aux_outs = self._aux_db_sess.run(None, {"egemaps_93": eg, "logmel_8k": mel})
            a_aux, v_aux = float(aux_outs[0][0, 0]), float(aux_outs[0][0, 1])
            p_aux = aux_outs[1][0].astype(np.float64)
            b_aux = float(aux_outs[2][0, 0]) if len(aux_outs) >= 3 else float(p_aux[4])
            if self.w_aux_db_av > 0.0:
                wa_av = self.w_aux_db_av
                a = (1.0 - wa_av) * a + wa_av * a_aux
                v = (1.0 - wa_av) * v + wa_av * v_aux
            if self.w_aux_db_cls > 0.0:
                wa_c = self.w_aux_db_cls
                probs = (1.0 - wa_c) * np.clip(probs, 0.0, 1.0) + wa_c * np.clip(p_aux, 0.0, 1.0)
                probs = probs / max(float(np.sum(probs)), 1e-9)
            if self.w_aux_db_bin > 0.0:
                wa_b = self.w_aux_db_bin
                b0_c = float(np.clip(p_bin_nn, 1e-6, 1.0 - 1e-6))
                b1_c = float(np.clip(b_aux, 1e-6, 1.0 - 1e-6))
                lb_nn = (1.0 - wa_b) * float(np.log(b0_c / (1.0 - b0_c))) + wa_b * float(np.log(b1_c / (1.0 - b1_c)))
                p_bin_nn = float(1.0 / (1.0 + np.exp(-np.clip(lb_nn, -20.0, 20.0))))

        if self._has_ensemble_cfg:
            eg_gbdt = (
                sanitize_egemaps_93_np(eg)
                if self.feature_sanitizer == "v2_pitch_rel_codec_mask"
                else eg
            )
            if self._gbdt5_sess is not None and self.w_gbdt_cls > 0.0:
                p_g5 = self._gbdt5_sess.run(None, {"egemaps_93": eg_gbdt})[0][0].astype(np.float64)
                if abs(self.gbdt5_runtime_temp_scale - 1.0) > 1e-6:
                    # Rescale GBDT softmax temperature at runtime (log-prob scaling == T_old / T_new)
                    lp_g5 = np.log(np.clip(p_g5, 1e-9, 1.0)) * self.gbdt5_runtime_temp_scale
                    lp_g5 = lp_g5 - float(np.max(lp_g5))
                    p_g5 = np.exp(lp_g5)
                    p_g5 = p_g5 / max(float(np.sum(p_g5)), 1e-9)

                wc = self.w_gbdt_cls
                if self.blend_mode == "linear":
                    probs = (1.0 - wc) * np.clip(probs, 0.0, 1.0) + wc * np.clip(p_g5, 0.0, 1.0)
                    probs = probs / max(float(np.sum(probs)), 1e-9)
                else:
                    # Bayesian Product-of-Experts (log-space) blend
                    p_nn_c = np.clip(probs, 1e-6, 1.0)
                    p_g5_c = np.clip(p_g5, 1e-6, 1.0)
                    log_p = (1.0 - wc) * np.log(p_nn_c) + wc * np.log(p_g5_c)
                    log_p = log_p - float(np.max(log_p))
                    probs = np.exp(log_p)
                    probs = probs / max(float(np.sum(probs)), 1e-9)

            if self._gbdt_bin_sess is not None and self.w_gbdt_bin > 0.0:
                p_gb = float(self._gbdt_bin_sess.run(None, {"egemaps_93": eg_gbdt})[0][0, 0])
                wb = self.w_gbdt_bin
                if self.bin_blend_mode == "linear":
                    p_bin_base = float(np.clip((1.0 - wb) * p_bin_nn + wb * p_gb, 0.0, 1.0))
                else:
                    b_nn_c = float(np.clip(p_bin_nn, 1e-6, 1.0 - 1e-6))
                    b_gb_c = float(np.clip(p_gb, 1e-6, 1.0 - 1e-6))
                    log_b_base = (1.0 - wb) * float(np.log(b_nn_c / (1.0 - b_nn_c))) + wb * float(np.log(b_gb_c / (1.0 - b_gb_c)))
                    p_bin_base = float(1.0 / (1.0 + np.exp(-np.clip(log_b_base, -20.0, 20.0))))
            else:
                p_bin_base = p_bin_nn

            if self._ssl_sess is not None:
                if precomputed_ssl is not None:
                    ssl_out = precomputed_ssl
                elif win_16k is not None and len(win_16k) > 0:
                    ssl_out = self.run_ssl_only(win_16k)
                elif self.w_ssl_av > 0.0 or self.w_ssl_cls > 0.0 or self.w_ssl_bin > 0.0:
                    raise ValueError(
                        "SSL specialist is active and weighted; pass win_16k or precomputed_ssl to predict_from_features()"
                    )
                else:
                    ssl_out = None
                if ssl_out is not None:
                    a_s, v_s, p_s, b_s = ssl_out
                    if self.w_ssl_av > 0.0:
                        w_av = self.w_ssl_av
                        a = (1.0 - w_av) * a + w_av * a_s
                        v = (1.0 - w_av) * v + w_av * v_s
                    if self.w_ssl_cls > 0.0:
                        w_c = self.w_ssl_cls
                        if self.ssl_cls_blend_mode == "log_poe":
                            p0_c = np.clip(probs, 1e-6, 1.0)
                            ps_c = np.clip(p_s, 1e-6, 1.0)
                            lp_mix = (1.0 - w_c) * np.log(p0_c) + w_c * np.log(ps_c)
                            lp_mix = lp_mix - float(np.max(lp_mix))
                            probs = np.exp(lp_mix)
                            probs = probs / max(float(np.sum(probs)), 1e-9)
                        else:
                            probs = (1.0 - w_c) * np.clip(probs, 0.0, 1.0) + w_c * np.clip(p_s, 0.0, 1.0)
                            probs = probs / max(float(np.sum(probs)), 1e-9)
                    if self.w_ssl_bin > 0.0:
                        w_b = self.w_ssl_bin
                        if self.ssl_bin_blend_mode == "linear":
                            p_bin_base = float(np.clip((1.0 - w_b) * p_bin_base + w_b * b_s, 0.0, 1.0))
                        else:
                            b0_c = float(np.clip(p_bin_base, 1e-6, 1.0 - 1e-6))
                            bs_c = float(np.clip(b_s, 1e-6, 1.0 - 1e-6))
                            lb_mix = (1.0 - w_b) * float(np.log(b0_c / (1.0 - b0_c))) + w_b * float(np.log(bs_c / (1.0 - bs_c)))
                            p_bin_base = float(1.0 / (1.0 + np.exp(-np.clip(lb_mix, -20.0, 20.0))))

            if self.cls_logit_adj_bias is not None:
                log_p_adj = np.log(np.clip(probs, 1e-9, 1.0)) + self.cls_logit_adj_bias
                log_p_adj = log_p_adj - float(np.max(log_p_adj))
                probs = np.exp(log_p_adj)
                probs = probs / max(float(np.sum(probs)), 1e-9)

            has_post_cal = (
                abs(self.f0_cal_slope) > 1e-9
                or abs(self.f0_cal_intercept) > 1e-9
                or abs(self.bin_post_temp - 1.0) > 1e-6
                or abs(self.bin_post_bias) > 1e-9
            )
            if has_post_cal:
                b_c = float(np.clip(p_bin_base, 1e-6, 1.0 - 1e-6))
                log_b = float(np.log(b_c / (1.0 - b_c)))
                log_b = log_b - self.f0_cal_slope * z_f0_global + self.f0_cal_intercept
                log_b = log_b / self.bin_post_temp + self.bin_post_bias
                p_bin = float(1.0 / (1.0 + np.exp(-np.clip(log_b, -20.0, 20.0))))
            else:
                p_bin = p_bin_base
            return a, v, tuple(float(x) for x in probs), p_bin

        p_tuple = tuple(float(x) for x in probs)
        if self._n_outputs >= 3:
            return a, v, p_tuple, p_bin_nn
        return a, v, p_tuple

    def predict(
        self,
        win_8k: np.ndarray,
        win_16k: np.ndarray,
        norm_feat_93: np.ndarray,
        precomputed_ssl: tuple[float, float, np.ndarray, float] | None = None,
    ):
        mel = self._extract_mel(win_8k)[None, :, :, :]  # [1, C, 64, 251]
        if precomputed_ssl is None and self._ssl_sess is not None:
            precomputed_ssl = self.run_ssl_only(win_16k, win_8k=win_8k)
        return self.predict_from_features(norm_feat_93, mel, win_16k=win_16k, precomputed_ssl=precomputed_ssl)
