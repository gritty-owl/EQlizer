"""Zero-ASR ONNX Runtime FP32 Predictor for EQlizer v3.1 (Tier-0 and Tier-1).

Runs strictly on CPU via onnxruntime (zero PyTorch/Transformers/ASR imports in runtime/).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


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


class OnnxEnsemblePredictor:
    """Val-calibrated Dual-Branch + Tier-0 CPU ONNX Ensemble (EQlizer v3.3).

    Computes eGeMAPS & 3-ch Log-Mel once, runs both ONNX sessions (+0.18 ms),
    and returns:
      - blended (arousal, valence)
      - temperature-calibrated blended 5-class probabilities (for SafetyGate & ECE)
      - blended binary distress probability p_distress_bin
    Provides `predict_discrete_class(probs)` / `adjust_probs_for_discrete(probs)`
    for prior-adjusted 5-class UAR & UI emotion display without distorting SafetyGate.
    """

    def __init__(
        self,
        dual_onnx_path: str | Path,
        tier0_onnx_path: str | Path | None = None,
        calibration_json_path: str | Path | None = None,
        n_threads: int = 2,
    ) -> None:
        from runtime.audio_dsp import extract_logmel_8k, extract_logmel_deltas_8k

        dual_p = Path(dual_onnx_path)
        tier0_p = Path(tier0_onnx_path) if tier0_onnx_path is not None else None
        self.has_dual = dual_p.exists()
        self.has_tier0 = tier0_p is not None and tier0_p.exists()
        if not self.has_dual and not self.has_tier0:
            raise FileNotFoundError(f"Missing ONNX models: {dual_p}, {tier0_p}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = n_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.db_sess = (
            ort.InferenceSession(str(dual_p), sess_options=opts, providers=["CPUExecutionProvider"])
            if self.has_dual
            else None
        )
        self.t0_sess = (
            ort.InferenceSession(str(tier0_p), sess_options=opts, providers=["CPUExecutionProvider"])
            if self.has_tier0
            else None
        )
        if self.db_sess is not None:
            mel_shape = self.db_sess.get_inputs()[1].shape
            self.mel_channels = int(mel_shape[1]) if len(mel_shape) >= 2 and isinstance(mel_shape[1], int) else 1
            self._extract_mel = extract_logmel_deltas_8k if self.mel_channels == 3 else extract_logmel_8k
        else:
            self.mel_channels = 0
            self._extract_mel = None

        cal: dict = {}
        if calibration_json_path is not None and Path(calibration_json_path).exists():
            cal = json.loads(Path(calibration_json_path).read_text(encoding="utf-8"))

        self.w_av = float(cal.get("w_av", 0.5)) if (self.has_dual and self.has_tier0) else (1.0 if self.has_dual else 0.0)
        self.w_cls = float(cal.get("w_cls", 0.8)) if (self.has_dual and self.has_tier0) else (1.0 if self.has_dual else 0.0)
        self.temp_ens = max(float(cal.get("temp_ens", 1.0)), 0.1) if (self.has_dual and self.has_tier0) else 1.0
        self.w_dis = float(cal.get("w_dis", 0.4)) if (self.has_dual and self.has_tier0) else (1.0 if self.has_dual else 0.0)
        self.prior_alpha = float(cal.get("prior_alpha", 0.0))
        prior_vec = cal.get("prior_train", [0.2, 0.2, 0.2, 0.2, 0.2])
        self._log_prior = np.log(np.clip(np.asarray(prior_vec, dtype=np.float64), 1e-7, 1.0))

    @classmethod
    def from_models_dir(cls, models_dir: str | Path, n_threads: int = 2):
        mdir = Path(models_dir)
        dual_p = mdir / "dual_branch_fp32.onnx"
        tier0_p = mdir / "tier0_egemaps_fp32.onnx"
        cal_p = mdir / "ensemble_calibration.json"
        if dual_p.exists() and tier0_p.exists():
            return cls(dual_p, tier0_p, cal_p if cal_p.exists() else None, n_threads=n_threads)
        if dual_p.exists():
            return OnnxDualBranchPredictor(dual_p, n_threads=n_threads)
        return OnnxTier0Predictor(tier0_p, n_threads=n_threads)

    @staticmethod
    def _softmax_1d(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits)
        e = np.exp(z)
        return e / np.sum(e)

    def adjust_probs_for_discrete(self, probs) -> tuple[float, float, float, float, float]:
        """Apply unified val-tuned prior adjustment without altering calibrated SafetyGate probs."""
        p_arr = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
        if abs(self.prior_alpha) < 1e-9:
            p_arr = p_arr / np.sum(p_arr)
            return tuple(float(x) for x in p_arr)
        adj = self._softmax_1d(np.log(p_arr) - self.prior_alpha * self._log_prior)
        return tuple(float(x) for x in adj)

    def predict_discrete_class(self, probs) -> int:
        """Return prior-adjusted argmax class index (0..4) for UAR & UI emotion label."""
        adj = self.adjust_probs_for_discrete(probs)
        return int(np.argmax(adj))

    def predict_from_features(
        self,
        norm_feat_93: np.ndarray,
        mel_batch: np.ndarray | None = None,
    ) -> tuple[float, float, tuple[float, float, float, float, float], float]:
        eg = np.asarray(norm_feat_93, dtype=np.float32).reshape(1, 93)
        if self.db_sess is not None and mel_batch is not None:
            o_db = self.db_sess.run(None, {"egemaps_93": eg, "logmel_8k": mel_batch})
            av_db = o_db[0][0]
            p_db = o_db[1][0]
            d_db = float(o_db[2][0, 0]) if len(o_db) >= 3 else float(p_db[4])
        else:
            av_db = p_db = d_db = None

        if self.t0_sess is not None:
            o_t0 = self.t0_sess.run(None, {"egemaps_93": eg})
            av_t0 = o_t0[0][0]
            p_t0 = o_t0[1][0]
            d_t0 = float(o_t0[2][0, 0]) if len(o_t0) >= 3 else float(p_t0[4])
        else:
            av_t0 = p_t0 = d_t0 = None

        if av_db is not None and av_t0 is not None:
            av = self.w_av * av_db + (1.0 - self.w_av) * av_t0
            p_blend = np.clip(self.w_cls * p_db + (1.0 - self.w_cls) * p_t0, 1e-7, 1.0)
            p_cal = self._softmax_1d(np.log(p_blend) / self.temp_ens) if abs(self.temp_ens - 1.0) > 1e-6 else (p_blend / np.sum(p_blend))
            d_val = float(self.w_dis * d_db + (1.0 - self.w_dis) * d_t0)
            return float(av[0]), float(av[1]), tuple(float(x) for x in p_cal), d_val
        if av_db is not None:
            return float(av_db[0]), float(av_db[1]), tuple(float(x) for x in p_db), float(d_db)
        return float(av_t0[0]), float(av_t0[1]), tuple(float(x) for x in p_t0), float(d_t0)

    def predict(
        self,
        win_8k: np.ndarray,
        win_16k: np.ndarray,
        norm_feat_93: np.ndarray,
    ) -> tuple[float, float, tuple[float, float, float, float, float], float]:
        mel = self._extract_mel(win_8k)[None, :, :, :] if self._extract_mel is not None else None
        return self.predict_from_features(norm_feat_93, mel)


class OnnxTier1Predictor:
    """CPU ONNX Runtime predictor for Tier-1 (WavLM L0-L6 FP32 + Fusion Head)."""

    def __init__(
        self,
        wavlm_onnx_path: str | Path,
        head_onnx_path: str | Path,
        n_threads: int = 4,
    ) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = n_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.wavlm_sess = ort.InferenceSession(
            str(wavlm_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        head_opts = ort.SessionOptions()
        head_opts.intra_op_num_threads = 2
        head_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.head_sess = ort.InferenceSession(
            str(head_onnx_path), sess_options=head_opts, providers=["CPUExecutionProvider"]
        )

    def predict(
        self,
        win_8k: np.ndarray,
        win_16k: np.ndarray,
        norm_feat_93: np.ndarray,
    ) -> tuple[float, float, tuple[float, float, float, float, float]]:
        wav = np.asarray(win_16k, dtype=np.float32).reshape(1, -1)
        eg = np.asarray(norm_feat_93, dtype=np.float32).reshape(1, 93)
        ssl_states = self.wavlm_sess.run(None, {"wav_16k": wav})[0]
        av, probs = self.head_sess.run(None, {"egemaps_93": eg, "ssl_l2_l6": ssl_states})
        a, v = float(av[0, 0]), float(av[0, 1])
        p_tuple = tuple(float(x) for x in probs[0])
        return a, v, p_tuple


class OnnxDualBranchPredictor:
    """CPU ONNX Runtime predictor for Native 8 kHz Dual-Branch Model (eGeMAPS 93-d + Log-Mel DS-CNN)."""

    def __init__(self, onnx_path: str | Path, n_threads: int = 2) -> None:
        from runtime.audio_dsp import extract_logmel_8k, extract_logmel_deltas_8k

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = n_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        mel_shape = self.sess.get_inputs()[1].shape
        self.mel_channels = int(mel_shape[1]) if len(mel_shape) >= 2 and isinstance(mel_shape[1], int) else 1
        self._extract_mel = extract_logmel_deltas_8k if self.mel_channels == 3 else extract_logmel_8k
        self._n_outputs = len(self.sess.get_outputs())

    def predict(
        self,
        win_8k: np.ndarray,
        win_16k: np.ndarray,
        norm_feat_93: np.ndarray,
    ):
        eg = np.asarray(norm_feat_93, dtype=np.float32).reshape(1, 93)
        mel = self._extract_mel(win_8k)[None, :, :, :]  # [1, C, 64, 251]
        outs = self.sess.run(None, {"egemaps_93": eg, "logmel_8k": mel})
        av, probs = outs[0], outs[1]
        a, v = float(av[0, 0]), float(av[0, 1])
        p_tuple = tuple(float(x) for x in probs[0])
        if self._n_outputs >= 3:
            return a, v, p_tuple, float(outs[2][0, 0])
        return a, v, p_tuple


class OnnxEnsemblePredictor:
    """Val-calibrated Dual-Branch + Tier-0 CPU ONNX Ensemble (EQlizer v3.3).

    Computes eGeMAPS & 3-ch Log-Mel once, runs both ONNX sessions (+0.18 ms),
    and returns:
      - blended (arousal, valence)
      - temperature-calibrated blended 5-class probabilities (for SafetyGate & ECE)
      - blended binary distress probability p_distress_bin
    Provides `predict_discrete_class(probs)` / `adjust_probs_for_discrete(probs)`
    for prior-adjusted 5-class UAR & UI emotion display without distorting SafetyGate.
    """

    def __init__(
        self,
        dual_onnx_path: str | Path,
        tier0_onnx_path: str | Path | None = None,
        calibration_json_path: str | Path | None = None,
        n_threads: int = 2,
    ) -> None:
        from runtime.audio_dsp import extract_logmel_8k, extract_logmel_deltas_8k

        dual_p = Path(dual_onnx_path)
        tier0_p = Path(tier0_onnx_path) if tier0_onnx_path is not None else None
        self.has_dual = dual_p.exists()
        self.has_tier0 = tier0_p is not None and tier0_p.exists()
        if not self.has_dual and not self.has_tier0:
            raise FileNotFoundError(f"Missing ONNX models: {dual_p}, {tier0_p}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = n_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.db_sess = (
            ort.InferenceSession(str(dual_p), sess_options=opts, providers=["CPUExecutionProvider"])
            if self.has_dual
            else None
        )
        self.t0_sess = (
            ort.InferenceSession(str(tier0_p), sess_options=opts, providers=["CPUExecutionProvider"])
            if self.has_tier0
            else None
        )
        if self.db_sess is not None:
            mel_shape = self.db_sess.get_inputs()[1].shape
            self.mel_channels = int(mel_shape[1]) if len(mel_shape) >= 2 and isinstance(mel_shape[1], int) else 1
            self._extract_mel = extract_logmel_deltas_8k if self.mel_channels == 3 else extract_logmel_8k
        else:
            self.mel_channels = 0
            self._extract_mel = None

        cal: dict = {}
        if calibration_json_path is not None and Path(calibration_json_path).exists():
            cal = json.loads(Path(calibration_json_path).read_text(encoding="utf-8"))

        self.w_av = float(cal.get("w_av", 0.5)) if (self.has_dual and self.has_tier0) else (1.0 if self.has_dual else 0.0)
        self.w_cls = float(cal.get("w_cls", 0.8)) if (self.has_dual and self.has_tier0) else (1.0 if self.has_dual else 0.0)
        self.temp_ens = max(float(cal.get("temp_ens", 1.0)), 0.1) if (self.has_dual and self.has_tier0) else 1.0
        self.w_dis = float(cal.get("w_dis", 0.4)) if (self.has_dual and self.has_tier0) else (1.0 if self.has_dual else 0.0)
        self.prior_alpha = float(cal.get("prior_alpha", 0.0))
        prior_vec = cal.get("prior_train", [0.2, 0.2, 0.2, 0.2, 0.2])
        self._log_prior = np.log(np.clip(np.asarray(prior_vec, dtype=np.float64), 1e-7, 1.0))

    @classmethod
    def from_models_dir(cls, models_dir: str | Path, n_threads: int = 2):
        mdir = Path(models_dir)
        dual_p = mdir / "dual_branch_fp32.onnx"
        tier0_p = mdir / "tier0_egemaps_fp32.onnx"
        cal_p = mdir / "ensemble_calibration.json"
        if dual_p.exists() and tier0_p.exists():
            return cls(dual_p, tier0_p, cal_p if cal_p.exists() else None, n_threads=n_threads)
        if dual_p.exists():
            return OnnxDualBranchPredictor(dual_p, n_threads=n_threads)
        return OnnxTier0Predictor(tier0_p, n_threads=n_threads)

    @staticmethod
    def _softmax_1d(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits)
        e = np.exp(z)
        return e / np.sum(e)

    def adjust_probs_for_discrete(self, probs) -> tuple[float, float, float, float, float]:
        """Apply unified val-tuned prior adjustment without altering calibrated SafetyGate probs."""
        p_arr = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
        if abs(self.prior_alpha) < 1e-9:
            p_arr = p_arr / np.sum(p_arr)
            return tuple(float(x) for x in p_arr)
        adj = self._softmax_1d(np.log(p_arr) - self.prior_alpha * self._log_prior)
        return tuple(float(x) for x in adj)

    def predict_discrete_class(self, probs) -> int:
        """Return prior-adjusted argmax class index (0..4) for UAR & UI emotion label."""
        adj = self.adjust_probs_for_discrete(probs)
        return int(np.argmax(adj))

    def predict_from_features(
        self,
        norm_feat_93: np.ndarray,
        mel_batch: np.ndarray | None = None,
    ) -> tuple[float, float, tuple[float, float, float, float, float], float]:
        eg = np.asarray(norm_feat_93, dtype=np.float32).reshape(1, 93)
        if self.db_sess is not None and mel_batch is not None:
            o_db = self.db_sess.run(None, {"egemaps_93": eg, "logmel_8k": mel_batch})
            av_db = o_db[0][0]
            p_db = o_db[1][0]
            d_db = float(o_db[2][0, 0]) if len(o_db) >= 3 else float(p_db[4])
        else:
            av_db = p_db = d_db = None

        if self.t0_sess is not None:
            o_t0 = self.t0_sess.run(None, {"egemaps_93": eg})
            av_t0 = o_t0[0][0]
            p_t0 = o_t0[1][0]
            d_t0 = float(o_t0[2][0, 0]) if len(o_t0) >= 3 else float(p_t0[4])
        else:
            av_t0 = p_t0 = d_t0 = None

        if av_db is not None and av_t0 is not None:
            av = self.w_av * av_db + (1.0 - self.w_av) * av_t0
            p_blend = np.clip(self.w_cls * p_db + (1.0 - self.w_cls) * p_t0, 1e-7, 1.0)
            p_cal = self._softmax_1d(np.log(p_blend) / self.temp_ens) if abs(self.temp_ens - 1.0) > 1e-6 else (p_blend / np.sum(p_blend))
            d_val = float(self.w_dis * d_db + (1.0 - self.w_dis) * d_t0)
            return float(av[0]), float(av[1]), tuple(float(x) for x in p_cal), d_val
        if av_db is not None:
            return float(av_db[0]), float(av_db[1]), tuple(float(x) for x in p_db), float(d_db)
        return float(av_t0[0]), float(av_t0[1]), tuple(float(x) for x in p_t0), float(d_t0)

    def predict(
        self,
        win_8k: np.ndarray,
        win_16k: np.ndarray,
        norm_feat_93: np.ndarray,
    ) -> tuple[float, float, tuple[float, float, float, float, float], float]:
        mel = self._extract_mel(win_8k)[None, :, :, :] if self._extract_mel is not None else None
        return self.predict_from_features(norm_feat_93, mel)
