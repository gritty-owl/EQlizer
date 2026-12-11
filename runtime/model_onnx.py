"""Zero-ASR ONNX Runtime FP32 Predictor for EQlizer v3.1 (Tier-0 and Tier-1).

Runs strictly on CPU via onnxruntime (zero PyTorch/Transformers/ASR imports in runtime/).
"""
from __future__ import annotations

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
    """CPU ONNX Runtime predictor for Native 8 kHz Dual-Branch Model + Optional <1 ms GBDT Ensemble."""

    def __init__(self, onnx_path: str | Path, n_threads: int = 2, use_ensemble: bool = True) -> None:
        import json
        from runtime.audio_dsp import extract_logmel_8k, extract_logmel_deltas_8k

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = n_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.onnx_path = Path(onnx_path)
        self.sess = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        mel_shape = self.sess.get_inputs()[1].shape
        self.mel_channels = int(mel_shape[1]) if len(mel_shape) >= 2 and isinstance(mel_shape[1], int) else 1
        self._extract_mel = extract_logmel_deltas_8k if self.mel_channels == 3 else extract_logmel_8k
        self._n_outputs = len(self.sess.get_outputs())

        # Optional sibling <1 ms tabular GBDT ONNX ensemble (auto-loaded when co-located in models/)
        self._gbdt5_sess: ort.InferenceSession | None = None
        self._gbdt_bin_sess: ort.InferenceSession | None = None
        self.w_gbdt_cls: float = 0.0
        self.w_gbdt_bin: float = 0.0
        self.has_gbdt_ensemble: bool = False

        if use_ensemble:
            parent = self.onnx_path.parent
            cfg_p = parent / "ensemble_config.json"
            g5_p = parent / "egemaps_gbdt_5cls.onnx"
            gb_p = parent / "egemaps_gbdt_bin.onnx"
            if cfg_p.exists() and g5_p.exists() and gb_p.exists():
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                g_opts = ort.SessionOptions()
                g_opts.intra_op_num_threads = 1
                g_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._gbdt5_sess = ort.InferenceSession(str(g5_p), sess_options=g_opts, providers=["CPUExecutionProvider"])
                self._gbdt_bin_sess = ort.InferenceSession(str(gb_p), sess_options=g_opts, providers=["CPUExecutionProvider"])
                self.w_gbdt_cls = float(cfg.get("w_gbdt_cls", 0.45))
                self.w_gbdt_bin = float(cfg.get("w_gbdt_bin", 0.45))
                self.has_gbdt_ensemble = True

    def predict_from_features(self, norm_feat_93: np.ndarray, mel_tensor: np.ndarray):
        """Run inference directly from pre-extracted (93-d eGeMAPS, [C, 64, 251] or [1, C, 64, 251] Log-Mel)."""
        eg = np.asarray(norm_feat_93, dtype=np.float32).reshape(1, 93)
        mel = np.asarray(mel_tensor, dtype=np.float32)
        if mel.ndim == 3:
            mel = mel[None, :, :, :]
        outs = self.sess.run(None, {"egemaps_93": eg, "logmel_8k": mel})
        av, probs = outs[0], outs[1][0].astype(np.float64)
        a, v = float(av[0, 0]), float(av[0, 1])
        p_bin_nn = float(outs[2][0, 0]) if self._n_outputs >= 3 else float(probs[4])

        if self.has_gbdt_ensemble and self._gbdt5_sess is not None and self._gbdt_bin_sess is not None:
            p_g5 = self._gbdt5_sess.run(None, {"egemaps_93": eg})[0][0].astype(np.float64)
            p_gb = float(self._gbdt_bin_sess.run(None, {"egemaps_93": eg})[0][0, 0])
            wc = self.w_gbdt_cls
            wb = self.w_gbdt_bin
            # Bayesian Product-of-Experts (log-space) blend: preserves calibrated sharpness without
            # linear-mixture entropy inflation, while lifting UAR & Binary Distress AUROC/PR-AUC.
            p_nn_c = np.clip(probs, 1e-6, 1.0)
            p_g5_c = np.clip(p_g5, 1e-6, 1.0)
            log_p = (1.0 - wc) * np.log(p_nn_c) + wc * np.log(p_g5_c)
            log_p = log_p - float(np.max(log_p))
            probs = np.exp(log_p)
            probs = probs / max(float(np.sum(probs)), 1e-9)

            b_nn_c = float(np.clip(p_bin_nn, 1e-6, 1.0 - 1e-6))
            b_gb_c = float(np.clip(p_gb, 1e-6, 1.0 - 1e-6))
            log_b = (1.0 - wb) * float(np.log(b_nn_c / (1.0 - b_nn_c))) + wb * float(np.log(b_gb_c / (1.0 - b_gb_c)))
            p_bin = float(1.0 / (1.0 + np.exp(-np.clip(log_b, -20.0, 20.0))))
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
    ):
        mel = self._extract_mel(win_8k)[None, :, :, :]  # [1, C, 64, 251]
        return self.predict_from_features(norm_feat_93, mel)
