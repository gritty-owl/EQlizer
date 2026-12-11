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
