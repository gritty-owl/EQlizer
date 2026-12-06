"""Real microsoft/wavlm-base Truncated at Layer 6 (L0-L6) + ONNX FP32 Exporter.

Keeps ONLY the waveform CNN feature extractor and the first 6 Transformer layers
(Layers 0..5, i.e., hidden states L0..L6), dropping upper semantic/lexical layers 7..12
(Wagner et al., IEEE TPAMI 2023). Returns hidden states L2..L6 stacked for learned
softmax layer pooling.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class WavLMTruncatedL6(nn.Module):
    """Frozen WavLM-Base truncated at Layer 6 -> stacked L2..L6 hidden states [B, 5, T, 768]."""

    def __init__(self, model_name: str = "microsoft/wavlm-base", num_layers: int = 6) -> None:
        super().__init__()
        from transformers import WavLMModel

        full = WavLMModel.from_pretrained(model_name)
        full.encoder.layers = nn.ModuleList(list(full.encoder.layers[:num_layers]))
        self.wavlm = full
        for p in self.wavlm.parameters():
            p.requires_grad = False
        self.wavlm.eval()

    def forward(self, wav_16k: torch.Tensor) -> torch.Tensor:
        """Input: wav_16k [B, 40000] float32. Output: stacked L2..L6 [B, 5, T, 768]."""
        # Per-window zero-mean unit-variance waveform normalization (standard WavLM input)
        mean = wav_16k.mean(dim=-1, keepdim=True)
        std = wav_16k.std(dim=-1, keepdim=True).clamp(min=1e-5)
        x = (wav_16k - mean) / std
        out = self.wavlm(x, output_hidden_states=True, return_dict=True)
        # hidden_states has length 7: (L0=CNN proj, L1, L2, L3, L4, L5, L6)
        # Stack L2..L6 -> shape [B, 5, T, 768]
        return torch.stack(out.hidden_states[2:7], dim=1)


def export_wavlm_l6_onnx(
    out_path: str | Path,
    model_name: str = "microsoft/wavlm-base",
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = WavLMTruncatedL6(model_name=model_name, num_layers=6).eval().cpu()
    dummy = torch.randn(1, 40_000, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy,),
            str(out),
            input_names=["wav_16k"],
            output_names=["l2_l6_states"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    return out


def benchmark_wavlm_onnx(onnx_path: str | Path, n_runs: int = 50, n_threads: int = 4) -> dict[str, float]:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = n_threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    dummy = np.random.default_rng(42).standard_normal((1, 40_000)).astype(np.float32)
    for _ in range(5):
        sess.run(None, {"wav_16k": dummy})
    lats = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        out = sess.run(None, {"wav_16k": dummy})[0]
        lats.append((time.perf_counter() - t0) * 1000.0)
    return {
        "n_threads": float(n_threads),
        "p50_ms": float(np.percentile(lats, 50)),
        "p95_ms": float(np.percentile(lats, 95)),
        "max_ms": float(np.max(lats)),
        "out_shape": list(out.shape),
        "finite": bool(np.all(np.isfinite(out))),
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    onnx_file = root / "models" / "wavlm_l6_fp32.onnx"
    print(f"Exporting real microsoft/wavlm-base L0-L6 to {onnx_file} ...")
    export_wavlm_l6_onnx(onnx_file)
    for thr in (4, 8):
        res = benchmark_wavlm_onnx(onnx_file, n_runs=40, n_threads=thr)
        print(f"  REAL WavLM-Base L0-L6 ONNX FP32 ({thr}T): p50={res['p50_ms']:.1f}ms, p95={res['p95_ms']:.1f}ms, max={res['max_ms']:.1f}ms, shape={res['out_shape']}, finite={res['finite']}")
