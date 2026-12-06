"""DistilHuBERT (ntu-spml/distilhubert, 2-layer HuBERT, 23M params) ONNX FP32 Backbone.

Explicitly permitted by constraints.md §4 (HuBERT family). Drops upper lexical layers
and avoids WavLM's slow CPU gated-relative-position-bias ops while running well under
150 ms p95 on standard laptop CPU.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class DistilHuBERTBackbone(nn.Module):
    """Frozen DistilHuBERT -> stacked L0..L2 hidden states [B, 3, T, 768]."""

    def __init__(self, model_name: str = "ntu-spml/distilhubert") -> None:
        super().__init__()
        from transformers import HubertModel

        self.hubert = HubertModel.from_pretrained(model_name)
        for p in self.hubert.parameters():
            p.requires_grad = False
        self.hubert.eval()

    def forward(self, wav_16k: torch.Tensor) -> torch.Tensor:
        mean = wav_16k.mean(dim=-1, keepdim=True)
        std = wav_16k.std(dim=-1, keepdim=True).clamp(min=1e-5)
        x = (wav_16k - mean) / std
        out = self.hubert(x, output_hidden_states=True, return_dict=True)
        return torch.stack(out.hidden_states, dim=1)  # [B, 3, T, 768]


def export_distilhubert_onnx(out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    m = DistilHuBERTBackbone().eval().cpu()
    dummy = torch.randn(1, 40_000, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            m,
            (dummy,),
            str(out),
            input_names=["wav_16k"],
            output_names=["l0_l2_states"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    return out


def benchmark_onnx(onnx_path: str | Path, input_name: str = "wav_16k", n_runs: int = 40, n_threads: int = 4) -> dict:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = n_threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    w = np.random.default_rng(42).standard_normal((1, 40_000)).astype(np.float32)
    for _ in range(5):
        sess.run(None, {input_name: w})
    lats = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        y = sess.run(None, {input_name: w})[0]
        lats.append((time.perf_counter() - t0) * 1000.0)
    return {
        "n_threads": n_threads,
        "p50_ms": float(np.percentile(lats, 50)),
        "p95_ms": float(np.percentile(lats, 95)),
        "max_ms": float(np.max(lats)),
        "shape": list(y.shape),
        "finite": bool(np.all(np.isfinite(y))),
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    wavlm_file = root / "models" / "wavlm_l6_fp32.onnx"
    if wavlm_file.exists():
        rw = benchmark_onnx(wavlm_file, n_runs=15, n_threads=4)
        print(f"ISOLATED WavLM-Base L0-L6 FP32 (4T): p50={rw['p50_ms']:.1f}ms, p95={rw['p95_ms']:.1f}ms")

    dh_file = root / "models" / "distilhubert_fp32.onnx"
    print(f"Exporting ntu-spml/distilhubert to {dh_file} ...")
    export_distilhubert_onnx(dh_file)
    for thr in (4, 8):
        rd = benchmark_onnx(dh_file, n_runs=40, n_threads=thr)
        print(f"ISOLATED DistilHuBERT FP32 ({thr}T): p50={rd['p50_ms']:.1f}ms, p95={rd['p95_ms']:.1f}ms, max={rd['max_ms']:.1f}ms, shape={rd['shape']}, finite={rd['finite']}")
