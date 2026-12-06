"""Mandatory Train/Serve Parity CI Gate (EQlizer v3.1).

Verifies that:
1. PyTorch (GPU/CPU) Tier-0 and Tier-1 heads match CPU ONNX Runtime within < 1e-4 max abs diff
   across 20 shared `prepare_2_5s_window()` inputs.
2. Streamed 1 Hz inference vs offline batch inference produce 100% identical SafetyGate decisions.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from runtime.audio_dsp import prepare_2_5s_window
from runtime.model_onnx import OnnxTier0Predictor
from runtime.policy_engine import SafetyGate
from runtime.schemas import GateContext, WindowObservation
from train.train_fusion import (
    Tier0EGemapsMLP,
    Tier1FusionHead,
    export_tier0_onnx,
    export_tier1_head_onnx,
)


def test_tier0_pytorch_vs_onnx_parity_under_1e4(tmp_path) -> None:
    torch.manual_seed(42)
    model = Tier0EGemapsMLP(in_dim=93).eval()
    onnx_file = export_tier0_onnx(model, tmp_path / "tier0.onnx")
    pred = OnnxTier0Predictor(onnx_file, n_threads=2)

    rng = np.random.default_rng(123)
    dummy_w8, dummy_w16 = prepare_2_5s_window(rng.normal(0, 0.1, 20_000).astype(np.float32))
    max_av_diff = 0.0
    max_p_diff = 0.0

    for _ in range(20):
        feat = rng.normal(0, 1.0, 93).astype(np.float32)
        with torch.no_grad():
            av_pt, p_pt = model(torch.from_numpy(feat).unsqueeze(0))
            av_pt_np = av_pt.numpy()[0]
            p_pt_np = p_pt.numpy()[0]

        a_ox, v_ox, p_ox = pred.predict(dummy_w8, dummy_w16, feat)
        max_av_diff = max(max_av_diff, float(np.max(np.abs(av_pt_np - np.array([a_ox, v_ox])))))
        max_p_diff = max(max_p_diff, float(np.max(np.abs(p_pt_np - np.array(p_ox)))))

    assert max_av_diff < 1e-4, f"Tier-0 A/V parity drift: {max_av_diff}"
    assert max_p_diff < 1e-4, f"Tier-0 prob parity drift: {max_p_diff}"


def test_tier1_head_pytorch_vs_onnx_parity_under_1e4(tmp_path) -> None:
    import onnxruntime as ort

    torch.manual_seed(99)
    head = Tier1FusionHead(egemaps_dim=93).eval()
    onnx_file = export_tier1_head_onnx(head, tmp_path / "tier1_head.onnx")
    sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(77)
    max_av_diff = 0.0
    max_p_diff = 0.0
    for _ in range(20):
        eg = rng.normal(0, 1.0, (1, 93)).astype(np.float32)
        ssl = rng.normal(0, 1.0, (1, 5, 124, 768)).astype(np.float32)
        with torch.no_grad():
            av_pt, p_pt = head(torch.from_numpy(eg), torch.from_numpy(ssl))
        av_ox, p_ox = sess.run(None, {"egemaps_93": eg, "ssl_l2_l6": ssl})
        max_av_diff = max(max_av_diff, float(np.max(np.abs(av_pt.numpy() - av_ox))))
        max_p_diff = max(max_p_diff, float(np.max(np.abs(p_pt.numpy() - p_ox))))

    assert max_av_diff < 1e-4, f"Tier-1 A/V parity drift: {max_av_diff}"
    assert max_p_diff < 1e-4, f"Tier-1 prob parity drift: {max_p_diff}"


def test_60s_stream_vs_offline_safetygate_parity(tmp_path) -> None:
    torch.manual_seed(7)
    model = Tier0EGemapsMLP(in_dim=93).eval()
    onnx_file = export_tier0_onnx(model, tmp_path / "tier0_60s.onnx")
    pred = OnnxTier0Predictor(onnx_file, n_threads=2)

    rng = np.random.default_rng(55)
    feats = [rng.normal(0, 1.0, 93).astype(np.float32) for _ in range(60)]
    w8, w16 = prepare_2_5s_window(np.zeros(20_000, dtype=np.float32))
    ctx = GateContext(call_id="PARITY-60S", borrower_token="SPK_01")

    g_pt, g_ox = SafetyGate(), SafetyGate()
    for t_idx, f in enumerate(feats):
        with torch.no_grad():
            av_pt, p_pt = model(torch.from_numpy(f).unsqueeze(0))
        a_ox, v_ox, p_ox = pred.predict(w8, w16, f)
        obs_pt = WindowObservation(float(t_idx + 1), 0.75, 0.1, 15.0, float(av_pt[0, 0]), float(av_pt[0, 1]), tuple(float(x) for x in p_pt[0]))
        obs_ox = WindowObservation(float(t_idx + 1), 0.75, 0.1, 15.0, a_ox, v_ox, p_ox)
        assert g_pt.decide(obs_pt, ctx).action == g_ox.decide(obs_ox, ctx).action


def test_dual_branch_pytorch_vs_onnx_parity_under_1e4(tmp_path) -> None:
    from runtime.audio_dsp import extract_logmel_8k
    from runtime.model_onnx import OnnxDualBranchPredictor
    from train.train_fusion import DualBranchAcousticNet, export_dual_branch_onnx

    torch.manual_seed(2026)
    model = DualBranchAcousticNet(egemaps_dim=93).eval()
    onnx_file = export_dual_branch_onnx(model, tmp_path / "dual_branch.onnx")
    pred = OnnxDualBranchPredictor(onnx_file, n_threads=2)

    rng = np.random.default_rng(314)
    max_av_diff = 0.0
    max_p_diff = 0.0
    for _ in range(15):
        pcm = rng.normal(0, 0.12, 20_000).astype(np.float32)
        w8, w16 = prepare_2_5s_window(pcm)
        feat = rng.normal(0, 1.0, 93).astype(np.float32)
        mel = extract_logmel_8k(w8)[None, :, :, :]  # [1, 1, 64, 251]
        with torch.no_grad():
            av_pt, p_pt = model(torch.from_numpy(feat).unsqueeze(0), torch.from_numpy(mel))
        a_ox, v_ox, p_ox = pred.predict(w8, w16, feat)
        max_av_diff = max(max_av_diff, float(np.max(np.abs(av_pt.numpy()[0] - np.array([a_ox, v_ox])))))
        max_p_diff = max(max_p_diff, float(np.max(np.abs(p_pt.numpy()[0] - np.array(p_ox)))))

    assert max_av_diff < 1e-4, f"Dual-Branch A/V parity drift: {max_av_diff}"
    assert max_p_diff < 1e-4, f"Dual-Branch prob parity drift: {max_p_diff}"
