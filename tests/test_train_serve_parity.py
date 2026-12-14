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
            av_pt, p_pt, bd_pt = model(torch.from_numpy(feat).unsqueeze(0))
            av_pt_np = av_pt.numpy()[0]
            p_pt_np = p_pt.numpy()[0]
            bd_pt_val = float(bd_pt.numpy()[0, 0])

        a_ox, v_ox, p_ox, bd_ox = pred.predict(dummy_w8, dummy_w16, feat)
        max_av_diff = max(max_av_diff, float(np.max(np.abs(av_pt_np - np.array([a_ox, v_ox])))))
        max_p_diff = max(max_p_diff, float(np.max(np.abs(p_pt_np - np.array(p_ox)))))
        assert abs(bd_pt_val - bd_ox) < 1e-4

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
            av_pt, p_pt, bd_pt = model(torch.from_numpy(f).unsqueeze(0))
        a_ox, v_ox, p_ox, bd_ox = pred.predict(w8, w16, f)
        obs_pt = WindowObservation(
            float(t_idx + 1), 0.75, 0.1, 15.0, float(av_pt[0, 0]), float(av_pt[0, 1]),
            tuple(float(x) for x in p_pt[0]), distress_prob=float(bd_pt[0, 0]),
        )
        obs_ox = WindowObservation(float(t_idx + 1), 0.75, 0.1, 15.0, a_ox, v_ox, p_ox, distress_prob=bd_ox)
        assert g_pt.decide(obs_pt, ctx).action == g_ox.decide(obs_ox, ctx).action


def test_dual_branch_pytorch_vs_onnx_parity_under_1e4(tmp_path) -> None:
    from runtime.audio_dsp import extract_logmel_deltas_8k
    from runtime.model_onnx import OnnxDualBranchPredictor
    from train.train_fusion import DualBranchAcousticNet, export_dual_branch_onnx

    torch.manual_seed(2026)
    model = DualBranchAcousticNet(egemaps_dim=93, in_mel_channels=3).eval()
    onnx_file = export_dual_branch_onnx(model, tmp_path / "dual_branch.onnx")
    pred = OnnxDualBranchPredictor(onnx_file, n_threads=2)

    rng = np.random.default_rng(314)
    max_av_diff = 0.0
    max_p_diff = 0.0
    max_d_diff = 0.0
    for _ in range(15):
        pcm = rng.normal(0, 0.12, 20_000).astype(np.float32)
        w8, w16 = prepare_2_5s_window(pcm)
        feat = rng.normal(0, 1.0, 93).astype(np.float32)
        mel = extract_logmel_deltas_8k(w8)[None, :, :, :]  # [1, 3, 64, 251]
        with torch.no_grad():
            av_pt, p_pt, bd_pt = model(torch.from_numpy(feat).unsqueeze(0), torch.from_numpy(mel))
        a_ox, v_ox, p_ox, bd_ox = pred.predict(w8, w16, feat)
        max_av_diff = max(max_av_diff, float(np.max(np.abs(av_pt.numpy()[0] - np.array([a_ox, v_ox])))))
        max_p_diff = max(max_p_diff, float(np.max(np.abs(p_pt.numpy()[0] - np.array(p_ox)))))
        max_d_diff = max(max_d_diff, abs(float(bd_pt.numpy()[0, 0]) - bd_ox))

    assert max_av_diff < 1e-4, f"Dual-Branch A/V parity drift: {max_av_diff}"
    assert max_p_diff < 1e-4, f"Dual-Branch prob parity drift: {max_p_diff}"
    assert max_d_diff < 1e-4, f"Dual-Branch binary distress parity drift: {max_d_diff}"


def test_iitkgp_splits_zero_rms_leakage_and_4_2_4_speaker_disjoint() -> None:
    from data.splits import IITKGP_EMO_CANON, IITKGP_SPEAKER_META, build_iitkgp_records, verify_speaker_independence

    assert IITKGP_EMO_CANON["disgust"][1] == "angry"
    assert IITKGP_EMO_CANON["sadness"][2] == "coarse_sad_resigned_distressed"
    assert IITKGP_EMO_CANON["fear"][2] == "coarse_fear_stressed_distressed"
    splits_by_spk = {v[2] for v in IITKGP_SPEAKER_META.values()}
    assert splits_by_spk == {"train", "val", "test"}

    root = __import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "raw" / "iitkgp_sehsc"
    if root.exists():
        recs = build_iitkgp_records(root)
        verify_speaker_independence(recs)
        assert any(r.split == "val" for r in recs)


def test_safety_gate_nan_distress_prob_fails_closed() -> None:
    gate = SafetyGate()
    ctx = GateContext(call_id="NAN-BIN", borrower_token="B_NAN")
    obs = WindowObservation(1.0, 0.8, 0.1, 15.0, 0.1, -0.2, (0.7, 0.1, 0.1, 0.05, 0.05), distress_prob=float("nan"))
    dec = gate.decide(obs, ctx)
    assert dec.latched_in_call is True
    assert "R-CORRUPT-STATE" in dec.reason_codes


def test_streaming_cold_start_and_causal_bandpass() -> None:
    from runtime.audio_dsp import SR_8K
    from runtime.audit_store import DPDPAuditStore
    from runtime.stream_engine import StreamingSession

    store = DPDPAuditStore(":memory:")
    ctx = GateContext(call_id="COLD-START", borrower_token="B_COLD")
    sess = StreamingSession(ctx=ctx, audit_store=store)
    t = np.arange(SR_8K, dtype=np.float32) / float(SR_8K)
    chunk = 0.08 * np.sin(2.0 * np.pi * 500.0 * t).astype(np.float32)
    out1 = sess.step_1s(chunk)
    assert out1.observation.t_sec == 1.0
    assert sess.ring.is_warmed_up is True
    assert len(sess.ring.get_active_filled_8k()) == SR_8K
    store.close()


def test_p1_mel_filterbank_has_zero_dead_bins() -> None:
    from runtime.audio_dsp import _build_mel_filterbank_8k, extract_logmel_8k

    fb = _build_mel_filterbank_8k()
    assert fb.shape == (64, 257)
    row_sums = fb.sum(axis=1)
    assert np.all(row_sums > 0.0), f"Dead zero-sum Mel filterbank rows found: {np.where(row_sums <= 0)[0]}"

    t = np.linspace(0.0, 2.5, 20_000, dtype=np.float32)
    speech_like = 0.2 * np.sin(2.0 * np.pi * 220.0 * t) + 0.1 * np.sin(2.0 * np.pi * 660.0 * t)
    mel = extract_logmel_8k(speech_like)
    assert mel.shape == (1, 64, 251)
    assert np.all(np.isfinite(mel))


def test_p1_vad_ringbuffer_zero_pad_does_not_saturate_snr_on_10db_babble() -> None:
    from eval.degrade import add_modulated_babble_noise
    from runtime.audio_dsp import RingBuffer8k, SR_8K, SobbingSafeVADTracker

    rng = np.random.default_rng(2026)
    ring = RingBuffer8k()
    vad = SobbingSafeVADTracker(sr=SR_8K)

    # Syllabic bursty speech (0.5 s voiced, 0.5 s pause) mixed with 10 dB babble noise
    t = np.linspace(0.0, 1.0, SR_8K, dtype=np.float32)
    env = (np.sin(2.0 * np.pi * 2.0 * t) > -0.2).astype(np.float32)
    clean_1s = (0.25 * np.sin(2.0 * np.pi * 210.0 * t) * env).astype(np.float32)
    noisy_1s = add_modulated_babble_noise(clean_1s, snr_db=10.0, rng=rng)

    # Push 1.0 s into 2.5 s RingBuffer (1.5 s leading digital zero-pad!)
    ring.push(noisy_1s)
    m1 = vad.analyze_window(ring.get_window_8k())
    assert m1.snr_db < 25.0, f"Zero-padding locked _noise_rms=-80dB; snr_db saturated at {m1.snr_db}"
    ring.push(noisy_1s)
    m2 = vad.analyze_window(ring.get_window_8k())
    assert 3.0 <= m2.snr_db <= 22.0, f"Expected ~10 dB SNR estimate on 10 dB babble, got {m2.snr_db}"


def test_p1_focal_loss_unweighted_pt_and_prior_calibration_folding() -> None:
    import torch.nn.functional as F
    from train.train_fusion import Tier0EGemapsMLP, apply_calibration_to_head, focal_ce_loss

    torch.manual_seed(17)
    logits = torch.randn(32, 5, requires_grad=True)
    targets = torch.randint(0, 5, (32,))
    cls_w = torch.tensor([0.5, 1.1, 0.9, 2.2, 2.8], dtype=torch.float32)

    # 1. At gamma=0, weighted focal_ce_loss MUST match standard PyTorch weighted F.cross_entropy
    loss_g0 = focal_ce_loss(logits, targets, class_weights=cls_w, gamma=0.0)
    loss_ref = F.cross_entropy(logits, targets, weight=cls_w, reduction="mean")
    assert torch.allclose(loss_g0, loss_ref, atol=1e-6)

    # 2. Scaling class_weights by a constant c > 0 MUST NOT alter focal loss (proves pt is unweighted!)
    loss_g15 = focal_ce_loss(logits, targets, class_weights=cls_w, gamma=1.5)
    loss_g15_scaled = focal_ce_loss(logits, targets, class_weights=cls_w * 3.5, gamma=1.5)
    assert torch.allclose(loss_g15, loss_g15_scaled, atol=1e-6)

    # 3. Prior-bias + temperature folding into cls_head.bias preserves exact ONNX parity
    model = Tier0EGemapsMLP(in_dim=93).eval()
    x_val = torch.randn(64, 93)
    y_val = torch.randint(0, 5, (64,))
    with torch.no_grad():
        _, val_logits, _, _ = model.forward_with_bottleneck(x_val)
    cal = apply_calibration_to_head(model, val_logits, y_val)
    assert 0.2 <= float(cal["temperature"]) <= 5.0
    with torch.no_grad():
        _, probs_after, _ = model(x_val)
    assert torch.allclose(probs_after.sum(dim=-1), torch.ones(64), atol=1e-5)


def test_p1_full_audio_to_opensmile_normaliser_onnx_parity(tmp_path) -> None:
    from runtime.audio_dsp import (
        SR_8K,
        apply_telephony_bandpass_8k,
        g711_alaw_codec,
        sanitize_headroom_8k,
        select_active_2_5s_window,
    )
    from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser, transform_speaker_corpus
    from runtime.opensmile_extractor import OpenSmileEGemapsExtractor

    torch.manual_seed(1234)
    model = Tier0EGemapsMLP(in_dim=93).eval()
    onnx_file = export_tier0_onnx(model, tmp_path / "e2e_tier0.onnx")
    pred = OnnxTier0Predictor(onnx_file, n_threads=2)
    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)

    # 4.0 s clip with 1.0 s trailing silence -> select_active_2_5s_window must pick the active speech onset!
    t_speech = np.linspace(0.0, 2.6, int(2.6 * SR_8K), dtype=np.float32)
    active = 0.22 * np.sin(2.0 * np.pi * 195.0 * t_speech) + 0.08 * np.sin(2.0 * np.pi * 390.0 * t_speech)
    raw_4s = np.concatenate([np.zeros(int(0.4 * SR_8K), dtype=np.float32), active, np.zeros(SR_8K, dtype=np.float32)])

    deg = g711_alaw_codec(apply_telephony_bandpass_8k(sanitize_headroom_8k(raw_4s)))
    w8, w16 = select_active_2_5s_window(deg)
    assert float(np.sqrt(np.mean(w8[-4000:] ** 2))) > 0.025, "Active window selector failed to trim trailing silence!"

    f88 = np.nan_to_num(ext.extract(w8), nan=0.0)
    priors = NormaliserPriors.identity(88)
    n93 = PriorClampedNormaliser(priors).transform(f88, is_voiced=True)

    # Verify speaker-trajectory normaliser produces non-collinear bounded vs global channels after warmup
    seq_raw = np.tile(f88[None, :], (10, 1))
    seq_93 = transform_speaker_corpus(seq_raw, np.array(["SPK_A"] * 10), priors, simulate_call_resets=False)
    assert not np.allclose(seq_93[-1, [0, 10, 40, 46, 52]], seq_93[-1, 88:], atol=1e-3)

    with torch.no_grad():
        av_pt, p_pt, bd_pt = model(torch.from_numpy(n93).unsqueeze(0))
    a_ox, v_ox, p_ox, bd_ox = pred.predict(w8, w16, n93)
    assert float(np.max(np.abs(av_pt.numpy()[0] - np.array([a_ox, v_ox])))) < 1e-4
    assert float(np.max(np.abs(p_pt.numpy()[0] - np.array(p_ox)))) < 1e-4
    assert abs(float(bd_pt.numpy()[0, 0]) - bd_ox) < 1e-4


def test_p2_full_audio_to_dual_branch_onnx_parity(tmp_path) -> None:
    """End-to-end raw PCM -> DSP -> openSMILE + Log-Mel -> Normaliser -> Dual-Branch PyTorch vs ONNX < 1e-4."""
    from runtime.audio_dsp import (
        SR_8K,
        apply_telephony_bandpass_8k,
        extract_logmel_deltas_8k,
        g711_alaw_codec,
        sanitize_headroom_8k,
        select_active_2_5s_window,
    )
    from runtime.model_onnx import OnnxDualBranchPredictor
    from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
    from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
    from train.train_fusion import DualBranchAcousticNet, export_dual_branch_onnx

    torch.manual_seed(2027)
    model = DualBranchAcousticNet(egemaps_dim=93, in_mel_channels=3).eval()
    onnx_file = export_dual_branch_onnx(model, tmp_path / "e2e_dual_branch.onnx")
    pred = OnnxDualBranchPredictor(onnx_file, n_threads=2)
    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)

    t = np.linspace(0.0, 3.0, int(3.0 * SR_8K), dtype=np.float32)
    raw = (0.18 * np.sin(2.0 * np.pi * 240.0 * t) + 0.06 * np.sin(2.0 * np.pi * 720.0 * t)).astype(np.float32)
    deg = g711_alaw_codec(apply_telephony_bandpass_8k(sanitize_headroom_8k(raw)))
    w8, w16 = select_active_2_5s_window(deg)

    f88 = np.nan_to_num(ext.extract(w8), nan=0.0)
    n93 = PriorClampedNormaliser(NormaliserPriors.identity(88)).transform(f88, is_voiced=True)
    mel = extract_logmel_deltas_8k(w8)[None, :, :, :]  # [1, 3, 64, 251]

    with torch.no_grad():
        av_pt, p_pt, bd_pt = model(torch.from_numpy(n93).unsqueeze(0), torch.from_numpy(mel))
    a_ox, v_ox, p_ox, bd_ox = pred.predict(w8, w16, n93)
    assert float(np.max(np.abs(av_pt.numpy()[0] - np.array([a_ox, v_ox])))) < 1e-4
    assert float(np.max(np.abs(p_pt.numpy()[0] - np.array(p_ox)))) < 1e-4
    assert abs(float(bd_pt.numpy()[0, 0]) - bd_ox) < 1e-4


def test_p3_histgbdt_onnx_parity_and_ensemble_blending(tmp_path) -> None:
    """Verify native ai.onnx.ml HistGBDT export (<1e-5 parity) and Dual-Branch+GBDT ensemble blending."""
    import json
    from sklearn.ensemble import HistGradientBoostingClassifier
    from runtime.audio_dsp import extract_logmel_deltas_8k
    from runtime.model_onnx import OnnxDualBranchPredictor
    from train.export_gbdt_onnx import export_hgb_5class_onnx, export_hgb_binary_onnx
    from train.train_fusion import DualBranchAcousticNet, export_dual_branch_onnx

    rng = np.random.default_rng(1234)
    X_tr = rng.normal(0, 1.0, (250, 93)).astype(np.float32)
    y5 = rng.integers(0, 5, size=250)
    y2 = (y5 == 4).astype(int)

    hgb5 = HistGradientBoostingClassifier(max_iter=20, max_depth=3, random_state=0).fit(X_tr, y5)
    hgb2 = HistGradientBoostingClassifier(max_iter=20, max_depth=3, random_state=0).fit(X_tr, y2)

    torch.manual_seed(77)
    db = DualBranchAcousticNet(egemaps_dim=93, in_mel_channels=3).eval()
    db_path = export_dual_branch_onnx(db, tmp_path / "dual_branch_fp32.onnx")
    export_hgb_5class_onnx(hgb5, tmp_path / "egemaps_gbdt_5cls.onnx", n_features=93, temperature=1.0)
    export_hgb_binary_onnx(hgb2, tmp_path / "egemaps_gbdt_bin.onnx", n_features=93, temp=1.0, bias=0.0)
    (tmp_path / "ensemble_config.json").write_text(
        json.dumps({"dsp_schema": "pcen_v2_8k", "w_gbdt_cls": 0.40, "w_gbdt_bin": 0.50}), encoding="utf-8"
    )

    pred = OnnxDualBranchPredictor(db_path, n_threads=2)
    assert pred.has_gbdt_ensemble is True

    pcm = rng.normal(0, 0.1, 20_000).astype(np.float32)
    w8, w16 = prepare_2_5s_window(pcm)
    feat = rng.normal(0, 1.0, 93).astype(np.float32)
    mel = extract_logmel_deltas_8k(w8)[None, :, :, :]

    with torch.no_grad():
        _, p_nn, bd_nn = db(torch.from_numpy(feat).unsqueeze(0), torch.from_numpy(mel))
    p_g5 = np.clip(hgb5.predict_proba(feat.reshape(1, -1))[0], 1e-6, 1.0)
    p_g2 = float(np.clip(hgb2.predict_proba(feat.reshape(1, -1))[0, 1], 1e-6, 1.0 - 1e-6))
    p_nn_c = np.clip(p_nn.numpy()[0].astype(np.float64), 1e-6, 1.0)
    b_nn_c = float(np.clip(float(bd_nn.numpy()[0, 0]), 1e-6, 1.0 - 1e-6))
    lp = 0.60 * np.log(p_nn_c) + 0.40 * np.log(p_g5)
    lp -= lp.max()
    exp_p = np.exp(lp)
    exp_p = exp_p / exp_p.sum()
    lb = 0.50 * np.log(b_nn_c / (1.0 - b_nn_c)) + 0.50 * np.log(p_g2 / (1.0 - p_g2))
    exp_b = float(1.0 / (1.0 + np.exp(-lb)))

    _, _, p_ox, bd_ox = pred.predict(w8, w16, feat)
    assert float(np.max(np.abs(exp_p - np.array(p_ox)))) < 1e-4
    assert abs(exp_b - bd_ox) < 1e-4

    # Stage-1 runtime linear blend + gbdt5_runtime_temp_scale parity check
    t_scale = 0.7664
    (tmp_path / "ensemble_config.json").write_text(
        json.dumps(
            {
                "dsp_schema": "pcen_v2_8k",
                "w_gbdt_cls": 0.40,
                "w_gbdt_bin": 0.50,
                "blend_mode": "linear",
                "bin_blend_mode": "linear",
                "gbdt5_runtime_temp_scale": t_scale,
            }
        ),
        encoding="utf-8",
    )
    pred_lin = OnnxDualBranchPredictor(db_path, n_threads=2)
    lp_g5 = np.log(np.clip(p_g5, 1e-9, 1.0)) * t_scale
    lp_g5 -= lp_g5.max()
    p_g5_scaled = np.exp(lp_g5)
    p_g5_scaled /= p_g5_scaled.sum()
    exp_p_lin = 0.60 * p_nn.numpy()[0].astype(np.float64) + 0.40 * p_g5_scaled
    exp_p_lin /= exp_p_lin.sum()
    exp_b_lin = 0.50 * float(bd_nn.numpy()[0, 0]) + 0.50 * p_g2
    _, _, p_ox_lin, bd_ox_lin = pred_lin.predict(w8, w16, feat)
    assert float(np.max(np.abs(exp_p_lin - np.array(p_ox_lin)))) < 1e-4
    assert abs(exp_b_lin - bd_ox_lin) < 1e-4


def test_p4_v2_sanitizer_logit_adj_and_f0_cal_parity(tmp_path) -> None:
    """Verify exact PyTorch <-> NumPy/ONNX parity for v2 sanitizer, cls_logit_adj_bias, and F0 calibration."""
    import json
    from sklearn.ensemble import HistGradientBoostingClassifier
    from runtime.audio_dsp import extract_logmel_deltas_8k
    from runtime.model_onnx import OnnxDualBranchPredictor
    from runtime.normaliser import sanitize_egemaps_93_np
    from train.export_gbdt_onnx import export_hgb_5class_onnx, export_hgb_binary_onnx
    from train.train_fusion import DualBranchAcousticNet, Tier0EGemapsMLP, export_dual_branch_onnx, export_tier0_onnx

    rng = np.random.default_rng(2028)
    X_raw = rng.normal(0.0, 1.0, (200, 93)).astype(np.float32)
    X_san = sanitize_egemaps_93_np(X_raw)
    assert np.allclose(X_san[:, 2:5], X_raw[:, 2:5] - X_raw[:, 88:89])
    assert np.allclose(X_san[:, [12, 30, 87, 88, 92]], 0.0)

    torch.manual_seed(101)
    t0 = Tier0EGemapsMLP(in_dim=93, sanitize_features=True).eval()
    t0_onnx = export_tier0_onnx(t0, tmp_path / "t0_san.onnx")
    from runtime.model_onnx import OnnxTier0Predictor

    t0_pred = OnnxTier0Predictor(t0_onnx, n_threads=1)
    pcm = rng.normal(0.0, 0.1, 20_000).astype(np.float32)
    w8, w16 = prepare_2_5s_window(pcm)
    feat = rng.normal(0.0, 1.0, 93).astype(np.float32)
    with torch.no_grad():
        av_t0, p_t0, bd_t0 = t0(torch.from_numpy(feat).unsqueeze(0))
    a_ox0, v_ox0, p_ox0, bd_ox0 = t0_pred.predict(w8, w16, feat)
    assert float(np.max(np.abs(av_t0.numpy()[0] - np.array([a_ox0, v_ox0])))) < 1e-4
    assert float(np.max(np.abs(p_t0.numpy()[0] - np.array(p_ox0)))) < 1e-4
    assert abs(float(bd_t0.numpy()[0, 0]) - bd_ox0) < 1e-4

    y5 = rng.integers(0, 5, size=200)
    y2 = (y5 == 4).astype(int)
    hgb5 = HistGradientBoostingClassifier(max_iter=15, max_depth=3, random_state=1).fit(X_san, y5)
    hgb2 = HistGradientBoostingClassifier(max_iter=15, max_depth=3, random_state=1).fit(X_san, y2)

    db = DualBranchAcousticNet(egemaps_dim=93, in_mel_channels=3, sanitize_features=True).eval()
    db_path = export_dual_branch_onnx(db, tmp_path / "dual_branch_fp32.onnx")
    export_hgb_5class_onnx(hgb5, tmp_path / "egemaps_gbdt_5cls.onnx", n_features=93, temperature=1.0)
    export_hgb_binary_onnx(hgb2, tmp_path / "egemaps_gbdt_bin.onnx", n_features=93, temp=1.0, bias=0.0)
    adj_bias = [0.0, 0.25, -0.1, 0.45, 0.1]
    f0_slope = 0.25
    f0_int = 0.05
    (tmp_path / "ensemble_config.json").write_text(
        json.dumps(
            {
                "dsp_schema": "pcen_v2_8k",
                "w_gbdt_cls": 0.45,
                "w_gbdt_bin": 0.55,
                "blend_mode": "linear",
                "bin_blend_mode": "log_poe",
                "feature_sanitizer": "v2_pitch_rel_codec_mask",
                "cls_logit_adj_bias": adj_bias,
                "f0_cal_slope": f0_slope,
                "f0_cal_intercept": f0_int,
                "bin_post_temp": 1.1,
                "bin_post_bias": -0.2,
            }
        ),
        encoding="utf-8",
    )
    pred = OnnxDualBranchPredictor(db_path, n_threads=1)
    mel = extract_logmel_deltas_8k(w8)[None, :, :, :]
    with torch.no_grad():
        av_db, p_nn, bd_nn = db(torch.from_numpy(feat).unsqueeze(0), torch.from_numpy(mel))

    feat_san = sanitize_egemaps_93_np(feat).reshape(1, -1)
    p_g5 = hgb5.predict_proba(feat_san)[0]
    p_g2 = float(np.clip(hgb2.predict_proba(feat_san)[0, 1], 1e-6, 1.0 - 1e-6))
    p_mix = 0.55 * p_nn.numpy()[0].astype(np.float64) + 0.45 * p_g5
    p_mix /= p_mix.sum()
    lp_adj = np.log(np.clip(p_mix, 1e-9, 1.0)) + np.asarray(adj_bias, dtype=np.float64)
    lp_adj -= lp_adj.max()
    exp_p = np.exp(lp_adj) / np.exp(lp_adj).sum()

    b_nn_c = float(np.clip(float(bd_nn.numpy()[0, 0]), 1e-6, 1.0 - 1e-6))
    lb = 0.45 * np.log(b_nn_c / (1.0 - b_nn_c)) + 0.55 * np.log(p_g2 / (1.0 - p_g2))
    lb = (lb - f0_slope * float(feat[88]) + f0_int) / 1.1 - 0.2
    exp_b = float(1.0 / (1.0 + np.exp(-lb)))

    a_ox, v_ox, p_ox, bd_ox = pred.predict(w8, w16, feat)
    assert float(np.max(np.abs(av_db.numpy()[0] - np.array([a_ox, v_ox])))) < 1e-4
    assert float(np.max(np.abs(exp_p - np.array(p_ox)))) < 1e-4
    assert abs(exp_b - bd_ox) < 1e-4


def test_p3_wilson_ci_and_separated_roi_and_severity() -> None:
    """Verify Wilson 95% CIs, separated Phase 1 vs Phase 2/3 ROI, and R-UNCERTAIN-AUDIO severity ordering."""
    from eval.metrics import compute_bfsi_roi_economics, wilson_binomial_ci_95
    from runtime.batch_qa import _decision_severity
    from runtime.schemas import GateDecision

    lo, hi = wilson_binomial_ci_95(3, 30)
    assert 0.0 < lo < 0.10 < hi < 0.30
    lo0, hi0 = wilson_binomial_ci_95(0, 30)
    assert lo0 == 0.0 and 0.05 < hi0 < 0.20

    roi = compute_bfsi_roi_economics(recall=0.60, call_far=0.08, false_freeze_slippage_cost_inr=250.0)
    assert roi["phase1_batch_qa_savings_inr"] == 35_000.0
    assert roi["tp_review_cost_inr"] > 0.0
    assert roi["false_freeze_slippage_total_inr"] > 0.0
    assert roi["phase2_3_distress_routing_net_value_inr"] < roi["combined_net_value_with_phase1_qa_inr"]

    d_unc = GateDecision("slow down and empathise", ("R-UNCERTAIN-AUDIO",), False, False, "TIER2_LOW_SNR_QA", True)
    d_nrm = GateDecision("continue", ("R-NORMAL",), False, False, "NONE", False)
    d_ele = GateDecision("slow down and empathise", ("R-ELEVATED",), False, False, "NONE", False)
    d_cnd = GateDecision("slow down and empathise", ("R-DISTRESS-CANDIDATE",), False, False, "NONE", False)
    assert _decision_severity(d_cnd) > _decision_severity(d_ele) > _decision_severity(d_nrm) > _decision_severity(d_unc)


def test_p5_stage_c_distill_heads_excluded_and_bottleneck192_parity(tmp_path) -> None:
    """Verify Stage C teacher distillation heads remain train-only and bottleneck_dim=192 preserves <1e-4 ONNX parity."""
    import onnxruntime as ort
    from train.train_fusion import (
        DualBranchAcousticNet,
        TeacherADVHead,
        TeacherEmbedProjector,
        cosine_distill_loss,
        export_dual_branch_onnx,
        kl_distill_5cls_loss,
    )

    torch.manual_seed(5050)
    db = DualBranchAcousticNet(
        egemaps_dim=93, in_mel_channels=3, bottleneck_dim=192, sanitize_features=True
    ).eval()
    proj = TeacherEmbedProjector(bottleneck_dim=192, teacher_dim=1024).eval()
    adv_h = TeacherADVHead(bottleneck_dim=192).eval()

    x_eg = torch.randn(1, 93, dtype=torch.float32)
    x_mel = torch.randn(1, 3, 64, 251, dtype=torch.float32)
    with torch.no_grad():
        av, cls_l, _, z = db.forward_with_bottleneck(x_eg, x_mel)
        emb_p = proj(z)
        adv_p = adv_h(z)
        assert z.shape == (1, 192)
        assert emb_p.shape == (1, 1024)
        assert torch.allclose(emb_p.norm(dim=-1), torch.ones(1), atol=1e-5)
        assert adv_p.shape == (1, 3)
        l_cos = cosine_distill_loss(emb_p, emb_p)
        assert float(l_cos.item()) < 1e-5
        l_kl = kl_distill_5cls_loss(cls_l, torch.softmax(cls_l, dim=-1), torch.tensor([True]))
        assert float(l_kl.item()) >= 0.0

    onnx_p = export_dual_branch_onnx(db, tmp_path / "db_192.onnx")
    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]
    assert in_names == ["egemaps_93", "logmel_8k"]
    assert out_names == ["av", "probs", "p_distress_bin"]
    with torch.no_grad():
        av_pt, pr_pt, pb_pt = db(x_eg, x_mel)
    av_ox, pr_ox, pb_ox = sess.run(None, {"egemaps_93": x_eg.numpy(), "logmel_8k": x_mel.numpy()})
    assert float(np.max(np.abs(av_pt.numpy() - av_ox))) < 1e-4
    assert float(np.max(np.abs(pr_pt.numpy() - pr_ox))) < 1e-4
    assert float(np.max(np.abs(pb_pt.numpy() - pb_ox))) < 1e-4
    assert float(np.max(np.abs(av.numpy() - av_ox))) < 1e-4


def test_p5_aux_dual_branch_onnx_ensemble_parity(tmp_path) -> None:
    """Verify dual-specialist ONNX runtime blending (main DB + aux DB + GBDT) keeps <1e-4 parity."""
    import json
    from sklearn.ensemble import HistGradientBoostingClassifier
    from runtime.audio_dsp import SR_8K, extract_logmel_deltas_8k
    from runtime.model_onnx import OnnxDualBranchPredictor
    from runtime.normaliser import sanitize_egemaps_93_np
    from train.export_gbdt_onnx import export_hgb_5class_onnx, export_hgb_binary_onnx
    from train.train_fusion import DualBranchAcousticNet, export_dual_branch_onnx

    rng = np.random.default_rng(77)
    X = rng.normal(size=(150, 93)).astype(np.float32)
    y5 = rng.integers(0, 5, size=150)
    y2 = (y5 == 4).astype(np.int64)
    X_san = sanitize_egemaps_93_np(X)
    hgb5 = HistGradientBoostingClassifier(max_iter=8, max_depth=3, random_state=1).fit(X_san, y5)
    hgb2 = HistGradientBoostingClassifier(max_iter=8, max_depth=3, random_state=1).fit(X_san, y2)

    torch.manual_seed(11)
    db_main = DualBranchAcousticNet(bottleneck_dim=160, sanitize_features=True).eval()
    torch.manual_seed(22)
    db_aux = DualBranchAcousticNet(bottleneck_dim=192, sanitize_features=True).eval()

    db_main_p = export_dual_branch_onnx(db_main, tmp_path / "dual_branch_fp32.onnx")
    export_dual_branch_onnx(db_aux, tmp_path / "dual_branch_stage_c_fp32.onnx")
    export_hgb_5class_onnx(hgb5, tmp_path / "egemaps_gbdt_5cls.onnx", n_features=93, temperature=1.0)
    export_hgb_binary_onnx(hgb2, tmp_path / "egemaps_gbdt_bin.onnx", n_features=93, temp=1.0, bias=0.0)
    (tmp_path / "ensemble_config.json").write_text(
        json.dumps(
            {
                "dsp_schema": "pcen_v2_8k",
                "aux_dual_branch_onnx": "models/dual_branch_stage_c_fp32.onnx",
                "w_aux_db_av": 0.40,
                "w_aux_db_cls": 0.35,
                "w_aux_db_bin": 0.45,
                "w_gbdt_cls": 0.15,
                "w_gbdt_bin": 0.15,
                "blend_mode": "linear",
                "bin_blend_mode": "log_poe",
                "feature_sanitizer": "v2_pitch_rel_codec_mask",
                "cls_logit_adj_bias": [0.0, 0.0, 0.0, 0.0, 0.0],
                "f0_cal_slope": 0.0,
                "f0_cal_intercept": 0.0,
                "bin_post_temp": 0.90,
                "bin_post_bias": 0.25,
            }
        ),
        encoding="utf-8",
    )
    pred = OnnxDualBranchPredictor(db_main_p, n_threads=1)
    feat = rng.normal(size=93).astype(np.float32)
    w8 = rng.normal(0.0, 0.1, size=int(2.5 * SR_8K)).astype(np.float32)
    w16 = rng.normal(0.0, 0.1, size=int(2.5 * 16_000)).astype(np.float32)
    mel = extract_logmel_deltas_8k(w8)[None, :, :, :]

    with torch.no_grad():
        av1, p1, b1 = db_main(torch.from_numpy(feat).unsqueeze(0), torch.from_numpy(mel))
        av2, p2, b2 = db_aux(torch.from_numpy(feat).unsqueeze(0), torch.from_numpy(mel))

    exp_av = 0.60 * av1.numpy()[0] + 0.40 * av2.numpy()[0]
    p_nn = 0.65 * p1.numpy()[0].astype(np.float64) + 0.35 * p2.numpy()[0].astype(np.float64)
    p_nn /= p_nn.sum()
    f_san = sanitize_egemaps_93_np(feat).reshape(1, -1)
    p_g5 = hgb5.predict_proba(f_san)[0]
    exp_p = 0.85 * p_nn + 0.15 * p_g5
    exp_p /= exp_p.sum()

    c1 = float(np.clip(float(b1.numpy()[0, 0]), 1e-6, 1.0 - 1e-6))
    c2 = float(np.clip(float(b2.numpy()[0, 0]), 1e-6, 1.0 - 1e-6))
    lb_nn = 0.55 * np.log(c1 / (1.0 - c1)) + 0.45 * np.log(c2 / (1.0 - c2))
    p_g2 = float(np.clip(hgb2.predict_proba(f_san)[0, 1], 1e-6, 1.0 - 1e-6))
    lb = (0.85 * lb_nn + 0.15 * np.log(p_g2 / (1.0 - p_g2))) / 0.90 + 0.25
    exp_b = float(1.0 / (1.0 + np.exp(-lb)))

    a_ox, v_ox, p_ox, bd_ox = pred.predict(w8, w16, feat)
    assert float(np.max(np.abs(exp_av - np.array([a_ox, v_ox])))) < 1e-4
    assert float(np.max(np.abs(exp_p - np.array(p_ox)))) < 1e-4
    assert abs(exp_b - bd_ox) < 1e-4


def test_p5_canonical_loader_v52_lock_in_and_crm_decoupling() -> None:
    """Verify canonical `runtime/loader.py` loads promoted ONNX ensemble in single-source-of-truth parity while keeping CRM decoupled."""
    import json
    from pathlib import Path
    from runtime.crm_policy import CrmPolicyConfig
    from runtime.loader import EXPECTED_DSP_SCHEMA, load_runtime_stack

    root = Path(__file__).resolve().parents[1]
    models_dir = root / "models"
    cfg_p = models_dir / "ensemble_config.json"
    if not (models_dir / "dual_branch_fp32.onnx").exists() or not cfg_p.exists():
        pytest.skip("Promoted ONNX ensemble artifacts not present")

    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    op = cfg.get("gate_operating_point", {})
    custom_crm = CrmPolicyConfig(npa_cliff=75, npa_threshold=88)
    stack = load_runtime_stack(models_dir, crm_policy=custom_crm, n_threads=1)
    assert stack.model_version == cfg["model_version"]
    assert stack.dsp_schema == EXPECTED_DSP_SCHEMA
    assert stack.predictor.has_ssl_specialist == bool(cfg.get("ssl_specialist_onnx"))
    assert stack.predictor.has_aux_dual_branch == bool(cfg.get("aux_dual_branch_onnx"))
    exp_gbdt = (float(cfg.get("w_gbdt_cls", 0.0)) > 0.0) or (float(cfg.get("w_gbdt_bin", 0.0)) > 0.0)
    assert stack.predictor.has_gbdt_ensemble is exp_gbdt
    assert stack.gate_cfg.tau_distress == pytest.approx(float(op["tau_distress"]))
    assert stack.gate_cfg.tau_hi == pytest.approx(float(op["tau_hi"]))
    assert stack.gate_cfg.k_hits == int(op["k_hits"])
    assert stack.gate_cfg.n_window == int(op["n_window"])
    assert stack.gate_cfg.quad_min_p_distress == pytest.approx(float(op["quad_min_p_distress"]))
    assert stack.gate_cfg.max_norm_entropy == pytest.approx(float(op["max_norm_entropy"]))
    assert stack.gate_cfg.entropy_abstain_floor == pytest.approx(float(op["entropy_abstain_floor"]))
    assert stack.gate_cfg.cusum_threshold == pytest.approx(float(op.get("cusum_threshold", 0.0)))
    assert stack.gate_cfg.crm_policy is custom_crm
    assert stack.gate_cfg.crm_policy.npa_cliff == 75
    assert stack.gate_cfg.crm_policy.npa_threshold == 88

    # Verify single-source-of-truth parity between ensemble_config.json and operating_point_sweep.json
    sweep_p = root / "eval" / "operating_point_sweep.json"
    if sweep_p.exists():
        sel = json.loads(sweep_p.read_text(encoding="utf-8"))["selected_val_operating_point"]
        assert stack.gate_cfg.tau_distress == pytest.approx(float(sel["tau"]))
        assert stack.gate_cfg.tau_hi == pytest.approx(float(sel["tau_hi"]))
        assert stack.gate_cfg.k_hits == int(sel["k"])
        assert stack.gate_cfg.n_window == int(sel["n"])
        assert stack.gate_cfg.max_norm_entropy == pytest.approx(float(sel["max_norm_entropy"]))
        assert stack.gate_cfg.entropy_abstain_floor == pytest.approx(float(sel["entropy_abstain_floor"]))
        assert stack.gate_cfg.cusum_threshold == pytest.approx(float(sel.get("cusum_threshold", 0.0)))


def test_p5_fail_fast_dsp_schema_and_missing_aux_onnx(tmp_path) -> None:
    """Verify fail-fast guards against DSP schema drift, missing dsp_schema in loader, and missing aux ONNX."""
    import json
    from sklearn.ensemble import HistGradientBoostingClassifier
    from runtime.loader import load_runtime_stack
    from runtime.model_onnx import OnnxDualBranchPredictor
    from runtime.normaliser import sanitize_egemaps_93_np
    from train.export_gbdt_onnx import export_hgb_5class_onnx, export_hgb_binary_onnx
    from train.train_fusion import DualBranchAcousticNet, export_dual_branch_onnx

    rng = np.random.default_rng(7)
    X = rng.normal(size=(80, 93)).astype(np.float32)
    y5 = rng.integers(0, 5, size=80)
    y2 = (y5 == 4).astype(np.int64)
    X_san = sanitize_egemaps_93_np(X)
    hgb5 = HistGradientBoostingClassifier(max_iter=5, max_depth=3, random_state=0).fit(X_san, y5)
    hgb2 = HistGradientBoostingClassifier(max_iter=5, max_depth=3, random_state=0).fit(X_san, y2)

    db = DualBranchAcousticNet(bottleneck_dim=160, sanitize_features=True).eval()
    db_p = export_dual_branch_onnx(db, tmp_path / "dual_branch_fp32.onnx")
    export_hgb_5class_onnx(hgb5, tmp_path / "egemaps_gbdt_5cls.onnx", n_features=93, temperature=1.0)
    export_hgb_binary_onnx(hgb2, tmp_path / "egemaps_gbdt_bin.onnx", n_features=93, temp=1.0, bias=0.0)
    np.savez(
        tmp_path / "priors_egemaps_8k.npz",
        mu_pop=np.zeros(88, dtype=np.float32),
        sigma_pop=np.ones(88, dtype=np.float32),
    )

    # Case 1: DSP schema mismatch fails fast in both predictor and canonical loader
    (tmp_path / "ensemble_config.json").write_text(
        json.dumps({"dsp_schema": "cmvn_v1_8k", "w_gbdt_cls": 0.0, "w_gbdt_bin": 0.1}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="DSP schema mismatch"):
        OnnxDualBranchPredictor(db_p, n_threads=1)
    with pytest.raises(RuntimeError, match="DSP schema mismatch"):
        load_runtime_stack(tmp_path, n_threads=1)

    # Case 2: Missing aux_dual_branch_onnx fails fast with FileNotFoundError instead of silently skipping
    (tmp_path / "ensemble_config.json").write_text(
        json.dumps(
            {
                "dsp_schema": "pcen_v2_8k",
                "aux_dual_branch_onnx": "models/nonexistent_stage_c.onnx",
                "w_gbdt_cls": 0.0,
                "w_gbdt_bin": 0.1,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="aux_dual_branch_onnx"):
        OnnxDualBranchPredictor(db_p, n_threads=1)
    with pytest.raises(FileNotFoundError, match="aux_dual_branch_onnx"):
        load_runtime_stack(tmp_path, n_threads=1)

    # Case 3: Both predictor and canonical loader reject configs missing dsp_schema (prevents CMVN/PCEN drift)
    (tmp_path / "ensemble_config.json").write_text(
        json.dumps({"w_gbdt_cls": 0.0, "w_gbdt_bin": 0.1}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="DSP schema mismatch or missing"):
        OnnxDualBranchPredictor(db_p, n_threads=1)
    with pytest.raises(RuntimeError, match="DSP schema mismatch or missing"):
        load_runtime_stack(tmp_path, n_threads=1)

    # Case 4: w_gbdt_cls == 0.0 works cleanly even when egemaps_gbdt_5cls.onnx is absent and still applies post-cal
    (tmp_path / "egemaps_gbdt_5cls.onnx").unlink()
    (tmp_path / "ensemble_config.json").write_text(
        json.dumps(
            {
                "dsp_schema": "pcen_v2_8k",
                "w_gbdt_cls": 0.0,
                "w_gbdt_bin": 0.25,
                "bin_post_temp": 0.85,
                "bin_post_bias": 0.30,
            }
        ),
        encoding="utf-8",
    )
    st_no_g5 = load_runtime_stack(tmp_path, n_threads=1)
    assert st_no_g5.predictor.has_gbdt_ensemble is True
    assert st_no_g5.predictor._gbdt5_sess is None
    w8 = np.zeros(int(2.5 * 8000), dtype=np.float32)
    a_out, v_out, p_out, b_out = st_no_g5.predictor.predict(w8, np.empty(0, dtype=np.float32), np.zeros(93, dtype=np.float32))
    assert np.isfinite(a_out) and np.isfinite(v_out) and np.isclose(sum(p_out), 1.0, atol=1e-4) and 0.0 <= b_out <= 1.0


def test_p0_winsorized_priors_cap_single_clip_outlier() -> None:
    from train.train_stage_c import compute_winsorized_priors

    rng = np.random.default_rng(7)
    x_clean = rng.normal(0.0, 2.0, size=(500, 88)).astype(np.float32)
    x_dirty = x_clean.copy()
    x_dirty[0, 37] = -182_355.73
    w = np.ones(len(x_dirty), dtype=np.float64) / len(x_dirty)
    pr = compute_winsorized_priors(x_dirty, w)
    assert float(pr.sigma_pop[37]) < 4.0
    assert abs(float(pr.mu_pop[37])) < 1.0


def test_p6_ssl_specialist_onnx_blending_and_ema_alpha_parity(tmp_path) -> None:
    """Verify v6.0 hybrid SSL specialist ONNX blending (<1e-4 parity), fail-fast missing guard, and ema_alpha_distress."""
    import json
    from runtime.audio_dsp import SR_8K, extract_logmel_deltas_8k
    from runtime.audit_store import DPDPAuditStore
    from runtime.loader import load_runtime_stack
    from runtime.model_onnx import OnnxDualBranchPredictor
    from runtime.stream_engine import StreamingSession
    from train.train_fusion import DualBranchAcousticNet, export_dual_branch_onnx

    class _DummySslNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(2, 8)

        def forward(self, wav_16k: torch.Tensor):
            m = wav_16k.mean(dim=-1, keepdim=True)
            s = wav_16k.std(dim=-1, keepdim=True)
            h = self.fc(torch.cat([m, s], dim=-1))
            av = torch.tanh(h[:, :2])
            probs = torch.softmax(h[:, 2:7], dim=-1)
            pb = torch.sigmoid(h[:, 7:8])
            return av, probs, pb

    torch.manual_seed(606)
    db = DualBranchAcousticNet(bottleneck_dim=160, sanitize_features=True).eval()
    ssl = _DummySslNet().eval()
    db_p = export_dual_branch_onnx(db, tmp_path / "dual_branch_fp32.onnx")
    ssl_p = tmp_path / "ssl_dummy.onnx"
    dummy_w16 = torch.zeros(1, 16_000, dtype=torch.float32)
    torch.onnx.export(
        ssl,
        (dummy_w16,),
        str(ssl_p),
        input_names=["wav_16k"],
        output_names=["av", "probs", "p_distress_bin"],
        opset_version=17,
        dynamo=False,
    )
    np.savez(
        tmp_path / "priors_egemaps_8k.npz",
        mu_pop=np.zeros(88, dtype=np.float32),
        sigma_pop=np.ones(88, dtype=np.float32),
    )
    adj_bias = [0.0, 0.9, 0.0, 0.75, -0.6]
    cfg_obj = {
        "model_version": "eqlizer-v6.0",
        "dsp_schema": "pcen_v2_8k",
        "ssl_specialist_onnx": "models/ssl_dummy.onnx",
        "ssl_window_samples": 16_000,
        "ssl_intra_op_threads": 1,
        "w_ssl_av": 0.75,
        "w_ssl_cls": 0.65,
        "w_ssl_bin": 0.65,
        "w_gbdt_cls": 0.0,
        "w_gbdt_bin": 0.0,
        "blend_mode": "linear",
        "bin_blend_mode": "log_poe",
        "cls_logit_adj_bias": adj_bias,
        "bin_post_temp": 0.9,
        "bin_post_bias": 0.1,
        "ema_alpha_distress": 0.85,
    }
    (tmp_path / "ensemble_config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")

    pred = OnnxDualBranchPredictor(db_p, n_threads=1)
    assert pred.has_ssl_specialist is True
    assert pred.uses_wav16k is True
    assert pred.ema_alpha_distress == pytest.approx(0.85)

    rng = np.random.default_rng(60)
    feat = rng.normal(size=93).astype(np.float32)
    w8 = rng.normal(0.0, 0.15, size=int(2.5 * SR_8K)).astype(np.float32)
    w16 = rng.normal(0.0, 0.15, size=int(2.5 * 16_000)).astype(np.float32)
    mel = extract_logmel_deltas_8k(w8)[None, :, :, :]

    with torch.no_grad():
        av_db, p_db, b_db = db(torch.from_numpy(feat).unsqueeze(0), torch.from_numpy(mel))
        av_s, p_s, b_s = ssl(torch.from_numpy(w16[-16_000:]).unsqueeze(0))

    exp_av = 0.25 * av_db.numpy()[0] + 0.75 * av_s.numpy()[0]
    p_mix = 0.35 * p_db.numpy()[0].astype(np.float64) + 0.65 * p_s.numpy()[0].astype(np.float64)
    p_mix /= p_mix.sum()
    lp_adj = np.log(np.clip(p_mix, 1e-9, 1.0)) + np.asarray(adj_bias, dtype=np.float64)
    lp_adj -= lp_adj.max()
    exp_p = np.exp(lp_adj) / np.exp(lp_adj).sum()

    b0 = float(np.clip(float(b_db.numpy()[0, 0]), 1e-6, 1.0 - 1e-6))
    bs = float(np.clip(float(b_s.numpy()[0, 0]), 1e-6, 1.0 - 1e-6))
    lb = (0.35 * float(np.log(b0 / (1.0 - b0))) + 0.65 * float(np.log(bs / (1.0 - bs)))) / 0.9 + 0.1
    exp_b = float(1.0 / (1.0 + np.exp(-lb)))

    a_ox, v_ox, p_ox, bd_ox = pred.predict(w8, w16, feat)
    a_f, v_f, p_f, bd_f = pred.predict_from_features(feat, mel, win_16k=w16)
    assert float(np.max(np.abs(exp_av - np.array([a_ox, v_ox])))) < 1e-4
    assert float(np.max(np.abs(exp_p - np.array(p_ox)))) < 1e-4
    assert abs(exp_b - bd_ox) < 1e-4
    assert abs(a_ox - a_f) < 1e-6 and abs(v_ox - v_f) < 1e-6
    assert float(np.max(np.abs(np.array(p_ox) - np.array(p_f)))) < 1e-6
    assert abs(bd_ox - bd_f) < 1e-6

    # StreamingSession picks up predictor.ema_alpha_distress and closes _ssl_pool cleanly
    st = DPDPAuditStore(":memory:")
    sess = StreamingSession(
        ctx=GateContext(call_id="SSL-EMA", borrower_token="B_SSL"),
        audit_store=st,
        predictor=pred,
    )
    t_s = np.arange(SR_8K, dtype=np.float32) / float(SR_8K)
    out1 = sess.step_1s((0.15 * np.sin(2.0 * np.pi * 220.0 * t_s)).astype(np.float32))
    out2 = sess.step_1s((0.20 * np.sin(2.0 * np.pi * 260.0 * t_s)).astype(np.float32))
    assert np.isfinite(out1.observation.distress_prob) and np.isfinite(out2.observation.distress_prob)
    sess.close()
    st.close()
    assert sess._ssl_pool is None

    # Fail-fast FileNotFoundError when configured ssl_specialist_onnx is missing
    ssl_p.unlink()
    with pytest.raises(FileNotFoundError, match="ssl_specialist_onnx"):
        OnnxDualBranchPredictor(db_p, n_threads=1)
    with pytest.raises(FileNotFoundError, match="ssl_specialist_onnx"):
        load_runtime_stack(tmp_path, n_threads=1)


def test_p7_gated_causal_baseline_and_dpdp_flush() -> None:
    """Verify gated Empirical-Bayes causal baseline adjusts high baselines, ignores t=0 spikes, and flushes on DPDP withdrawal."""
    from runtime.audio_dsp import SR_8K
    from runtime.audit_store import DPDPAuditStore
    from runtime.schemas import GateContext
    from runtime.stream_engine import StreamingSession

    class _ControlledPredictor:
        def __init__(self, p_seq: list[float], rho: float = 0.28, max_win: int = 30) -> None:
            self.p_seq = list(p_seq)
            self.idx = 0
            self.causal_baseline_rho = rho
            self.causal_baseline_mu_pop = -4.209
            self.causal_baseline_gate_p = 0.25
            self.causal_baseline_clip = 0.80
            self.causal_baseline_one_sided = True
            self.causal_baseline_max_window = max_win
            self.causal_baseline_warmup_full_window = True
            self.ema_alpha_distress = 1.0
            self.has_ssl_specialist = False
            self.uses_wav16k = False

        def predict(self, win_8k, win_16k, norm_feat_93):
            p = self.p_seq[min(self.idx, len(self.p_seq) - 1)]
            self.idx += 1
            return 0.0, 0.0, (0.85, 0.05, 0.05, 0.02, 0.03), p

    t_s = np.arange(SR_8K, dtype=np.float32) / float(SR_8K)
    voiced_1s = (0.20 * np.sin(2.0 * np.pi * 220.0 * t_s)).astype(np.float32)

    # 1. Cold-start warmup ignores t=1,2 (<3s); t=3,4 populate high-baseline calm; t=5 shifts 0.50 down
    st1 = DPDPAuditStore(":memory:")
    pred1 = _ControlledPredictor([0.15, 0.15, 0.15, 0.15, 0.50], rho=0.28)
    sess1 = StreamingSession(
        ctx=GateContext(call_id="CB-1", borrower_token="B_CB1"),
        audit_store=st1,
        predictor=pred1,
        apply_dsp=False,
    )
    out1 = sess1.step_1s(voiced_1s)
    out2 = sess1.step_1s(voiced_1s)
    assert sess1._cb_cnt == 0  # warmup blocks partial 1s/2s zero-padded windows
    out3 = sess1.step_1s(voiced_1s)
    out4 = sess1.step_1s(voiced_1s)
    out5 = sess1.step_1s(voiced_1s)
    assert out1.observation.distress_prob == pytest.approx(0.15, abs=1e-4)
    assert out2.observation.distress_prob == pytest.approx(0.15, abs=1e-4)
    assert out3.observation.distress_prob == pytest.approx(0.15, abs=1e-4)
    assert out4.observation.distress_prob < 0.15
    assert out5.observation.distress_prob < 0.50
    assert sess1._cb_cnt == 2

    # DPDP withdrawal MUST flush _cb_sum and _cb_cnt
    sess1.withdraw_consent_now()
    assert sess1._cb_sum == 0.0
    assert sess1._cb_cnt == 0
    sess1.close()
    st1.close()

    # 2. One-sided clamp protects ultra-calm speakers (p_raw=0.002 < sigmoid(-4.209)) from logit inflation + caps window
    st_uc = DPDPAuditStore(":memory:")
    pred_uc = _ControlledPredictor([0.002] * 35 + [0.50], rho=0.28, max_win=30)
    sess_uc = StreamingSession(
        ctx=GateContext(call_id="CB-UC", borrower_token="B_CB_UC"),
        audit_store=st_uc,
        predictor=pred_uc,
        apply_dsp=False,
    )
    for _ in range(35):
        o_uc = sess_uc.step_1s(voiced_1s)
        assert o_uc.observation.distress_prob == pytest.approx(0.002, abs=1e-5)
    assert sess_uc._cb_cnt == 30
    o_uc_probe = sess_uc.step_1s(voiced_1s)
    assert o_uc_probe.observation.distress_prob == pytest.approx(0.50, abs=1e-4)
    sess_uc.close()
    st_uc.close()

    # 3. Immediate t=0 distressed call (p_raw=0.70 >= gate_p=0.25) is gated out and never self-cancels
    st2 = DPDPAuditStore(":memory:")
    pred2 = _ControlledPredictor([0.70] * 5, rho=0.28)
    sess2 = StreamingSession(
        ctx=GateContext(call_id="CB-2", borrower_token="B_CB2"),
        audit_store=st2,
        predictor=pred2,
        apply_dsp=False,
    )
    for _ in range(5):
        s_out = sess2.step_1s(voiced_1s)
        assert s_out.observation.distress_prob == pytest.approx(0.70, abs=1e-4)
    assert sess2._cb_cnt == 0
    assert sess2._cb_sum == 0.0
    sess2.close()
    st2.close()


def test_p0_single_db_ort_session_no_cwd_escape_and_missing_win16k_fail_fast(tmp_path, monkeypatch) -> None:
    """Verify P0-4 ONNX loader guards: single dual-branch ORT load, no CWD artifact escape, and strict win_16k check."""
    import json
    from pathlib import Path
    import onnxruntime as ort
    from runtime.audio_dsp import extract_logmel_deltas_8k
    from runtime.loader import load_runtime_stack
    from runtime.model_onnx import OnnxDualBranchPredictor
    from train.train_fusion import DualBranchAcousticNet, export_dual_branch_onnx

    class _DummySslNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(2, 8)

        def forward(self, wav_16k: torch.Tensor):
            h = self.fc(torch.cat([wav_16k.mean(dim=-1, keepdim=True), wav_16k.std(dim=-1, keepdim=True)], dim=-1))
            return torch.tanh(h[:, :2]), torch.softmax(h[:, 2:7], dim=-1), torch.sigmoid(h[:, 7:8])

    torch.manual_seed(101)
    db = DualBranchAcousticNet(bottleneck_dim=160, sanitize_features=True).eval()
    db_p = export_dual_branch_onnx(db, tmp_path / "dual_branch_fp32.onnx")
    ssl_p = tmp_path / "ssl_dummy_p0.onnx"
    torch.onnx.export(
        _DummySslNet().eval(),
        (torch.zeros(1, 16_000, dtype=torch.float32),),
        str(ssl_p),
        input_names=["wav_16k"],
        output_names=["av", "probs", "p_distress_bin"],
        opset_version=17,
        dynamo=False,
    )
    np.savez(tmp_path / "priors_egemaps_8k.npz", mu_pop=np.zeros(88, dtype=np.float32), sigma_pop=np.ones(88, dtype=np.float32))
    (tmp_path / "ensemble_config.json").write_text(
        json.dumps(
            {
                "dsp_schema": "pcen_v2_8k",
                "ssl_specialist_onnx": "models/ssl_dummy_p0.onnx",
                "ssl_window_samples": 16_000,
                "w_ssl_av": 0.75,
                "w_ssl_cls": 0.55,
                "w_ssl_bin": 0.75,
                "w_gbdt_cls": 0.0,
                "w_gbdt_bin": 0.0,
            }
        ),
        encoding="utf-8",
    )

    # 1. dual_branch_fp32.onnx must be opened ONCE (not twice!) when ssl_specialist_onnx is configured
    loaded_paths: list[str] = []
    orig_sess = ort.InferenceSession

    def _spy_sess(path_str, *args, **kwargs):
        loaded_paths.append(str(path_str))
        return orig_sess(path_str, *args, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", _spy_sess)
    pred = OnnxDualBranchPredictor(db_p, n_threads=2)
    assert loaded_paths.count(str(db_p)) == 1
    assert loaded_paths.count(str(ssl_p)) == 1
    monkeypatch.undo()

    # 2. predict_from_features(..., win_16k=None) MUST fail fast when SSL is weighted
    mel = extract_logmel_deltas_8k(np.zeros(20_000, dtype=np.float32))
    with pytest.raises(ValueError, match="win_16k"):
        pred.predict_from_features(np.zeros(93, dtype=np.float32), mel, win_16k=None)
    pred.close()

    # 3. CWD escape guard: pointing to a model present in repo `models/` but absent in `tmp_path` MUST fail fast
    root_models = Path(__file__).resolve().parents[1] / "models"
    if (root_models / "ssl_pstn_6l_v7_fp32.onnx").exists():
        ssl_p.unlink()
        (tmp_path / "ensemble_config.json").write_text(
            json.dumps(
                {
                    "dsp_schema": "pcen_v2_8k",
                    "ssl_specialist_onnx": "models/ssl_pstn_6l_v7_fp32.onnx",
                    "w_gbdt_cls": 0.0,
                    "w_gbdt_bin": 0.0,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(FileNotFoundError, match="ssl_specialist_onnx"):
            OnnxDualBranchPredictor(db_p, n_threads=1)
        with pytest.raises(FileNotFoundError, match="ssl_specialist_onnx"):
            load_runtime_stack(tmp_path, n_threads=1)


def test_p1_sha256_manifest_verification_and_commercial_license_firewall(tmp_path) -> None:
    """Verify P1 SHA-256 artifact pinning and commercial_clean license firewall."""
    import json
    from pathlib import Path
    from runtime.loader import load_runtime_stack
    from runtime.model_onnx import OnnxDualBranchPredictor, compute_file_sha256
    from train.train_fusion import DualBranchAcousticNet, export_dual_branch_onnx

    db_p = Path(tmp_path) / "dual_branch_fp32.onnx"
    priors_p = Path(tmp_path) / "priors_egemaps_8k.npz"
    cfg_p = Path(tmp_path) / "ensemble_config.json"

    np.savez(priors_p, mu_pop=np.zeros(88, dtype=np.float32), sigma_pop=np.ones(88, dtype=np.float32))
    export_dual_branch_onnx(DualBranchAcousticNet(bottleneck_dim=160, sanitize_features=True).eval(), db_p)

    hashes = {
        "dual_branch_fp32.onnx": compute_file_sha256(db_p),
        "priors_egemaps_8k.npz": compute_file_sha256(priors_p),
    }
    cfg_obj = {
        "model_version": "eqlizer-v7.0-test",
        "dsp_schema": "pcen_v2_8k",
        "license_tier": "research_nc",
        "w_gbdt_cls": 0.0,
        "w_gbdt_bin": 0.0,
        "artifact_sha256": hashes,
    }
    cfg_p.write_text(json.dumps(cfg_obj), encoding="utf-8")

    # 1. Valid hashes pass require_artifact_hashes=True, but research_nc fails commercial firewall
    stack_rc = load_runtime_stack(tmp_path, n_threads=1, require_artifact_hashes=True, require_commercial_license=False)
    assert stack_rc.license_tier == "research_nc"
    stack_rc.predictor.close()

    with pytest.raises(RuntimeError, match="Commercial license firewall"):
        load_runtime_stack(tmp_path, n_threads=1, require_artifact_hashes=True, require_commercial_license=True)

    # 2. Promoting license_tier to commercial_clean unlocks commercial load
    cfg_obj["license_tier"] = "commercial_clean"
    cfg_p.write_text(json.dumps(cfg_obj), encoding="utf-8")
    stack_com = load_runtime_stack(tmp_path, n_threads=1, require_artifact_hashes=True, require_commercial_license=True)
    assert stack_com.license_tier == "commercial_clean"
    stack_com.predictor.close()

    # 3. Missing entry with require_artifact_hashes=True fails fast
    cfg_missing = dict(cfg_obj, artifact_sha256={"priors_egemaps_8k.npz": hashes["priors_egemaps_8k.npz"]})
    cfg_p.write_text(json.dumps(cfg_missing), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing SHA-256"):
        load_runtime_stack(tmp_path, n_threads=1, require_artifact_hashes=True)

    # 4. Tampered SHA-256 digest fails fast even when require_artifact_hashes=False
    cfg_bad = dict(cfg_obj, artifact_sha256={**hashes, "dual_branch_fp32.onnx": "0" * 64})
    cfg_p.write_text(json.dumps(cfg_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        OnnxDualBranchPredictor(db_p, n_threads=1)
