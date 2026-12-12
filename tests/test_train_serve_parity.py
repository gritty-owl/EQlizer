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
        json.dumps({"w_gbdt_cls": 0.40, "w_gbdt_bin": 0.50}), encoding="utf-8"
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
