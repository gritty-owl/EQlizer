# EQlizer v3.1 — P1 ML, DSP, Calibration & Evaluation Bug-Report Log

**Date:** 2026-12-10  
**Scope:** Priority-1 (P1) Deep-Dive Audit & Applied Engineering Fixes across ML Loss Functions, Logit Calibration, Audio DSP / Feature Extraction, Causal Speaker Normalisation Parity, Multi-Codec Training Augmentation, and Evaluation / Operating-Point Harnesses.

---

## Summary Matrix of Discovered & Resolved P1 Bugs

| ID | Severity | Subsystem | File(s) Modified | Root Bug Summary | Verification / Regression Check |
|---|---|---|---|---|---|
| **P1-01** | **CRITICAL** | Loss Function | `train/train_fusion.py` | Weighted `F.cross_entropy` passed into `exp(-ce)` computed $p_t^{w_y}$ instead of $p_t$, over-weighting easy minority samples by $>3\times$ and suppressing hard calm boundary samples by $\sim 2\times$. | `tests/test_train_serve_parity.py::test_p1_focal_loss_unweighted_pt_and_prior_calibration_folding` |
| **P1-02** | **CRITICAL** | Calibration | `train/train_fusion.py`, `train/*.py` | Zero-gradient `.clamp(0.2, 5.0)` inside LBFGS closure stalled temperature optimization, and scalar-only $T$ could not remove $+\log w_c$ class-weight logit bias (causing `T = 0.746` sharpening and high false alarms). | `tests/test_train_serve_parity.py::test_p1_focal_loss_unweighted_pt_and_prior_calibration_folding` |
| **P1-03** | **HIGH** | Mini-Batch Stability | `train/train_fusion.py`, `train/*.py` | Size-1 tail mini-batches crashed `BatchNorm2d` in `DualBranchAcousticNet` and yielded zero-variance `0 / 1e-6` degenerate gradients in `ccc_loss`. | Guarded in `ccc_loss` (`batch < 4` smooth-L1 fallback) & `len(idx) < 2` skip in all trainers |
| **P1-04** | **HIGH** | Spectral DSP | `runtime/audio_dsp.py` | Integer FFT-bin floor quantization at `n_fft=256` (`31.25 Hz`/bin) left Mel rows `0` and `5` identically all-zero (`0.0`), pinning two low-F0 rows at `log(1e-6) = -13.82` and inflating per-window `std(log_mel)` by $\sim 3\times$. | `tests/test_train_serve_parity.py::test_p1_mel_filterbank_has_zero_dead_bins` |
| **P1-05** | **CRITICAL** | VAD & SNR Tracker | `runtime/audio_dsp.py` | `RingBuffer8k` startup left-zero-padding (`1.5 s` zeros at `t=1 s`) initialized `SobbingSafeVADTracker._noise_rms = 1e-4` (`-80 dB`), permanently locking `bg_mask` empty and pegging `snr_db = 45.0 dB` on `10 dB` babble calls. | `tests/test_train_serve_parity.py::test_p1_vad_ringbuffer_zero_pad_does_not_saturate_snr_on_10db_babble` |
| **P1-06** | **HIGH** | Train/Serve Gain Parity | `runtime/audio_dsp.py`, `train/run_tier0_pipeline.py`, `runtime/batch_qa.py` | `_load_wav_8k` rescaled every clip to `peak = 0.85` (amplifying quiet `resigned` whispers $10\text{–}20\times$ to match `angry` shouts and shrinking loudness `sigma_pop`), while `stream_engine.py` and `batch_qa.py` used unnormalized gain. | `tests/test_train_serve_parity.py::test_p1_full_audio_to_opensmile_normaliser_onnx_parity` |
| **P1-07** | **HIGH** | Utterance Framing | `runtime/audio_dsp.py`, `train/*.py`, `eval/*.py`, `data/ingest_indian.py` | Offline clips $>2.5\text{ s}$ used causal tail slicing `x[-20000:]`, cutting off active speech onsets and packing `0.5–1.0 s` of trailing studio silence into training and eval features. | `tests/test_train_serve_parity.py::test_p1_full_audio_to_opensmile_normaliser_onnx_parity` |
| **P1-08** | **HIGH** | Normaliser Parity | `runtime/normaliser.py`, `train/*.py` | Single-step `PriorClampedNormaliser(priors).transform(x)` per training clip fixed `_voiced_steps = 1` (`w_shrink = 0.2`), making `z_bounded_anat = 0.992 * z_global_anat` ($99.99\%$ collinear) and never exposing warmed-up speaker EWMA offsets (`t >= 5 s`). | `tests/test_train_serve_parity.py::test_p1_full_audio_to_opensmile_normaliser_onnx_parity` |
| **P1-09** | **HIGH** | Streaming EMA & CPU | `runtime/stream_engine.py`, `runtime/audio_dsp.py` | Unvoiced/silence windows (`voiced_ratio < 0.15`) updated `_ema_a/_ema_v/_ema_p` (washing out `p_distressed` during 1–2 s breathing pauses mid-sobbing), ignored NaN in `_ema_v/_ema_p`, and ran unused `8->16 kHz` resampling on every 1 Hz step. | `tests/test_runtime_modules.py::test_opensmile_real_extraction_and_streaming_skeleton` |
| **P1-10** | **HIGH** | Telephony Augmentation | `train/run_tier0_pipeline.py`, `train/cache_and_train_all.py` | Training only used a single static `G.711 mu-law` (`12–22 dB` white noise) snapshot per clip, never called AMR-NB / colored syllabic noise / PLC / gain jitter (`8–22 dB`), omitted `SpecAugment` in `cache_and_train_all.py`, and crashed if `dual_branch_results.json` was missing. | Verified via `compileall` & training pipeline unit integration |
| **P1-11** | **MEDIUM-HIGH** | Pipeline Drift & GRL Leak | `train/run_tier0_pipeline.py`, `train/run_dual_branch_pipeline.py`, `train/cache_and_train_all.py` | Three out-of-sync training scripts: `run_tier0_pipeline.py` and `run_dual_branch_pipeline.py` included RAVDESS in `m_sent` (turning the 12-sentence adversary into a RAVDESS-vs-CREMA-D corpus discriminator) and used unstable `23:1` inverse weights. | Unified `m_crema`, sqrt-dampened weights, `SpecAugment`, & calibration across all 3 scripts |
| **P1-12** | **MEDIUM-HIGH** | Proxy Target Scaling | `data/splits.py` | `_scale_circumplex` scaled `sad` (`base_v = -0.70`) to `-0.721` at `intensity = 80`, so $0\%$ of RAVDESS strong-sad distressed clips ever reached `SafetyGate.quiet_distress_valence_thr = -0.75`. | Updated `CIRCUMPLEX_ANCHORS` & radial scaling `[0.55, 1.20]` so high-intensity `sad`/`fearful` span `[-0.68, -0.96]` |
| **P1-13** | **CRITICAL** | Call-Level Simulator | `eval/call_sim.py`, `eval/sweep_operating_point.py` | Latches firing **before** `distress_onset_sec` (on the non-distress first half of mixed calls) were counted as True Positives with `max(0.0, t - onset) = 0.0 s` latency, crossfade overlaps (`-0.60 s`) were omitted from `onset_sec`, and `R-DEESCALATION-FAILED` locks were conflated with `R-DISTRESS`. | Sample-accurate crossfade onset tracking + pre-onset latches classified as `premature_fp` + `R-DISTRESS` filter |
| **P1-14** | **CRITICAL** | BFSI Threshold Sweep | `eval/sweep_operating_point.py` | Objective `10*(1 - rec) + 1*far` omitted the `1.5%` distress base-rate prevalence (`150` vs `9,850` calls), under-penalizing `FAR` by $15.8\times$ and selecting `tau = 0.35` (`43.8%` FAR, `-₹22,086` net loss). | Replaced with prevalence-weighted `compute_bfsi_roi_economics()` net-value maximization over `tau in [0.35..0.70]` |
| **P1-15** | **HIGH** | Indian Eval & Blinding | `eval/eval_indian_set.py`, `data/ingest_indian.py`, `eval/annotate_cli.py` | Shared one stateful `SobbingSafeVADTracker` across 148 independent clips; fed unbandpassed broadband audio into G.711 priors in `ingest_indian.py`; matched `rater_id` via filename substrings (collapsing to row `0`, `alpha = 0.0`); and printed ground-truth `wav.name` during "blind" annotation. | `tests/test_e2e_demo.py::test_indian_ingestion_and_2speaker_affine_calibration` |
| **P1-16** | **MEDIUM-HIGH** | Invariance, Fairness & CI Parity | `eval/invariance.py`, `eval/fairness.py`, `eval/reproduce_all.py`, `tests/test_train_serve_parity.py`, `tests/test_e2e_demo.py` | ActorID-sorted `[:192]` slice tested only 2–3 speakers and omitted the pre-GRL raw `eGeMAPS` probe; `fairness.py` hid `distress_recall_delta_max` (`32.3 pp` gender gap) and emitted fake `[0.4069, 0.4069]` CI for `n_speakers=1`; `reproduce_all.py` read wrong latency JSON; parity tests used random Gaussian vectors only. | Full 51-test suite (`pytest tests/ -v`) + `75/75` AST mutation kill rate |

---

## Detailed Bug Analyses & Applied Solutions

### P1-01 — Weighted Cross-Entropy Exponent Distortion in `focal_ce_loss`
- **Location:** `train/train_fusion.py` (`focal_ce_loss`)
- **Bug Mechanism:**
  ```python
  # BEFORE (BUGGY):
  ce = F.cross_entropy(logits, targets, weight=class_weights, reduction="none")
  pt = torch.exp(-ce)
  return (((1.0 - pt) ** gamma) * ce).mean()
  ```
  Because `weight=class_weights` multiplies per-sample negative log-likelihood by $w_y$, `ce` equals $-w_y \log p_t$. Taking `torch.exp(-ce)` therefore evaluated $p_t^{w_y}$ rather than $p_t$:
  - For an already well-classified minority `distressed` clip ($p_t = 0.80, w_y = 2.5, \gamma = 1.5$), $(1 - 0.80^{2.5})^{1.5} = 0.2797$ vs. true $(1 - 0.80)^{1.5} = 0.0894$ (**$3.13\times$ over-weighting of easy minority examples** on top of $w_y$).
  - For an ambiguous majority `calm_cooperative` clip ($p_t = 0.50, w_y = 0.55, \gamma = 1.5$), $(1 - 0.50^{0.55})^{1.5} = 0.1785$ vs. true $0.3536$ (**$2.0\times$ suppression of hard calm boundary examples**).
  - Unnormalized `.mean()` also caused mini-batch loss scale drift with batch class composition.
- **Applied Fix:** Computed unweighted `ce_unweighted = F.cross_entropy(logits, targets, reduction="none")` and true target probability `pt = torch.exp(-ce_unweighted).clamp(min=1e-7, max=1.0)`, applied the focal modulator `((1.0 - pt) ** gamma) * ce_unweighted`, and normalized by `alpha_t.sum().clamp(min=1e-6)` so $\gamma = 0$ reduces identically to PyTorch weighted cross-entropy and scaling `class_weights` by any positive scalar leaves the loss invariant.

---

### P1-02 — Zero-Gradient LBFGS Clamp Trap & Uncorrected Class-Weight Logit Bias in Calibration
- **Location:** `train/train_fusion.py` (`fit_temperature_scaling`, `apply_calibration_to_head`, `compute_ece_and_distress_brier`)
- **Bug Mechanism:**
  1. Clamping `t = torch.exp(log_t).clamp(min=0.2, max=5.0)` inside the LBFGS closure created zero-gradient plateaus at boundaries without Strong-Wolfe line search.
  2. Training with up-weighted minority classes shifts raw logits by $+\log w_c$ (inflating `p_distressed` on calm callers). Scalar temperature scaling `logits / T` cannot shift class priors, forcing NLL minimization to pick `T = 0.7459` / `0.5912 < 1.0` (sharpening mis-centered logits).
- **Applied Fix:**
  - Replaced `.clamp()` with a smooth $C^\infty$ sigmoid bijection `_smooth_temp(raw_t)` onto $(0.2, 5.0)$ initialized at exact $T = 1.0$ with `line_search_fn="strong_wolfe"`.
  - Added `apply_calibration_to_head()` which jointly optimizes scalar temperature $T$ and an L2-regularized zero-mean 5-class prior-correction vector $b_{\text{cal}}$ on held-out validation speakers, folding $T \cdot b_{\text{cal}}$ directly into `model.cls_head.bias` before ONNX export (zero ONNX graph changes) and logging pre/post 5-class ECE and binary Distress Brier scores.

---

### P1-03 — Size-1 Mini-Batch Crash (`BatchNorm2d`) & Zero-Variance `ccc_loss`
- **Location:** `train/train_fusion.py` (`ccc_loss`), `train/cache_and_train_all.py`, `train/run_tier0_pipeline.py`, `train/run_dual_branch_pipeline.py`
- **Bug Mechanism:** When `len(X_tr) % batch_size == 1`, the final mini-batch crashed `DualBranchAcousticNet` (`BatchNorm2d` requires $>1$ spatial/batch element or $>1$ sample) and caused `var_p = var_t = cov = 0` in `ccc_loss`.
- **Applied Fix:** Added `if pred.shape[0] < 4: return F.smooth_l1_loss(pred, target)` fallback in `ccc_loss` and skipped degenerate `len(idx) < 2` tail mini-batches across all training loops.

---

### P1-04 — Dead Zero-Sum Mel Filterbank Channels (`[0, 5]`) & Z-Score Variance Compression
- **Location:** `runtime/audio_dsp.py` (`_build_mel_filterbank_8k`, `extract_logmel_8k`)
- **Bug Mechanism:** At `n_fft = 256` (`31.25 Hz`/bin), integer bin flooring `np.floor((n_fft + 1) * hz_pts / sr)` collapsed `center == left + 1` and `right == center` for Mel rows `0` and `5`. Because `fb[m - 1, left:center]` evaluates to `0.0` at `left` and excludes `center` while `right > center` was `False`, rows `0` and `5` were identically `0.0`. Those two dead rows sat permanently at `log(1e-6) = -13.8155`, inflating per-window `std(log_mel)` and compressing speech harmonic contrast in the `200–400 Hz` $F_0$ band.
- **Applied Fix:** Upgraded `_build_mel_filterbank_8k` to continuous-Hz Slaney-normalized triangular filters over `n_fft = 512` (`15.625 Hz`/bin, keeping `nperseg = 256, noverlap = 176` = `80`-sample hop so output tensor shape stays exact `[1, 64, 251]`), with nearest-bin fallback guaranteeing all 64 Mel rows have strictly positive energy.

---

### P1-05 — `SobbingSafeVADTracker` Zero-Padding `-80 dB` Lockout (`snr_db = 45.0 dB` on 10 dB Babble)
- **Location:** `runtime/audio_dsp.py` (`SobbingSafeVADTracker`, `RingBuffer8k`)
- **Bug Mechanism:** `RingBuffer8k` initializes 20,000 zeros (`2.5 s`). On the first `1.0 s` step, $60\%$ of the window is exact `0.0`, so `np.percentile(rms, 10)` locked `_noise_rms = 1e-4` (`-80 dBFS`). On `10 dB` babble calls, `rms / 1e-4 >> 2.2` produced `speech_prob ≈ 1.0` on every frame, keeping `bg_mask = speech_prob < 0.05` empty forever and saturating `snr_db = 45.0 dB` (disabling `SafetyGate`'s `min_snr_db = 5.0` guardrail).
- **Applied Fix:** Excluded digital zero-padding frames (`frame_peak <= 1e-6`) from noise-floor initialization/updates, added modulation-guarded minimum-statistics upward floor recovery (`p10_act > 1.5 * _noise_rms` when `p10_act <= 0.75 * p90_act`), and added `SobbingSafeVADTracker.reset()`.

---

### P1-06 — Destructive Per-Clip `peak = 0.85` Rescaling & Train/Serve Gain Mismatch
- **Location:** `runtime/audio_dsp.py` (`sanitize_headroom_8k`), `train/run_tier0_pipeline.py` (`_load_wav_8k`), `runtime/batch_qa.py` (`_read_channel_8k`)
- **Bug Mechanism:** `_load_wav_8k` normalized every clip to `peak = 0.85`, erasing vocal-effort differences between quiet `resigned` speech and loud `angry` speech and making training loudness `sigma_pop` artificially narrow, whereas live `stream_engine.py` and `batch_qa.py` applied neither peak scaling nor telephony bandpass.
- **Applied Fix:** Replaced `peak = 0.85` rescaling with shared `sanitize_headroom_8k()` (preventing `> 0.98` digital clipping and rescuing ultra-faint `< -38 dBFS` audio with capped $\le 2.5\times$ gain while preserving natural inter-emotion loudness dynamics), added `[-6, +3] dB` train-time line-gain jitter, and applied `apply_telephony_bandpass_8k(sanitize_headroom_8k(x))` in `batch_qa.py`.

---

### P1-07 — Causal Tail Slicing Cropping Off Utterance Onsets on Offline Clips
- **Location:** `runtime/audio_dsp.py` (`select_active_2_5s_window`), `train/*.py`, `eval/*.py`, `data/ingest_indian.py`
- **Bug Mechanism:** `prepare_2_5s_window` took `x[-20000:]` (most recent 2.5 s), which is appropriate for `RingBuffer8k` streaming (`len == 20000`) but for `3.5–5.0 s` offline RAVDESS/Indian WAVs discarded the active speech onset and packed `0.5–1.0 s` of trailing studio silence.
- **Applied Fix:** Implemented $O(N)$ cumulative-energy `select_active_2_5s_window()` to center offline clips $>2.5\text{ s}$ on their highest-energy 2.5 s vocal span while keeping causal `prepare_2_5s_window()` / `prepare_2_5s_window_8k()` for live `RingBuffer8k` streaming.

---

### P1-08 — Single-Step `PriorClampedNormaliser` Collinearity (`0.992 × z_global`) During Training
- **Location:** `runtime/normaliser.py` (`transform_speaker_corpus`), `train/cache_and_train_all.py`, `train/run_tier0_pipeline.py`, `train/run_dual_branch_pipeline.py`
- **Bug Mechanism:** Instantiating a fresh `PriorClampedNormaliser(priors)` per training clip fixed `_voiced_steps = 1` (`w_shrink = 0.2, alpha = 0.04`), yielding `z_bounded_anat = 0.992 * z_global_anat` ($99.99\%$ collinear) on $100\%$ of training samples. In live streaming (`t >= 5 s`), `_mu_ewma` drifts up to $\pm 1.0\,\sigma_{\text{pop}}$, creating feature combinations unseen during training.
- **Applied Fix:** Added `transform_speaker_corpus()` to run causal speaker-grouped adaptation across training speakers with randomized call-start resets (`reset_prob = 0.20`), exposing the model to both cold-start (`t = 1 s`) and warmed-up (`t = 5..60 s`) dual-stream states while keeping `val`/`test` evaluation zero-leakage per clip.

---

### P1-09 — Unvoiced Silence Diluting Causal Speech EMA & Unused 1 Hz `8→16 kHz` Resampling
- **Location:** `runtime/stream_engine.py` (`StreamingSession.step_1s`), `runtime/audio_dsp.py` (`prepare_2_5s_window_8k`, `RingBuffer8k.get_window_8k`)
- **Bug Mechanism:** `step_1s()` folded unvoiced silence predictions (`voiced_ratio < 0.15`) into `_ema_a/_ema_v/_ema_p` (diluting `p_distressed` during brief breathing pauses mid-crying), only checked `isfinite(_ema_a)` (missing NaNs in `_ema_v`/`_ema_p`), and ran `scipy.signal.resample_poly` `8->16 kHz` every second even for 8 kHz-only Tier-0 and Dual-Branch predictors.
- **Applied Fix:** Restricted EMA updates strictly to voiced speech windows while immediately propagating any non-finite predictor output to `SafetyGate` (`R-CORRUPT-STATE`), and bypassed 16 kHz resampling unless a `wavlm_sess` Tier-1 predictor is loaded.

---

### P1-10 & P1-11 — Missing Multi-Codec / Colored-Noise / SpecAugment Training & Three Divergent Training Scripts
- **Location:** `train/run_tier0_pipeline.py`, `train/run_dual_branch_pipeline.py`, `train/cache_and_train_all.py`
- **Bug Mechanism:**
  1. Training only degraded audio with stationary white Gaussian noise (`12–22 dB`) and `G.711 mu-law` (`eval/degrade.py` was never called), causing `0.0%` calm Indian recall under `AMR-NB 4.75k + 10 dB babble`.
  2. `cache_and_train_all.py` cached 1 static view per clip, omitted `SpecAugment` on Dual-Branch, and crashed on line 289 if `eval/dual_branch_results.json` was missing.
  3. `run_tier0_pipeline.py` and `run_dual_branch_pipeline.py` included RAVDESS (`sentences 0..1`) in the 12-way Masked GRL adversary (`sentences 2..11` exist only in CREMA-D, leaking corpus identity) and used raw `23:1` inverse class weights.
- **Applied Fix:** Upgraded `_degrade_8k("train")` with disjoint `AMR-NB 12.2k` (when `libopencore_amrnb` is present) + `G.711 mu-law`, burst packet-loss PLC, band-limited syllabic-modulated noise (`8–22 dB` SNR), and `[-6, +3] dB` gain jitter; expanded `cache_and_train_all.py` to `2x` multi-condition train views + `spec_augment_logmel` + feature jitter + safe `dual_branch_results.json` existence check; and unified CREMA-D-only `m_crema` Masked GRL, sqrt-dampened weights, and `apply_calibration_to_head` across all three scripts.

---

### P1-12 — Unreachable Quiet-Distress Quadrant Under Proxy Circumplex Scaling
- **Location:** `data/splits.py` (`CIRCUMPLEX_ANCHORS`, `_scale_circumplex`)
- **Bug Mechanism:** Scaling `sad` (`base_v = -0.70`) by `0.55 + 0.60 * (intensity / 100)` capped RAVDESS strong-sad (`intensity = 80`) at `valence_proxy = -0.721`, never reaching `SafetyGate.quiet_distress_valence_thr = -0.75`.
- **Applied Fix:** Calibrated `sad` (`-0.38, -0.80`) and `fearful` (`0.72, -0.82`) anchors with radial scale `[0.55, 1.20]` (clamped to `[-1, 1]`) so high-intensity `distressed` targets span `[-0.68, -0.96]` while low-intensity `resigned`/`stressed` remain above `-0.70`.

---

### P1-13 & P1-14 — Call Simulator Premature FP-as-TP Bug, Crossfade Timing Drift, & Prevalence-Blind Threshold Sweep
- **Location:** `eval/call_sim.py`, `eval/sweep_operating_point.py`
- **Bug Mechanism:**
  1. `call_sim.py` counted any `account_locked_sqlite` (`R-DEESCALATION-FAILED`, `R-CORRUPT-STATE`, or `R-DISTRESS`) and counted latches **before** `distress_onset_sec` (during the non-distress first half of a mixed call) as True Positives while clamping negative `latched_at - distress_onset_sec` to `0.0 s` (producing the impossible `1.35 s` median latch time under `k = 3` at `1 Hz`). It also omitted `4 * 0.15 s = 0.60 s` of crossfade overlap when computing `distress_onset_sec`.
  2. `sweep_operating_point.py` minimized `10 * (1 - rec) + 1 * far` without multiplying by the `1.5%` BFSI distress prevalence (`150` vs `9,850` calls), under-penalizing `FAR` by $15.8\times$ and picking `tau = 0.35` (`43.8%` FAR, `-₹22,086` net loss).
- **Applied Fix:** Added sample-accurate crossfade onset tracking in both scripts, restricted distress detections strictly to `"R-DISTRESS"`, classified pre-onset latches (`t_sec <= onset_sec`) as `premature_fp_calls`, expanded the grid to `tau in [0.35..0.70]`, and ranked operating points directly by prevalence-weighted `compute_bfsi_roi_economics()` net value per 10,000 calls (`n = 30` test calls/class).

---

### P1-15 — Indian Evaluation Stateful VAD Leakage, Unfiltered Ingestion, Rater-ID Collision & Broken Blinding
- **Location:** `eval/eval_indian_set.py`, `data/ingest_indian.py`, `eval/annotate_cli.py`
- **Bug Mechanism:**
  1. `eval_indian_set.py` instantiated one `SobbingSafeVADTracker` outside the 148-clip loop, leaking noise-floor state across speakers, and omitted per-gender distress recall.
  2. `data/ingest_indian.py` extracted features on broadband uncompanded audio (mismatching narrowband G.711 `priors_egemaps_8k.npz`) and matched `rater_id` via filename substring `next((i for i, p in enumerate(rater_csvs) if r["rater_id"] in p.stem), 0)`, collapsing all raters into index `0` (`alpha = 0.0`) whenever filenames didn't contain `rater_id`.
  3. `eval/annotate_cli.py` printed `wav.name` (`SPK_01_EN1_distressed.wav`) directly to the console during "blind" annotation and crashed on invalid numeric input.
- **Applied Fix:** Isolated `SobbingSafeVADTracker` per clip and added gender distress-recall + low-speaker warnings in `eval_indian_set.py`; added telephony bandpass + G.711 A-law + exact `rater_id` dictionary indexing in `data/ingest_indian.py`; and blinded `annotate_cli.py` (`Clip #001`, temporary `_blind_preview_<rater>.wav` cleanup, and validated retry prompts).

---

### P1-16 — Content-Invariance Truncation, Missing Pre-GRL Probe, Hidden Fairness Gap & Superficial Parity Tests
- **Location:** `eval/invariance.py`, `eval/fairness.py`, `eval/reproduce_all.py`, `tests/test_train_serve_parity.py`, `tests/test_e2e_demo.py`
- **Bug Mechanism:** `invariance.py` sliced `[:192]` on an ActorID-sorted manifest (evaluating only 2–3 test speakers) and omitted the pre-GRL raw `eGeMAPS 93-d` sentence probe; `fairness.py` omitted `distress_recall_delta_max` and emitted `[0.4069, 0.4069]` as a 95% CI when `n_speakers == 1`; `reproduce_all.py` ignored `latency_report.json` and `operating_point_sweep.json`; `test_train_serve_parity.py` only tested random Gaussian vectors; and `test_e2e_demo.py` failed on clean clones without gitignored WAVs while silently skipping `ingest_and_evaluate_indian`.
- **Applied Fix:** Added speaker-stratified round-robin sampling + pre-vs-post GRL lexical leakage reduction in `invariance.py`; added `distress_recall_delta_max`, `ci_valid`, and `low_speaker_sample_warning` in `fairness.py`; wired `latency_report.json` and `operating_point_sweep.json` into `reproduce_all.py`; guarded gitignored WAV checks and enabled standalone ONNX testing in `test_e2e_demo.py`; and added 4 end-to-end P1 regression tests in `test_train_serve_parity.py`.
