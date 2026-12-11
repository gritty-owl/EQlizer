# EQlizer v3.3: Voice-Only Affect Detection and Fail-Closed Distress Routing for Narrowband Indian Telephony

**Perfios × Techfest IIT Bombay 2026 · Theme 1 (Debt Collections) · Problem 1**  
*Offline CPU Ensemble (`p50 = 83.9 ms`, `p95 = 95.6 ms` vs. `500 ms` SLA) · Zero-ASR Data Minimization Verified (`58/58` pytest, `93/93` AST mutants killed)*

---

## 1. Problem Framing, Baseline & Business Impact

In Indian retail debt collections, outbound teams and AI voicebots handle 10,000+ calls/day where manual QA audits only **2–3%** of calls. Transcript sentiment cannot distinguish a calm promise (*"Main shukravaar tak payment kar dunga"*) from the exact same words spoken with vocal tremor, breathy sobbing, or extreme stress. Pushing a vulnerable borrower risks **RBI Integrated Ombudsman** complaints (illustrative cost: **₹15,000–₹25,000/complaint**) and violates **RBI Responsible Business Conduct (RBC) Directions, 2025** and **MD – Regulatory Framework for Microfinance Loans, 2022**.

**EQlizer v3.3** is a CPU-only, offline, zero-ASR acoustic perception and guardrail sidecar.
- **Economic Buyer & Phased Wedge:** **CCO / Head of Collections QA** (Phase 1: 100% Post-Call Batch QA CLI on newly IVR-consented calls & agent-channel conduct; Phase 2: Outbound AI Voicebot Guardrail) $\to$ **Head of Collections** (Phase 3: Human-Agent Copilot).
- **Unit Economics (per 10,000 Consented Calls — `eval/operating_point_sweep.json`):** Because missed-distress Ombudsman escalation (`₹20,000`) is **416×** costlier than a 4-minute human review (`4 × ₹12 = ₹48`), conservative `val`-selected operating-point tuning (`tau = 0.40, tau_hi = 0.85, k = 5/7, q_min = 0.40`) eliminates false alarms (`0.00%` FAR, `0.00%` premature pre-onset latches, `100.0%` alert precision) and yields **`+₹85,010`** held-out net value per 10k calls:

| Operating Point (`r_prevent = 10%`, `1.5%` prevalence) | True Catches / False Handoffs | Alert Precision | Escalation + QA Savings | Review Cost (`× ₹48`) | Break-Even $r_{\text{prevent}}$ | Net Value / 10k Calls |
|---|---:|---:|---:|---:|---:|---:|
| **Measured Held-Out v3.3** (`16.67%` rec @ `0.00%` FAR) | `25` / `0` | `100.00%` | `₹50,010 + ₹35,000` | `₹0` | `0.0%` (`₹0`) | **`+₹85,010`** |
| **Target Production** (`80.0%` rec @ `8.0%` FAR, illustrative) | `120` / `788` | `13.22%` | `₹2,40,000 + ₹35,000` | `−₹37,824` | `1.6%` (`₹315`) | **`+₹2,37,176`** |

*(Note: `compute_bfsi_roi_economics` in `eval/metrics.py` includes a `₹35,000` baseline automated-QA savings term alongside live distress-routing escalation savings.)*

---

## 2. Data, Zero-RMS Splits & Telephony Realism

### 2.1 Corpora, Speaker-Disjoint Splits & Coarse Marginals (`#D-01`, `#D-07`)
We combine **CREMA-D** (`7,442` clips, `91` speakers, `12` EN sentences via `summaryTable.csv`), **RAVDESS** (`1,440` speech clips, `24` speakers, `2` EN sentences), and a curated speaker-disjoint, gender-balanced **`4 / 2 / 4` subset of IITKGP-SEHSC** (Hindi, `10` speakers `5M + 5F` verified by F0 pitch audit, `15` fixed Hindi sentences: `4` train [`2F+2M`, sessions `1..6`] = `2,160` clips; `2` val [`1F+1M`, sessions `1..2`] = `360` clips; `4` unseen test [`2F+2M`, sessions `1..2`] = `720` clips; opaque `IITKGP_01..10` IDs) into `data/processed/manifest_frozen.csv` (`11,084` base utterances → `20,541` multi-condition train views, `1,580` val, `1,937` held-out test across `22` unseen speakers: `n_test_en = 1,217`, `n_test_hi = 720`).

Per `constraints.md` §2.1, `cooperative` is merged into `calm_cooperative` and `evasive` is omitted from classification (replaced by non-punitive pause/clarification cues). To guarantee **zero RMS-loudness target leakage** (`ML-01` fix):
- On `CREMA-D` / `RAVDESS`, labels use annotated `VoiceVote` + `VoiceLevel` / intensity (`fine_5class`).
- On `IITKGP-SEHSC` (no crowd intensity tags), `neutral`/`happy` map to `calm_cooperative`, `anger`/`disgust` map to `angry`, and `sadness`/`fear` use **zero-RMS coarse marginalized training heads** (`coarse_sad_resigned_distressed` maximizing `p_resigned + p_distressed`; `coarse_fear_stressed_distressed` maximizing `p_stressed + p_distressed`) plus soft binary distress targets (`0.70` / `0.55`), evaluated on a leak-free 4-bucket taxonomy (`calm_cooperative`, `angry`, `fear_stressed`, `sad_distressed`) alongside calibrated binary distress AUROC/PR-AUC.

### 2.2 Disjoint Codecs & `AMR-NB` CELP Feature Distortion Audit
Training uses `3`-view EN / `2`-view HI `8 kHz` `300–3,400 Hz` bandpass + `G.711 μ-law` / clean PSTN / `AMR-NB 12.2k` + pink/white noise (`6–40 dB` SNR) and partial-window crops; evaluation uses **unseen** `G.711 A-law` (`8–36 dB`) plus `Gyan.FFmpeg` `libopencore_amrnb` `4.75k` CELP + modulated babble noise (`10 dB`). On 60 held-out clips (`eval/codec_audit_results.json`), **HNR** (`ρ = 0.864`), **F0** (`ρ = 0.749`), and **Shimmer** (`ρ = 0.699`) survive `AMR-NB 4.75k`, while **Loudness** shifts by **`1.54 σ`** (mandating codec-matched priors) and **Jitter** drops to `ρ = 0.282`.

---

## 3. EQlizer v3.3 Ensemble Architecture & Training Pipeline

### 3.1 CPU Kill-Gate (`#D-05`) & Offline `WavLM L2..L6` Distillation
On CPU (`4 threads`, `2.5 s` windows, ONNX FP32), real pretrained **`microsoft/wavlm-base` (L0–L6)** measured **`1,867.3 ms p95`** and **`ntu-spml/distilhubert`** measured **`790.6 ms p95`**, failing the `500 ms` SLA. Instead of running SSL models at inference, EQlizer v3.3 extracts offline `WavLM-Base` `L2..L6` pooled embeddings once on GPU (`5.12 min` teacher training → `EN UAR 0.5116`, `Arousal CCC 0.6025`, `Valence CCC 0.5673`, `HI UAR4 0.5031`) and distills its `cls` (KL `T=2.0`), `av` (`smooth_l1`), and binary distress posteriors into two fast native 8 kHz CPU models (zero runtime WavLM dependency):
- **Primary Branch — `DualBranchAcousticNet` (`models/dual_branch_fp32.onnx`, `1.74 MiB`):** Residual Gated `eGeMAPS 93-d` + **`3`-channel `[Log-Mel, Δ, ΔΔ]` SE-ResNet + BiGRU + 4-head Attentive Stats Pool**, emitting `av` `[1, 2]`, 5-class `probs` `[1, 5]`, and Platt-calibrated `p_distress_bin` `[1, 1]`.
- **Complementary Branch — `Tier-0 v3` (`models/tier0_egemaps_fp32.onnx`, `467 KiB`):** Residual Gated `93-d eGeMAPS` MLP emitting `av`, `probs`, and `p_distress_bin`.
- **Val-Calibrated Runtime Ensemble (`OnnxEnsemblePredictor`, `+0.14 ms` p50 / `+0.18 ms` p95 ONNX overhead):** Runs both sessions on shared features using strictly `val`-fitted weights from `models/ensemble_calibration.json` (`w_av = 0.50`, `w_cls = 0.80`, scalar temperature `temp_ens = 0.7449` reducing `val` ECE `0.1006 → 0.0329`, unified `prior_alpha = 0.65` on EN-balanced `prior_train` for discrete classification & UI labels while preserving raw temperature-calibrated `probs` for `SafetyGate` and ECE, and `w_dis = 0.40` binary distress blend).

### 3.2 Normalisation, Group-DRO Checkpointing & Delayed Masked GRL
- **Prior-Clamped Dual-Stream Normalisation (`runtime/normaliser.py`):** Inverse-speaker-weighted `priors_egemaps_8k.npz` clamps speaker EWMA baselines inside `±1.0 σ_pop` around codec-matched priors (`88 + 5 = 93-d`), preserving sustained `>= +2.00 σ` crying while keeping pathology channels strictly global.
- **Group-DRO Balancing & Dual Masked GRL:** Subgroup inverse-sqrt balancing across `(gender, age_band)` (`1.20×` HI transfer boost) + delayed gradient-reversal heads separately on `CREMA-D` (12 EN sentences) and `IITKGP-SEHSC` (15 HI sentences).
- **Train/Serve Parity (`tests/test_train_serve_parity.py`):** `< 1e-4` PyTorch-vs-ONNX parity across `Tier-0`, `Tier-1`, and `Dual-Branch` (`3`-ch Log-Mel + `p_distress_bin`) and `100%` identical 60 s `SafetyGate` traces.

---

## 4. `SafetyGate`, Compliance & Verification Proofs

Model scores **never** select actions. `SafetyGate` (`runtime/policy_engine.py`, **zero `reset()`/`unlatch()` methods**) enforces:
1. **Granular DPDP Consent & RBI Calling Windows:** Separates `affect_analysis` consent (`NO_INFERENCE_HUMAN_QUEUE`), flushes RAM ring buffers on live mid-call consent withdrawal while preserving latched urgency/CRM state, and enforces `08:00–19:00 IST` (`general_recovery`, RBI RBC 2025) and `09:00–18:00 IST` (`microfinance_loan`, RBI MFI MD 2022).
2. **Irreversible Distress Latch & DPD-Aware CRM Staging:** Evaluates acute distress (`k=5/7 >= 0.40`, `2-of-2 >= 0.85`, or A/V quadrant with `p_distress_bin >= 0.40`) **before** uncertainty abstention, persisting append-only SQLite WAL cross-call locks (`locked_accounts`) strictly for `R-DISTRESS` with DPD-aware CRM actions (`DPD < 80`, `DPD 80–90`, `DPD > 90`) and `legal_hold`-guarded `/erase` & `erase_borrower`.
3. **Call-Scoped Uncertainty & `M=25` Supervisor Escalation:** Softens `1..7` ambiguous/low-SNR windows before failing closed in-call (`R-PERSISTENT-UNCERTAINTY`, `TIER2_LOW_SNR_QA`, no borrower lock) and escalates sustained `angry`/`stressed` after `M = 25` voiced windows without arousal drop (`TIER1_SUPERVISOR_ESCALATION`).
4. **Verification Suite:** **`58/58` pytest tests PASS** (including `10,000` adversarial post-latch sequences, Hypothesis invariants, AST zero-ASR import check, raw-PCM-to-ONNX parity, `--cached` replay, IVR consent manifest gating, and runtime lock→resolve→re-lock CRM tests) and **`93/93` (`100.0%`) AST mutants killed** (`tests/mutate_gate.py`).

---

## 5. Results Summary Table (`eval/reproduce_all.py` on Held-Out `CREMA-D + IITKGP-SEHSC + RAVDESS`)

| # | Official Metric (`constraints.md` §5) | EQlizer v3.3 Value | Test Set Used | Baseline Value |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | **Ensemble `0.6427`** (DB: `0.6241`, T0: `0.6050`) | Held-out `CREMA-D + IITKGP-SEHSC + RAVDESS` (`n=1,937`, 22 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `0.5691` |
| 1b | **Valence CCC** | **Ensemble `0.5355`** (DB: `0.5239`, T0: `0.4757`) | Held-out `CREMA-D + IITKGP-SEHSC + RAVDESS` (`n=1,937`, 22 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `0.3274` |
| 2 | **Discrete 5-Class UAR & Binary Distress** | **Ensemble `0.5463`** (`CI [0.4579, 0.6151]`, **`ECE = 0.0368`**) / DB `0.4800`; **EN Bin Distress:** **`0.8117` AUROC / `0.4452` PR-AUC**; **HI 4-Cls (`n=720`):** **`0.4375`** (`G.711`, AUROC `0.7994`) / **`0.4521`** (`AMR-NB 4.75k+10dB`, **`0.8115` AUROC, `0.5143` PR-AUC**) | `CREMA-D + RAVDESS` (`n=1,217`) + `IITKGP-SEHSC` (`n=720` unseen `2M+2F`) | `eGeMAPS+LogReg`: `0.4819` |
| 3 | **Content-Invariance Ablation** | Matched-text UAR **`0.4850`** (`+0.2350` vs text); Reversed-speech Arousal $r =$ **`0.8649`** (HI: **`0.9472`** `G.711`, **`0.9270`** `AMR-NB`); 12-way lexical probe `0.5052 -> 0.2031` (`2.438x` chance, `71.6%` excess drop); 128-d `z` ablation: `0.4654 -> 0.3951` (`18.4%` excess drop) | Matched-text held-out clips (`n=192`, 14 spk) + HI `n=720` | Text-only: `0.2500` · Chance: `0.0833` |
| 4 | **PTP Commitment Credibility (Stretch)** | **not attempted** *(gated behind Core-Complete per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Call-Level FAR** | **`16.67%` recall @ `0.00%` FAR** (`0.00%` premature FP, `5.4s` median latch, `4.61%` abstention, **`+₹85,010` BFSI net value / 10k calls**, `100.0%` precision; `val`: `20.83% @ 0.00%`, `+₹97,500`) | Crossfaded held-out calls (`n=60`, `tau=0.40, tau_hi=0.85, k=5/7`) | Unweighted frame softmax (>80% FAR) |
| 6 | **Demographic Fairness Gaps ($\Delta_{\max}$ UAR)** | Overall Gender $\Delta =$ **`0.0404`** (Distress $\Delta = 0.1489$); Public EN Gender $\Delta =$ **`0.0548`** (Distress $\Delta = 0.1460$); **Hindi (`IITKGP-SEHSC` `2M+2F`) UAR $\Delta =$ `0.0396`** (Distress $\Delta = 0.1333$); Age (`18–30 / 31–50 / 50+`) $\Delta =$ `0.2542` (`50+` `n=1` spk, `ci_valid=false`) | `CREMA-D + IITKGP-SEHSC + RAVDESS` held-out speakers (22 speakers, speaker-cluster 95% CIs) | Reported transparently per subgroup |
| 7 | **Streaming CPU Latency (`1 Hz` vs `<500 ms` SLA)** | **`p50 = 83.9 ms`, `p95 = 95.6 ms`**, `max = 121.5 ms` (`0.1522` core-s/call-s $\approx$ **294 concurrent calls / 64-core CPU**) | 295 continuous 1 Hz 8 kHz chunks on `AMD Ryzen 7 7735HS with Radeon Graphics` CPU | Real `WavLM-Base` L0–L6 FP32: `1,867.3 ms p95` (killed) |

---

## 6. Error Analysis & Honest Limitations

1. **Why Hindi `fear_stressed` Reads `0.0000` (`eval/iitkgp_hindi_benchmark.json`):** Because `IITKGP-SEHSC` `fear` clips are trained with the coarse merged loss `-log(p_stressed + p_distressed)` rather than RMS heuristics, the network can minimize the training loss cleanly by routing `fear` probability mass into `p_distressed`. That preserves zero-RMS integrity and drives **`0.5143` binary distress PR-AUC (`0.8115` AUROC)** under `AMR-NB 4.75k + 10 dB`, at the cost of `0.0000` discrete recall in the standalone `fear_stressed` bucket (`sad_distressed` reaches `0.6917` `G.711` / `0.8250` `AMR-NB`). Disjoint EN 5-class recall reaches `calm=0.7056, stressed=0.3806, angry=0.8009, resigned=0.4839, distressed=0.3604`.
2. **Age `50+` Fairness Gap (`0.2542`) Is Single-Speaker Limited:** In `eval/fairness_results.json`, the `50+` subgroup contains `n = 1` held-out speaker (`78` clips, `ci_valid = false`, `low_speaker_sample_warning = true`), making `uar_delta_max` statistically noisy until more `50+` speakers are added; meanwhile, the valid `31–50` cohort (`5` speakers, `371` clips) still lags `18–30` in binary distress recall (`0.0000` vs `0.1856`).
3. **`tau` as a Bank-Configurable Recall/FAR/ROI Knob:** At the conservative `val`-selected point (`tau = 0.40, tau_hi = 0.85, k = 5/7`), SafetyGate prioritizes zero wrongful 7-day freezes (`16.67%` recall @ `0.00%` FAR, `+₹85,010 / 10k` calls, well below the `#D-02` `80%` call-recall stretch target). Banks deploying soft shadow QA or human-agent prompts rather than automatic freezes can tune `tau` lower on the validation Recall/FAR/ROI Pareto frontier (`tau = 0.25–0.35`, raising `val` recall toward `37.5%–45.8%`) while keeping underlying distress ranking strength (`0.8117` EN / `0.8115` HI AUROC).
4. **Private Zero-Shot `local_audio/` Pending Re-Run with v3.3 Weights:** Because the `148`-clip consented Indian volunteer folder (`local_audio/`) is gitignored and absent from non-origin workstations, `eval/indian_eval_results.json` still reflects the prior `v3.2` checkpoint (`AMR-NB 4.75k` `0.2964` UAR / `0.50` contradiction accuracy). Final `local_audio/` re-evaluation of the `v3.3` ONNX artifacts (alongside blind 3-rater Krippendorff's $\alpha$ and uncut multi-turn calls) must be run on the consent-gated host machine holding `local_audio/`.
