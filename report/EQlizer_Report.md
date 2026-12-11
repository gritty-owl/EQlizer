# EQlizer: Voice-Only Affect Detection and Fail-Closed Distress Routing for Narrowband Indian Telephony

**Perfios × Techfest IIT Bombay 2026 · Theme 1 (Debt Collections) · Problem 1**  
*Offline CPU Runtime (`p95 = 130.5 ms` vs. `500 ms` SLA) · Zero-ASR Data Minimization Verified · DPDP-Aligned*

---

## 1. Problem Framing, Baseline & Business Impact

In Indian retail debt collections, outbound teams and AI voicebots handle 10,000+ calls/day where manual QA audits only **2–3%** of calls. Transcript sentiment cannot distinguish a calm promise (*"Main shukravaar tak payment kar dunga"*) from the exact same words spoken with vocal tremor, breathy sobbing, or extreme stress. Pushing a vulnerable borrower risks **RBI Integrated Ombudsman** complaints (illustrative cost: **₹15,000–₹25,000/complaint**) and violates **RBI Responsible Business Conduct (RBC) Directions, 2025** and **MD – Regulatory Framework for Microfinance Loans, 2022**.

**EQlizer** is a CPU-only, offline, zero-ASR acoustic perception and guardrail sidecar.  
- **Economic Buyer & Phased Wedge:** **CCO / Head of Collections QA** (Phase 1: 100% Post-Call Batch QA CLI on newly IVR-consented calls & agent-channel conduct; Phase 2: Outbound AI Voicebot Guardrail) $\to$ **Head of Collections** (Phase 3: Human-Agent Copilot).
- **Unit Economics (per 10,000 Consented Calls — Measured Held-Out vs. Target Production):** Because missed-distress Ombudsman escalation (`₹20,000`) is **416×** costlier than a 4-minute human review (`4 × ₹12 = ₹48`), prevalence-weighted operating-point selection (`1.5%` distress prevalence = `150` calls, `r_prevent = 10%` base case, `₹35,000` QA savings) yields positive net value even at the **current measured held-out operating point** (`36.67%` recall @ `16.67%` FAR from `eval/operating_point_sweep.json`) and scales substantially as Indian-domain fine-tuning reaches production targets:

| Operating Point (`r_prevent = 10%`, `1.5%` prevalence) | True Catches / False Handoffs | Alert Precision | Escalation + QA Savings | Review Cost (`× ₹48`) | Break-Even $r_{\text{prevent}}$ | Net Value / 10k Calls |
|---|---:|---:|---:|---:|---:|---:|
| **Measured Held-Out** (`36.67%` rec @ `16.67%` FAR) | `55` / `1,642` | `3.24%` | `₹1,10,010 + ₹35,000` | `−₹78,816` | `7.16%` (`₹1,433`) | **`+₹66,194`** |
| **Target Production** (`80.0%` rec @ `8.0%` FAR, illustrative) | `120` / `788` | `13.22%` | `₹2,40,000 + ₹35,000` | `−₹37,824` | `1.6%` (`₹315`) | **`+₹2,37,176`** |

---

## 2. Data, Label Mapping & Telephony Realism

### 2.1 Corpora, Speaker-Independent Splits & `#D-01` / `#D-07` Mapping
We combine **CREMA-D** (`7,442` clips, `91` speakers, `12` EN sentences), **RAVDESS** (`1,440` speech clips, `24` speakers, `2` EN sentences), and a curated speaker-disjoint, gender-balanced subset of **IITKGP-SEHSC** (Hindi, `10` speakers `5M + 5F`, `15` fixed Hindi sentences: `4` train speakers `2F+2M` across sessions `1..4` = `1,344` clips; `6` unseen test speakers `3F+3M` session `1` = `504` clips; opaque `IITKGP_01..10` IDs) into a strictly speaker-disjoint split (`9,691` mapped clips across `125` speakers: `6,750` train / `1,220` val / `1,721` test). Meanwhile, the `148`-clip consented Indian debt-collection benchmark (`local_audio/`, `7` speakers `6M + 1F`, EN + HI) remains **100% excluded from training** for pure zero-shot evaluation and is also evaluated jointly with the `6` unseen `IITKGP-SEHSC` test speakers (`652` clips across **`13` unseen Indian speakers: `9M + 4F`**).

Per `constraints.md` §2.1, we merge `cooperative` into `calm_cooperative` and drop `evasive` from the emotion classifier (inferring "evasion" from pauses penalises elderly, non-native, or poor-2G callers; instead, high VAD pause ratio emits a non-punitive *"Line/answer unclear — rephrase simply"* hint). Because `CREMA-D` filename tags only include intensity (`LO/MD/HI`) on sentence `IEO` (`22%` of clips), we parse **`processedResults/summaryTable.csv`** (`VoiceVote` + crowd-sourced continuous `VoiceLevel` `[0, 100]` across all `7,442` clips) + `RAVDESS` intensity + per-speaker RMS intensity ranks on `IITKGP-SEHSC` (`#D-07`, excluding `surprise`/`sarcastic`):
- `calm_cooperative`: `Neutral`, `Calm`, or `Happy (VoiceLevel < 65 / lower intensity)`
- `stressed` *(constructed proxy)*: `Fearful (VoiceLevel < 60 / lower intensity)` or `Angry/Disgust (< 45)`
- `angry`: `Angry/Disgust (VoiceLevel >= 45)`
- `resigned` *(constructed proxy)*: `Sad (VoiceLevel < 50 / lower RMS quartile)`
- `distressed`: `Sad (VoiceLevel >= 50 / upper RMS)` or `Fearful (VoiceLevel >= 60 / upper RMS)`

Continuous `(Arousal, Valence)` proxy training targets scale Russell Circumplex anchors by `VoiceLevel / 100.0` (labelled proxy supervision per `constraints.md` §3.4 & §6).

### 2.2 Disjoint Codecs & `AMR-NB` CELP Feature Distortion Audit
Train audio uses `8 kHz` `300–3,400 Hz` bandpass + `G.711 μ-law` / `AMR-NB 12.2k` (`12–22 dB` noise); evaluation uses **unseen** `G.711 A-law` + harsher noise (`8–16 dB`), plus `Gyan.FFmpeg` `libopencore_amrnb` (`12.2k` & `4.75k` CELP) + modulated babble + `3%` burst packet loss. On 60 held-out clips (`eval/codec_audit_results.json`):
- **HNR** (`ρ = 0.864`), **F0** (`ρ = 0.749`), and **Shimmer** (`ρ = 0.699`) survive `AMR-NB 4.75k`, while **Loudness** shifts by **`1.54 σ`** (proving codec-matched priors are mandatory) and **Jitter** drops to `ρ = 0.282` on `G.711 A-law` (never gate distress on jitter alone).

---

## 3. Architecture & Hardware Kill-Gate Decisions

### 3.1 Real-CPU Neural SSL Kill-Gate (`#D-05`)
On our target `i5-13450HX` CPU (`4 threads`, `2.5 s` windows, ONNX FP32), real pretrained **`microsoft/wavlm-base` (L0–L6)** measured **`1,867.3 ms p95`** and **`ntu-spml/distilhubert`** measured **`790.6 ms p95`**—both violating the `500 ms` SLA. We locked **Tier-0** (`openSMILE eGeMAPSv02` 93-d Prior-Clamped Dual-Stream MLP + Dual Masked GRL) as the primary engine (`130.5 ms p95` full end-to-end) and trained a **native 8 kHz Log-Mel DS-CNN Dual-Branch** (`4.06 ms p95` ONNX+LogMel, continuous-Hz `n_fft=512` Mel filterbank with zero dead bins) that outperforms both Tier-0 and `eGeMAPS+LogReg` on held-out 5-class UAR (`0.4694`, ECE `0.0464`) and zero-shot `local_audio` UAR (`0.4277`).

### 3.2 Prior-Clamped Dual-Stream Normalisation, Gender-Fairness Training & Dual Masked GRL
- **Speaker-Equalized Prior-Clamped Normalisation (`runtime/normaliser.py`):** Global priors (`priors_egemaps_8k.npz`) are computed with inverse clips-per-speaker weighting so `4` `IITKGP-SEHSC` speakers do not skew priors over `79` EN speakers. Anatomical EWMA baselines (`F0`, `loudness`, `F1–F3`) are **clamped inside a `±1.0 σ_pop` trust tube** around codec-matched training priors and concatenated with raw global z-scores (`88 + 5 = 93-d`). On continuous `+3.0 σ` crying from `t = 0..300 s`, unbounded EWMA decays to `0.00 σ`, whereas prior-clamped holds **`>= +2.00 σ`** indefinitely. Pathology channels (`jitter=30, shimmer=32, HNR=34`) remain strictly global.
- **Gender-Balanced Distress Weighting & Worst-Group Checkpointing (`#D-07`):** Male distress samples (`× 1.45`) and Hindi samples (`× 1.35`) are weighted inside `focal_ce_loss` with worst-group gender distress checkpoint selection, slashing the public gender distress-recall gap from **`24.43 pp`** down to **`8.06 pp`** overall (`9.22 pp` on English `CREMA-D + RAVDESS`, `9.80 pp` on balanced `3M+3F` Hindi `IITKGP-SEHSC`, and `4.14 pp` on combined Indian `9M+4F`).
- **Dual Per-Corpus Masked GRL (`train/train_fusion.py`):** Attached separately to `CREMA-D`’s 12 EN fixed sentences and `IITKGP-SEHSC`’s 15 HI fixed sentences (`-λ` backward reversal) so the 128-d bottleneck cannot cheat via lexical or corpus identity, then dropped before ONNX FP32 export.
- **Train/Serve Parity (`tests/test_train_serve_parity.py`):** Shared `prepare_2_5s_window()` guarantees `< 1e-4` PyTorch-vs-ONNX deviation and `100%` identical 60 s `SafetyGate` traces.

---

## 4. `SafetyGate` v3.1, Responsible Design & DPDP Alignment

Model scores **never** select actions. `SafetyGate` (`runtime/policy_engine.py`, **zero `reset()`/`unlatch()` methods**) enforces:
1. **Granular Consent & Loan-Type Windows:** Separates `affect_analysis` consent (`NO_INFERENCE_HUMAN_QUEUE`) from call recording, with a live mid-call `[Withdraw Voice Consent]` kill-switch zeroing the RAM ring buffer and preserving latched urgency/CRM routing context. Enforces `08:00–19:00 IST` (`general_recovery`, RBI RBC 2025) and `09:00–18:00 IST` (`microfinance_loan`, RBI MFI MD 2022).
2. **Irreversible Distress Latch, Decoupled Queues & Append-Only Cross-Call Lock:** Evaluates acute distress (`k-of-n >= τ`, `2-of-2 >= τ_hi`, or quadrant w/ `p_distressed >= 0.30`) **before** uncertainty abstention (emitting cautious `R-DISTRESS-CANDIDATE` rather than `continue` on pre-latch hits). **Only `R-DISTRESS`** writes an append-only, TTL-bounded cross-call lock to SQLite WAL `locked_accounts` (`TIER1_URGENT_DISTRESS`, supporting clean re-locking after supervisor resolution), with RBI IRACP DPD-aware CRM staging (`DPD < 80` 7d cool-off, `DPD 80–90` 24h specialist callback, `DPD > 90` post-NPA review). Corrupt/NaN telemetry fails closed **in-call** (`R-CORRUPT-STATE` → `TIER2_TECH_FALLBACK`, no borrower lock).
3. **Call-Scoped Uncertainty & `M=25` Supervisor Escalation:** Low SNR (`< 5 dB` via zero-pad-safe minimum-statistics VAD tracker) or high entropy emits `slow down and empathise` (`R-UNCERTAIN-AUDIO`) for `1..7` windows and latches **in-call only** at window `8` (`R-PERSISTENT-UNCERTAINTY`, `TIER2_LOW_SNR_QA`). Sustained `angry/stressed` tracks `M = 25` voiced windows for arousal reduction (`>= 0.10`) before escalating **in-call** to `TIER1_SUPERVISOR_ESCALATION` (warm transfer without automatic 7-day collection freezes).
4. **Code-Level Proofs, Zero-ASR Data Minimization & RBI FREE-AI Alignment:** `55/55` pytest checks PASS (`10,000` adversarial post-latch sequences + Hypothesis + AST zero-ASR import check + end-to-end raw-PCM Tier-0 & Dual-Branch parity + IVR consent manifest gating + `--cached` replay + `IITKGP-SEHSC` split balance) and **`89 / 89` (`100.0%`) AST mutants killed** (`tests/mutate_gate.py`). Zero-ASR enforces **data minimization** (zero lexical/transcript capture or storage), while acknowledging that paralinguistic affect inference still triggers **DPDP Act 2023 / Rules 2025** consent, purpose-limitation, and erasure duties—addressed via itemised EN/HI IVR consent, RAM-flushing live withdrawal, stereo `agent_conduct_only` channel isolation, `legal_hold`-aware `/erase` + `erase_borrower`, and **RBI FREE-AI (Aug 2025)** governance.

---

## 5. Results Summary Table (`make reproduce` on Held-Out `CREMA-D + RAVDESS + IITKGP-SEHSC` & Indian Set)

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Test Set Used | Baseline Value |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | **`0.5616`** (Dual-Branch: `0.5535`; `RAVDESS`: `0.7520`) | `CREMA-D + RAVDESS + IITKGP-SEHSC` (`n=1,721`, 24 unseen speakers, 8 kHz `G.711 A-law`) | `eGeMAPS+Ridge`: `0.5272` (`+0.034`) |
| 1b | **Valence CCC** | **`0.4077`** (Dual-Branch: **`0.4748`**) | `CREMA-D + RAVDESS + IITKGP-SEHSC` (`n=1,721`, 24 unseen speakers, 8 kHz `G.711 A-law`) | `eGeMAPS+Ridge`: `0.3452` (`+0.063` / `+0.130`) |
| 2 | **Discrete 5-Class UAR** | **`0.4624`** Tier-0 (CI `[0.411, 0.503]`) / **`0.4694`** Dual-Branch (ECE `0.0464`); **Combined Indian (`n=652`, 13 unseen spk `9M+4F`):** **`0.3706`** (`G.711`, DB `0.3877`, zero-shot `local_audio` DB **`0.4277`**) / **`0.3733`** (`AMR-NB 4.75k + 10 dB`, DB `0.3871`, `IITKGP 3M+3F` **`0.4029`**) | `CREMA-D + RAVDESS + IITKGP-SEHSC` (`n=1,721`) + Combined Indian (`n=652`: `148` zero-shot `local_audio` + `504` unseen `IITKGP-SEHSC`) | `eGeMAPS+LogReg`: `0.4650` (public) |
| 3 | **Content-Invariance Ablation** | `CREMA-D` matched-text UAR **`0.3328`** (`+0.0828` vs text), Arousal $r = 0.9262$, 12-way lexical probe `0.4896 -> 0.2031` (**`70.51%`** output excess drop); 128-d `z` controlled ablation: No-GRL `0.4624` -> GRL **`0.4049`** (**`15.18%`** excess drop, UAR `0.4221 -> 0.4223`); Combined Indian Arousal $r = 0.9073$ (`G.711`) / `0.8894` (`AMR-NB`), `AMR-NB` contradiction distress recall **`100.0%`** | `CREMA-D` (`n=192`, 14 spk) + Combined Indian (`n=652`, 13 spk) | Text-only: `0.2500` · Chance: `0.0833` / `0.2000` |
| 4 | **PTP Commitment Credibility (Stretch)** | **not attempted** *(gated per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Call-Level FAR** | **`36.67%` recall @ `16.67%` FAR** (`7.68 s` median post-onset latch; `10.29%` abstention; val-tuned `tau=0.45, tau_hi=0.75, k=3, n=5`) | Crossfaded held-out calls (`n=60`, 24 unseen EN+HI speakers, sample-accurate onset) | Unweighted frame softmax (>80% FAR) |
| 6 | **Demographic Fairness Gaps ($\Delta_{\max}$)** | **Overall Gender (`11F + 13M`):** UAR $\Delta =$ **`0.0223`**, Distress Recall $\Delta =$ **`0.0806`** (`50.0%` F vs `41.9%` M); **Public EN Gender:** Distress $\Delta =$ **`0.0922`** (down from `0.2443`!); **Hindi `IITKGP` (`3F + 3M`):** UAR $\Delta =$ **`0.0271`**, Distress $\Delta =$ **`0.0980`** (`ci_valid=true`); **Combined Indian (`9M + 4F`):** UAR $\Delta =$ **`0.0267`** (`G.711`), Distress $\Delta =$ **`0.0414`** (`low_speaker_sample_warning=false`); **Age:** UAR $\Delta =$ `0.0599` (`50+` `n=1` spk, `ci_valid=false`) | Speaker-cluster bootstrap 95% CIs (`eval/fairness_results.json`, `eval/indian_eval_results.json`) | Prior baseline Gender Distress $\Delta = 0.2443$; prior Indian `n=1` F |
| 7 | **Streaming CPU Latency (`1 Hz`)** | **`p50 = 108.3 ms`, `p95 = 130.5 ms`**, `max = 166.4 ms` (`0.098` core-s/call-s $\approx$ **458 concurrent calls / 64-core CPU**) | 295 continuous 1 Hz chunks (`i5-13450HX`) | `WavLM-Base` L0–L6 FP32: `1,867.3 ms` (killed) |

---

## 6. Top-5 Engineering Failure Register & Next Steps

1. **Constructed Proxy Classes (`stressed`, `resigned`) & `#D-02` UAR Floor Gap:** Absent in public corpora; mapped via `CREMA-D` `summaryTable.csv` `VoiceLevel` and `IITKGP-SEHSC` per-speaker RMS ranks (`#D-01`, `#D-07`). Dual-Branch (`0.4694`) now exceeds `eGeMAPS+LogReg` (`0.4650`), though both remain below the `#D-02` `0.55` floor and `resigned` recall on Indian clips remains low (`4.7%–16.7%`) — requiring native collections-domain fine-tuning.
2. **Remaining Subgroup & Annotation Gaps (Gender Distress Gap & `n=1` Indian Female Now Resolved):** Curated `IITKGP-SEHSC` (`5M + 5F`) + gender-fairness training cut the overall gender distress-recall gap from **`24.43 pp` to `8.06 pp`** (`9.22 pp` on English, `4.14 pp` on combined Indian `9M + 4F`) and raised unseen female Indian speakers from `n = 1` to **`n = 4`** (`low_speaker_sample_warning: false`). Remaining gaps: age `50+` still has `n = 1` speaker (`ci_valid = false`), `local_audio/` standalone still has `n = 1` woman (`SPK_07`), and blind 3-rater Krippendorff's $\alpha$ annotation + uncut multi-turn Indian calls remain pending via `eval/annotate_cli.py` and `data/ingest_indian.py`.
3. **Call-Level Recall/FAR Trade-Off (`36.67% @ 16.67% FAR`):** While prevalence-weighted tuning and `IITKGP-SEHSC` training lifted call-level recall from `30.0%` to `36.67%` (net ROI `+₹66,194` / 10k calls), call-level distress recall remains below the `#D-02` `80%` target; a dedicated binary distress head calibrated on real multi-turn Indian recordings is the primary next ML milestone.
4. **`AMR-NB` CELP Distortion & Synthetic Crossfades:** Multi-codec (`AMR-NB 12.2k` + colored noise + gain jitter) + Hindi training holds `AMR-NB 4.75k + 10 dB` Indian UAR at `0.3733` (`0.4029` on balanced `IITKGP 3M+3F`, `100%` contradiction distress recall on `local_audio`), though spliced crossfaded calls still lack natural conversational cadence.
5. **Reproducibility & DPDP Privacy Boundary:** Raw volunteer audio (`local_audio/`) and actor names are never committed; `make reproduce` verifies full audio-to-ONNX on `CREMA-D` + `RAVDESS` + curated `IITKGP-SEHSC` (`IITKGP_01..10`), while `batch_qa.py` enforces stereo channel isolation in `agent_conduct_only` mode so unconsented mono borrower audio is never scored.

### 6.1 Mandatory Pre-Deployment Validation Checklist
1. **Blind 3-Rater Perceived Annotation & Krippendorff's $\alpha$ (`eval/annotate_cli.py`, `data/ingest_indian.py`):** Complete 3 independent blinded raters on a stratified 50–60 clip Indian subset (~15–20 min/rater) to separate model error from acted/elicited label ambiguity and validate human-grounded continuous `(Arousal, Valence)` CCC + 2-speaker affine calibration.
2. **Elderly (`50+`) & Domain-Specific Indian Female Coverage:** While `IITKGP-SEHSC` resolved the female Indian speaker floor (`n = 4` unseen Indian women across `eval/indian_eval_results.json`, `3F + 3M` balanced Hindi slice) and cut the gender distress gap to `< 10 pp` across every corpus, age `50+` still has `n = 1` speaker (`ci_valid = false`) and `local_audio/` debt-collection scripts should add `2+` elderly/female volunteers before pilot rollout.
3. **Uncut Multi-Turn Indian Role-Play Calls (`CALL_A` & `CALL_B` in `data/scripts_en_hi.md`):** Record and stream `6–10` uncut 60–90 s conversational calls through `StreamingSession` to validate real agent-turn silence stability, natural mild-irritation FAR, and `PriorClampedNormaliser` (`alpha = 0.04`) warmup during escalating distress.
