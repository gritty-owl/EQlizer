# EQlizer — Voice-Only Affect Detection, Fail-Closed Distress Guardrail & Hardened CRM Staging

**An offline, CPU-only, zero-ASR paralinguistic distress detector and fail-closed CRM compliance guardrail for narrowband (`8 kHz`) Indian debt-collection calls.**

*Perfios × Techfest IIT Bombay 2026 · Theme 1 (Debt Collections) · Problem 1: Paralinguistic State Detection from Voice, Not Transcript*

<p align="left">
  <a href="https://www.python.org/downloads/release/python-3110/"><img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11" /></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/Inference-ONNX%20Runtime%20CPU-005CED?logo=onnx&logoColor=white" alt="ONNX Runtime CPU" /></a>
  <a href="#tests--verification"><img src="https://img.shields.io/badge/AST%20Mutants%20Killed-211%2F211%20(100%25)-2EA44F" alt="AST Mutants Killed 211/211" /></a>
  <a href="#dpdp-act-2023-rbi-governance--ast-firewall"><img src="https://img.shields.io/badge/Zero--ASR-AST%20Verified-1F883D" alt="Zero-ASR AST Verified" /></a>
  <a href="#benchmarks-economics--honest-limits"><img src="https://img.shields.io/badge/CPU%20p95%20Latency-105.5%20ms%20(%3C500%20ms%20SLA)-0969DA" alt="CPU p95 Latency 105.5 ms" /></a>
  <a href="#dpdp-act-2023-rbi-governance--ast-firewall"><img src="https://img.shields.io/badge/Compliance-DPDP%20Act%202023%20%26%20RBI-8250DF" alt="DPDP Act 2023 & RBI Aligned" /></a>
  <a href="https://github.com/gritty-owl/EQlizer/contributors"><img src="https://img.shields.io/github/contributors/gritty-owl/EQlizer?color=orange" alt="GitHub Contributors" /></a>
  <a href="https://github.com/gritty-owl/EQlizer/stargazers"><img src="https://img.shields.io/github/stars/gritty-owl/EQlizer?style=social" alt="GitHub Stars" /></a>
</p>

> **Demo Video Walkthrough:** [**Watch the EQlizer End-to-End Demo Video**](https://youtu.be/YOUR_DEMO_VIDEO_ID) *(TODO: replace `YOUR_DEMO_VIDEO_ID` with the final recorded video URL; offline backup capture target per [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md): `report/demo_backup.mp4`)*

| Verification Dimension | Verified Benchmark / Marker | Proof Source |
|---|---|---|
| **1 Hz CPU End-to-End Latency** | **`p50 = 94.69 ms` / `p95 = 105.55 ms`** (`max = 130.24 ms`, `< 500 ms` SLA) incl. `SafetyGate` + SQLite WAL `sync=FULL`; **`107` concurrent calls / 64-core server** | [eval/latency_report.json](eval/latency_report.json) |
| **Zero-ASR Data Minimization** | **0 ASR / tokenizer / LLM / network imports** in `runtime/` + **0 transcript/audio columns** in SQLite WAL audit schema | [tests/test_no_asr.py](tests/test_no_asr.py) |
| **Safety Kernel Mutation Proof** | **`211 / 211` (`100.0%`) AST mutants killed** (`168/168` `SafetyGate` + `43/43` `CrmPolicy`) + `10,000` adversarial fuzz sequences | [tests/mutate_gate.py](tests/mutate_gate.py) |
| **50–60 s Realistic Unseen Calls (`Meta EARS`)** | Window AUROC **`0.7680`**, PR-AUC **`0.6660`**, Deployed Recall **`52.0%`** @ **`3.0%` full / `4.0%` exposure FAR** & **`0.0%` Anger FAR** | [eval/call_sim_v2_results.json](eval/call_sim_v2_results.json) |
| **Held-Out `call_sim` & BFSI ROI** | `n=30`: **`30.0%` recall @ `0.00%` FAR** (**`+₹87,840 / 10k`** invariant through `₹500` slippage + **`+₹35,000`** Phase 1 QA); `n=100`: **`38.0%` @ `2.0%` FAR** | [eval/call_sim_results.json](eval/call_sim_results.json), [eval/call_sim_results_100.json](eval/call_sim_results_100.json) |
| **Blind 3-Rater Indian Validation (`local_audio/`)** | All-148 binary distress AUROC **`0.9493`**; Held-out `SPK_03..07` (`n=104`) AUROC **`0.9557`**, PR-AUC **`0.8522`**, **`66.67%` @ `2.33%` clip FAR**; GT CCC `0.6839 / 0.6640` | [eval/indian_human_rater_report.json](eval/indian_human_rater_report.json) |

---

## Table of Contents

1. [Project Description](#project-description)
2. [Component Architecture & Module Map](#component-architecture--module-map)
3. [How to Install and Run the Project](#how-to-install-and-run-the-project)
4. [How to Use the Project](#how-to-use-the-project)
5. [Tests & Verification](#tests--verification)
6. [Benchmarks, Economics & Honest Limits](#benchmarks-economics--honest-limits)
7. [DPDP Act 2023, RBI Governance & AST Firewall](#dpdp-act-2023-rbi-governance--ast-firewall)
8. [How to Contribute](#how-to-contribute)
9. [Credits & Acknowledgements](#credits--acknowledgements)
10. [License](#license)

---

## Project Description

### What EQlizer Does

Indian outbound debt-collections teams place `10,000+` calls/day while manual QA reviews only **2–3%** of calls. Transcript sentiment fails when words contradict vocal tone (*"Main shukravaar tak payment kar dunga"* spoken calmly vs. under vocal tremor or breathy sobbing). Pushing an acutely distressed borrower creates **RBI Integrated Ombudsman** risk (illustrative **₹15,000–₹25,000/complaint**, modeled at `₹20,000`) and breaches **RBI Responsible Business Conduct (RBC) Directions, 2025** and the **Master Direction – Regulatory Framework for Microfinance Loans, 2022**.

EQlizer runs **100% locally on CPU** at `1 Hz` (`8 kHz` narrowband telephony audio) and separates two distinct BFSI deployment phases (`1.5%` distress prevalence = `150` distress / `9,850` non-distress calls per `10k`, `r_prevent = 10%` → `₹1,952` net per true catch after `₹48` review):

1. **Phase 1 — Standalone Post-Call Batch QA (`+₹35,000 / 10k` calls):** Replaces 2–3% random human sampling with 100% IVR-consented acoustic QA flagging ([runtime/batch_qa.py](runtime/batch_qa.py)) plus strictly isolated stereo channel-1 agent-conduct scoring.
2. **Phase 2/3 — Soft Bot Suppression & Human-Confirmed Copilot (`0–3%` Ultra-Low FAR):** Rather than blindly issuing automatic 7-day freezes (which produce negative ROI under false-freeze slippage), EQlizer latches a one-shot **`24 h` `SOFT_BOT_SUPPRESSION`** lock and stages an immutable `StagedCrmSpec` for **1-click agent confirmation** across configurable DPD bands. At the deployed operating point (`tau=0.55, k=5/7, rho=0.28`), held-out `n=30` achieves **`30.00%` recall @ `0.00%` FAR** (**`+₹87,840 / 10k` ROI invariant through `₹500` slippage**, `+₹1,22,840 / 10k` combined with Phase 1 QA), while `n=100` reaches **`38.0%` @ `2.0%` FAR** and external 50–60 s `Meta EARS` (`n=200`) reaches **`52.0%` @ `3.0%` full / `4.0%` exposure FAR** with **`0.0%` anger FAR**.

### Why We Used These Technologies

| Technology / Design Choice | Why Chosen Over Alternatives |
|---|---|
| **`ONNX Runtime FP32` Parallel CPU Ensemble** | Full `WavLM-Base` (`1,867.3 ms p95`) and `DistilHuBERT` (`790.6 ms p95`) violated our `< 500 ms` CPU SLA. Running a contiguous 6-layer PSTN SSL specialist (`4T` thread pool) in parallel with `openSMILE` + `8 kHz Dual-Branch CNN-BiGRU` (`1T`) + `< 1 ms` `HistGBDT` keeps end-to-end latency at **`94.69 ms p50 / 105.55 ms p95`** with zero PyTorch/ASR runtime dependencies. |
| **3-Channel `pcen_v2_8k` + Codec-Sanitized `93-d` `eGeMAPSv02`** | Replacing destructive utterance CMVN with `[Global Log-Mel, Causal IIR PCEN, PCEN Delta]` preserves spectral tilt, while `build_egemaps_sanitizer_matrix()` strips `1.54σ`-drifting AMR-NB loudness channels, low-survival jitter (`ρ=0.28`), and raw anatomical shortcuts that leak gender/age. |
| **Poisson Duration-Scaled `k=5/7` Gate + Gated EB Baseline** | `CUSUM` false-accumulated `41.0%` FAR over 50–60 s calls (`#D-16`). Pairing `k=5/7` persistence (`tau=0.55`) with a Gated Empirical-Bayes causal baseline (`rho=0.28`, updated only on calm voiced windows `p_raw < 0.25`) cut `Meta EARS` anger FAR from `20.0% → 0.0%` without attenuating `t=0` distressed callers. |
| **SQLite WAL `sync=FULL` + Standalone Outbox Relay** | Ensures crash-safe one-shot locks, `Idempotency-Key` + SHA-256 `request_hash` enforcement, `LockStateConflictError` guards, and decoupled downstream HTTP delivery (`CircuitBreaker` + lease claims + exponential backoff) without blocking the 1 Hz audio thread. |
| **Zero-CDN Stdlib Web Cockpit + Streamlit UI** | Guarantees offline hackathon/bank-laptop reliability (`demo/web_server.py` uses Python stdlib `ThreadingHTTPServer` + pure HTML/CSS/JS with zero external network calls, alongside a classic `streamlit` dashboard). |
| **Python `3.11` + `pandas==2.2.3` Pin** | Verified across `opensmile==2.6.0`, `onnxruntime`, and Windows Smart App Control (`pandas 3.x` unsigned `.pyd` wheels triggered Windows blocks, `#D-04`). |

### Key Challenges Solved

- **Breathy Sobbing vs. Low-SNR Noise (`SobbingSafeVADTracker`):** Naive frame-energy VADs misclassify breathy crying as background noise and trigger uncertainty abstention. We fixed `bg_mask` using a symmetric log-ratio sigmoid that updates `_noise_rms` strictly on pure non-speech frames (`speech_prob < 0.05`) with downward recovery, and evaluated acute distress before uncertainty inside `SafetyGate`.
- **AMR-NB 4.75k Distortion & `openSMILE` `int16` Wrap-Around:** Harsh `AMR-NB 4.75k` shifted loudness `1.54σ` (`eval/codec_audit_results.json`), and loud peaks `+1.0` wrapped `opensmile==2.6.0` two's-complement `int16` samples. Tight clipping (`[-0.9999, 0.9999]`), codec-matched priors, and PSTN codec hardening cut Hindi `AMR-NB` `neutral -> distressed` drift from `20.83% → 14.17%`.
- **Cross-Lingual Indian `stressed` / `resigned` Prior Compression (`#D-17`):** Western class priors compressed raw Indian `p_stressed` / `p_resigned` below `0.45`. We added zero-retraining 2-window Russell Circumplex fallbacks (`R-HARDSHIP` / `R-ELEVATED`) inside `SafetyGate` plus a leak-free 2-speaker post-hoc adapter (`SPK_01..02` → `SPK_03..07`: UAR `0.4569 → 0.5408`, `stressed 47.4%`, `resigned 55.6%`).
- **Pass-1 → Pass-2 Blind Annotator Valence Clarification (`#D-11`):** Pass-1 audio-only audits revealed raters conflating Valence `+0.8` with intensity on `angry` clips (`α=0.4777`). Relabeling anchors and adding an inline sign-mismatch guard lifted Pass-2 Valence `α` to `0.6892` (`Binary Distressed α = 0.8409`, `8/8` contradiction unanimity).

### Future Features & Roadmap

- **Multi-Speaker Indian Acoustic Training:** Expand Indian female and `50+` age coverage (`IITKGP` currently `4` test speakers; `local_audio` `SPK_07` `n=1` female) to lift raw zero-shot 5-class recall without 2-speaker post-hoc calibration.
- **Commercial-Clean Backbone Swap (`#D-16`):** Replace `CC-BY-NC-SA-4.0` `audEERING` SSL / `CC-BY-NC-4.0` `Meta EARS` and non-commercial `openSMILE` with an Apache-2.0/MIT speech encoder + commercial-clean DSP (`require_commercial_license=True` already enforces this boundary at load time).
- **Live Telephony & Production CRM Integration:** Connect live SIP/RTP media trunking and bank-side NBFC CRM webhook endpoints (`outbox_relay/worker.py` already ships the tested `HttpWebhookTransport`), plus field A/B threshold calibration and Stretch Goal #1 (PTP commitment credibility, currently gated behind Core-Complete per `DECISIONS.md`).

---

## Component Architecture & Module Map

![EQlizer Zero-ASR Perception, Lean SafetyGate Kernel & Hardened CRM Staging Architecture](report/figs/crm_architecture_flow.png)

```mermaid
flowchart LR
    subgraph Audio["1. Narrowband Telephony Input (8 kHz)"]
        IN["Mic / WAV / RTP Chunk (1 s @ 8 kHz)"] --> DSP["Sanitize Headroom + Causal 300-3400 Hz Bandpass"]
        DSP --> RB["RingBuffer8k (2.5 s = 20,000 samples)"]
        RB --> VAD["SobbingSafeVADTracker (Pure-BG Noise Floor + SNR)"]
    end

    subgraph Perception["2. Parallel CPU Zero-ASR Ensemble (94.7 ms p50 / 105.5 ms p95)"]
        RB -->|"2.5 s @ 8 kHz"| MEL["3-ch pcen_v2_8k (Log-Mel + Causal PCEN + Delta)"]
        RB -->|"2.5 s @ 8 kHz"| OS["openSMILE eGeMAPSv02 (88-d)"]
        OS --> NORM["PriorClampedNormaliser (93-d) + Sanitizer"]
        MEL --> DB["Dual-Branch CNN-BiGRU ONNX (1T)"]
        NORM --> DB
        NORM --> GBDT["HistGBDT 5-Class ONNX (w=0.35)"]
        RB -->|"Trailing 2.0 s @ 16 kHz"| SSL["6-Layer PSTN SSL ONNX (4T ThreadPool)"]
        DB --> BLEND["Calibrated Fusion + Gated EB Causal Baseline (rho=0.28) + Speech EMA"]
        GBDT --> BLEND
        SSL --> BLEND
    end

    subgraph Guardrail["3. Deterministic Safety & Policy Kernel"]
        BLEND -->|"WindowObservation"| SG["SafetyGate (No reset/unlatch · 168/168 Mutants Killed)"]
        CTX["GateContext (Consent, IST Hour, Loan Type, DPD)"] --> SG
        SG -->|"trigger_reason, ctx"| CRM["crm_policy.py (DPD Band Resolver · 43/43 Mutants Killed)"]
        CRM -->|"Immutable StagedCrmSpec"| DISP["ActionDispatcher (1-Click Confirm + Drift & SHA-256 Guard)"]
    end

    subgraph Persistence["4. Persistence & Transactional Outbox"]
        SG -->|"1 Hz Audit + One-Shot Soft Lock"| DB3["SQLite WAL Audit Store (PRAGMA synchronous=FULL)"]
        DISP -->|"CONFIRMED_LOCAL + Legal Hold"| DB3
        DB3 -->|"Lease Claim + Circuit Breaker"| RELAY["outbox_relay/worker.py (HttpWebhookTransport)"]
        RELAY -->|"Idempotency-Key + X-Request-Hash"| EXT["Downstream NBFC CRM / Webhook"]
    end
```

| Layer | Directory | Core Responsibility |
|---|---|---|
| **Offline CPU Runtime** | [runtime/](runtime/) | `8 kHz` DSP, `openSMILE` eGeMAPS extraction, prior-clamped speaker normaliser, ONNX ensemble inference, Gated EB causal baseline, deterministic `SafetyGate`, NBFC CRM policy resolver, SQLite WAL audit store, and Batch QA CLI. Zero `torch`/`transformers`/ASR/network imports. |
| **Transactional Relay** | [outbox_relay/](outbox_relay/) | Standalone worker polling `confirmed_crm_events` with atomic lease claims (`DISPATCHING`), exponential backoff, dead-letter handling (`DEAD_LETTER`), `CircuitBreaker`, and `HttpWebhookTransport` sending `Idempotency-Key`, `X-Request-Hash`, `X-Policy-Version`, and `X-Supersedes-Event-Id`. |
| **Interactive Cockpits** | [demo/](demo/) | (1) Zero-CDN animated web cockpit ([demo/web_server.py](demo/web_server.py) + [demo/web/](demo/web/)) with 5 dynamic multi-phase Hinglish scenarios, live 1 Hz mic/WAV streaming, 60 fps oscilloscope, and ROI Lab; (2) Classic 2-tab Streamlit cockpit ([demo/app.py](demo/app.py)); (3) 6 pre-encoded 3-codec WAV assets & `--cached` replay traces. |
| **Datasets & Blinding** | [data/](data/) | Speaker-disjoint corpus splitting ([data/splits.py](data/splits.py)), Stage C (`SUBESCO`/`URDU`/`MELD`) & `Meta EARS` / `SIMSAMU` ingestion, blind 3-rater Indian evaluation & 2-speaker calibration ([data/ingest_indian.py](data/ingest_indian.py)), volunteer consent & EN/HI scripts. |
| **Training & Calibration** | [train/](train/) | Tier-0 GRL MLP, Dual-Branch CNN-BiGRU (`pcen_v2_8k`), HistGBDT ONNX export, PSTN Super-Teacher distillation, and 6-layer PSTN SSL + within-speaker Meta EARS contrastive training & validation calibration. |
| **Evaluation & Annotation** | [eval/](eval/) | Single-command `reproduce_all.py`, realistic 50–60 s `call_sim_v2.py`, `call_sim.py`, `invariance.py`, `fairness.py`, `codec_audit.py`, `benchmark_e2e_cpu.py`, and blind 3-rater browser/terminal annotation UI (`annotate_cli.py`). |
| **Verification & Mutation** | [tests/](tests/) | `113` pytest tests across 11 suites + `211`-mutant Windows-safe AST mutation harness (`mutate_gate.py`). |
| **Reports & Artifacts** | [report/](report/) & `models/` | 5-page Technical Report ([report/EQlizer_Report.md](report/EQlizer_Report.md), [report/EQlizer_Report.pdf](report/EQlizer_Report.pdf)), summary table, 4 diagnostic PNGs, and 8 gitignored ONNX/config artifacts. |

<details>
<summary><strong>SafetyGate Priority Cascade, DPD Policy Bands & Full Module Explorer (Click to Expand)</strong></summary>

#### 1. `SafetyGate.decide()` Priority Cascade ([runtime/policy_engine.py](runtime/policy_engine.py))
1. **Granular DPDP Consent (`!ctx.consent.affect_analysis`):** Emits `NO_INFERENCE_HUMAN_QUEUE` (`R-CONSENT`), preserving any prior post-latch CRM tier/spec.
2. **RBI Loan-Type Calling Window (`is_within_calling_window`):** Enforces `08:00–19:00 IST` (`general_recovery`) and `09:00–18:00 IST` (`microfinance_loan`) → `BLOCK_OUTSIDE_CALLING_WINDOW` (`R-HOURS`).
3. **Irreversible Post-Latch Guard (`self.latched`):** No `reset()` or `unlatch()` method exists. `R-PERSISTENT-UNCERTAINTY` and `R-DEESCALATION-FAILED` allow one-time borrower-protective promotion to `R-DISTRESS` (`_try_promote_to_distress`).
4. **Telemetry & Silence Validation:** Invalid `dpd_bucket` or non-finite/out-of-bounds observation fails closed in-call to `R-CORRUPT-STATE` (`TIER2_TECH_FALLBACK`, **no cross-call lock**). Silence (`voiced_ratio < 0.15`) emits `R-SILENCE-WAIT` and decays streaks after `4` consecutive silent windows.
5. **Acute Distress (`k=5/7` @ `tau=0.55`, `tau_hi=0.95` streak `2`, or quadrant streak `2`) BEFORE Uncertainty:** Ensures breathy sobbing never fails open. Emits `R-DISTRESS-CANDIDATE` pre-latch; latches `R-DISTRESS` with one-shot `SOFT_BOT_SUPPRESSION`.
6. **Bounded Uncertainty Abstention (`snr_db < 5.0` or `norm_entropy > 0.94` with `p_distress >= 0.03`):** `R-UNCERTAIN-AUDIO` for `1..7` windows, then call-scoped `R-PERSISTENT-UNCERTAINTY` at window `8` (**no cross-call lock**).
7. **Angry / Stressed De-Escalation Monitor (`M=25`):** `p_angry >= 0.45` or `p_stressed >= 0.45` routes to `R-ELEVATED`; `25` voiced windows without `>= 0.10` arousal drop latch `R-DEESCALATION-FAILED` (`TIER1_SUPERVISOR_ESCALATION`, **no cross-call lock**).
8. **Circumplex Fallbacks (`#D-17`) & Resigned (`p_resigned >= 0.45`):** Emits non-latching `R-ELEVATED` or `R-HARDSHIP` (`SURFACE_POLICY_APPROVED_HARDSHIP_OPTIONS` / `LOG_HARDSHIP_REQUEST_FOR_CREDIT_REVIEW`).
9. **Normal Continue:** `continue` (`R-NORMAL`) + pause clarity cue if `pause_ratio > 0.45`.

#### 2. Parameterized `CrmPolicyConfig` DPD Bands for `R-DISTRESS` ([runtime/crm_policy.py](runtime/crm_policy.py))

| Exact DPD Band | `CrmStageCode` | Downstream Endpoint | Initial Lock (`log_decision`) | 1-Click Agent Upgrade (`confirm_crm_action`) |
|---|---|---|---|---|
| **`0..79` DPD** (`< npa_cliff`) | `STAGE_COOLING_OFF_AND_HARDSHIP_TICKET` | `POST /dialer/suppress-and-hardship-ticket` | `SOFT_BOT_SUPPRESSION` (`24 h`) | `CONFIRMED_HARD_COOLOFF` (**7 days**) |
| **`80..88` DPD** (`>= npa_cliff`) | `STAGE_PRIORITY_HARDSHIP_CALLBACK` | `POST /specialists/priority-hardship-callback` | `SOFT_BOT_SUPPRESSION` (`24 h`) | `CONFIRMED_PRIORITY_CALLBACK` (**24 h SLA**) |
| **`89..90` DPD** (`>= npa_threshold - 1`) | `STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW` | `POST /specialists/same-day-hardship-review` | `SOFT_BOT_SUPPRESSION` (**capped `4 h`**) | `CONFIRMED_SAME_DAY_REVIEW` (**4 h SLA**) |
| **`>= 91` DPD** (`> npa_threshold`) | `STAGE_POST_THRESHOLD_HARDSHIP_REVIEW` | `POST /specialists/post-threshold-hardship-review` | `SOFT_BOT_SUPPRESSION` (`24 h`) | `CONFIRMED_POST_THRESHOLD_REVIEW` (**72 h SLA**) |

#### 3. Complete File Inventory
- **`runtime/`:** [schemas.py](runtime/schemas.py), [audio_dsp.py](runtime/audio_dsp.py), [opensmile_extractor.py](runtime/opensmile_extractor.py), [normaliser.py](runtime/normaliser.py), [model_onnx.py](runtime/model_onnx.py), [loader.py](runtime/loader.py), [stream_engine.py](runtime/stream_engine.py), [policy_engine.py](runtime/policy_engine.py), [crm_policy.py](runtime/crm_policy.py), [dispatcher.py](runtime/dispatcher.py), [audit_store.py](runtime/audit_store.py), [batch_qa.py](runtime/batch_qa.py).
- **`outbox_relay/` & `demo/`:** [worker.py](outbox_relay/worker.py), [web_server.py](demo/web_server.py), [demo/web/](demo/web/), [dynamic_scenarios.py](demo/dynamic_scenarios.py), [dynamic_cached_traces.json](demo/dynamic_cached_traces.json), [app.py](demo/app.py), [prepare_demo_assets.py](demo/prepare_demo_assets.py), [cached_traces.json](demo/cached_traces.json), [demo/wavs/](demo/wavs/).
- **`data/` & `train/`:** [splits.py](data/splits.py), [ingest_indian.py](data/ingest_indian.py), [ingest_stage_c.py](data/ingest_stage_c.py), [ingest_ears_train.py](data/ingest_ears_train.py), [ingest_call_sim_v2.py](data/ingest_call_sim_v2.py), [consent_form.md](data/consent_form.md), [scripts_en_hi.md](data/scripts_en_hi.md), [train_stage_d_ssl6l_v7.py](train/train_stage_d_ssl6l_v7.py), [calibrate_stage_d_ssl_ensemble.py](train/calibrate_stage_d_ssl_ensemble.py), [cache_and_train_all.py](train/cache_and_train_all.py), [export_gbdt_onnx.py](train/export_gbdt_onnx.py), [run_tier0_pipeline.py](train/run_tier0_pipeline.py), [train_fusion.py](train/train_fusion.py), [train_stage_c.py](train/train_stage_c.py).
- **`eval/`, `tests/`, `report/`:** [reproduce_all.py](eval/reproduce_all.py), [call_sim_v2.py](eval/call_sim_v2.py), [call_sim.py](eval/call_sim.py), [eval_dual_branch.py](eval/eval_dual_branch.py), [eval_indian_set.py](eval/eval_indian_set.py), [eval_stage_c_external.py](eval/eval_stage_c_external.py), [invariance.py](eval/invariance.py), [fairness.py](eval/fairness.py), [codec_audit.py](eval/codec_audit.py), [degrade.py](eval/degrade.py), [benchmark_e2e_cpu.py](eval/benchmark_e2e_cpu.py), [sweep_operating_point.py](eval/sweep_operating_point.py), [stage1_calibration.py](eval/stage1_calibration.py), [annotate_cli.py](eval/annotate_cli.py), [metrics.py](eval/metrics.py), [mutate_gate.py](tests/mutate_gate.py), [EQlizer_Report.md](report/EQlizer_Report.md), [EQlizer_Report.pdf](report/EQlizer_Report.pdf), [results_summary_table.md](report/results_summary_table.md).

</details>

<details>
<summary><strong>Fail-Closed &amp; Edge-Case Behavior</strong></summary>

| Edge Case / Adversarial Input | Runtime Behavior | Implemented &amp; Tested In |
|---|---|---|
| **NaN / ±Inf PCM or non-finite model output** | `AcousticFrameProcessor.analyze_chunk()` flushes `ring` & resets `bp_filter` without poisoning IIR `_zi` state; `SafetyGate._fail_closed_corrupt()` latches in-call **`R-CORRUPT-STATE`** (`TIER2_TECH_FALLBACK`, **no cross-call borrower lock**). | [runtime/stream_engine.py](runtime/stream_engine.py), [runtime/policy_engine.py](runtime/policy_engine.py), [tests/test_runtime_modules.py](tests/test_runtime_modules.py) |
| **Breathy sobbing mistaken for low SNR** | `SobbingSafeVADTracker` updates background `_noise_rms` strictly on non-speech frames (`speech_prob < 0.05`) using a symmetric log-ratio sigmoid + downward recovery; `SafetyGate` evaluates acute distress **before** uncertainty abstention. | [runtime/audio_dsp.py](runtime/audio_dsp.py), [runtime/policy_engine.py](runtime/policy_engine.py), [tests/test_safety_fuzz.py](tests/test_safety_fuzz.py) |
| **Low-SNR / High-Entropy noise (`< 5 dB` or entropy `> 0.94`)** | Emits `R-UNCERTAIN-AUDIO` (`1..7` windows) with `uncertainty_badge=True`, then latches call-scoped `R-PERSISTENT-UNCERTAINTY` (`TIER2_LOW_SNR_QA`, zero borrower lock) at window `8`; promotes one-time if clear distress emerges later. | [runtime/policy_engine.py](runtime/policy_engine.py) |
| **Mid-call `t=0` distressed speaker vs long calm speaker** | `PriorClampedNormaliser` adapts only 5 anatomical channels clamped to `mu_0 ± 1.0*sigma_0` (zero model feedback), while Gated EB Causal Baseline (`rho=0.28`) updates only when `p_raw < 0.25`. | [runtime/normaliser.py](runtime/normaliser.py), [runtime/stream_engine.py](runtime/stream_engine.py) |
| **Cross-lingual under-confidence on Indian `resigned` / `stressed`** | 2-window Russell Circumplex hysteresis (`#D-17`): `_is_quad_hardship` (`A <= 0.10, V <= -0.20, p_res >= 0.08`, streak `2`) → `R-HARDSHIP`; `_is_quad_stressed` (`A >= 0.35, V <= 0.05, p_str >= 0.15`, streak `2`) → `R-ELEVATED` (non-latching). | [runtime/policy_engine.py](runtime/policy_engine.py) |
| **Agent disputes a latched call (`Dismiss False Latch`)** | Logs `R-AGENT-DISPUTE` in `agent_disputes` for QA, while in-call latch & cross-call bot lock remain immutable; only `supervisor_resolve_lock()` clears cross-call protection (and never resurrects mid-call). | [runtime/dispatcher.py](runtime/dispatcher.py), [runtime/audit_store.py](runtime/audit_store.py) |
| **Stale DPD context or post-resolve confirm replay** | `ActionDispatcher.confirm_crm_action()` enforces `StagedCrmSpec` `(call_id, borrower_token, dpd_days, hardship_eligible)` drift checks (`ValueError`), SHA-256 intent hash checks (`IdempotencyConflictError`), and `LockStateConflictError`. | [runtime/dispatcher.py](runtime/dispatcher.py), [runtime/audit_store.py](runtime/audit_store.py), [tests/test_crm_staging.py](tests/test_crm_staging.py) |
| **Mid-call DPDP §6(4) consent withdrawal** | `withdraw_consent_now()` routes to `NO_INFERENCE_HUMAN_QUEUE` (`R-CONSENT`), preserves prior latch provenance, and wipes ring buffer, bandpass `_zi`, `PriorClampedNormaliser`, `_cb_window`, and affect EMA in RAM. | [runtime/stream_engine.py](runtime/stream_engine.py), [tests/test_crm_staging.py](tests/test_crm_staging.py) |
| **Mono mixed recording passed to `agent_conduct_only`** | `_read_channel_8k(..., channel_idx=1, require_stereo=True)` raises `ValueError` and refuses mono mixed audio containing unconsented borrower speech. | [runtime/batch_qa.py](runtime/batch_qa.py), [tests/test_r2_telephony_and_batch.py](tests/test_r2_telephony_and_batch.py) |

</details>

---

## How to Install and Run the Project

### 1. Prerequisites
- **Python 3.11** *(Strictly required — verified on `Python 3.11.0` for `opensmile==2.6.0`, `onnxruntime`, `torch>=2.2`, and `pandas==2.2.3`. Do **not** use Python 3.13/3.14).*
  - **Windows:** `winget install Python.Python.3.11` (or python.org)
  - **macOS:** `brew install python@3.11`
  - **Linux (Ubuntu/Debian):** `sudo apt install python3.11 python3.11-venv`
- **Git**
- **FFmpeg with `libopencore_amrnb`** *(Required for AMR-NB 4.75k CELP codec tests, cockpit AMR-NB channel simulation, and `eval/codec_audit.py`; dashboards fall back cleanly to G.711 A-law + babble if absent):*
  - **Windows:** `winget install --id Gyan.FFmpeg -e` *(restart terminal after install)*
  - **macOS:** `brew install ffmpeg`
  - **Linux:** `sudo apt install ffmpeg`
  - **Verify:** `ffmpeg -encoders | findstr amr` (Windows) or `ffmpeg -encoders | grep amr` (macOS/Linux) — should list `libopencore_amrnb`.

### 2. Clone & Install Dependencies

**Windows (PowerShell):**
```powershell
git clone https://github.com/gritty-owl/EQlizer.git
cd EQlizer

py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux (bash/zsh):**
```bash
git clone https://github.com/gritty-owl/EQlizer.git
cd EQlizer

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Windows Wheel Note:** [requirements.txt](requirements.txt) intentionally pins `pandas==2.2.3` (avoids Windows Smart App Control blocks on newer `pandas 3.x` wheels) and includes `onnx>=1.16` for HistGBDT ONNX export.  
> *(Optional — NVIDIA GPU local retraining only):* `.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124`

### 3. Download & Verify Pretrained ONNX Models (`219.47 MiB` Download / `354.8 MiB` Unpacked)

Because `models/ssl_pstn_6l_v7_fp32.onnx` (`364.0 MB`) exceeds GitHub's `100 MB` per-file Git push limit (and Git LFS bandwidth caps risk breaking clean judge clones), pretrained weights are **gitignored** and hosted via **[GitHub Releases (`v7.0-models`)](https://github.com/gritty-owl/EQlizer/releases/tag/v7.0-models)** with SHA-256 checksum verification pinned in [models_manifest.json](models_manifest.json). *(You can skip this step if you only want `--cached` demo replay and safety/CRM unit tests.)*

```powershell
# Windows PowerShell — downloads, extracts, and SHA-256-verifies all 8 files into models/
.\.venv\Scripts\python.exe scripts\fetch_models.py
```

```bash
# macOS / Linux (or: make models)
python3 scripts/fetch_models.py
```

<details>
<summary><strong>Model Artifacts, Offline Archive Transfer & Author Release Packaging</strong></summary>

- **Manual / Airgapped Transfer (`--from-archive` or `--from-dir`):** If downloading `eqlizer-v7.0-models.tar.gz` on another machine from **[GitHub Releases (`v7.0-models`)](https://github.com/gritty-owl/EQlizer/releases/tag/v7.0-models)** (or using a custom mirror via `--url <URL>` / `EQLIZER_MODELS_URL`), install and SHA-256-verify all 8 files in one step:
  ```powershell
  .\.venv\Scripts\python.exe scripts\fetch_models.py --from-archive <path_to_eqlizer-v7.0-models.tar.gz>
  # or from an extracted folder:
  .\.venv\Scripts\python.exe scripts\fetch_models.py --from-dir <path_to_extracted_folder>
  ```
- **Verify Existing `models/` Checksums & ONNX Load (`--verify-only`):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\fetch_models.py --verify-only
  ```
- **Author Release Bundling (`--package`):** Build a deterministic `dist/eqlizer-v7.0-models.tar.gz` + `SHA256SUMS.txt` for GitHub Releases:
  ```powershell
  .\.venv\Scripts\python.exe scripts\fetch_models.py --package
  ```

| File in `models/` | Size | Role in Runtime Stack |
|---|---:|---|
| `ssl_pstn_6l_v7_fp32.onnx` | `364.0 MB` | Contiguous 6-layer `L0..L5` PSTN SSL specialist (`w_ssl_av=0.75, w_ssl_cls=0.55, w_ssl_bin=0.75`) |
| `dual_branch_fp32.onnx` | `2.28 MB` | Primary 8 kHz `pcen_v2_8k` CNN-BiGRU Dual-Branch NN (fail-fast `dsp_schema` checked at load time) |
| `dual_branch_stage_c_fp32.onnx` | `2.33 MB` | Auxiliary Dual-Branch ONNX checkpoint |
| `egemaps_gbdt_5cls.onnx` | `2.67 MB` | HistGBDT 5-class ONNX head (`w_gbdt_cls=0.35`, codec-sanitized 93-d eGeMAPS) |
| `egemaps_gbdt_bin.onnx` | `253 KB` | HistGBDT binary distress ONNX head (`w_gbdt_bin=0.0` in ensemble) |
| `tier0_egemaps_fp32.onnx` | `513 KB` | Tier-0 fallback `eGeMAPS`-only MLP |
| `ensemble_config.json` | `1.67 KB` | Calibrated ensemble blend weights, `causal_baseline_rho=0.28`, `ema_alpha_distress=0.65`, `gate_operating_point` (`tau=0.55, k=5/7`) |
| `priors_egemaps_8k.npz` | `1.22 KB` | Speaker-equalized `pcen_v2_8k` population priors *(must match the trained ONNX weights in `models/`)* |

</details>

### 4. Verify Reproducibility & Canonical Runtime Load

```powershell
# Zero-corpus judge verification (SHA-256 models + live ONNX on demo/wavs/ + eval parity + Zero-ASR AST):
.\.venv\Scripts\python.exe scripts\verify_reproducibility.py

# Full verification (adds 211-mutant SafetyGate AST harness + pytest suites; macOS/Linux: make judge-check):
.\.venv\Scripts\python.exe scripts\verify_reproducibility.py --full

# Direct runtime stack load check:
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe -c "import numpy as np; from runtime.loader import load_runtime_stack; s = load_runtime_stack('models'); out = s.predictor.predict(np.zeros(32000, np.float32), np.empty(0, np.float32), np.zeros(93, np.float32)); print('OK -> version:', s.model_version, 'schema:', s.dsp_schema, 'av:', round(out[0],3), round(out[1],3), 'p_distress_bin:', round(out[3],4))"
```

*(Expected runtime load output: `OK -> version: eqlizer-v7.0 schema: pcen_v2_8k av: 0.666 -0.743 p_distress_bin: 0.0012`.)*

---

## How to Use the Project

### Authentication & Credentials

- **Zero Local Passwords or API Keys Required:** All dashboards, CLI tools, and ONNX pipelines run **100% offline with zero external API keys, logins, or passwords**.
- **Tokenized Identifiers & Optional Webhook Auth:** Calls identify borrowers strictly by opaque DPDP tokens (e.g., `SPK_01`, `BOR_DEMO_90`) and track human actions by configurable operator IDs (`AGT-COPILOT-01`, `SUP-COPILOT-01`, `DPO-DEMO-01`). When connecting [outbox_relay/worker.py](outbox_relay/worker.py) to a production CRM endpoint, `HttpWebhookTransport(..., bearer_token=...)` supports standard Bearer token authentication.

### 1. Dynamic Animated Web Cockpit (Zero External CDNs)

```powershell
# Live ONNX + Outbox Relay mode -> open http://127.0.0.1:8080
.\.venv\Scripts\python.exe -m demo.web_server --port 8080

# Zero-CPU Cached 5-Scenario Hinglish Fallback (works without models/ or audio datasets)
.\.venv\Scripts\python.exe -m demo.web_server --port 8080 --cached
```

<details>
<summary><strong>Built-In Dynamic Call Scenarios (<code>demo/web_server.py</code>)</strong></summary>

1. **Same Words, Sudden Breakdown (`DPD=45`, `G.711 A-law 8 kHz`):** Calm confirmation (`R-NORMAL`) → brief pause (`R-SILENCE-WAIT`) → identical request spoken trembling (`R-DISTRESS` via `k=5/7` @ `tau=0.55`, `SOFT_BOT_SUPPRESSION` → 1-click upgrade to `CONFIRMED_HARD_COOLOFF`).
2. **Calm → Frustrated / Angry (`DPD=45`, `0%` False Freeze):** Raised frustration triggers `R-ELEVATED` + `M=25` De-Escalation Heat Ring → latches `R-DEESCALATION-FAILED` (`STAGE_SUPERVISOR_WARM_TRANSFER`, `account_locked_sqlite=False`).
3. **Frustrated → Supervisor Transfer → Emotional Collapse (`DPD=85`, 2-Axis Promotion):** Confirms Event `#1` (`STAGE_SUPERVISOR_WARM_TRANSFER`), then sobbing triggers 2-Axis Promotion (`R-DEESCALATION-FAILED` → `R-DISTRESS`, `STAGE_PRIORITY_HARDSHIP_CALLBACK` 24 h SLA) with Event `#2` carrying `X-Supersedes-Event-Id`.
4. **Bilingual Contradiction Trap (`DPD=45`):** Terrifying words spoken calmly stay `R-NORMAL`; positive words spoken trembling latch `R-DISTRESS`.
5. **Noisy 2G Traffic Line → Uncertainty Latch → Clear Distress Promotion (`DPD=90`, `AMR-NB 4.75k + 10 dB Babble`):** `< 5 dB` noise latches `R-PERSISTENT-UNCERTAINTY` at window `8` → clear speech promotes to `R-DISTRESS` (`STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW`, `4 h` Band 3 cap).

</details>

<details>
<summary><strong>Web Cockpit REST API Surface (<code>demo/web_server.py</code>)</strong></summary>

- `GET /` & `GET /static/{styles.css,app.js}` — Zero-CDN local web cockpit.
- `GET /api/bootstrap` — Engine capabilities, `GateConfig` operating point, 5 scenario metadata definitions, ROI presets, and initial SQLite store snapshot.
- `GET /api/scenarios/{scenario_id}/audio?codec=...&phase_idx=...` — In-RAM 8 kHz WAV synthesis (`X-Audio-Provenance`, `X-Has-Real-Audio`).
- `POST /api/sessions/start` — Opens a stateful `StreamingSession` with `GateContext` & `CrmPolicyConfig`.
- `POST /api/sessions/{sid}/step` & `POST /api/sessions/{sid}/chunk` — Streams scenario steps (`until_phase_end`, `all`, `count`) or raw 1 Hz mic/WAV chunks (`pcm_f32` / `wav_b64`).
- `POST /api/sessions/{sid}/confirm`, `/dispute`, `/withdraw_consent` — 1-click CRM staging, `R-AGENT-DISPUTE` logging, and DPDP §6(4) RAM flush.
- `POST /api/outbox/dispatch` — Runs `OutboxRelayWorker.poll_once()` across `ok` (`200`), `retry_503` (exponential backoff + circuit breaker), or `perm_422` (`DEAD_LETTER`).
- `POST /api/locks/resolve`, `/api/dpdp/release_hold`, `/api/dpdp/erase`, `/api/roi/compute`, and `GET /api/store/snapshot`.

</details>

### 2. Classic 2-Tab Streamlit Cockpit

```powershell
# Live CPU ONNX mode (WAV upload, live browser mic, EN/HI clips, ROI sliders, SQLite/Outbox tab)
.\.venv\Scripts\python.exe -m streamlit run demo/app.py

# Emergency / Clean-Clone Zero-CPU Cached Mode (RAVDESS matched-text pair + demo/wavs/)
.\.venv\Scripts\python.exe -m streamlit run demo/app.py -- --cached
```

### 3. Post-Call Batch QA CLI (Works Out-of-the-Box on Tracked `demo/wavs/`)

```powershell
# Immediate smoke check on the 6 bundled 3-codec WAVs (outputs Markdown compliance table):
.\.venv\Scripts\python.exe -m runtime.batch_qa demo/wavs --mode ivr_consented_borrower --allow-demo-unmanifested --limit 6

# Production consented borrower QA (strict per-call --consent-manifest required):
.\.venv\Scripts\python.exe -m runtime.batch_qa <wav_folder> --mode ivr_consented_borrower --consent-manifest <consent.csv> --db-path qa_audit.db --jsonl-out qa_report.jsonl

# Legacy / unconsented calls — strict stereo channel-1 agent conduct only (rejects mono audio):
.\.venv\Scripts\python.exe -m runtime.batch_qa <stereo_wav_folder> --mode agent_conduct_only --limit 20
```

*Sample `batch_qa` output on `demo/wavs/` (`15.3x` real-time CPU throughput):*

| File | Dur (s) | Final Action | Reason | Queue Tier | CRM Stage | Cross-Call Lock |
|---|---:|---|---|---|---|---|
| `calm_ptp_clean_8k.wav` | 12 | `continue` | `R-NORMAL` | `NONE` | `NONE` | `False` |
| `calm_ptp_amrnb_babble.wav` | 12 | `slow down and empathise` | `R-DISTRESS-CANDIDATE` | `NONE` | `NONE` | `False` |
| `distressed_ptp_g711_alaw.wav` | 13 | `hand off to a human agent` | `R-DISTRESS` | `TIER1_URGENT_DISTRESS` | `STAGE_COOLING_OFF_AND_HARDSHIP_TICKET` | `True` |

### 4. Embedding EQlizer in Python (Minimal Streaming Example)

```python
import numpy as np
from runtime.audit_store import DPDPAuditStore
from runtime.loader import load_runtime_stack
from runtime.schemas import ConsentFlags, GateContext
from runtime.stream_engine import StreamingSession

stack = load_runtime_stack("models")
store = DPDPAuditStore("eqlizer_audit.db")
ctx = GateContext(
    call_id="CALL-1001",
    borrower_token="TOK_9812A",
    loan_type="general_recovery",
    ist_hour=11.5,
    dpd_bucket=45,
    hardship_eligible=True,
    consent=ConsentFlags(recording=True, affect_analysis=True),
)

with StreamingSession(
    ctx=ctx,
    audit_store=store,
    predictor=stack.predictor,
    egemaps_extractor=stack.egemaps_extractor,
    normaliser_priors=stack.priors,
    gate_cfg=stack.gate_cfg,
) as sess:
    out = sess.step_1s(np.zeros(8000, dtype=np.float32))
    print(out.decision.action, out.decision.reason_codes, out.observation.latency_ms)
store.close()
```

### 5. Reproducing Benchmarks & Datasets (Optional — Requires Public/External Corpora)

<details>
<summary><strong>Dataset Sources, Commercial Firewall & Reproduction Commands (Click to Expand)</strong></summary>

#### Public & Research Datasets (Zero Paid APIs)
| Dataset | Role & Split | License | Commercial Firewall Note |
|---|---|---|---|
| **CREMA-D** (`data/raw/cremad/`) | `7,442` clips, `91` EN spk | **ODC-By 1.0** | Permissive attribution (`50/50` clean + noisy `G.711 A-law` held-out test) |
| **RAVDESS** (`data/raw/ravdess/`) | `1,440` speech clips, `24` EN spk | **CC BY-NC-SA 4.0** | Non-commercial; swap for commercial rollout |
| **IITKGP-SEHSC** (`data/raw/iitkgp_sehsc/`) | Hindi `4/2/4` spk (`720` held-out test) | **Academic Research** | Opaque `IITKGP_01..10` IDs; non-commercial |
| **SUBESCO** (`data/ingest_stage_c.py`) | `4,800` train / `1,200` `ext_test` Bangla | **CC-BY-4.0** | Permissive attribution |
| **URDU-Dataset** (`data/ingest_stage_c.py`) | `256` train / `44` `ext_test` Urdu | **Research-Only** | Academic terms (Latif et al.) |
| **MELD** (`data/ingest_stage_c.py`) | `2,140` `ext_test` (eval-only, excluded from train) | **GPL-3.0** | Eval-only due to sitcom music/laughter prior shift |
| **Meta EARS** (`data/ingest_ears_train.py`, `ingest_call_sim_v2.py`) | `629` train (`p001..079`) / `64` val (`p080..087`) / `240` eval (`p088..107`) | **CC-BY-NC-4.0** | Strictly non-commercial (`#D-16`) |
| **SIMSAMU** (`data/ingest_call_sim_v2.py`) | `61` native `8 kHz` dispatch calls (`76–106 s`) | **MIT** | Permissive |
| **audEERING wav2vec2 & openSMILE** | SSL warm-start & `eGeMAPSv02` extractor | **CC-BY-NC-SA-4.0** / NC | Production commercial rollout requires Apache-2.0/MIT SSL + commercial DSP (`#D-12 / #D-16`) |

#### Rebuild Splits, Reproduce All Metrics & Run Blind Annotation
- **Without external raw corpora (clean judge clone):** `python eval/reproduce_all.py --summary-only` regenerates [report/results_summary_table.md](report/results_summary_table.md) from the tracked `eval/*.json` artifacts, and `python scripts/verify_reproducibility.py --full` validates live ONNX models, `demo/wavs/`, Zero-ASR AST invariants, and tests.
- **With external corpora mounted (`data/raw/`):**
```powershell
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe data/splits.py
.\.venv\Scripts\python.exe eval/reproduce_all.py     # or: make reproduce
.\.venv\Scripts\python.exe eval/call_sim_v2.py
.\.venv\Scripts\python.exe eval/benchmark_e2e_cpu.py
.\.venv\Scripts\python.exe -m eval.annotate_cli --audio-dir local_audio --rater R1 --ui
```

#### Volunteer Indian Set (`local_audio/`, Team A Only — NEVER Push to Git)
- Consent & bilingual scripts live in [data/consent_form.md](data/consent_form.md) and [data/scripts_en_hi.md](data/scripts_en_hi.md).
- `148` clips across `7` untouched speakers (`6M + 1F`) are gitignored; only de-identified outputs (`SPK_01..07` scalars, zero audio/paths) are tracked in [data/processed/indian_eval_outputs.csv](data/processed/indian_eval_outputs.csv) and [data/processed/indian_human_rater_outputs.csv](data/processed/indian_human_rater_outputs.csv).

</details>

---

## Tests & Verification

EQlizer ships **113 tests across 11 pytest suites** plus a **211-mutant AST mutation harness** ([tests/mutate_gate.py](tests/mutate_gate.py)) covering safety invariants, 10,000 adversarial post-latch fuzz sequences, Hypothesis properties, AST zero-ASR import enforcement, PyTorch↔ONNX `< 1e-4` parity, CRM staging/idempotency, transactional outbox concurrency, dynamic HTTP cockpit E2E flows, and Batch QA compliance.

### Run All Verification Commands

```powershell
# Windows PowerShell (on macOS/Linux prefix commands with PYTHONPATH=. instead)
$env:PYTHONPATH = (Get-Location).Path

# 1. SafetyGate + CrmPolicy AST Mutation Harness (168/168 + 43/43 = 211/211 killed)
.\.venv\Scripts\python.exe tests/mutate_gate.py

# 2. Full Pytest Suite (113 tests with models/ synced; skips 4 model tests without models/)
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 3. Targeted Suites (examples)
.\.venv\Scripts\python.exe -m pytest tests/test_no_asr.py tests/test_safety_fuzz.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_crm_staging.py tests/test_outbox_relay.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_dynamic_web_demo.py tests/test_r2_telephony_and_batch.py -v
```

<details>
<summary><strong>Windows Smart App Control & Troubleshooting Guide (Click if You Hit DLL / Path Errors)</strong></summary>

1. **Windows Smart App Control blocks `torch\lib\shm.dll` (`OSError: [WinError 4551]`):**
   EQlizer's **production runtime, `SafetyGate`, CRM staging, Outbox Relay, Dynamic Web Cockpit, and `batch_qa` run purely on `onnxruntime` CPU with zero `torch` dependency.** If a locked-down Windows policy blocks `torch\lib\shm.dll`, verify all pure-runtime, safety, CRM, outbox, web, and Batch-QA tests (`74 passed`) immediately:
   ```powershell
   $env:PYTHONPATH = (Get-Location).Path
   .\.venv\Scripts\python.exe -m pytest tests/ --ignore=tests/test_e2e_demo.py --ignore=tests/test_r3_eval_harness.py --ignore=tests/test_train_serve_parity.py -k "not test_concurrent_multistream_benchmark_smoke" -v
   ```
2. **`ModuleNotFoundError: No module named 'runtime'`:**
   Ensure `$env:PYTHONPATH = (Get-Location).Path` (PowerShell) or `PYTHONPATH=.` (bash/zsh) is set before running scripts directly.
3. **`opensmile` or `pandas` install fails on Python 3.13 / 3.14:**
   Always build `.venv` with Python `3.11` (`py -3.11 -m venv .venv`).
4. **AMR-NB warning in demo UI (`FFmpeg libopencore_amrnb not detected`):**
   Install FFmpeg (`winget install --id Gyan.FFmpeg -e` / `brew install ffmpeg` / `sudo apt install ffmpeg`) and open a fresh terminal. Without FFmpeg, dashboards fall back cleanly to `G.711 A-law + modulated babble`.

</details>

---

## Benchmarks, Economics & Honest Limits

### Official 7-Metric Reproducibility Table (`make reproduce`)

Source: [report/results_summary_table.md](report/results_summary_table.md) & `eval/*.json` (`tau=0.55, tau_hi=0.95, k=5/7, causal_baseline_rho=0.28, ema_alpha_distress=0.65`).

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Evaluation Set & Protocol | Baseline |
|---:|---|---|---|---|
| **1a** | **Arousal CCC** | **`0.7339`** *(EN proxy)*; **`0.6839`** *(Indian 3-rater GT)* | EN `CREMA-D + RAVDESS` (`n=1,217`, 18 spk Russell proxy); **Indian `SPK_03..07` (`n=104`, blind 3-rater GT, `α=0.8167`)** | `eGeMAPS+Ridge`: `0.5577` |
| **1b** | **Valence CCC** | **`0.6826`** *(EN proxy)*; **`0.6640`** *(Indian 3-rater GT)* | EN `CREMA-D + RAVDESS` (`n=1,217`, 18 spk Russell proxy); **Indian `SPK_03..07` (`n=104`, blind 3-rater GT, `α=0.6892`)** | `eGeMAPS+Ridge`: `0.3438` |
| **2** | **Discrete 5-Class UAR & Binary** | **`0.5450`** (CI95 `[0.4534, 0.6104]`; Binary PR `0.5468`, AUC `0.8764`) · **HI `IITKGP` AUC `0.9260` (`0.9351`) / PR `0.7900`** | Held-out EN (`n=1,217`, 18 spk) + HI `IITKGP-SEHSC` (`n=720`, 4 spk; `AMR-NB 4.75k` `neu→dis` cut `20.83% → 14.17%`) | `eGeMAPS+LogReg`: `0.4928` |
| **3** | **Content-Invariance Ablation** | Matched-text UAR **`0.4723`** (`+0.2223` vs text); Time-rev `r = 0.8454`; Lexical probe `0.5156 → 0.2135` | `CREMA-D` matched-text held-out clips (`n=192`, 14 spk, 12 sentences) | Text-only: `0.2500` (`0.0833` chance) |
| **4** | **PTP Commitment Credibility (Stretch)** | *not attempted* | Intentionally gated behind Core-Complete per [DECISIONS.md](DECISIONS.md) | — |
| **5** | **Call Distress Recall @ FAR & ROI** | `n=30`: **`30.00%` @ `0.00%` FAR** (`4.32 s`, **`+₹87,840/10k`** @ `₹0–₹500` slip + Phase 1 `+₹35k`); `n=100`: **`38.0%` @ `2.0%` FAR**; **`Meta EARS` (50–60 s, `n=200`):** **`52.0%` @ `3.0%` full / `4.0%` exp. FAR, `0.0%` anger FAR** | `call_sim` (`50/50` clean+noisy `G.711 A-law`) + `call_sim_v2` (`Meta EARS` `20` spk + `SIMSAMU` `61` calls `0%` calm/angry `R-DIS`) | Frame softmax (`>80%` FAR) |
| **6** | **Demographic Fairness Gaps (`Δ_max`)** | EN Gender UAR **`0.0596`** (Dis `0.1863`); Age (`18–30 / 31–50`) UAR **`0.1975`** (Dis `0.1196`); HI Gender UAR `0.1270` (Dis `0.4000` `low_spk`) | Held-out `CREMA-D + IITKGP-SEHSC + RAVDESS` (`22` speakers @ `tau=0.55`) | Speaker-cluster 95% CIs |
| **7** | **Streaming CPU Latency (`< 500 ms`)** | **`p50 = 94.69 ms` / `p95 = 105.55 ms`** (`max = 130.24 ms`, **`107` calls / 64c**) | `295` continuous 1 Hz `8 kHz` chunks incl. `SafetyGate` + SQLite WAL `FULL` | `WavLM-Base` L0–L6: `1,867.3 ms p95` (killed) |

<details>
<summary><strong>Visual Benchmark, ROI & Blind Indian Rater Diagnostics (Click to Expand)</strong></summary>

![EQlizer Benchmark Progression Across 50-60s Meta EARS, AMR-NB, and Core Benchmarks](report/figs/v70_benchmark_progression.png)

![Paired Speaker Bootstrap and Phase 2/3 Break-Even ROI Diagnostics](report/figs/roi_and_bootstrap_diagnostics.png)

![AMR-NB CELP Feature Distortion Audit](report/figs/amr_nb_distortion_audit.png)

- **Blind 3-Rater Pass-2 Indian Validation ([eval/indian_human_rater_report.json](eval/indian_human_rater_report.json), `n=148`, `7` spk):** Krippendorff's `α`: Arousal `0.8167`, Binary Distressed `0.8409`, 5-Class `0.6931`, Valence `0.6892` (clarified from raw Pass-1 `0.4777`); `8/8` (`100%`) contradiction unanimity; `SUBESCO_ext_test` (`n=1,200`) AUROC **`0.9706`** ([eval/stage_c_external_eval.json](eval/stage_c_external_eval.json)).
- **Zero-Retraining `#D-17` Indian Calibration (`SPK_01..02` `n=44` → held-out `SPK_03..07` `n=104`):** Binary distress AUROC **`0.9557`** / PR-AUC **`0.8522`** (`66.67%` @ `2.33%` clip FAR); raw 5-class UAR `0.4569` → 2-spk post-hoc calibrated UAR **`0.5408`** (`stressed 47.4%`, `resigned 55.6%`, `distressed 72.2%`).

</details>

### Honest Engineering Limits & Failure Register

1. **Short-Call & Narrowband Trade-Offs:** Prioritizing ultra-low FAR (`0.00%–2.0%`) and positive slippage ROI yields `30.00%` recall @ `0.00%` FAR (`n=30`) and `38.0%` @ `2.0%` FAR (`n=100`) on short `call_sim` splices (shaped by `CREMA-D`'s `1.30 s` active distress Bayes ceiling), while long 50–60 s `Meta EARS` calls reach `52.0%` recall @ `3.0%` FAR (`0.0%` anger FAR). G.711 `IITKGP neutral→distressed` is `8.33%` (`5.00%` in `indian_eval`), and `AMR-NB 4.75k + 10 dB babble` is `14.17%`.
2. **Small Indian / Age Subgroups & Raw Prior Compression:** `IITKGP` test (`4` spk `2M+2F`, Gender Distress `Δ=0.4000`), Age `50+` (`n=1`), and `local_audio` female `SPK_07` (`n=1`, flat acting `α_A=0.1545`) carry `low_speaker_sample_warning: true`. Raw zero-shot `argmax` compresses Indian `stressed`/`resigned` to `0.0%`, mitigated live by `#D-17` 2-window circumplex `R-HARDSHIP`/`R-ELEVATED` fallbacks and `2`-speaker post-hoc calibration (`54.08%` UAR).
3. **Commercial Licensing Firewall (`#D-12 / #D-16`):** `Meta EARS` (`CC-BY-NC-4.0`), `audEERING wav2vec2` (`CC-BY-NC-SA-4.0`), `RAVDESS`, `IITKGP`, `URDU`, and `openSMILE` restrict commercial use; production deployment requires swapping to Apache-2.0/MIT backbones & commercial-clean corpora/DSP (enforced at load time via `load_runtime_stack(..., require_commercial_license=True)`).
4. **Live Telephony Trunking & Production CRM Endpoints:** `outbox_relay/worker.py` provides a tested transactional HTTP webhook relay with circuit breaker and lease recovery, while live SIP/RTP media trunking and bank-side NBFC CRM API endpoints remain post-hackathon integration scope.

---

## DPDP Act 2023, RBI Governance & AST Firewall

- **Zero-ASR Data Minimization:** [tests/test_no_asr.py](tests/test_no_asr.py) statically enforces zero ASR, tokenizer, LLM, or network imports in `runtime/`. SQLite `audit_logs` stores **zero audio, transcript, or PII columns**, keying callers strictly by opaque `borrower_token` hashes.
- **Granular Consent & Live §6(4) Withdrawal Kill-Switch:** Bilingual EN/HI IVR scripts separate recording from `affect_analysis`. Triggering `withdraw_consent_now()` stops inference (`NO_INFERENCE_HUMAN_QUEUE`), preserves any prior latch protection, and immediately zeros RAM buffers (`RingBuffer8k`, bandpass `_zi`, `PriorClampedNormaliser` EWMA, `_cb_window`, and affect EMA).
- **Legal Holds & Symmetric Erasure:** `erase_call()` and `erase_borrower()` delete eligible records across `audit_logs`, `agent_disputes`, `confirmed_crm_events`, `locked_accounts`, and `locked_accounts_migration_archive` while enforcing `call_legal_holds` (with TTL expiry and DPO `release_legal_hold()`).
- **Dual-Mode DPDP Batch QA:** [runtime/batch_qa.py](runtime/batch_qa.py) separates `ivr_consented_borrower` (borrower `ch 0` with mandatory `--consent-manifest`) from `agent_conduct_only` (strict stereo `ch 1` isolation under employer QA authority, `crm_stage_code="NONE"`, `cross_call_lock=False`).

---

## How to Contribute

Contributions and audit PRs are welcome! Please follow the [Contributor Covenant](https://www.contributor-covenant.org/) and GitHub's [Contributing Guidelines](https://docs.github.com/en/communities/setting-up-your-project-for-healthy-contributions/setting-guidelines-for-repository-contributors).

1. **Fork & Branch:** Fork [gritty-owl/EQlizer](https://github.com/gritty-owl/EQlizer), create a focused feature/fix branch, and log non-trivial design trade-offs in [DECISIONS.md](DECISIONS.md).
2. **Mandatory Safety & Parity Gates Before Opening a PR:**
   - `pytest tests/test_no_asr.py -v` must pass (zero ASR, LLM, or network imports inside `runtime/`).
   - `python tests/mutate_gate.py` must maintain `>= 95%` (target `100.0%`) AST mutant kill rate on `SafetyGate` & `crm_policy.py`.
   - Any DSP/model change must maintain PyTorch↔ONNX `< 1e-4` parity (`tests/test_train_serve_parity.py`) and `< 500 ms` CPU p95 latency (`eval/benchmark_e2e_cpu.py`).
   - **Privacy Rule:** Never commit raw audio (`*.wav`), `local_audio/`, `*.db`, or large `*.onnx` weights (enforced by [.gitignore](.gitignore)).

---

## Credits & Acknowledgements

### Contributors
- **Prathmesh Vilasrao Shahane** — *GitHub / Social:* *(add profile link)*
- **Yash Panchal** — *GitHub / Social:* *(add profile link)*
- *(Add any additional team members / mentors and links here)*

### Datasets, Pretrained Research Models & Open-Source Tooling
- **Corpora:** [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) (Cao et al., 2014), [RAVDESS](https://zenodo.org/record/1188976) (Livingstone & Russo, 2018), **IITKGP-SEHSC** (Koolagudi et al., 2011), [SUBESCO](https://huggingface.co/datasets/sustcsenlp/bn_emotion_speech_corpus), **URDU-Dataset** (Latif et al.), [MELD](https://github.com/declare-lab/MELD), [Meta EARS](https://huggingface.co/datasets/philgzl/ears), and [SIMSAMU](https://huggingface.co/datasets/medkit/simsamu).
- **Models & Libraries:** [audEERING `wav2vec2-large-robust-12-ft-emotion-msp-dim`](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim), [openSMILE (`eGeMAPSv02`)](https://audeering.github.io/opensmile-python/), [ONNX Runtime](https://onnxruntime.ai/), [PyTorch](https://pytorch.org/), [SciPy](https://scipy.org/), [Hypothesis](https://hypothesis.readthedocs.io/), and [Streamlit](https://streamlit.io/).

---

## License

No standalone root `LICENSE` file is currently committed in this repository; if publishing openly, select a license via [choosealicense.com](https://choosealicense.com/) (and ensure compatibility with upstream dependencies).

**Upstream Licensing Boundary (`research_nc` vs. `commercial_clean`):** Because EQlizer incorporates non-commercial research components (`Meta EARS` **CC-BY-NC-4.0**, `audEERING wav2vec2` **CC-BY-NC-SA-4.0**, `RAVDESS` **CC-BY-NC-SA-4.0**, `IITKGP-SEHSC` Academic Research, `URDU-Dataset` Research-Only, `MELD` **GPL-3.0**, and `openSMILE` non-commercial binary license), the shipped model bundle is strictly for **research and hackathon evaluation**. Commercial rollout requires swapping to Apache-2.0/MIT backbones and commercial-clean corpora/DSP (enforced programmatically via `load_runtime_stack(..., require_commercial_license=True)`).

---

### Additional Documentation
- [DECISIONS.md](DECISIONS.md) — Architectural Decision Log (`#D-01`–`#D-18`)
- [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md) — 20-minute finals presentation & live-demo choreography
- [report/EQlizer_Report.md](report/EQlizer_Report.md) & [report/EQlizer_Report.pdf](report/EQlizer_Report.pdf) — 5-page Technical Report
- [report/results_summary_table.md](report/results_summary_table.md) — Generated 7-metric summary table
- [Makefile](Makefile) & [requirements.txt](requirements.txt) — Task shortcuts & pinned dependencies
