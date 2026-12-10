# EQlizer: Voice-Only Affect Detection and Fail-Closed Distress Routing for Narrowband Indian Telephony

**Perfios × Techfest IIT Bombay 2026 · Theme 1 (Debt Collections) · Problem 1**  
*Offline CPU Runtime (`p95 = 55.5 ms` vs. `500 ms` SLA) · Zero-ASR Verified · DPDP-Aligned*

---

## 1. Problem Framing, Baseline & Business Impact

In Indian retail debt collections, outbound teams and AI voicebots handle 10,000+ calls/day where manual QA audits only **2–3%** of calls. Transcript sentiment cannot distinguish a calm promise (*"Main shukravaar tak payment kar dunga"*) from the exact same words spoken with vocal tremor, breathy sobbing, or extreme stress. Pushing a vulnerable borrower risks **RBI Integrated Ombudsman** complaints (illustrative cost: **₹15,000–₹25,000/complaint**) and violates **RBI Responsible Business Conduct (RBC) Directions, 2025** and **MD – Regulatory Framework for Microfinance Loans, 2022**.

**EQlizer** is a CPU-only, offline, zero-ASR acoustic perception and guardrail sidecar.  
- **Economic Buyer & Phased Wedge:** **CCO / Head of Collections QA** (Phase 1: 100% Post-Call Batch QA CLI on newly IVR-consented calls & agent-channel conduct; Phase 2: Outbound AI Voicebot Guardrail) $\to$ **Head of Collections** (Phase 3: Human-Agent Copilot).
- **Illustrative Unit Economics (per 10,000 Consented Calls — All Inputs Labelled as Assumptions):** At `1.5%` distress prevalence (`150` calls), `80%` distress recall (`120` true catches), and `8%` call-level FAR (`788` false handoffs on `9,850` non-distress calls), **Alert Precision is `13.2%`**. Because missed-distress escalation (`₹20,000`) is **416×** costlier than a 4-minute human review (`4 × ₹12 = ₹48`), EQlizer breaks even at just **`₹315` expected loss avoided per caught distress call** ($r_{\text{prevent}} \ge 1.6\%$, even with `₹0` QA savings):

| Assumed Prevention Rate ($r_{\text{prevent}}$) | Prevented Escalations | Escalation Savings | QA Savings | Review Cost (`788 × ₹48`) | Net Value / 10k Calls |
|---:|---:|---:|---:|---:|---:|
| `1.6%` (Break-Even w/o QA) | `1.9` | `₹38,000` | `₹0` | `−₹37,824` | **`+₹176`** |
| `5.0%` (Conservative) | `6.0` | `₹1,20,000` | `₹35,000` | `−₹37,824` | **`+₹1,17,176`** |
| `10.0%` (Base Case) | `12.0` | `₹2,40,000` | `₹35,000` | `−₹37,824` | **`+₹2,37,176`** |

---

## 2. Data, Label Mapping & Telephony Realism

### 2.1 Corpora, Speaker-Independent Splits & `#D-01` Mapping
We combine **CREMA-D** (`7,442` clips, `91` speakers, `12` fixed sentences) and **RAVDESS** (`1,440` speech clips, `24` speakers, `2` fixed sentences) into a strictly speaker-disjoint split (`7,843` mapped clips across `115` speakers: `5,406` train / `1,220` val / `1,217` test).

Per `constraints.md` §2.1, we merge `cooperative` into `calm_cooperative` and drop `evasive` from the emotion classifier (inferring "evasion" from pauses penalises elderly, non-native, or poor-2G callers; instead, high VAD pause ratio emits a non-punitive *"Line/answer unclear — rephrase simply"* hint). Because `CREMA-D` filename tags only include intensity (`LO/MD/HI`) on sentence `IEO` (`22%` of clips), we parse **`processedResults/summaryTable.csv`** (`VoiceVote` + crowd-sourced continuous `VoiceLevel` `[0, 100]` across all `7,442` clips) + `RAVDESS` intensity:
- `calm_cooperative`: `Neutral`, `Calm`, or `Happy (VoiceLevel < 65)`
- `stressed` *(constructed proxy)*: `Fearful (VoiceLevel < 60)` or `Angry/Disgust (< 45)`
- `angry`: `Angry/Disgust (VoiceLevel >= 45)`
- `resigned` *(constructed proxy)*: `Sad (VoiceLevel < 50)`
- `distressed`: `Sad (VoiceLevel >= 50)` or `Fearful (VoiceLevel >= 60)`

Continuous `(Arousal, Valence)` proxy training targets scale Russell Circumplex anchors by `VoiceLevel / 100.0` (labelled proxy supervision per `constraints.md` §3.4 & §6).

### 2.2 Disjoint Codecs & `AMR-NB` CELP Feature Distortion Audit
Train audio uses `8 kHz` `300–3,400 Hz` bandpass + `G.711 μ-law` (`12–22 dB` noise); evaluation uses **unseen** `G.711 A-law` + harsher noise (`8–16 dB`), plus `Gyan.FFmpeg` `libopencore_amrnb` (`12.2k` & `4.75k` CELP) + modulated babble + `3%` burst packet loss. On 60 held-out clips (`eval/codec_audit_results.json`):
- **HNR** (`ρ = 0.864`), **F0** (`ρ = 0.749`), and **Shimmer** (`ρ = 0.699`) survive `AMR-NB 4.75k`, while **Loudness** shifts by **`1.54 σ`** (proving codec-matched priors are mandatory) and **Jitter** drops to `ρ = 0.282` on `G.711 A-law` (never gate distress on jitter alone).

---

## 3. Architecture & Hardware Kill-Gate Decisions

### 3.1 Real-CPU Neural SSL Kill-Gate (`#D-05`)
On our target `i5-13450HX` CPU (`4 threads`, `2.5 s` windows, ONNX FP32), real pretrained **`microsoft/wavlm-base` (L0–L6)** measured **`1,867.3 ms p95`** and **`ntu-spml/distilhubert`** measured **`790.6 ms p95`**—both violating the `500 ms` SLA. We locked **Tier-0** (`openSMILE eGeMAPSv02` 93-d Prior-Clamped Dual-Stream MLP + Masked GRL) as the primary engine (`55.5 ms p95` full end-to-end) and built a **native 8 kHz Log-Mel DS-CNN** (`4.06 ms p95`) as a fast Branch B ablation.

### 3.2 Prior-Clamped Dual-Stream Normalisation & Masked GRL
- **Prior-Clamped Normalisation (`runtime/normaliser.py`):** Anatomical EWMA baselines (`F0`, `loudness`, `F1–F3`) are **clamped inside a `±1.0 σ_pop` trust tube** around codec-matched training priors and concatenated with raw global z-scores (`88 + 5 = 93-d`). On continuous `+3.0 σ` crying from `t = 0..300 s`, unbounded EWMA decays to `0.00 σ`, whereas prior-clamped holds **`>= +2.00 σ`** indefinitely without model-gated feedback loops. Pathology channels (`jitter=30, shimmer=32, HNR=34`) remain strictly global.
- **Train-Time Masked GRL (`train/train_fusion.py`):** Attached exclusively to `CREMA-D`’s 12 fixed sentences (`+ 0.25 * m_crema * L_CE` with `-λ` backward reversal) so the bottleneck cannot cheat via corpus/mic identity, then dropped before ONNX FP32 export.
- **Train/Serve Parity (`tests/test_train_serve_parity.py`):** Shared `prepare_2_5s_window()` guarantees `< 1e-4` PyTorch-vs-ONNX deviation and `100%` identical 60 s `SafetyGate` traces.

---

## 4. `SafetyGate` v3.1, Responsible Design & DPDP Alignment

Model scores **never** select actions. `SafetyGate` (`runtime/policy_engine.py`, **zero `reset()`/`unlatch()` methods**) enforces:
1. **Granular Consent & Loan-Type Windows:** Separates `affect_analysis` consent (`NO_INFERENCE_HUMAN_QUEUE`) from call recording, with a live mid-call `[Withdraw Voice Consent]` kill-switch zeroing the RAM ring buffer. Enforces `08:00–19:00 IST` (`general_recovery`, RBI RBC 2025) and `09:00–18:00 IST` (`microfinance_loan`, RBI MFI MD 2022).
2. **Irreversible Distress Latch & Cross-Call SQLite Lock:** Evaluates acute distress (`3-of-5 >= τ`, `2-of-2 >= τ_hi`, or quadrant w/ `p_distressed >= 0.30`) **before** uncertainty abstention so breathy sobbing at `2 dB SNR` never fails open. Corrupt/NaN active-speech inputs fail closed (`R-CORRUPT-STATE`). Persistent distress/corrupt locks write to SQLite WAL `locked_accounts` (`R-ACCOUNT-LOCK` across re-dials), while **DPD-aware CRM staging** protects `DPD >= 80` accounts from blind 7-day NPA freezes.
3. **Call-Scoped Uncertainty & `M=25` De-Escalation:** Low SNR (`< 5 dB` via pure non-speech `VAD < 0.05` min-stats tracker) or high entropy emits `slow down and empathise` (`R-UNCERTAIN-AUDIO`) for `1..7` windows and latches **in-call only** at window `8` (`R-PERSISTENT-UNCERTAINTY`, `TIER2_LOW_SNR_QA` — no cross-call account lock). Sustained `angry/stressed` tracks `M = 25` voiced windows for arousal reduction (`>= 0.10`) before escalating.
4. **Code-Level Proofs & RBI FREE-AI Alignment:** `45/45` pytest checks PASS (`10,000` adversarial post-latch sequences + Hypothesis + AST zero-ASR import check) and **`75 / 75` (`100.0%`) AST mutants killed** (`tests/mutate_gate.py`). Audit logs (`runtime/audit_store.py`) store zero audio/transcripts and respect `legal_hold` on `/erase`, aligning with **DPDP Act 2023 / Rules 2025** (phased to May 2027) and **RBI FREE-AI (Aug 2025)** (*Understandable by Design*, *People First*).

---

## 5. Results Summary Table (`make reproduce` on Held-Out `CREMA-D + RAVDESS`)

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Test Set Used | Baseline Value |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | **`0.5804`** (Dual-Branch: **`0.5940`**) | `CREMA-D + RAVDESS` (`n=1,217`, 18 unseen speakers, 8 kHz `G.711 A-law`) | `eGeMAPS+Ridge`: `0.4996` (`+0.081`) |
| 1b | **Valence CCC** | **`0.4498`** | `CREMA-D + RAVDESS` (`n=1,217`, 18 unseen speakers, 8 kHz `G.711 A-law`) | `eGeMAPS+Ridge`: `0.3196` (`+0.130`) |
| 2 | **Discrete 5-Class UAR** | **`0.4499`** (`CREMA-D+RAVDESS`, CI `[0.391, 0.497]`); **`0.2884`** zero-shot Indian EN+HI (`G.711 A-law`, CI `[0.224, 0.348]`, `distressed=0.406`, Dual-Branch `0.531`) | `CREMA-D+RAVDESS` (`n=1,217`) + Consented Indian (`n=148`, 7 spk) | `eGeMAPS+LogReg`: `0.4666` (public) |
| 3 | **Content-Invariance Ablation** | `CREMA-D` matched-text UAR **`0.4559`** (`+0.2449` vs text), Arousal $r = 0.8726$; Indian matched-text (`n=140`) `0.2929`, contradiction distress recall **`0.5000`**, Arousal $r = 0.7407$ | `CREMA-D` (`n=192`) + Indian (`n=148`) | Text-only: `0.2110` · Chance: `0.0833` / `0.2000` |
| 4 | **PTP Commitment Credibility (Stretch)** | **not attempted** *(gated per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Call-Level FAR** | **`50.0%` recall @ `43.8%` FAR** (`5.5 s` median latch; `29.6%` abstention; val-tuned `tau=0.35, k=3, n=5`) | Crossfaded held-out calls (`n=32`, 8–16 dB noise) | Unweighted frame softmax |
| 6 | **Demographic Fairness Gaps ($\Delta_{\max}$ UAR)** | **Gender:** `0.0474` (public), **`0.0131`** (Indian); **Age:** `0.0677` (`18–30/31–50/50+`); **Language (EN vs HI):** **`0.0018`** (`G.711`) / **`0.0286`** (`AMR-NB`) | Speaker-cluster bootstrap 95% CIs | Reported across all subgroups |
| 7 | **Streaming CPU Latency (`1 Hz`)** | **`p50 = 46.8 ms`, `p95 = 55.5 ms`**, `max = 70.8 ms` (`0.0467` core-s/call-s $\approx$ **958 concurrent calls / 64-core CPU**) | 295 continuous 1 Hz chunks (`i5-13450HX`) | `WavLM-Base` L0–L6 FP32: `1,867.3 ms` (killed) |

---

## 6. Top-5 Engineering Failure Register & Next Steps

1. **Constructed Proxy Classes (`stressed`, `resigned`):** Absent in public corpora; mapped deterministically via `CREMA-D` `summaryTable.csv` `VoiceLevel` (`#D-01`). Consented Indian evaluation (`data/ingest_indian.py`) reports per-class recall separately on direct human annotations.
2. **Acted-to-PSTN Domain & Indian Language Gap:** Public training is North American acted English; Indian volunteers (`SPK_01..08`, EN + HI + 16 uncut multi-turn calls) evaluate cross-lingual transfer and multi-turn FAR without training leakage.
3. **`AMR-NB` CELP Distortion:** Jitter correlation drops under `G.711 A-law` (`0.282`) and loudness shifts `1.54 σ` under `AMR-NB 4.75k`, requiring codec-matched priors and multi-cue fusion.
4. **Crossfaded Call Splices:** Concatenated clips lack natural conversational cadence; uncut multi-turn Indian role-played calls are evaluated separately.
5. **Reproducibility Privacy Boundary:** Raw volunteer audio and speaker-identifiable `WavLM` vectors are never committed; `make reproduce` verifies full audio-to-ONNX on `CREMA-D` + `RAVDESS` and Indian metrics from opaque `SPK_01..08` `7-d` outputs (`indian_eval_outputs.csv`).
