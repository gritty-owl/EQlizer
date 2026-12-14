# EQlizer v7.0: Voice-Only Affect Detection, Fail-Closed Distress Guardrail & Hardened CRM Staging

**Perfios × Techfest IIT Bombay 2026 · Theme 1 (Debt Collections) · Problem 1**  
*Offline CPU Runtime (`p50 = 94.7 ms / p95 = 105.5 ms` vs. `500 ms` SLA) · Zero-ASR Data Minimization Verified · Zero Paid APIs*

---

## 1. Problem Framing, Phased Wedge & Exact Unit Economics (`1.5%` Prevalence)

Indian outbound collections teams handle `10,000+` calls/day while manual QA audits only **2–3%** of calls. Transcript sentiment cannot distinguish a calm promise (*"Main shukravaar tak payment kar dunga"*) from the exact same sentence spoken under vocal tremor or breathy sobbing. Pushing a distressed borrower triggers **RBI Integrated Ombudsman** risk (illustrative cost: **₹15,000–₹25,000/complaint**) and breaches **RBI Responsible Business Conduct (RBC) Directions, 2025** and **MD – Regulatory Framework for Microfinance Loans, 2022**.

**EQlizer v7.0** is a CPU-only, offline acoustic perception and fail-closed guardrail sidecar separating two distinct economic phases:
1. **Phase 1 — Standalone Post-Call Batch QA (`+₹35,000 / 10k` calls):** Replaces 2–3% random human sampling with 100% IVR-consented acoustic QA flagging (`runtime/batch_qa.py`), delivering net QA-labor savings independent of live dialer intervention.
2. **Phase 2/3 — Soft Bot Suppression & Human-Confirmed Copilot (Ultra-Low `0–3%` FAR):** At `1.5%` distress prevalence (`150` distress / `9,850` non-distress calls per `10k`), `r_prevent = 10%` (`₹2,000` gross / `₹1,952` net per true catch after `₹48` review), `v5.2` had negative auto-freeze ROI (`−₹3,22,965` @ `₹250` slippage), and even `v6.0` (`9–10%` FAR) went negative (`−₹1,56,670` to `−₹4,51,940`) at `₹250–₹500` slippage. Under `v7.0`'s Poisson duration-scaled `k=5/7` SafetyGate + Gated Causal Baseline (`rho=0.28`, `tau=0.55`), **held-out `n=30` achieves `0.00%` FAR (`+₹87,840/10k` invariant through `₹500` slippage)** while **`n=100` cuts FAR `3.5–4.5×` (`2.00%` full & exposure FAR at `38.0%` recall)**.

| Scenario (`1.5%` prev., `r_prevent=10%`, `n=30+30` Held-Out) | Recall / FAR | Prec. | Phase 2/3 Copilot (`₹0` slip) | Phase 1 QA | Combined / 10k | Auto-Freeze (`₹250` slip) |
|---|---|---:|---:|---:|---:|---:|
| **Held-Out `v7.0` Full & Exposure FAR** (`tau=0.55, k=5/7, rho=0.28`) | `30.00%` / `0.00%` | `100.0%` | **`+₹87,840`** *(BE `18.58%`)* | `+₹35,000` | **`+₹1,22,840`** | **`+₹87,840`** *(0 FPs)* |
| **Target Production** *(illustrative)* | `80.00%` / `8.00%` | `13.22%` | **`+₹1,96,416`** | `+₹35,000` | **`+₹2,31,416`** | `−₹584` |

---

## 2. Corpora, External Benchmarks (`Meta EARS` + `SIMSAMU`), Licences & Codec Audit

We combine base speaker-disjoint splits (`train` `20,538` views / `val` `1,580`: `1,220` EN + `360` HI / `test` `1,937`: `1,217` EN `18` spk + `720` HI `4` spk `2F+2M`, `data/splits.py`), `5,056` South-Asian Stage C train clips (`SUBESCO` `4,800` + `URDU` `256`), **`629` train (`79` spk `p001..p079`) + `64` val (`8` spk `p080..p087`) speaker-disjoint `Meta EARS` freeform monologues**, plus held-out external & volunteer sets (`local_audio/` `148` clips `7` spk; `Meta EARS` `20` unseen spk `p088..p107`; `medkit/simsamu` `61` native `8 kHz` calls):
- **CREMA-D** (`ODC-By 1.0`, `91` spk), **RAVDESS** (`CC BY-NC-SA 4.0`, `24` spk), **IITKGP-SEHSC** (Hindi, Academic Research Terms, `4/2/4` spk). *(CREMA-D structural Bayes-ceiling audit shows `14/22` `call_sim` speakers are CREMA-D with `1.30 s` median active distress duration, `32.9%` intent-vs-`VoiceVote` disagreement, and `46.9%` of non-distress calls containing $\ge 1$ sad/fearful clip.)*
- **Stage C & v7.0 Corpora:** **SUBESCO** (`CC-BY-4.0`, `1,200` `ext_test`), **URDU-Dataset** (Latif et al., Research-Only, `44` `ext_test`), **MELD** (`GPL-3.0`, eval-only), **Meta EARS** (`philgzl/ears`, **`CC-BY-NC-4.0`** — strictly non-commercial), **SIMSAMU** (`medkit/simsamu`, **`MIT`**), **audEERING wav2vec2** (`CC-BY-NC-SA-4.0`), and **openSMILE** (non-commercial binary license). **Commercial firewall:** commercial bank rollout must swap non-commercial backbones/datasets (`models_v5_2_backup/` fallback / Apache-2.0 SSL retrain + licensed DSP).
- **3-Rater Blind Indian Audit & `#D-17` Calibration (`local_audio/`, `n=148`):** Zero-shot `v7.0` hits **all-148 binary AUROC `0.9493` / PR-AUC `0.8311`** (`0.9375` / `0.8242` under `G.711`, `contradiction_8 = 75.0%`) and **held-out `SPK_03..07`** (`n=104`) **AUROC `0.9557` / PR-AUC `0.8522`** (`66.67%` recall @ **`2.33%` clip FAR** vs `v6.0` `4.65%`). Threshold-free OVR AUROC (`#D-17`) confirms strong latent affect separation (`resigned` **`0.8784`** human / `0.8033` elicited; `stressed` vs `calm` arousal **`0.8529`** / `0.8304`; `stressed` OVR `0.7213`), and leak-free 2-speaker post-hoc 5-class calibration (`SPK_01..02`, `n=44` → held-out `SPK_03..07`, `n=104`) lifts 5-class UAR **`0.4569 → 0.5408`** (`0.5569` excl. ties, CI95 `[0.4547, 0.6223]`), recovering `stressed` **`0.0% → 47.4%`**, `resigned` **`0.0% → 55.6%`**, and `distressed` **`72.2%`** (`52.64%` elicited UAR).
- **Codec & `AMR-NB 4.75k` Audit (`eval/codec_audit_results.json`):** Unseen `G.711 A-law` + `AMR-NB 4.75k` (`eval/degrade.py`): HNR (`ρ=0.864`) & F0 (`ρ=0.749`) survive while Loudness shifts `1.54σ`; `v7.0` codec hardening (`4-bit`/`3-bit`, `350–2950 Hz`, `20 ms` PLC, mild VTLN) cuts `IITKGP` `AMR-NB 4.75k` `neutral -> distressed` drift from `20.83%` (`v6.0`) to **`14.17%`** (`-6.66 pp`).

### 2.1 Discrete 5-State Taxonomy, Public Label Mapping & `evasive` Drop Rationale (`constraints.md` §2.1)

Per `constraints.md` §2.1 (*"merge or drop a category where public data is insufficient, but document the mapping"*), EQlizer outputs continuous `(Arousal, Valence) ∈ [-1, +1]` (radially scaled via `0.55 + 0.65 * (VoiceLevel / 100.0)` to reach `SafetyGate` distress quadrants) and classifies **5 discrete states**:
- **`cooperative` merged into `calm_cooperative`:** Public emotion datasets (`CREMA-D`, `RAVDESS`, `IITKGP-SEHSC`) do not separate cooperative compliance from neutral/calm affect; merging avoids inventing ungrounded labels.
- **`evasive` dropped cleanly:** No public audio corpus labels evasion, and equating pauses or onset latency with "evasion" creates a severe borrower-fairness hazard against elderly, low-literacy, dialect-diverse, or 2G-packet-loss callers. Instead, `pause_ratio > 0.45` emits a non-punitive UI clarity cue (`"Line/answer unclear — rephrase simply"`) with zero credibility penalty.

| Target State | `CREMA-D` (`VoiceVote`, `VoiceLevel ∈ [0,100]`) | `RAVDESS` (`emotion`, `intensity`) | `IITKGP-SEHSC` (`eval` / aux) | Validity / Proxy Status |
|---|---|---|---|---|
| `calm_cooperative` | `N`, or `H` with `VoiceLevel < 65` | `neutral`, `calm`, `happy (normal)` | `neutral` | Direct public match |
| `stressed` *(proxy)* | `F` with `VoiceLevel < 60`, or `A`/`D` `< 45` | `fearful (normal)` / `angry,disgust (normal)` | `happy` (eval only; `6-cls` aux) | **Constructed proxy** (`§6`) |
| `angry` | `A` or `D` with `VoiceLevel >= 45` | `angry` / `disgust (strong)` | `angry`, `disgust` | Direct public match |
| `resigned` *(proxy)* | `S` with `VoiceLevel < 50` | `sad (normal)` | `fearful` / excluded from binary `1/0` | **Constructed proxy** (`§6`) |
| `distressed` | `S` with `VoiceLevel >= 50`, or `F >= 60` | `sad (strong)` / `fearful (strong)` | `sad` (`binary_distress=1`) | Direct high-intensity match |

### 2.2 Blind 3-Rater Indian Annotation Protocol & Pass-1 → Pass-2 Scale Clarification (`constraints.md` §3.4)

In [annotate_cli.py](../eval/annotate_cli.py), three raters (`R1`, `R2`, `R3`) independently annotated all `148` consented clips in `local_audio/` (`7` speakers `6M+1F`, `444` total ratings) under strict **audio-only blinding** in per-rater deterministic shuffled order (`seed=42`, zero filenames or speaker IDs). **Pass-1 raw auditing** exposed a Valence scale-clarity flaw on `angry` clips (several raters treated `+0.8` "Cheerful" as *high intensity*, giving `Pass-1 Valence α = 0.4777` overall and `-0.2561` on `angry`). We relabeled the UI anchors (`-0.4 = Anxious/Irritated/Angry`, `+0.8 = Cheerful/Happy (never angry)`), added an inline sign-mismatch confirmation guard, and ran blind `--recheck-flagged` **Pass-2** mixing flagged clips with randomized calm decoys (`R1: 31+10, R2: 9+5, R3: 3+5`, `0` remaining flags; calm decoy exact-state test-retest `100% / 80% / 40%`), permanently archiving both passes in [indian_human_rater_report.json](../eval/indian_human_rater_report.json). Krippendorff's α improved across every axis (`Pass-1 → Pass-2`): **Arousal `0.8097 → 0.8167`**, **Binary Distressed `0.8289 → 0.8409`**, **5-Class `0.6535 → 0.6931`**, and **Valence `0.4777 → 0.6892`**, with **`8/8` (`100%`)** contradiction unanimity, a human majority ceiling of `42.9%` on `resigned` vs elicited prompts, and sole female `SPK_07` acting flatness (`α_A = 0.1545`).

![AMR-NB CELP Feature Distortion Audit](figs/amr_nb_distortion_audit.png)

---

## 3. Architecture Progression (`v5.2` → `v6.0` → `v7.0`), Causal Baseline & `call_sim_v2`

- **Hybrid `v7.0` Perception Stack (`#D-15`, `#D-16`):** Parallel CPU pipeline (`94.7 ms p50 / 105.5 ms p95`, `107` calls/64c WAL `FULL`) fusing warm-started 6-layer PSTN SSL **`ssl_pstn_6l_v7_fp32.onnx`** (`364.0 MB`, `7.63e-6` ONNX parity, fine-tuned `L3..L5` with `11` teacher-KD base + `2` same-speaker Meta EARS contrastive `(distress, anger/calm)` pairs + `3` transition windows per microbatch, `cls5_mask=0` on EARS/stream) + orthogonal `v4.1` **`dual_branch_fp32.onnx`** (`pcen_v2_8k`) + `egemaps_gbdt_5cls.onnx` (`w_ssl_cls=0.55, w_gbdt_cls=0.35, w_ssl_bin=0.75`).
- **Gated Empirical-Bayes Causal Speaker Baseline (`runtime/stream_engine.py`, `rho=0.28`):** Updates ONLY on calm voiced windows (`p_raw < 0.25`, preventing `t=0` distressed self-cancellation; cleared on `withdraw_consent_now()`), pulling high-baseline conversational EARS calm logits down from `-1.8937` to `-2.2821` (`cal_mu=-4.2089`).
- **Duration-Robust SafetyGate Sweep (`eval/sweep_operating_point.py`):** Replaced CUSUM (which false-accumulated `41.0%` FAR on 50–60 s calls) with Poisson duration-scaled FAR caps across `51/51` base val (`<= 6%`) + `32/32` EARS val (`<= 1/32`) and canonical **`k=5/7`** persistence (`tau=0.55, tau_hi=0.95, ema=0.65`).

### 3.1 Speaker Normalization & Demographic Proxy Mitigation (`constraints.md` §3.2)

To separate genuine vocal distress from immutable speaker physiology (pitch, vocal tract, age, handset gain) without turning normalization into a gender/age proxy:
- **Zero-Feedback Prior-Clamped Causal Normalization (`PriorClampedNormaliser`, [normaliser.py](../runtime/normaliser.py)):** Using speaker-equalized, codec-degraded training priors `(mu_pop, sigma_pop)` (`priors_egemaps_8k.npz`), a slow causal EWMA (`alpha=0.04`, `shrink_windows=5`) adapts **strictly anatomical channels** (`F0=0, loudness=10, F1=40, F2=46, F3=52`) clamped within `mu_0 ± 1.0*sigma_0` (preserving `t=0` crying with zero model-output feedback), while **vocal-pathology channels** (`jitter=30, shimmer=32, HNR=34`) remain global codec-matched z-scores (`[z_bounded, z_global_anat] = 93-d`).
- **ONNX-Traceable Demographic & Codec Sanitizer (`build_egemaps_sanitizer_matrix()`, `SANITIZE_ZERO_INDICES`):** Converts absolute `F0` percentiles (`2..4`) to pitch-relative offsets (`x[2:5] - x[88]`), zeroes raw global anatomical shortcuts (`88..92`) that leak speaker gender/age pitch/formants, zeroes mic-gain/AMR-NB loudness/dBp channels (`12..19, 87`) and low-survival jitter (`30..31`), and pairs with train-time Equal-Opportunity logit-gap loss + causal baseline `rho=0.28`, cutting EN Gender UAR gap `0.1155` (`v5.2`) → **`0.0596`** (`v7.0`) and Age UAR gap `0.2142` → **`0.1975`**.

- **Realistic 50–60 s Unseen `Meta EARS` + `SIMSAMU` Benchmark (`eval/call_sim_v2.py`):**

| `call_sim_v2` Benchmark (External Unseen Speakers) | Locked `v6.0` (`tau=0.30, rho=0`) | Promoted `v7.0` (`tau=0.55, rho=0.28`) | Delta |
|---|---:|---:|---:|
| **Meta EARS Track B** (`20` spk `p088..p107`, `200` calls, `47.6 s`) | | | |
| Window AUROC / Window PR-AUC (`n=7,268` voiced win) | `0.6316` / `0.4860` | **`0.7680`** / **`0.6660`** | **`+13.64` / `+18.00 pp`** |
| Deployed Call Recall (`clean / noisy`) | `37.0%` (`50% / 24%`) | **`52.0%`** (`66% / 38%`) | **`+15.0 pp`** |
| Deployed Full FAR / Exposure FAR / **`Anger FAR`** | `11.0%` / `7.5%` / `20.0%` | **`3.0%`** / **`4.0%`** / **`0.0%`** | **`-8.0` / `-3.5` / `-20.0 pp`** |
| Style Recall (`distress / fear / pain / sadness`) | `56% / 16% / 44% / 32%` | **`64% / 40% / 68% / 36%`** | `+8 / +24 / +24 / +4 pp` |
| **SIMSAMU Track C** (`61` native `8 kHz` calls, `76–106 s`) | `0%` calm `R-DIS` (`auroc_mean 0.698`) | **`0%` calm/angry `R-DIS`** (`0.730`) | `auroc +0.032` |

![Model Progression Across 50-60s Meta EARS, AMR-NB, and Core Benchmarks](figs/v70_benchmark_progression.png)

![Paired Speaker Bootstrap and Phase 2/3 Break-Even ROI Diagnostics](figs/roi_and_bootstrap_diagnostics.png)

---

## 4. `SafetyGate` & Hardened CRM Staging Architecture (`Probes AA–AK`)

Model scores never execute CRM actions. Instead, [policy_engine.py](../runtime/policy_engine.py) (**`168/168 = 100.0%` `SafetyGate` + `43/43 = 100.0%` `crm_policy.py` = `211/211` AST mutants killed**) emits `(trigger_reason, latched, ctx)` into [crm_policy.py](../runtime/crm_policy.py) (`eqlizer-crm-policy-v1.0`), adding `#D-17` 2-window non-latching circumplex fallbacks for `R-HARDSHIP` (`A<=0.10, V<=-0.20, p_res>=0.08`, streak `2`) and `R-ELEVATED` (`A>=0.35, V<=0.05, p_str>=0.15`, streak `2`), shipped `R-DEESCALATION-FAILED → R-DISTRESS` one-time promotion, `R-SILENCE-WAIT` streak decay, and [outbox_relay/worker.py](../outbox_relay/worker.py) transactional dry-run/HTTP relay. It freezes an immutable `StagedCrmSpec` across configurable DPD bands (`0..79` 7d ticket, `80..88` 24h callback (`CONFIRMED_PRIORITY_CALLBACK`), `89..90` 4h same-day review, `>=91` 72h post-threshold review) over `SQLite WAL` Schema v3 (`PRAGMA synchronous=FULL`, `LockStateConflictError`, SHA-256 `request_hash`, call-atomic 5-table + `call_legal_holds` DPDP erasure, and RAM withdrawal flush verified by **`113/113` passing pytest cases (`0` skipped)**).

![EQlizer v7.0 Zero-ASR Perception, Lean SafetyGate Kernel & Hardened CRM Staging Architecture](figs/crm_architecture_flow.png)

### 4.1 Agent-Side Conduct Monitoring (Stretch Goal #2, `constraints.md` §2.3)

[batch_qa.py](../runtime/batch_qa.py) separates two strict DPDP-clean QA modes to support RBI Fair Practices Code agent supervision without mixing borrower consent scopes:
- **`ivr_consented_borrower`:** Evaluates borrower channel (`ch 0`) ONLY when paired with a verified per-call `--consent-manifest` (`affect_analysis=True`; fails closed with `ValueError` if omitted).
- **`agent_conduct_only`:** Enforces **strict stereo channel-1 isolation** (`_read_channel_8k(..., channel_idx=1, require_stereo=True)` — raises `ValueError` and refuses mono mixed audio containing unconsented borrower speech). Under employer QA authority (`ema_alpha=0.45`), it scores agent hostility/tone breaches (`R-AGENT-HOSTILITY` → `AGENT_CONDUCT_SUPERVISOR_REVIEW` on `>=3` elevated or `>=2` `p_angry >= 0.70` windows; `R-AGENT-ELEVATED` → `AGENT_CONDUCT_COACHING_FLAG`; `R-AGENT-LOW-SNR`; `R-AGENT-CORRUPT-AUDIO`; `R-AGENT-NORMAL`) with **`crm_stage_code="NONE"` and `cross_call_lock=False`**, never invoking borrower `SafetyGate` or borrower locks.

---

## 5. DPDP Act 2023, Structural Safety & Ethics Governance (`constraints.md` §3.6 & §8)

- **Zero-ASR Data Minimization:** [test_no_asr.py](../tests/test_no_asr.py) statically enforces via AST inspection that `runtime/` imports zero ASR, Whisper, transcript, or external network libraries; SQLite `audit_logs` stores **zero audio, transcript, or PII columns**, identifying callers strictly by opaque `borrower_token` hashes with zero paid external APIs and informed written consent for all volunteer `local_audio/` recordings (gitignored).
- **Granular Consent, Live Withdrawal RAM Flush & Schema v3 Erasure (DPDP §6):** Bilingual EN/HI IVR consent separates call recording from `affect_analysis`. Triggering `withdraw_consent_now()` immediately routes to `NO_INFERENCE_HUMAN_QUEUE`, preserves any already-latched vulnerability protection, and resets in-RAM DSP/speaker state (audio ring buffer, bandpass `_zi`, `PriorClampedNormaliser` EWMA, causal baseline `_cb_sum/_cb_cnt`, affect EMA). Unheld calls erase cleanly across all 5 SQLite tables while `call_legal_holds` supports TTL expiry and DPO `release_legal_hold()`.
- **Code-Level Structural Protection (`constraints.md` §3.6):** Deterministic `SafetyGate` exposes **no `reset()` or `unlatch()` method** — once `R-DISTRESS` latches, `"continue"` or `"escalate"` actions are mathematically unreachable regardless of subsequent audio or telemetry, verified across `10,000` adversarial fuzz sequences, Hypothesis property sweeps, **`113/113` passing pytest tests**, and **`211/211` (`100.0%`) AST mutants killed**. Cross-call account locks persist **strictly for `R-DISTRESS`** (`SOFT_BOT_SUPPRESSION` → 1-click agent-confirmed hard cool-off/review; never for anger, low SNR, or software faults).

---

## 6. Official 7-Metric Summary (`make reproduce`, `results_summary_table.md`, `eval/*.json`)

| # | Official Metric (`constraints.md` §5) | EQlizer `v5.2` → `v6.0` | Promoted `v7.0` Value | Test Split & Baseline |
|---:|---|---:|---:|---|
| 1a | **Arousal CCC** | `0.6562` → `0.7326` | **`0.7339`** *(EN proxy)*; **`0.6839`** *(IN human GT)* `(T0: 0.6166)` | EN `n=1,217` (Russell proxy from discrete labels) vs Ridge `0.5577`; **Indian `SPK_03..07` `n=104` (3-rater continuous GT, `α=0.8167`)** |
| 1b | **Valence CCC** | `0.5419` → `0.6788` | **`0.6826`** *(EN proxy)*; **`0.6640`** *(IN human GT)* `(T0: 0.4797)` | EN `n=1,217` (Russell proxy from discrete labels) vs Ridge `0.3438`; **Indian `SPK_03..07` `n=104` (3-rater continuous GT, `α=0.6892`)** |
| 2 | **Discrete 5-Class UAR & Binary** | `0.5432` → `0.5526` (`PR 0.552`) | **`0.5450`** (`PR 0.5468, AUC 0.8764`); HI PR **`0.7900`** | EN vs LogReg `0.4928` (`p=0.169`); HI `0.5542` |
| 3 | **Content-Invariance** | `0.4234` → `0.4676` | **`0.4723`** (`+0.2223`); Rev `r=0.8454`; probe `0.2135` | `CREMA-D` matched (`n=192`, text `0.2500`) |
| 4 | **PTP Credibility (Stretch)** | not attempted | **not attempted** *(gated per `DECISIONS.md`)* | — |
| 5 | **Call Distress Recall @ FAR** | `23.3%@13.3%` → `30.0%@10.0%` | `n=30` **`30.0%` @ `0.00%` FAR** (`+₹87.8k` @ ₹0–500 slip); `n=100` **`38.0%` @ `2.0%` FAR**; `EARS` `52.0% @ 3.0%` | Crossfaded `n=30/100` (`tau=0.55, k=5/7`) + `EARS` (`n=200`) / `SIMSAMU` (`0%` FAR) |
| 6 | **Fairness Gaps (`tau=0.55`)** | EN Gen `0.1155` → `0.0883` | EN Gen UAR **`0.0596`** (`Dis 0.1863`); Age **`0.1975`**; HI UAR `0.1270` (`Dis 0.4000`, `low_spk`) | `22` spk CIs (`eval/fairness_results.json`) |
| 7 | **CPU Streaming Latency** | `40.2 / 42.8` → `93.9 / 102.9` | **`p50 = 94.7 ms`, `p95 = 105.5 ms`**, `107` calls/64c | `295` 1 Hz chunks (WAL `FULL`) vs WavLM `1,867 ms` |

> **Blind 3-Rater Indian Held-Out Supplement (`SPK_03..07`, `n=104`, `eval/indian_human_rater_report.json`):** Arousal CCC `0.6839`, Valence CCC `0.6640`, raw 5-class UAR `0.4569` → 2-speaker post-hoc calibrated UAR **`0.5408`** (`stressed 47.4%`, `resigned 55.6%`, `distressed 72.2%`), binary distress AUROC **`0.9557`**.

---

## 7. Top-5 Engineering Failure Register & Honest Trade-Offs

1. **Trade-Offs vs `v6.0` on Short Synthetic / Clip Metrics:** EN UAR ticked `-0.0076` (`0.5526 → 0.5450`), G.711 `IITKGP neutral→distressed` rose `6.67% → 8.33%` (`5.00%` in `indian_eval`), and `n=100` short `call_sim` recall traded `48.0% @ 9.0% FAR → 38.0% @ 2.0% FAR` (because prioritizing ultra-low FAR & positive slippage ROI drops short 9.9 s `CREMA-D` half-calls cleanly while crushing `Meta EARS` `52.0% @ 3.0% FAR / 0% anger FAR`).
2. **Zero-Shot Indian Prior Compression & Subgroup Caps (`#D-17`):** Raw zero-shot `argmax` under-predicts Indian `stressed` & `resigned` (`0.0%`) due to Western class-prior shift, mitigated without retraining via `#D-17` 2-window circumplex `R-HARDSHIP`/`R-ELEVATED` routing in `SafetyGate` (verified live at 1 Hz on Indian `G.711` clips with `0%` false triggers on calm clips) and 2-speaker post-hoc calibration (`54.08%` UAR, `47.4%` stressed, `55.6%` resigned); raw zero-shot `argmax` recovery remains future multi-speaker Indian training work, alongside subgroup caps: Hindi `Gender Distress Δ = 0.4000` (`2M+2F`), Age `50+` `n=1`, and `local_audio` female `SPK_07` `n=1` (`low_speaker_sample_warning: true`).
3. **Commercial Licensing Firewall (`#D-16`):** `Meta EARS` (`CC-BY-NC-4.0`) and `audEERING` SSL (`CC-BY-NC-SA-4.0`) plus `RAVDESS`/`IITKGP`/`URDU`/`openSMILE` restrict commercial use; production deployment requires swapping to an Apache-2.0/MIT SSL backbone trained on commercial-clean data (or `models_v5_2_backup/` / C++ DSP).
4. **Live Telephony Trunking & Production CRM Endpoints:** `call_sim_v2` evaluates 50–106 s `Meta EARS` + `SIMSAMU` calls and `outbox_relay/worker.py` ships a tested transactional dry-run/HTTP webhook relay, while live SIP/RTP telephony trunking and live NBFC CRM production endpoints remain post-hackathon integration scope.
5. **Post-Hackathon Calibration & Production Hardening:** `#D-09`/`#D-17` `SafetyGate` items (`R-DEESCALATION-FAILED → R-DISTRESS`, `R-SILENCE-WAIT` streak decay, and non-latching 2-window circumplex `R-HARDSHIP`/`R-ELEVATED` hysteresis) are shipped and mutation-tested (`211/211`); remaining post-hackathon work is multi-speaker Indian fine-tuning (removing reliance on 2-speaker post-hoc calibration), expanding female/50+ Indian speaker coverage, and field A/B threshold calibration.
