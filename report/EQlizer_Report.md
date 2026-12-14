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
- **3-Rater Blind Indian Audit (`local_audio/`, `n=148`, `eval/indian_human_rater_report.json`):** Pass-2 clarified **Krippendorff's α**: Arousal **`0.8167`**, Binary Distressed **`0.8409`**, 5-Class **`0.6931`**, Valence **`0.6892`**, with **`8/8` (`100%`)** contradiction match. Zero-shot `v7.0` hits **all-148 binary AUROC `0.9493` / PR-AUC `0.8311`** (`0.9375` / `0.8242` under `G.711`, `contradiction_8 = 75.0%`) and **held-out `SPK_03..07`** (`n=104`) **AUROC `0.9557` / PR-AUC `0.8522`** (`66.67%` recall @ **`2.33%` clip FAR** vs `v6.0` `4.65%`).
- **Codec & `AMR-NB 4.75k` Audit (`eval/codec_audit_results.json`):** Unseen `G.711 A-law` + `AMR-NB 4.75k` (`eval/degrade.py`): HNR (`ρ=0.864`) & F0 (`ρ=0.749`) survive while Loudness shifts `1.54σ`; `v7.0` codec hardening (`4-bit`/`3-bit`, `350–2950 Hz`, `20 ms` PLC, mild VTLN) cuts `IITKGP` `AMR-NB 4.75k` `neutral -> distressed` drift from `20.83%` (`v6.0`) to **`14.17%`** (`-6.66 pp`).

![AMR-NB CELP Feature Distortion Audit](figs/amr_nb_distortion_audit.png)

---

## 3. Architecture Progression (`v5.2` → `v6.0` → `v7.0`), Causal Baseline & `call_sim_v2`

- **Hybrid `v7.0` Perception Stack (`#D-15`, `#D-16`):** Parallel CPU pipeline (`94.7 ms p50 / 105.5 ms p95`, `107` calls/64c WAL `FULL`) fusing warm-started 6-layer PSTN SSL **`ssl_pstn_6l_v7_fp32.onnx`** (`364.0 MB`, `7.63e-6` ONNX parity, fine-tuned `L3..L5` with `11` teacher-KD base + `2` same-speaker Meta EARS contrastive `(distress, anger/calm)` pairs + `3` transition windows per microbatch, `cls5_mask=0` on EARS/stream) + orthogonal `v4.1` **`dual_branch_fp32.onnx`** (`pcen_v2_8k`) + `egemaps_gbdt_5cls.onnx` (`w_ssl_cls=0.55, w_gbdt_cls=0.35, w_ssl_bin=0.75`).
- **Gated Empirical-Bayes Causal Speaker Baseline (`runtime/stream_engine.py`, `rho=0.28`):** Updates ONLY on calm voiced windows (`p_raw < 0.25`, preventing `t=0` distressed self-cancellation; cleared on `withdraw_consent_now()`), pulling high-baseline conversational EARS calm logits down from `-1.8937` to `-2.3079` (`cal_mu=-4.2089`).
- **Duration-Robust SafetyGate Sweep (`eval/sweep_operating_point.py`):** Replaced CUSUM (which false-accumulated `41.0%` FAR on 50–60 s calls) with Poisson duration-scaled FAR caps across `51/51` base val (`<= 6%`) + `32/32` EARS val (`<= 1/32`) and canonical **`k=5/7`** persistence (`tau=0.55, tau_hi=0.95, ema=0.65`).
- **Realistic 50–60 s Unseen `Meta EARS` + `SIMSAMU` Benchmark (`eval/call_sim_v2.py`):**

| `call_sim_v2` Benchmark (External Unseen Speakers) | Locked `v6.0` (`tau=0.30, rho=0`) | Promoted `v7.0` (`tau=0.55, rho=0.28`) | Delta |
|---|---:|---:|---:|
| **Meta EARS Track B** (`20` spk `p088..p107`, `200` calls, `47.6 s`) | | | |
| Window AUROC / Window PR-AUC (`n=7,268` voiced win) | `0.6316` / `0.4860` | **`0.7714`** / **`0.6700`** | **`+13.98` / `+18.40 pp`** |
| Deployed Call Recall (`clean / noisy`) | `37.0%` (`50% / 24%`) | **`52.0%`** (`66% / 38%`) | **`+15.0 pp`** |
| Deployed Full FAR / Exposure FAR / **`Anger FAR`** | `11.0%` / `7.5%` / `20.0%` | **`3.0%`** / **`4.0%`** / **`0.0%`** | **`-8.0` / `-3.5` / `-20.0 pp`** |
| Style Recall (`distress / fear / pain / sadness`) | `56% / 16% / 44% / 32%` | **`64% / 40% / 68% / 36%`** | `+8 / +24 / +24 / +4 pp` |
| **SIMSAMU Track C** (`61` native `8 kHz` calls, `76–106 s`) | `0%` calm `R-DIS` (`auroc_mean 0.698`) | **`0%` calm/angry `R-DIS`** (`0.706`) | `auroc +0.008` |

![Model Progression Across 50-60s Meta EARS, AMR-NB, and Core Benchmarks](figs/v70_benchmark_progression.png)

![Paired Speaker Bootstrap and Phase 2/3 Break-Even ROI Diagnostics](figs/roi_and_bootstrap_diagnostics.png)

---

## 4. `SafetyGate` & Hardened CRM Staging Architecture (`Probes AA–AK`)

Model scores never execute CRM actions. Instead, [policy_engine.py](../runtime/policy_engine.py) (`137/137 = 100.0%` AST mutants killed, unchanged from `v5.2/v6.0`) emits `(trigger_reason, latched, ctx)` into [crm_policy.py](../runtime/crm_policy.py) (`eqlizer-crm-policy-v1.0`), freezing an immutable `StagedCrmSpec` across configurable DPD bands (`0..79` 7d ticket, `80..88` 24h callback, `89..90` 4h same-day review, `>=91` 72h post-threshold review) over `SQLite WAL` (`PRAGMA synchronous=FULL`, `LockStateConflictError`, SHA-256 `request_hash`, call-atomic 5-table DPDP erasure with `legal_hold=1`, and RAM baseline/EMA withdrawal flush verified by `91/91` pytest).

![EQlizer v7.0 Zero-ASR Perception, Lean SafetyGate Kernel & Hardened CRM Staging Architecture](figs/crm_architecture_flow.png)

---

## 5. Official 7-Metric Summary (`results_summary_table.md`, `eval/*.json`)

| # | Official Metric (`constraints.md` §5) | EQlizer `v5.2` → `v6.0` | Promoted `v7.0` Value | Test Split & Baseline |
|---:|---|---:|---:|---|
| 1a | **Arousal CCC** | `0.6562` → `0.7326` | **`0.7348`** (Tier-0: `0.6166`) | EN (`n=1,217`, `18` spk) vs Ridge `0.5577` |
| 1b | **Valence CCC** | `0.5419` → `0.6788` | **`0.6832`** (Tier-0: `0.4797`) | EN (`n=1,217`, `18` spk) vs Ridge `0.3438` |
| 2 | **Discrete 5-Class UAR & Binary** | `0.5432` → `0.5526` (`PR 0.552`) | **`0.5483`** (`PR 0.5459, AUC 0.8766`); HI PR **`0.7901`** | EN vs LogReg `0.4928` (`p=0.169`); HI `0.5531` |
| 3 | **Content-Invariance** | `0.4234` → `0.4676` | **`0.4723`** (`+0.2223`); Rev `r=0.8454`; probe `0.2135` | `CREMA-D` matched (`n=192`, text `0.2500`) |
| 4 | **PTP Credibility (Stretch)** | not attempted | **not attempted** *(gated per `DECISIONS.md`)* | — |
| 5 | **Call Distress Recall @ FAR** | `23.3%@13.3%` → `30.0%@10.0%` | `n=30` **`30.0%` @ `0.00%` FAR** (`+₹87.8k` @ ₹0–500 slip); `n=100` **`38.0%` @ `2.0%` FAR** | Crossfaded held-out calls (`tau=0.55, k=5/7`) |
| 6 | **Fairness Gaps (`tau=0.55`)** | EN Gen `0.1155` → `0.0883` | EN Gen UAR **`0.0596`** (`Dis 0.1863`); Age **`0.1975`**; HI UAR `0.1270` (`Dis 0.4000`, `low_spk`) | `22` spk CIs (`eval/fairness_results.json`) |
| 7 | **CPU Streaming Latency** | `40.2 / 42.8` → `93.9 / 102.9` | **`p50 = 94.7 ms`, `p95 = 105.5 ms`**, `107` calls/64c | `295` 1 Hz chunks (WAL `FULL`) vs WavLM `1,867 ms` |

---

## 6. Top-5 Engineering Failure Register & Honest Trade-Offs

1. **Trade-Offs vs `v6.0` on Short Synthetic / Clip Metrics:** EN UAR ticked `-0.0043` (`0.5526 → 0.5483`), G.711 `IITKGP neutral→distressed` rose `6.67% → 8.33%` (`5.00%` in `indian_eval`), and `n=100` short `call_sim` recall traded `48.0% @ 9.0% FAR → 38.0% @ 2.0% FAR` (because prioritizing ultra-low FAR & positive slippage ROI drops short 9.9 s `CREMA-D` half-calls cleanly while crushing `Meta EARS` `52.0% @ 3.0% FAR / 0% anger FAR`).
2. **Zero-Shot Indian Proxy & Subgroup Caps:** On `local_audio/` `G.711`, `stressed` & `resigned` remain `0.0%` (`R-HARDSHIP` inactive), Hindi `Gender Distress Δ = 0.4000` (`2M+2F`), Age `50+` `n=1`, and `local_audio` female `SPK_07` `n=1` (`low_speaker_sample_warning: true`).
3. **Commercial Licensing Firewall (`#D-16`):** `Meta EARS` (`CC-BY-NC-4.0`) and `audEERING` SSL (`CC-BY-NC-SA-4.0`) plus `RAVDESS`/`IITKGP`/`URDU`/`openSMILE` restrict commercial use; production deployment requires swapping to an Apache-2.0/MIT SSL backbone trained on commercial-clean data (or `models_v5_2_backup/` / C++ DSP).
4. **Live Uncut Calls & Outbox Workers:** `call_sim_v2` evaluates 50–106 s `Meta EARS` + `SIMSAMU` calls, while live telephony RTP trunking and downstream CRM webhook outbox workers remain post-hackathon scope.
5. **Deferred CRM Refinements (`#D-09`):** `R-DEESCALATION-FAILED → R-DISTRESS`, `R-HARDSHIP` hysteresis, and `R-SILENCE-WAIT` streak decay remain logged for post-hackathon hardening.
