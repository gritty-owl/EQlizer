# EQlizer v3.3.1 — Consolidated Senior Finance-ML Audit, Rubric Diagnostic & Hardened CRM Staging Plan (v3.1)

> **Revision:** **v3.1 (Final Pre-Execution Spec + Probe O & Probe E Solutions)** — incorporates all 17 peer-review corrections plus the val-calibrated `entropy_abstain_floor` (Issue 1 / Probe O) and narrow one-time `R-PERSISTENT-UNCERTAINTY -> R-DISTRESS` promotion (Issue 2 / Probe E) ahead of the **Monday Dec 14 code freeze** for Finals (15–18 Dec 2026).  
> **Audit Scope:** Full technical, ML, CRM-staging, RBI/DPDP compliance, BFSI unit-economics, reproducibility, and live-demo audit of `d:\EQlizer` (commit `e09643e` + working tree), consolidated with a parallel rubric evaluation against [constraints.md](../.skills/constraints.md) and **15 live CRM pipeline probes (Probes A–O)**.  
> **Live Verification Executed:** `pytest tests/` → **`60 passed, 9 warnings`**; [mutate_gate.py](../tests/mutate_gate.py) → **`93/93 killed (100.0%)`**; live ONNX ablation across `1,217` held-out EN test clips (`models/*.onnx`); live entropy test on [calm_ptp_amrnb_babble.wav](../demo/wavs/calm_ptp_amrnb_babble.wav); live DB inspection of `demo/eqlizer_demo.db` (`12` `locked_accounts` rows, **`0` current duplicate `(borrower_token, source_call_id)` pairs**).  
> **Historical Reference:** Preserves [HACKATHON_AUDIT_REPORT.md](HACKATHON_AUDIT_REPORT.md) (v3.1) untouched.

---

# Part 1: EQlizer v3.3.1 — Senior Finance-ML Oversight & Rubric Diagnostic

## 1.1 Executive Summary & Rubric Diagnostic Heuristic

### What Is Genuinely Strong
- **Safety-engineering shell:** Irreversible [SafetyGate](../runtime/policy_engine.py#L105-L400) (zero `reset()`/`unlatch()` methods), `10,000` adversarial post-latch fuzz sequences, static AST zero-ASR import check ([test_no_asr.py](../tests/test_no_asr.py)), and `93/93` (`100.0%`) AST mutants killed.
- **CPU latency & DSP discipline:** Honest kill-gating of WavLM (`1,867.3 ms p95`) and DistilHuBERT (`790.6 ms p95`) down to **`35.8 ms p50 / 38.9 ms p95`** on real disk SQLite WAL ([latency_report.json](../eval/latency_report.json)); real `libopencore_amrnb` CELP distortion audit ([codec_audit_results.json](../eval/codec_audit_results.json)); causal bandpass + cold-start `openSMILE` fix in [stream_engine.py](../runtime/stream_engine.py#L150-L175).
- **Progress since the prior v3.1 audit ([HACKATHON_AUDIT_REPORT.md](HACKATHON_AUDIT_REPORT.md)):** v3.2–v3.3.1 legitimately removed RMS-to-label leakage on `IITKGP-SEHSC`, added `2` Hindi speakers to `val`, added a Platt-calibrated binary distress head, promoted Dual-Branch + GBDT over Tier-0, separated Phase 1 Batch QA from Phase 2/3 live routing in [metrics.py](../eval/metrics.py#L114-L165), and fixed `ui_hold_sec` caution bypass.

### Core Diagnosis
The v3.3.1 migration left the repository in a **split-brain state between v3.1 docs and v3.3.1 code**, left **core CRM/audit/compliance bugs unresolved**, and introduced **v3.3 ML & evaluation regressions** — collapsing `resigned`/`stressed` to `0.0%` on Indian debt-collection calls, collapsing `66.2%` of Indian `AMR-NB 4.75k + 10 dB` calls into `angry`, dropping call-level distress recall to **`26.67%` @ `20.00%` full-call FAR (`1.99%` precision at `1.5%` prevalence)**, and widening subgroup distress disparities on small test speaker pools.

### Internal Rubric Diagnostic Heuristic: **`55.0 / 100`** (`constraints.md` §7)
> *Note on interpretation:* Because the parallel judge evaluation ran within the same model/context lineage, **`55.0 / 100`** should be treated strictly as an **internal ranking/diagnostic heuristic**, not an independent human-judge score prediction.

| Official Finals Pillar | Weight | Heuristic Score | Primary Deduction Drivers |
|---|---:|---:|---|
| **1. Performance against success metrics** | **30%** | **14.5 / 30** | Beats Ridge on EN CCC (`0.6629/0.5404`) and crushes 500 ms SLA (`38.9 ms p95`), **but** UAR (`0.4822`) is statistically tied with `LogReg` (`0.4941`) and below `#D-02` (`0.55`), hits `0.0%` recall on Indian `stressed`/`resigned`, collapses under AMR-NB (`0.2866` UAR, `12.5%` contradiction acc), achieves **`26.67%` call recall @ `20.00%` full-call FAR (`1.99%` precision)** / **`13.33%` exposure FAR (`2.96%` precision)** at `1.5%` prevalence, Hindi Valence CCC = `0.0722`, and shows `24.02 pp` EN / `45–50 pp` HI gender / `32.27 pp` age `31–50` disparities. |
| **2. Working prototype & live demo** | **25%** | **14.5 / 25** | Clean offline Streamlit UI, **but** lacks mandatory live mic / WAV upload (`constraints.md` §2.2), lacks ≤ 3 min backup video, `--cached` `calm_ptp_amrnb_babble` falsely latches `R-PERSISTENT-UNCERTAINTY` at 18 dB SNR, `--cached` consent kill-switch corrupts chart (`t_sec=1.0` duplicate + `NaN`), `--cached` uses North American RAVDESS instead of scripted Hindi pair, Tab 2 flashes **`−₹3,13,186`** ROI by default, and CRM staging/confirm bugs remain live. |
| **3. Rigour of evaluation** | **15%** | **8.5 / 15** | Speaker-disjoint splits & Wilson/cluster CIs are solid, **but** [cache_and_train_all.py](../train/cache_and_train_all.py) does not reproduce [dual_branch_results.json](../eval/dual_branch_results.json) or [ensemble_config.json](../models/ensemble_config.json) (linear vs Log-PoE & missing keys), `onnx` is missing from [requirements.txt](../requirements.txt), mandatory **Krippendorff's α is missing** (`20/148` clips by R1 only), `make reproduce` is incomplete and Windows-hardcoded, and 128-d GRL ablation tests Tier-0 instead of promoted Dual-Branch/GBDT. |
| **4. Responsible design** | **15%** | **11.0 / 15** | Best-in-class structural `SafetyGate`, **but** `erase_borrower()` wipes `confirmed_crm_events` & `agent_disputes` under retention hold, post-latch `R-CONSENT`/`R-HOURS` corrupts openers & drops retention flag, `batch_qa.py` fails open without `--consent-manifest` and runs distress locks on agent legs, `TIER2_LOW_SNR_QA` permanently blocks `TIER1_URGENT_DISTRESS` upgrades, and `dismiss_false_latch()` falsely logs cleared holds. |
| **5. Presentation & documentation** | **15%** | **6.5 / 15** | **Catastrophic v3.1↔v3.3 split-brain:** [EQlizer_Report.md](EQlizer_Report.md), [README.md](../README.md), [DECISIONS.md](../DECISIONS.md), and [DEMO_RUNBOOK.md](../DEMO_RUNBOOK.md) contradict [results_summary_table.md](results_summary_table.md) and `eval/*.json` on every single metric; no PDF report; missing dataset citations/licences (`constraints.md` §4 & §11) & paid-API declaration; Age `31–50` gap omitted. |
| **TOTAL** | **100%** | **55.0 / 100** | *Projected recovery with Stage 1–3 triage (`+12..16` + `+8..12` = **`75–83 / 100`** heuristic range).* |

---

## 1.2 Critical Documentation Split-Brain (`v3.1` Docs vs. `v3.3.1` Code & JSONs)

Any judge comparing [EQlizer_Report.md](EQlizer_Report.md) against [results_summary_table.md](results_summary_table.md) and `eval/*.json` will hit **9 immediate credibility-breaking contradictions**:

| Dimension | Claimed in `EQlizer_Report.md` / `README.md` / `DECISIONS.md` / `DEMO_RUNBOOK.md` (Stale v3.1) | Actual in `results_summary_table.md` / `eval/*.json` / Runtime Code (Current v3.3.1) | Citations |
|---|---|---|---|
| **Active Model & Files** | Tier-0 MLP default; `README` tells teammates to copy 3 files (`tier0`, `dual_branch`, `priors`) | Dual-Branch v3 + `<1 ms` HistGBDT ONNX Ensemble (requires 6 files in `models/`, incl. `egemaps_gbdt_*.onnx` + `ensemble_config.json`) | [README.md](../README.md#L92-L95), [model_onnx.py](../runtime/model_onnx.py#L100-L114), [app.py](../demo/app.py#L63-L70) |
| **Splits & Sample Warnings** | `9,691` clips (`1,721` test, `24` spk); IITKGP `4 train / 0 val / 6 test (3F+3M)`; Indian `13` spk (`9M+4F`), `low_speaker_sample_warning: false` | `11,083` base rows (`20,538` train views / `1,580` val / `1,937` test: `1,217` EN `18` spk + `720` HI `4` spk); IITKGP `4/2/4 (2F+2M)`; **`low_speaker_sample_warning: true` on every Indian slice** | [splits.py](../data/splits.py#L270-L284), [dual_branch_results.json](../eval/dual_branch_results.json#L2-L6), [indian_eval_results.json](../eval/indian_eval_results.json#L85-L120) |
| **5-Class UAR vs. Baseline** | Claims Dual-Branch (`0.4694`) beats `eGeMAPS+LogReg` (`0.4650`); Tier-0 `0.4624` | `eGeMAPS+LogReg` = `0.4941`, Ensemble = `0.4822`, DB standalone = `0.4330`, Tier-0 = `0.4033` *(statistical tie across 18 spk — needs paired bootstrap)* | [EQlizer_Report.md](EQlizer_Report.md#L72-L83), [tier0_results.json](../eval/tier0_results.json#L28-L37), [dual_branch_results.json](../eval/dual_branch_results.json#L52-L64) |
| **Arousal / Valence CCC** | `0.5616 / 0.4077` (Tier-0), `0.5535 / 0.4748` (DB) on `n=1,721` | **`0.6629 / 0.5404`** (Ensemble), `0.6429 / 0.4796` (Tier-0) on EN-only `n=1,217`; Hindi Valence CCC = **`0.0722`** | [EQlizer_Report.md](EQlizer_Report.md#L70-L71), [results_summary_table.md](results_summary_table.md#L7-L8), [fairness_results.json](../eval/fairness_results.json#L142) |
| **AMR-NB Indian Contradiction** | Claims **`100.0%`** AMR-NB contradiction distress recall, `0.3733` Indian AMR-NB UAR | **`12.5%` contradiction accuracy** (`25.0%` distress recall, **`0.0%` calm recall**), `local_audio` AMR-NB UAR = **`0.2866`** | [EQlizer_Report.md](EQlizer_Report.md#L73-L86), [indian_eval_results.json](../eval/indian_eval_results.json#L134-L189) |
| **Call-Level Distress Recall & FAR** | **`36.67%` @ `16.67%` FAR** (`tau=0.45, tau_hi=0.75, k=3, n=5`) | **`26.67%` @ `20.00%` non-distress FAR** (`13.33%` combined exposure FAR, `6.67%` premature, `tau=0.25, tau_hi=0.55, k=5, n=7`) | [EQlizer_Report.md](EQlizer_Report.md#L75), [operating_point_sweep.json](../eval/operating_point_sweep.json#L76-L122) |
| **BFSI ROI / 10k Calls** *(at `1.5%` prevalence)* | Claims **`+₹66,194`** net value (`3.24%` precision) | At `13.33%` exposure FAR (`1,313` FPs, **`2.96%` precision**, `~33` FPs/catch): `+₹15,066` (@ ₹0), **`−₹3,13,186`** (@ ₹250); at `20.00%` full-call FAR (`1,970` FPs, **`1.99%` precision**, `~49` FPs/catch): **`−₹16,470`** (@ ₹0), **`−₹5,08,970`** (@ ₹250) | [EQlizer_Report.md](EQlizer_Report.md#L18), [operating_point_sweep.json](../eval/operating_point_sweep.json#L128-L148), [app.py](../demo/app.py#L579-L584) |
| **Gender & Age Fairness** | Claims `24.43 pp` gap **"NOW RESOLVED"** → `8.06 pp` overall, **`< 10 pp` across every corpus** | **EN gender Δ = `24.02 pp`**, **Hindi gender Δ = `45.00 pp`** (`4` spk, dominated by `IITKGP_10`), **Age `31–50` Δ = `32.27 pp`** (omitted everywhere!) | [EQlizer_Report.md](EQlizer_Report.md#L76-L91), [fairness_results.json](../eval/fairness_results.json#L44-L256), [indian_eval_results.json](../eval/indian_eval_results.json#L115-L237) |
| **Latency & Test/Mutant Counts** | `p50=108.3 / p95=130.5 ms` (`458` calls/64c); `51`/`54`/`55` pytest; `73`/`89` mutants | **`p50=35.8 / p95=38.9 ms`** (`626` calls/64c); **`60` pytest passed**; **`93/93` (`100%`) mutants killed** | [latency_report.json](../eval/latency_report.json#L6-L12), live `pytest` & [mutate_gate.py](../tests/mutate_gate.py) |

---

## 1.3 ML Model Prediction Inaccuracies, Statistical Caveats & Root Causes

A direct ONNX inference breakdown across all `1,217` held-out EN test clips (`CREMA-D + RAVDESS`), plus inspection of [indian_eval_outputs.csv](../data/processed/indian_eval_outputs.csv) (`868` Indian clips) and [cache_and_train_all.py](../train/cache_and_train_all.py), exposes **9 root causes** — with strict statistical and empirical guardrails:

### Empirical ONNX Component Breakdown (`n = 1,217` Held-Out EN Test Clips, `18` Unseen Speakers)

| Model / Blend Variant | 5-Class UAR | `calm` (0) | `stressed` (1) | `angry` (2) | `resigned` (3) | `distressed` (4) | Bin Distress AUROC | Bin Distress PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `eGeMAPS + LogReg` | `0.4941` | — | — | — | — | — | — | — |
| **GBDT Standalone** (`egemaps_gbdt_*.onnx`) | `0.4954` | `0.6764` | `0.2910` | `0.6923` | **`0.4839`** | `0.3333` | `0.7934` | `0.3783` |
| **Dual-Branch NN Standalone** (`dual_branch_fp32.onnx`) | `0.4330` | `0.8597` | `0.2388` | `0.7692` | **`0.0000`** | `0.2973` | `0.7926` | `0.4232` |
| Linear Blend (`w_cls=0.55, w_bin=0.65`, in `cache_and_train_all.py`) | `0.4868` | `0.8139` | `0.2910` | `0.7195` | `0.2581` | `0.3514` | `0.8048` | `0.4208` |
| **Log-PoE Blend** (`runtime/model_onnx.py`, currently served) | `0.4822` | `0.8097` | `0.2910` | `0.7240` | **`0.2258`** | `0.3604` | `0.8073` | `0.4245` |

> **Statistical Guardrail (Do Not Overclaim):** With only `18` unseen EN test speakers (and speaker-cluster 95% CI `[0.4157, 0.5373]`), `0.4954` (`+0.13 pp` vs LogReg), `0.4941` (LogReg), and `0.4822` (`−1.19 pp` vs LogReg) are **statistical ties**. Do not claim *"beats LogReg"* or *"loses to LogReg"* as a hard effect without running a **paired speaker-level bootstrap** on `ΔUAR`.

### Root Causes in Code

1. **ML-01 (CRITICAL) — Log-PoE Multiplicative Veto & Suspected `resigned` Class-Weight Starvation**
   - **Where:** [cache_and_train_all.py](../train/cache_and_train_all.py#L373-L377), [model_onnx.py](../runtime/model_onnx.py#L134-L140).
   - **Mechanism:** `Dual-Branch NN` and `Tier-0` both get **`0.0000` (`0/31`)** recall on `resigned`. In EN train (`5,406` clips), `resigned` is `2.7%` (`146` vs `3,032` `calm`), while `cls_w` is capped at `2.80` (`1.93×` weight vs `calm`). *(Note: the `2.80` cap is a plausible hypothesis, currently untested as an isolated ablation.)* Meanwhile `egemaps_gbdt_5cls.onnx` uses full inverse weights (`L701`) and achieves `15/31` (`48.39%`) `resigned` recall (`7/31 = 22.58%` in Log-PoE; `8/31 = 25.81%` in linear).
   - **Verified Runtime Veto:** In `runtime/model_onnx.py:L136`, **Log-PoE** multiplies probabilities in log-space (`(1 - wc) * log(p_nn)`), so near-zero NN `p_resigned` vetoes GBDT. On `local_audio` (`G.711 A-law`), BOTH `stressed` (`0/28`) and `resigned` (`0/28`) columns in the 5×5 confusion matrix are all zeros ([indian_eval_results.json](../eval/indian_eval_results.json#L24-L60)), making `R-HARDSHIP` effectively dead on Indian callers.

2. **ML-02 (CRITICAL) — `egemaps_gbdt_bin.onnx` (`65%` Weight!) Was Trained With ZERO Hindi Speakers and Unmasked Loudness Columns**
   - **Where:** [cache_and_train_all.py](../train/cache_and_train_all.py#L687-L760), [ensemble_config.json](../models/ensemble_config.json#L3-L23), live ONNX tree inspection.
   - **Verified evidence:** `egemaps_gbdt_5cls.onnx` masked `abs_loud_cols = [12..19, 87, 89]` (`0` splits), **but `egemaps_gbdt_bin.onnx` splits on ALL 10 of them**, selected `gbdt_bin_hi_weight = 0.0` (`0` Hindi clips), and gets `0.3783` PR-AUC (`−4.49 pp` vs Dual-Branch NN's `0.4232`), yet receives **`65%` weight (`w_gbdt_bin = 0.65`)**. On `local_audio` at `tau = 0.25`, **`54/116` (`46.6%`)** of non-distressed Indian clips exceed `0.25`. Lowering `w_gbdt_bin` at runtime (tuned strictly on `split == 'val'`) requires zero retraining.

3. **ML-03 (CRITICAL) — 2:1 Hindi `angry` Anchor Bias Causes `71.4%` (`514/720`) of Unseen Hindi Clips to Predict `angry`**
   - **Where:** [cache_and_train_all.py](../train/cache_and_train_all.py#L391-L395), [L694-L702](../train/cache_and_train_all.py#L694-L702), [indian_eval_outputs.csv](../data/processed/indian_eval_outputs.csv).
   - **Mechanism:** 5-class Hindi anchors include `neutral` (`360` → `calm`) vs `angry + disgust` (`720` → `angry`) with `0` Hindi examples of the other 3 states (`514` `angry`, `137` `calm`, `56` `distressed`, `13` `stressed`, `0` `resigned` on the `720` test clips).

4. **ML-04 & Probe O (CRITICAL) — `AMR-NB 4.75k + 10 dB Babble` Collapse & Why Raising `T_gbdt` Backfires on Calm Calls**
   - **Where:** [cache_and_train_all.py](../train/cache_and_train_all.py#L123-L149), [indian_eval_results.json](../eval/indian_eval_results.json#L134-L189), [ensemble_config.json](../models/ensemble_config.json#L5).
   - **Verified Empirical Finding:** Training uses `AMR-NB 12.2k` on only `8%` of view 1 (`0%` babble/PLC), causing `local_audio` UAR to crash to `0.2866` (`66.2%` `angry`, `12.5%` contradiction acc). Crucially, **we tested raising `gbdt5_temperature` from `0.7664` to `1.0000` live on `demo/wavs/calm_ptp_amrnb_babble.wav` — and it BACKFIRED on Probe O**:
     - `log_poe`: `T = 0.7664` → `mean_ent = 0.9136` (`11/12 > 0.88`, latches `t = 9.0 s`) vs. **`T = 1.0000` → `mean_ent = 0.9244` (`12/12 > 0.88`, latches earlier at `t = 8.0 s`)**.
     - `linear`: `T = 0.7664` → `mean_ent = 0.9123` (`t = 9.0 s`) vs. **`T = 1.0000` → `mean_ent = 0.9233` (`12/12 > 0.88`, latches at `t = 8.0 s`)**.
   - **Design Consequence & Principled Val-Only Fix (Issue 1 — ~60–90 min, Zero Retraining):** One temperature knob cannot simultaneously suppress OOD overconfidence on `AMR-NB` collapse AND keep calm 2G calls below `norm_ent = 0.88`. **Do NOT assume `T >= 1.0` fixes Probe O**, **do NOT tune on `local_audio`**, and **do NOT fit a magic threshold to one WAV**. Instead, derive `entropy_abstain_floor` from the **lower tail of `p_distress` among true-distress validation windows**:
     1. Build a **`split == 'val'` streaming window table** through the production `StreamingSession` path (EMA `alpha = 0.45`, Stage 1 temperature) across clean `8 kHz`, `G.711 A-law`, `AMR-NB 12.2k` (`10–20 dB`), and `AMR-NB 7.4k` / `AMR-NB 4.75k + babble` (`10/15/20 dB`, noting explicitly in `DECISIONS.md` if `4.75k + babble` is included on `val` vs. kept codec-unseen), logging `(call_id, condition, label, snr_db, norm_ent, p_distress)`.
     2. Compute the **10th percentile of `p_distress` over true-distress windows** within each condition, take the **minimum across conditions** (so the weakest channel sets the floor), and round down coarsely (e.g., `0.04`).
     3. Evaluate a tiny `2`-point call-level grid (`floor × max_norm_entropy ∈ {0.88, 0.90}`) on `val` using the 8-consecutive-window rule, reporting calm `R-PERSISTENT-UNCERTAINTY` rates per condition with Wilson CIs and verifying true distress calls are not newly suppressed.
     4. Check `calm_ptp_amrnb_babble` **once**: if `0.05–0.10` sits below the val-derived floor, the false latch disappears; **if the floor lands `<= 0.03`, do NOT move it to force the demo to pass** — keep the latch and present it honestly as designed QA abstention.

5. **ML-05 (HIGH — Small-N Caveat) — Subgroup Fairness Gaps & Near-Zero Hindi Valence (`0.0722`)**
   - **Where:** [fairness_results.json](../eval/fairness_results.json#L44-L256), [indian_eval_results.json](../eval/indian_eval_results.json#L108-L243).
   - **Evidence & Statistical Scope:** EN gender distress Δ = `24.02 pp` (`F=47.8%` vs `M=23.8%`); Age `31–50` distress recall = `10.00%` vs `42.27%` for `18–30` (`32.27 pp` gap across `5` speakers / `10` distressed test clips — omitted from report/table); Hindi `IITKGP` gender distress Δ = `45.00 pp` (`F=53.3%` vs `M=8.3%`), **but `IITKGP` test has only `4` speakers (`2F+2M`) and is dominated by a single speaker (`IITKGP_10`)**. **Triage takeaway:** Do NOT spend pre-finals time retraining demographic weights on `4` Hindi speakers; **report honestly with speaker-cluster CIs and `low_speaker_sample_warning: true`**. Also `l_av` masks out all `IITKGP-SEHSC` rows (`L482, L605`), explaining Hindi `valence_ccc = 0.0722`.

6. **ML-06 (CRITICAL) — Precision (`2.96%` vs. `1.99%`), Break-Even FAR (`16.51%`) & Commercial Positioning**
   - **Where:** [sweep_operating_point.py](../eval/sweep_operating_point.py#L98-L215), [operating_point_sweep.json](../eval/operating_point_sweep.json#L76-L148).
   - **Exact Cost-Model Math (`1.5%` Distress Prevalence = `150` Distress / `9,850` Non-Distress per 10k Calls, `r_prevent = 10%`):**
     - At `26.67%` recall (`TP = 40`): each true catch saves `0.10 × ₹20,000 − ₹48 = ₹1,952` net; each false flag costs `₹48` review (`₹0` auto-freeze slippage). **Break-even FP count = `40 × 1,952 / 48 = 1,626.7` FPs → `16.51%` break-even FAR at `₹0` slippage.**
     - At `13.33%` combined-exposure FAR (`1,313` FPs): **`2.96%` precision** (`~33` FPs/catch), net = **`+₹15,066`** (@ ₹0) / **`−₹3,13,186`** (@ ₹250). *(Inside `16.51%` break-even at `₹0` slippage, though `FAR` CI `[6.9%, 24.2%]` straddles it.)*
     - At `20.00%` full-call FAR (`1,970` FPs): **`1.99%` precision** (`~49` FPs/catch — NOT 33!), review cost rises by `657 × ₹48 = ₹31,536`, yielding **`−₹16,470` even at `₹0` slippage** and **`−₹5,08,970`** at `₹250` slippage. Moreover, the `20.00%` FAR Wilson CI **`[9.5%, 37.3%]`** straddles the `16.51%` break-even.
   - **Mandatory Consequence:**
     1. Constrain validation `tau` selection to **`FAR <= 12–13%`** (strictly inside the `16.51%` break-even ceiling).
     2. **"Phase 1 QA" alone does not fix negative Phase 2/3 live ROI above `16.51%` FAR:** Clearly separate what **Phase 1 Post-Call Batch QA** adds (**`+₹35,000 / 10k`** standalone QA-coverage labor savings auditing `100%` of calls vs. `2–3%` manual sampling, independent of live bot routing) from **Phase 2/3 Human-Confirmed Copilot / Soft Bot Suppression** (which prevents `₹250` wrongful-freeze slippage and stays net-positive only when call-level `FAR < 16.51%`).

7. **ML-07 (CRITICAL) — Reproducibility Gaps (`cache_and_train_all.py`, `requirements.txt`, `Makefile`)**
   - `cache_and_train_all.py:L867-L890` evaluates test with linear blend (`0.4868`), whereas `dual_branch_results.json` has Log-PoE (`0.4822`) + undocumented keys (`blend_mode`, `gbdt5_dropped_abs_loudness_cols`, `neutral_to_calm_rate`, `neutral_to_angry_rate`). `export_gbdt_onnx.py` imports `onnx`, missing from `requirements.txt`. `Makefile` hardcodes Windows `.venv/Scripts/python.exe`.

8. **ML-08 (HIGH) — Content-Invariance Ablation Mismatch**
   - [invariance.py](../eval/invariance.py#L165-L226) runs the 128-d GRL ablation on `Tier0EGemapsMLP`, not `DualBranchAcousticNet`, and `55–65%` of live inference comes from un-debiased `HistGBDT` (`L346-L347` also duplicates UAR into `eqlizer_tier0_uar`).

9. **ML-09 (HIGH) — `X_traj` Cross-Clip Test Leakage & R1 Labeling Errors**
   - [fairness.py](../eval/fairness.py#L88) runs `transform_speaker_corpus(..., simulate_call_resets=False)` across all clips of a test speaker sequentially. Only `20/148` clips exist in [annotations_rater_R1.csv](../data/processed/annotations_rater_R1.csv), with valence-sign inversions (`L6`, `L20`).

---

## 1.4 Live Demo Landmines & Missing Deliverables

- **Live Demo Bugs ([app.py](../demo/app.py), [cached_traces.json](../demo/cached_traces.json)):**
  1. `--cached` `calm_ptp_amrnb_babble` falsely latches `R-PERSISTENT-UNCERTAINTY` at `t = 9.0 s` (`snr = 14–18.9 dB`, `distress_prob = 0.05–0.10`), missed because [test_e2e_demo.py](../tests/test_e2e_demo.py#L111) only checked `calm_ptp_clean_8k`.
  2. `--cached` `"Withdraw Voice Consent Now"` creates duplicate `t_sec = 1.0` + `NaN` `distress_prob`.
  3. Missing `st.file_uploader` + `st.audio_input` (`constraints.md` §2.2).
  4. Tab 2 displays `−₹313,186` default ROI (hardcoding `₹250` auto-freeze slippage) & unkeyed ROI sliders.
  5. `peak_out` masks `R-DISTRESS-CANDIDATE` and contradicts Tab 2; initial load auto-writes `eqlizer_demo.db`; sidebar changes drift from `last_ctx`; synthetic tones (`160/180 Hz`) sit below `300 Hz` bandpass; `--cached` plays North American RAVDESS instead of the scripted Hindi pair.
- **Missing Mandatory Deliverables:** `report/demo_backup.mp4` (≤ 3 min), multi-rater **Krippendorff's α**, and reconciled ≤ 6-page Technical Report PDF with dataset citations/licences (`CREMA-D` ODC-By, `RAVDESS` CC BY-NC-SA 4.0, `IITKGP-SEHSC` academic terms) + zero-paid-API note.

---

# Part 2: End-to-End CRM Staging Pipeline — Architectural Audit & Thin-Slice Implementation Plan

## 2.1 Root-Cause Diagnosis: Why Previous Audits Kept Finding New CRM Bugs

Studying [P0_BUG_REPORT_LOG.md](../P0_BUG_REPORT_LOG.md), [P1_BUG_REPORT_LOG.md](../P1_BUG_REPORT_LOG.md), [P2_BUG_REPORT_LOG.md](../P2_BUG_REPORT_LOG.md), and [HACKATHON_AUDIT_REPORT.md](HACKATHON_AUDIT_REPORT.md) alongside **15 live empirical probes (Probes A–O)** exposes **4 structural flaws**:

1. **Split-Brain Policy Resolution (Zero Single Source of Truth):** `policy_engine.py`, `dispatcher.py`, `audit_store.py`, and `demo/app.py` each independently re-evaluate `dpd_bucket >= 80`, parse prose substrings, and pick TTLs/endpoints. Putting endpoints/TTLs/openers inside `policy_engine.py` also bloats the safety kernel under 100% AST mutation testing with trivial constant-literal mutants.
2. **Automatic Hard Freeze Contradicts `1.99%–2.96%` Precision:** Persisting a 7-day account freeze automatically from `log_decision()` at `1.99%–2.96%` precision freezes ~33–49 healthy delinquent accounts per true catch (Judge Q5). In-call handoff (`latched_in_call=True`) is cheap and remains automatic; cross-call locks from `log_decision()` must default to **`SOFT_BOT_SUPPRESSION`** (explicit `soft_bot_suppression_hours = 24.0`, capped by any shorter band SLA; routes automated bot re-dials via `R-ACCOUNT-LOCK` to a human specialist without freezing human outreach) and only upgrade to **`CONFIRMED_HARD_COOLOFF`** inside `confirm_crm_action()` with explicit `confirmed_by=agent_id` — while **never resurrecting mid-call after supervisor resolution**.
3. **Half-Built Idempotency, Drift & Legacy DB Risk:** `confirmed_crm_events` lacks `idempotency_key`, `request_hash` conflict detection (computed strictly over **business intent, excluding actor `confirmed_by` and timestamps** so retries by a second agent replay cleanly rather than failing with `IdempotencyConflictError`), and outgoing `Idempotency-Key` headers; distress payloads omit `call_id`; `confirm` / `supervisor_resolve_lock` lack actor validation; and `UNIQUE(borrower_token, source_call_id)` requires **archiving** duplicates (`WHERE source_call_id IS NOT NULL`) before indexing + `BEGIN IMMEDIATE` + `PRAGMA synchronous=FULL` for CRM/lock/retention writes.
4. **Conflated Retention & Guard Bugs:** `erase_borrower()` destroys `confirmed_crm_events` and `agent_disputes` even under retention hold; post-latch `R-CONSENT` / `R-HOURS` drops `latch_reason`, `handoff_packet`, and retention flags; and DPDP retention must be framed accurately as a **minimal tokenized compliance decision record** under documented NBFC grievance-defense retention policy (not an automatic statutory "legal hold" triggered by an ML score, pending legal counsel sign-off).

---

## 2.2 Empirical Proof Matrix (15 Live Probes Executed on `e09643e`)

| Probe | Verified Failure Observed on Current Code | Thin-Slice Status | Exact Citation |
|---|---|---|---|
| **A** | `DPD = 90` stages `24h` callback (`dpd_at_expiry = 91.0`); `DPD = 105` gets `24h` TTL; distress payloads lack `call_id`. | **FIX NOW** | [policy_engine.py:L98-L102](../runtime/policy_engine.py#L98-L102), [audit_store.py:L186](../runtime/audit_store.py#L186), [dispatcher.py:L129-L152](../runtime/dispatcher.py#L129-L152) |
| **B** | Custom `GateConfig(dpd_npa_cliff=85)` at `DPD=82`: `SafetyGate` stages `7D`, `dispatcher` fires `24h`, `audit_store` writes `24h` TTL. | **FIX NOW** | [dispatcher.py:L137](../runtime/dispatcher.py#L137), [audit_store.py:L186](../runtime/audit_store.py#L186) |
| **C** | Decision staged at `DPD = 45`, confirmed with drifted `ctx(dpd_bucket=105)` → dispatches `npa-hardship-review` under `7D` label. | **FIX NOW** | [dispatcher.py:L129](../runtime/dispatcher.py#L129) |
| **D** | `dismiss_false_latch()` returns `cleared_uncertainty_hold=True` on `R-DEESCALATION-FAILED` & `R-CORRUPT-STATE` while gate stays latched. | **FIX NOW** | [dispatcher.py:L174-L193](../runtime/dispatcher.py#L174-L193) |
| **E** | `TIER2` uncertainty latch blocks subsequent `TIER1_URGENT_DISTRESS` crying upgrade. | **FIX NOW (Narrow 1-Time Promotion)** *(subject to Sunday 18:00 100%-mutant fallback cutoff)* | [policy_engine.py:L213-L214](../runtime/policy_engine.py#L213-L214) |
| **F** | Post-latch `R-CONSENT` on `R-DEESCALATION-FAILED` drops `latch_reason` → emits crying distress opener. | **FIX NOW** | [policy_engine.py:L181](../runtime/policy_engine.py#L181), [dispatcher.py:L58-L62](../runtime/dispatcher.py#L58-L62) |
| **G** | Supervisor resolves lock mid-call → next 1 Hz `log_decision()` silently re-inserts a fresh `R-DISTRESS` lock. *(Note: `supervisor_resolve_lock()` already soft-resolves via `UPDATE`, never `DELETE` — lock that invariant in tests!)* | **FIX NOW** | [audit_store.py:L181-L196](../runtime/audit_store.py#L181-L196), [L271-L281](../runtime/audit_store.py#L271-L281) |
| **H** | Re-dial on `R-ACCOUNT-LOCK` re-stages a fresh `STAGE_7D_COOLING_OFF` ticket and chains `('R-ACCOUNT-LOCK', 'R-ACCOUNT-LOCK')`. | **FIX NOW** | [policy_engine.py:L120-L156](../runtime/policy_engine.py#L120-L156) |
| **I** | Double-confirming writes 2 duplicate rows in `confirmed_crm_events` (no idempotency key or payload hash check). | **FIX NOW** | [audit_store.py:L199-L228](../runtime/audit_store.py#L199-L228) |
| **J** | `erase_borrower("B1")` under `legal_hold = 1` deletes `confirmed_crm_events` (`crm rows left = 0`). | **FIX NOW** | [audit_store.py:L313-L320](../runtime/audit_store.py#L313-L320) |
| **K** | `R-HARDSHIP` (`resigned`) ignores `DPD = 105` and fires on 1 frame. | **GUARD DPD > 90 NOW** *(defer `2-of-3` hysteresis)* | [policy_engine.py:L369-L384](../runtime/policy_engine.py#L369-L384) |
| **L** | `R-DISTRESS` stages hardship ticket with `policy_eligibility_check_required = False` even when `hardship_eligible = False`. | **FIX NOW** | [policy_engine.py:L144-L158](../runtime/policy_engine.py#L144-L158) |
| **M** | `StreamingSession.withdraw_consent_now()` post-latch logs `legal_hold = False`, drops `handoff_packet`, and `erase_call()` deletes the row. | **FIX NOW** | [stream_engine.py:L146-L148](../runtime/stream_engine.py#L146-L148) |
| **N** | `R-SILENCE-WAIT` freezes streaks; `batch_qa.py` fails open without manifest & runs distress gate on agent leg. | **DEFER** *(log as known limitation)* | [policy_engine.py:L224-L233](../runtime/policy_engine.py#L224-L233), [batch_qa.py:L165-L208](../runtime/batch_qa.py#L165-L208) |
| **O** | High 5-class entropy (`> 0.88`) latches `R-PERSISTENT-UNCERTAINTY` on 18 dB calm calls (`p_distress=0.05`). | **FIX NOW (Val-Calibrated `entropy_abstain_floor`)** *(10th-pct true-distress tail on degraded `val` views; keep latch if floor `<= 0.03`)* | [policy_engine.py:L310-L327](../runtime/policy_engine.py#L310-L327) |

---

## 2.3 Hardened Target Architecture (`runtime/crm_policy.py` + Lean Safety Kernel)

### Architectural Principle: **Lean Safety Kernel → Pure Policy Resolver → Immutable Spec → Idempotent Local Confirm**

```mermaid
flowchart LR
    OBS["WindowObservation + GateContext"] --> SG["SafetyGate (Lean Safety Kernel: 100% AST Mutated)"]
    SG -->|"emits trigger_reason, latched, ctx"| POL["runtime/crm_policy.py (POLICY_VERSION + Validated CrmPolicyConfig)"]
    POL -->|"resolves once"| SPEC["StagedCrmSpec (Parameterized Code, Endpoint, Operational TTL, Policy Version)"]
    SG -->|"one-shot SOFT_BOT_SUPPRESSION (BEGIN IMMEDIATE + INSERT OR IGNORE)"| AUD["DPDPAuditStore (SQLite WAL, sync=FULL for CRM/Locks)"]
    SPEC --> DISP["ActionDispatcher (Drift check + Intent SHA-256 request_hash + Idempotency-Key)"]
    DISP -->|"CONFIRMED_LOCAL / replayed:bool"| AUD
    DISP -->|"agent_confirm upgrades soft lock -> CONFIRMED_HARD_COOLOFF"| AUD
    SPEC --> UI["Streamlit Copilot (Context Drift Guard + Honest QA Dispute)"]
```

### Canonical Parameterized `CrmStageCode` Table (Configurable Internal NBFC Collection-Risk Policy)

> **Regulatory, Naming & Operational Contracts:**
> - **Not** "RBI IRACP bands" (IRACP governs asset classification/provisioning, and SMA-2 is `61–90 DPD`); these are **configurable internal NBFC collection-risk policy bands** (`CrmPolicyConfig`) constrained by RBI Fair Practices / RBC 2025 / MFI 2022 calling windows and empathetic borrower protection.
> - **`dpd_bucket` contract:** Explicitly defined as **exact `dpd_days: int >= 0`**.
> - **Zero TTLs baked into codes or endpoint paths:** Changing `cooloff_days` updates payload parameters without breaking code/URL semantics.
> - **No dead midnight cap:** Because `R-HOURS` blocks all calls past `19:00 IST` (`18:00` MFI), `24 - ist_hour >= 5 h`, so a `4 h` cap would never bind; and core-ledger DPD rolls over at midnight regardless of dialer suppression. The short `same_day_hours = 4.0` TTL (computed purely from UTC `now_ts`) exists strictly for **operational ticket/band freshness** before the next daily collection batch.
> - **Config invariants enforced in `CrmPolicyConfig.__post_init__`:**
>   - `cooloff_days >= 1` (prevents cool-off band overlapping `npa_threshold - 1` at `89`)
>   - `0 < npa_cliff <= npa_threshold - 2`
>   - `0.0 < same_day_hours <= priority_callback_hours <= 48.0` (prevents `72 h` from `DPD 88` spanning past `90`)
>   - `post_threshold_hours > 0.0` and `soft_bot_suppression_hours > 0.0`

| Trigger Reason | Internal NBFC Policy Band (`dpd_days`) | Parameterized `CrmStageCode` | `QueueTier` | Auto-Lock (`log_decision`) → On Agent Confirm | Parameterized Endpoint (`Idempotency-Key` header) |
|---|---|---|---|---|---|
| `R-DISTRESS` | `0 <= dpd < effective_cliff` (`min(npa_cliff, npa_threshold - cooloff_days)`, default `0..79`) | `STAGE_COOLING_OFF_AND_HARDSHIP_TICKET` | `TIER1_URGENT_DISTRESS` | `SOFT_BOT_SUPPRESSION` (`min(soft_bot_suppression_hours, band_sla)`) → `CONFIRMED_HARD_COOLOFF` (`cooloff_days * 24h`) | `POST /dialer/suppress-and-hardship-ticket` |
| `R-DISTRESS` | `effective_cliff <= dpd <= npa_threshold - 2` (default `80..88`, Pre-Threshold Escalation) | `STAGE_PRIORITY_HARDSHIP_CALLBACK` | `TIER1_URGENT_DISTRESS` | `SOFT_BOT_SUPPRESSION` → `CONFIRMED_HARD_COOLOFF` (`priority_callback_hours <= 48h`) | `POST /specialists/priority-hardship-callback` |
| `R-DISTRESS` | `npa_threshold - 1 <= dpd <= npa_threshold` (default `89..90`, Same-Day Boundary) | `STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW` | `TIER1_URGENT_DISTRESS` | `SOFT_BOT_SUPPRESSION` (`4h`) → `CONFIRMED_SAME_DAY_REVIEW` (`same_day_hours = 4h`) | `POST /specialists/same-day-hardship-review` |
| `R-DISTRESS` | `dpd > npa_threshold` (`>= 91`, Post-90 Governance) | `STAGE_POST_THRESHOLD_HARDSHIP_REVIEW` | `TIER1_URGENT_DISTRESS` | `SOFT_BOT_SUPPRESSION` (`24h`) → `CONFIRMED_POST_THRESHOLD_REVIEW` (`post_threshold_hours = 72h`) | `POST /specialists/post-threshold-hardship-review` |
| `R-ACCOUNT-LOCK` | Pre-existing active SQLite lock on bot re-dial (any `dpd`) | `STAGE_EXISTING_LOCK_SPECIALIST_ROUTING` | `TIER1_URGENT_DISTRESS` | `None` *(reuses existing lock; never renews/duplicates)* | `POST /specialists/route-existing-protected-account` |
| `R-HARDSHIP` | `dpd > npa_threshold` (`>= 91`, Post-90) | `LOG_HARDSHIP_REQUEST_FOR_CREDIT_REVIEW` | `NONE` | `None` *(forces credit review; never auto-surfaces performing restructuring above Day 90)* | `POST /crm/log-hardship-credit-review` |
| `R-HARDSHIP` | `dpd <= npa_threshold` & `hardship_eligible=True/False` | `SURFACE_POLICY_APPROVED_HARDSHIP_OPTIONS` / `LOG_HARDSHIP_REQUEST_FOR_CREDIT_REVIEW` | `NONE` | `None` | `POST /crm/surface-approved-restructuring-options` / `POST /crm/log-hardship-credit-review` |
| `R-DEESCALATION-FAILED` | Sustained `angry`/`stressed` (`M = 25`) | `STAGE_SUPERVISOR_WARM_TRANSFER` | `TIER1_SUPERVISOR_ESCALATION` | `None` | `POST /supervisors/warm-transfer-escalation` |
| `R-PERSISTENT-UNCERTAINTY` | `8` consecutive uncertain windows | `STAGE_CALL_HANDOFF_RETRY_CLEARER_LINE` | `TIER2_LOW_SNR_QA` | `None` | `POST /callbacks/retry-clearer-line` |
| `R-CORRUPT-STATE` | Non-finite/invalid telemetry or `dpd_bucket < 0` | `STAGE_TECH_FALLBACK_HUMAN_HANDOFF` | `TIER2_TECH_FALLBACK` | `None` | `POST /ops/telemetry-fallback-incident` |

---

## 2.4 Thin-Slice Implementation Steps (Pre-Freeze Scope)

1. **`runtime/schemas.py` & New `runtime/crm_policy.py`:**
   - Freeze `POLICY_VERSION = "eqlizer-crm-policy-v1.0"`, `CrmPolicyConfig` (with `__post_init__` invariants above), `CrmStageCode`, `LockMode = Literal["SOFT_BOT_SUPPRESSION", "CONFIRMED_HARD_COOLOFF", "CONFIRMED_SAME_DAY_REVIEW", "CONFIRMED_POST_THRESHOLD_REVIEW"]`, `DeliveryState = Literal["CONFIRMED_LOCAL"]`, and `StagedCrmSpec` (carrying `policy_version`, `code`, `endpoint`, `queue_tier`, `trigger_reason`, `dpd_days`, `hardship_eligible`, `soft_lock_ttl_sec`, `confirmed_lock_ttl_sec`, `cool_off_days`, `callback_sla_hours`, `policy_eligibility_check_required`, `prior_lock_id`).
   - Add `entropy_abstain_floor: float = 0.04` (populated from Stage 1 val-only calibration) to `GateConfig`.
   - Add `crm_spec: StagedCrmSpec | None = None` and `lock_transition_triggered: bool = False` to `GateDecision`, plus `IdempotencyConflictError(ValueError)`.
   - Implement `resolve_crm_spec(trigger_reason, ctx, cfg, prior_lock_id)` (including the `dpd > npa_threshold` `R-HARDSHIP` credit-review guard) and `select_handoff_opener(trigger_reason)` purely inside `runtime/crm_policy.py`.
2. **`runtime/policy_engine.py` (Lean Kernel Preserving 100% AST Mutation Coverage):**
   - Validate `ctx.dpd_bucket` (`isinstance(ctx.dpd_bucket, int) and not isinstance(ctx.dpd_bucket, bool) and ctx.dpd_bucket >= 0`), failing closed via `_fail_closed_corrupt(ctx)`.
   - Guard `prior_lock_reason == "R-ACCOUNT-LOCK"` against chaining; accept `prior_lock_id: int | None = None`.
   - Preserve `self.latch_reason` (and `_promoted_from` provenance when promoted) in post-latch `R-CONSENT` / `R-HOURS` `reason_codes` (fixes **Probe F**) and attach `crm_spec = resolve_crm_spec(...)` with `lock_transition_triggered = False`.
   - **Issue 1 kernel guard (Probe O):** Update entropy abstention to `abstain_entropy = (norm_ent > self.cfg.max_norm_entropy and (obs.distress_prob is None or p_distressed >= self.cfg.entropy_abstain_floor))`, keeping `obs.snr_db < self.cfg.min_snr_db` unconditional.
   - **Issue 2 narrow one-time promotion (Probe E):** When `self.latched and self.latch_reason == "R-PERSISTENT-UNCERTAINTY" and not self._promoted`:
     - Extract shared `_is_valid_active_obs(obs)` and `_is_quad_distress(obs, p_distressed, cfg)` helpers (keeping AST mutant count lean).
     - On a non-finite / corrupt / invalid observation: **neither promote nor mutate state** (no overwrite to `R-CORRUPT-STATE`, no streak advance). On `voiced_ratio < min_voiced_ratio`: return latched `R-PERSISTENT-UNCERTAINTY` unchanged. On `snr_db < min_snr_db`: reset fresh promotion streak counters (`_promo_hi_streak = 0`, `_promo_quad_streak = 0`) and return latched `R-PERSISTENT-UNCERTAINTY`.
     - Otherwise evaluate acute-distress criteria using **fresh post-latch counters** (`_promo_hist`, `_promo_hi_streak`, `_promo_quad_streak` starting at the uncertainty latch) with the same `tau_distress` / `tau_hi` / `k_hits` / `quad` rules.
     - On hit: set `self.latch_reason = "R-DISTRESS"`, `self._promoted = True`, `self.account_locked = True`, emit `reason_codes = ("R-DISTRESS", "R-PERSISTENT-UNCERTAINTY")` (or `("R-CONSENT"|"R-HOURS", "R-DISTRESS", "R-PERSISTENT-UNCERTAINTY")` on subsequent consent/hours steps), keep `action in SAFE_AFTER_LATCH`, and set `lock_transition_triggered = True` **for that single promotion step only**. Exclude `R-CORRUPT-STATE` (strictly absorbing) and leave `R-DEESCALATION-FAILED` untouched. *(Note: zero idempotency collision because `call_id:crm_stage_code` differs between `TIER2` callback and `TIER1` distress.)*
   - Delegate all spec/endpoint/TTL/opener resolution to `runtime/crm_policy.py` so `policy_engine.py` stays focused on safety invariants for `mutate_gate.py`.
3. **`runtime/audit_store.py` (Archive-Safe Dedupe Migration, One-Shot Soft Locks, Business-Intent Hash Idempotency & Symmetric Retention):**
   - **Archive-safe pre-index dedupe migration:** Before creating `UNIQUE INDEX idx_locked_accounts_call ON locked_accounts (borrower_token, source_call_id) WHERE source_call_id IS NOT NULL`, archive any superseded duplicate rows (`source_call_id IS NOT NULL AND id NOT IN (SELECT MAX(id) FROM locked_accounts WHERE source_call_id IS NOT NULL GROUP BY borrower_token, source_call_id)`) into `locked_accounts_migration_archive` instead of hard-deleting them.
   - Add columns via `PRAGMA table_info(...)` forward migration: `locked_accounts.lock_mode`, `locked_accounts.policy_version`, `locked_accounts.confirmed_by`; `confirmed_crm_events.idempotency_key`, `request_hash`, `policy_version`, `delivery_state`, `crm_stage_code`, `trigger_reason`; `agent_disputes.disputed_reason`. Create `UNIQUE INDEX idx_crm_idempotency ON confirmed_crm_events (idempotency_key) WHERE idempotency_key IS NOT NULL`.
   - **Durability:** Use `PRAGMA synchronous=FULL` + `BEGIN IMMEDIATE` + `threading.RLock` for `locked_accounts`, `confirmed_crm_events`, and `erase_*` transactions (`PRAGMA busy_timeout=5000`).
   - **One-shot soft bot lock (`log_decision`):** Execute `INSERT OR IGNORE INTO locked_accounts (...)` ONLY when `dec.account_locked_sqlite` AND `dec.lock_transition_triggered` AND `spec.code != "STAGE_EXISTING_LOCK_SPECIALIST_ROUTING"` AND `not self.is_account_locked(...)`, writing `lock_mode="SOFT_BOT_SUPPRESSION"`, `reason_code=spec.trigger_reason`, and `expires_ts_utc = now + spec.soft_lock_ttl_sec` (fixes **Probes A, B, G, H**).
   - **Soft-resolve & agent-confirm upgrade invariants:** Validate non-empty `supervisor_id` on `supervisor_resolve_lock()` and assert it **updates `resolved_by_supervisor` without deleting the row** (so `INSERT OR IGNORE` always collides on `(borrower_token, source_call_id)`). When `confirm_crm_action()` executes on a distress/hardship spec, upgrade any active `SOFT_BOT_SUPPRESSION` lock to `CONFIRMED_HARD_COOLOFF` (extending `expires_ts_utc` to `confirmed_lock_ttl_sec` and recording `confirmed_by=agent_id`).
   - **Business-intent hash-checked idempotency (`record_confirmed_crm_action`):** Inside `BEGIN IMMEDIATE`, check `SELECT ... FROM confirmed_crm_events WHERE idempotency_key = ?`. Compute `request_hash` **strictly over business intent** (`{call_id, borrower_token, crm_stage_code, endpoint, dpd_days, hardship_eligible, cool_off_days, callback_sla_hours, policy_version}` — **excluding `confirmed_by` and `ts_utc`**). If found with matching `request_hash`, return `(existing_record, replayed=True)`; if different `request_hash`, raise `IdempotencyConflictError`; else insert with `delivery_state="CONFIRMED_LOCAL"` and return `(record, replayed=False)` (fixes **Probe I**).
   - **Symmetric per-call retention in `erase_borrower()`:** Retain `agent_disputes`, `confirmed_crm_events`, and `locked_accounts` rows tied to any `call_id` with `legal_hold = 1` in `audit_logs`, while erasing non-held calls (fixes **Probe J**). Document accurately as minimal tokenized compliance decision retention (pending legal counsel sign-off).
4. **`runtime/dispatcher.py` & `runtime/stream_engine.py`:**
   - `dispatcher.confirm_crm_action(ctx, dec, agent_id)`: validate non-empty `agent_id`, `ctx.call_id`, `ctx.borrower_token`; require `dec.crm_spec is not None`; reject stale/drifted `ctx` (`ctx.dpd_bucket != spec.dpd_days or ctx.hardship_eligible != spec.hardship_eligible` → **Probe C**); derive `idempotency_key = f"{ctx.call_id}:LOCK-{spec.prior_lock_id}:{spec.code}"` if `spec.code == "STAGE_EXISTING_LOCK_SPECIALIST_ROUTING" and spec.prior_lock_id is not None` else `f"{ctx.call_id}:{spec.code}"`; build canonical payload (including `call_id`, `policy_version`, `dpd_days`, `cool_off_days`, `callback_sla_hours`, `lock_mode`) and attach `headers={"Idempotency-Key": idempotency_key}`; return `delivery_state="CONFIRMED_LOCAL"` + `replayed: bool`.
   - `dispatcher.dismiss_false_latch(ctx, dec, dispute_reason)`: set `cleared_uncertainty_hold=False`, `in_call_latch_immutable=True`, `uncertainty_qa_flagged=(trigger == "R-PERSISTENT-UNCERTAINTY")`, persist truthfully to `agent_disputes` (fixes **Probe D**).
   - `stream_engine.py`: pass `prior_lock_id` to `SafetyGate`; preserve `legal_hold=dec.account_locked_sqlite` and `handoff_packet` on post-latch consent withdrawal (`L147-L148`, fixes **Probe M**).
5. **Tests (`tests/`):**
   - Convert fixed probes into deterministic regression tests + add a **Hypothesis property test over `dpd_days in [0..200] × CrmPolicyConfig × ist_hour in [0..24)`** deriving expected `CrmStageCode`, `endpoint`, and TTL directly from `crm_policy.resolve_crm_spec()` (zero hand-edited magic strings).
   - Add explicit `distress_prob` (`nan`, `-0.1`, `1.1`), `dpd_bucket=-1`, `entropy_abstain_floor ± 1e-4` & `distress_prob is None` boundary checks, plus Issue 2 promotion tests (happy-path promotion, one-time-only, single-step `lock_transition_triggered`, `R-CORRUPT-STATE` non-promotion, `NaN` non-promotion, low-SNR non-promotion, post-promotion `R-CONSENT` provenance) into `mutate_gate.py:_run_fast_suite()` and verify **`100.0%` AST mutant kill rate**.
   - Loop `test_e2e_demo.py` over **all 6** traces in `cached_traces.json`.

### Explicitly Deferred Beyond Dec 14 Freeze (Documented in Known Limitations)
- Full generalized two-axis `fault_latched` vs `risk_tier` architecture & `R-DEESCALATION-FAILED -> R-DISTRESS` promotion (covered pragmatically for `R-PERSISTENT-UNCERTAINTY` via Issue 2).
- `R-HARDSHIP` `2-of-3` hysteresis (**Probe K**, gated behind Indian `resigned` ML recovery — `DPD > 90` credit-review guard is included now).
- `R-SILENCE-WAIT` streak decay & `batch_qa.py` agent-conduct rewrite (**Probe N**).

---

## 2.5 Chronological Execution Schedule, Time Boxes & Fallbacks (Freeze: Monday Dec 14)

```mermaid
flowchart LR
    PF["Pre-Flight: git commit & tag pre-crm-refactor"] --> S1["Stage 1: Val-Only Runtime ML Freeze (Paired Bootstrap, Blend/Temp, Val Calm Entropy, Tau FAR <= 13%)"]
    PF -.->|"Parallel Teammates"| PAR["50-Clip 3-Rater Blind Annotation (Alpha) + <=3 min Video Script"]
    S1 --> S2["Stage 2: Thin-Slice CRM Refactor (crm_policy.py, Soft Lock, Hash Idempotency, Symmetric Erase, Property Tests)"]
    S2 --> S3["Stage 3: Regenerate Eval & Cached Traces ONCE -> All Demo Fixes -> Single-Pass Doc Reconciliation & PDF"]
    PAR --> S3
    S3 --> FRZ["Monday Dec 14: Hard Code Freeze -> Rehearsal + <=3 min Backup Video"]
```

### Stage-by-Stage Schedule & Hard Fallbacks
- **Pre-Flight (10 min — Do Before Any Code Edit):** Commit current working tree and tag `pre-crm-refactor` (`git tag pre-crm-refactor`) so the uncommitted baseline is safely checkpointed.
- **Parallel Track (Teammates, Concurrent With Stages 1–2):** Complete 50-clip 3-rater blind annotation via `eval/annotate_cli.py --ui` + `data/ingest_indian.py` (real Krippendorff's α) and draft the ≤ 3-min video script.
- **Stage 1 — Val-Only Runtime ML, `entropy_abstain_floor` & Operating-Point Freeze (Time Box: ~3–4 hrs incl. +60–90 min val window table, Zero Retraining):**
  - Run paired speaker-level bootstrap on EN held-out (`n=1,217`, `18` spk) across `LogReg`, `GBDT`, `Dual-Branch`, `Linear`, and `Log-PoE`.
  - Sweep `blend_mode` and `w_gbdt_bin` strictly on `split == 'val'`, then build the degraded `val` `StreamingSession` window table (clean, G.711 A-law, AMR-NB 12.2k/7.4k + noise) to derive `entropy_abstain_floor` (10th percentile of true-distress windows, min across conditions, coarsely rounded down) and test the tiny `floor × {0.88, 0.90}` grid on `val` (**NEVER tune on `local_audio`**). Check `calm_ptp_amrnb_babble` once (if floor `<= 0.03`, keep the latch honestly).
  - Select `tau` on `val` constrained to **`FAR <= 12–13%`** (strictly inside `16.51%` break-even FAR) and lock commercial positioning (**Phase 1 Batch QA `+₹35k/10k` standalone + Phase 2/3 Soft Bot Suppression / Human-Confirmed Copilot**).
- **Stage 2 — Thin-Slice CRM Refactor (Time Box: ~4–5 hrs incl. +45–60 min for Issues 1 & 2; Hard Fallback Cutoff: Sunday 18:00):**
  - First implement the core CRM slice (`runtime/crm_policy.py` + `schemas.py`, `policy_engine.py`, `audit_store.py`, `dispatcher.py`, `stream_engine.py` covering **Probes A, B, C, D, F, G, H, I, J, L, M**), then add the Issue 1 (`entropy_abstain_floor`) & Issue 2 (`_try_promote_uncertainty_to_distress`) kernel rules + property (`DPD 0–200 × CrmPolicyConfig`) & `mutate_gate.py` (`100%`) tests.
  - **Fallback rule:** Implement Issue 2 *after* the core CRM slice; if Stage 2 AST mutation kill rate is not `100.0%` by **Sunday 18:00**, drop Issue 2 / non-essential policy polish first and ship only the minimal critical slice (**Probes A, G, I, J, M**).
- **Stage 3 — Single Trace/Eval Regen, Demo Fixes & Single-Pass Doc Reconciliation (Time Box: ~4–5 hrs):**
  1. **Regenerate `eval/*.json` and `demo/cached_traces.json` ONCE after Stage 2** (`prepare_demo_assets.py`), confirm `call_sim` / sweep metrics match Stage 1, and run the 6-trace `test_e2e_demo.py` check.
  2. **Fix ALL scheduled demo bugs in [demo/app.py](../demo/app.py):**
     - Add `st.file_uploader` + `st.audio_input` (`constraints.md` §2.2).
     - Fix `--cached` consent-withdraw (`sess._t_sec` + `distress_prob: 0.0` in `new_row`).
     - Fix Tab 2 default slippage (`₹0` Copilot slider vs `₹250` Auto-Freeze toggle) + preset-keyed widget keys.
     - Add sidebar context drift guard disabling Confirm until re-streamed + display current/final state alongside peak callout (`peak_out` fix).
     - Stop initial-load auto-write to `demo/eqlizer_demo.db`.
     - Change synthetic tones from `160/180 Hz` to `450/520 Hz`.
     - Align `--cached` / `DEMO_RUNBOOK.md` matched-text pair (use consented Hindi `SPK_*` pair if clean/latched, or document the RAVDESS pair honestly in `DEMO_RUNBOOK.md`).
  3. **Reconcile ALL docs ONCE from the frozen Stage 1 + Stage 2 + Stage 3 outputs:** Add `onnx>=1.16` to `requirements.txt`, update `README.md`, `DECISIONS.md`, `DEMO_RUNBOOK.md`, `EQlizer_Report.md` (with dataset citations/licences, zero-paid-API note, and honest Known Limitations), and export ≤ 6-page PDF.
- **Monday Dec 14:** Hard code freeze → 20-min rehearsal + record ≤ 3-min `report/demo_backup.mp4`.
