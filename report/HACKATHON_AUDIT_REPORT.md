# EQlizer v3.3 — Senior Finance ML Architecture Review & Hackathon Judge Report

> **Historical Audit + v3.2/v3.3 Resolution Status:** Sections 1–6 below archive the original **v3.1** red-team audit (`6.4/10`, `55/55` pytest, `89/89` mutants, `108.3 / 130.5 ms` latency, `0.4624` UAR, `16.67%` test FAR, `+₹66,194` ROI) that motivated our **v3.2** engineering fixes (`ML-01..ML-09`, `CRM-01..CRM-10`) and **v3.3** ensemble upgrade.
>
> **Current Verified EQlizer v3.3 Status (`feat/v3.3-combined`):**
> - **Resolved ML Architecture:** Zero-RMS `4/2/4` `IITKGP-SEHSC` splits (`ML-01`, `ML-02`), 3-ch Log-Mel+Deltas `SE-ResNet+BiGRU` + `Tier-0` GPU `WavLM L2..L6` distilled ensemble (`+0.18 ms` ONNX overhead), `val`-fitted [ensemble_calibration.json](../models/ensemble_calibration.json) (`temp_ens=0.7449`, `prior_alpha=0.65`, `w_dis=0.40`).
> - **Reproduced v3.3 Metrics (`n=1,937`, 22 unseen speakers):** **Arousal/Valence CCC `0.6427 / 0.5355`**, **EN 5-class UAR `0.5463`** (`ECE = 0.0368`), **Matched-text UAR `0.4850`**, **Reversed-speech Arousal `r = 0.8649`** (`HI 0.9472` `G.711` / `0.9270` `AMR-NB`), **EN `0.8117` / HI AMR-NB `0.8115` Binary Distress AUROC (`0.5143` HI PR-AUC)**, **Call Recall `16.67% @ 0.00% FAR` (`+₹85,010 / 10k calls`, `0.00%` premature FP, `4.61%` abstention, `5.4s` median latch)**, **Gender UAR gap `0.0404` (`0.0396` HI `2M+2F`)**, **CPU latency `p50 = 83.9 ms / p95 = 95.6 ms`**, **`58/58` pytest**, and **`93/93` (100%) SafetyGate mutants killed**. *(Note: `eval/indian_eval_results.json` for `148`-clip `local_audio/` remains on v3.2 pending re-run on the host holding private `local_audio/` WAVs.)*

> **Original Audit Scope (v3.1 Baseline):** Full technical, ML, CRM-staging, financial unit-economics, compliance, and demo audit of EQlizer v3.1...

---

## 1. Executive Summary & Hackathon Judge Scorecard

**EQlizer v3.1** has an unusually strong **safety-engineering and Indian regulatory shell** for a hackathon project:
- Honest CPU kill-gating (`WavLM-Base` at `1,867.3 ms p95` and `DistilHuBERT` at `790.6 ms p95` killed in favor of `< 150 ms` CPU models).
- Real `FFmpeg libopencore_amrnb` CELP distortion auditing ([codec_audit_results.json](../eval/codec_audit_results.json)).
- Thoughtful zero-feedback `PriorClampedNormaliser` ([normaliser.py](../runtime/normaliser.py)) and AST mutation-tested `SafetyGate` (`89/89` mutants killed, 10k post-latch fuzz sequences).
- Accurate framing of Zero-ASR as **DPDP Act 2023 data minimization**, plus loan-type RBI calling windows (`general_recovery` vs. `microfinance_loan`).

However, **underneath that shell, both the senior finance-ML audit and the parallel Hackathon Judge independently converged on the same verdict:** the project suffers from **severe ML prediction/labeling flaws**, **ambiguous and buggy CRM staging/audit semantics**, **defensible-only-on-paper BFSI ROI math**, and **live-demo landmines** that a technical or FinTech VC judge will expose inside a 5-minute Q&A.

### Parallel Hackathon Judge Rubric Verdict (`6.4 / 10` Overall)

| Judging Dimension | Judge Score | Core Justification |
|---|---:|---|
| **1. Innovation & Problem-Solution Fit** | **7.5 / 10** | Strong CCO/QA wedge, RBI/IRACP/DPDP fluency, real CPU latency discipline; undercut by `3.24%` alert precision (30 false handoffs per true catch) and flawed ROI math. |
| **2. Technical & ML Rigor** | **5.0 / 10** | Penalized heavily for circular RMS-to-label leakage on `IITKGP-SEHSC`, active MLP losing to `LogisticRegression`, AMR-NB class collapse touted as `100%` recall, Simpson's Paradox gender reporting, hidden `32.03 pp` age `31–50` collapse, and disabled bias calibration (`fit_bias=False`). |
| **3. Finance, Regulatory & CRM Validity** | **6.5 / 10** | Good RBI/IRACP/DPDP framing, undermined by contradictory DPD routing, `dismiss_false_latch` claiming holds are cleared without unlatching, `erase_borrower` deleting CRM/dispute evidence under `legal_hold`, and missing CRM idempotency. |
| **4. Product, UX & Demo Readiness** | **6.0 / 10** | Clean two-tab Streamlit UX, but `--cached` plays North American English RAVDESS (*"Kids are talking by the door"*) instead of the scripted Hindi collections pair, consent withdrawal breaks `--cached` chart indexing, and Tab 1 / Tab 2 contradict each other. |
| **5. Engineering Hygiene & Reliability** | **7.5 / 10** | Standout `SafetyGate` verification harness, dragged down by 7+ cross-doc metric contradictions, drifted training scripts, incomplete `make reproduce`, and local Windows user paths leaked into committed JSONs. |

---

## 2. ML Model Prediction Inaccuracies, Data Flaws & Evaluation Errors

Inspecting [indian_eval_outputs.csv](../data/processed/indian_eval_outputs.csv) directly explains *why* the model feels inaccurate in practice. On the 148-clip zero-shot Indian debt-collection set (`local_audio`, `G.711 A-law`), the confusion matrix for the active Tier-0 model is:

- **`calm_cooperative` (`n=32`):** **`16 / 32` (`50.0%`) misclassified as `distressed`**, `9 / 32` (`28.1%`) as `angry`, only `7 / 32` (`21.9%`) correct.
- **`resigned` (`n=28`):** **`0 / 28` (`0.0%`) correct** — `17 / 28` (`60.7%`) misclassified as `distressed`.
- **`stressed` (`n=28`):** **`1 / 28` (`3.6%`) correct** — `10` predicted `angry`, `9` predicted `distressed`, `8` predicted `calm_cooperative`.
- **Overall:** **`66 / 148` (`44.6%`) of ALL Indian debt-collection clips are predicted as `distressed`!**

Below are the **9 concrete root causes** found in code and data:

### ML-01 (CRITICAL) — Circular RMS-Loudness Target Leakage & Semantic Inversion on `IITKGP-SEHSC`
- **Where:** [splits.py](../data/splits.py#L334-L370)
- **What is wrong:** Because `IITKGP-SEHSC` lacks intensity annotations, `build_iitkgp_records()` ranks each speaker's clips by **raw audio RMS energy** (`rms = sqrt(mean(x^2))`) and uses that rank to split `sad` into `resigned` (bottom 45% RMS) vs. `distressed` (top 55% RMS), `fear` into `stressed` vs. `distressed`, and scales `(arousal_proxy, valence_proxy)` monotonically by RMS.
- **Why this breaks the ML pipeline:**
  1. **Feature-to-label leakage:** `eGeMAPS` feature #10 is literally `loudness_sma3_amean`. Defining class boundaries and A/V targets from RMS loudness on `504 / 1,721` (`29.3%`) of the public test set and `504 / 652` (`77.3%`) of the Indian benchmark creates circular training and evaluation.
  2. **Inverts quiet distress:** Low-RMS `sad` is labeled `resigned`, directly training the model against EQlizer's own `quiet_distress_valence_thr = -0.75` and [scripts_en_hi.md](../data/scripts_en_hi.md#L31) (*"quiet breaking-down takes"*).
  3. **Undocumented `#D-01` / `#D-07` contradiction:** [splits.py](../data/splits.py#L354-L355) forces 100% of `IITKGP` `disgust` into `intensity in [32, 42] -> stressed`, even though [DECISIONS.md](../DECISIONS.md#L103) claims *"maps `anger`/`disgust` → `angry`"*.
  4. **Near-random Hindi valence:** Held-out `IITKGP-SEHSC` `valence_ccc` is **`0.1653`** ([fairness_results.json](../eval/fairness_results.json#L111)).

### ML-02 (CRITICAL) — Zero Indian / Hindi Speakers in `val` Split
- **Where:** [splits.py](../data/splits.py#L271-L281), [manifest_frozen.csv](../data/processed/manifest_frozen.csv)
- **What is wrong:** `val` (`n=1,220`) contains **only `CREMA-D` (1,028) + `RAVDESS` (192)** and **zero `IITKGP-SEHSC` Hindi speakers** (`4 train / 0 val / 6 test`). Furthermore, `val` has only **20 `resigned` clips** (`1.6%` of `val`).
- **Impact:** Checkpoint selection (`_val_gender_fair_score`), temperature scaling, and `SafetyGate` operating-point selection ([sweep_operating_point.py](../eval/sweep_operating_point.py)) are tuned 100% on Western English studio actors and are completely blind to Indian English/Hindi prosody, while 20% of validation UAR swings wildly on just 20 `resigned` clips.

### ML-03 (CRITICAL) — Broken Calibration (`fit_bias=False`) Worsened Distress Brier & Inflated False Alarms
- **Where:** [train_fusion.py](../train/train_fusion.py#L257-L316), [tier0_results.json](../eval/tier0_results.json#L5-L19), [dual_branch_results.json](../eval/dual_branch_results.json#L5-L19)
- **What is wrong:** Although [P1_BUG_REPORT_LOG.md](../P1_BUG_REPORT_LOG.md#L50-L58) diagnosed that focal/class-weight logit bias `+\log w_c` + scalar `T < 1.0` sharpening drives false distress alarms, `apply_calibration_to_head()` defaults to **`fit_bias: bool = False`** (`L262`).
- **Measured damage:**
  - `Tier-0`: `T = 0.8094` (sharpening!), `prior_bias_shift = [0,0,0,0,0]`, **`distress_brier` got WORSE** (`0.0684 -> 0.0702`).
  - `Dual-Branch`: `T = 0.5727` (heavy sharpening!), **`distress_brier` got WORSE** (`0.0683 -> 0.0723`).
  - Because `cache_and_train_all.py:L168,L176` stacks `w_np[4] *= 1.30`, `sw_tr_np[male_distress] *= 1.45`, and `gamma = 1.5`, sharpening without bias recalibration massively over-predicts `p_distressed`.

### ML-04 (CRITICAL) — Noise-Induced Class Collapse Marketed as "`100%` Contradiction Distress Recall"
- **Where:** [indian_eval_results.json](../eval/indian_eval_results.json#L193-L207), [EQlizer_Report.md](../report/EQlizer_Report.md#L73)
- **What is wrong:** Under `AMR-NB 4.75k + 10 dB babble` on `local_audio`, Tier-0 collapses into predicting `distressed` on almost every clip:
  - `calm_cooperative` recall = **`3.12%`** (`1/32`!), `resigned` = `3.57%`, `stressed` = `10.71%`, `angry` = `25.0%`, `distressed` = **`93.75%`**.
  - `contradiction_8_accuracy` is `50.0%` (`4/4` distressed right, **`0/4` calm right**). Presenting `100.0%` contradiction distress recall in the report without disclosing the `3.12%` calm collapse is a huge Q&A trap.
  - Even worse: `abstention_rate` under `AMR-NB 4.75k + 10 dB babble` is only **`0.15%`** ([indian_eval_results.json](../eval/indian_eval_results.json#L141)) — `SafetyGate`'s SNR/entropy guardrail never abstained while the model collapsed.

### ML-05 (HIGH) — Training Only on Noisy Audio Caused Clean-Telephony OOD Failure & Metric Contradiction
- **Where:** [run_tier0_pipeline.py](../train/run_tier0_pipeline.py#L87-L101), [fairness_results.json](../eval/fairness_results.json#L100-L113), [indian_eval_results.json](../eval/indian_eval_results.json#L46-L79)
- **What is wrong:** `_degrade_8k(..., "train")` ALWAYS adds `8–22 dB` noise — **0% of training clips are clean/high-SNR telephony (`25–40 dB`)**.
- **Proof of damage:** Evaluating the **exact same 504 `IITKGP-SEHSC` test clips** with the **exact same `tier0_egemaps_fp32.onnx`**:
  - In `fairness_results.json` (cached with `8–16 dB` white noise): `UAR = 0.4203`, `M_distress_recall = 47.06%`, `gender_delta = 9.80 pp`.
  - In `indian_eval_results.json` (clean `G.711 A-law`, no added noise): `UAR = 0.3787`, `M_distress_recall = 21.57%` (**−25.5 pp drop!**), `gender_delta = 17.65 pp`.
  - Clean PSTN calls shift `HNR`, `spectralFlux`, and `loudness` out of distribution relative to noisy-only `priors_egemaps_8k.npz`.

### ML-06 (HIGH) — Simpson's Paradox in Gender Fairness & Undisclosed `32.03 pp` Age `31–50` Collapse
- **Where:** [fairness_results.json](../eval/fairness_results.json#L52-L83), [indian_eval_results.json](../eval/indian_eval_results.json#L35-L111), [EQlizer_Report.md](../report/EQlizer_Report.md#L76)
- **What is wrong:**
  1. **Age `31–50` hidden failure:** The statistically valid `31–50` cohort (`6` speakers, `455` clips, `ci_valid=true`) has **`distress_recall = 18.52%`** vs. `50.55%` for `18–30` — a **`32.03 pp` fairness gap** on India's core retail loan demographic, completely omitted from the summary table and report (which only cite `Age UAR Δ = 0.0599`).
  2. **Simpson's Paradox in Indian gender fairness:** [EQlizer_Report.md](../report/EQlizer_Report.md#L91) claims *"`< 10 pp` across every corpus"*. In reality, balanced `IITKGP 3M+3F` has a **`17.65 pp`** gap (`G.711`) and **`19.61 pp`** gap (`AMR-NB`), while `local_audio` (`6M+1F`) has an opposite-sign **`75.0 pp`** gap (`M=75%` vs `F=0%`). Pooling them arithmetically cancels opposite biases into `4.14 pp`.

### ML-07 (HIGH) — Active Production Default (`Tier-0`) Loses to `LogisticRegression` & Underperforms `Dual-Branch`
- **Where:** [tier0_results.json](../eval/tier0_results.json#L21-L40), [dual_branch_results.json](../eval/dual_branch_results.json#L21-L37), [app.py](../demo/app.py#L66-L69), [batch_qa.py](../runtime/batch_qa.py#L99)
- **What is wrong:** `Tier-0 MLP` (`0.4624` UAR) is **worse than plain `eGeMAPS + LogisticRegression` (`0.4650`)**, fails `#D-02`'s `0.55` UAR floor, and gets crushed by `Dual-Branch` on zero-shot Indian debt-collection calls (`0.4277` vs. `0.3321` under G.711; **`0.4098` vs. `0.2723` (+13.75 pp)** under `AMR-NB 4.75k + 10 dB`) and Valence CCC (`0.4748` vs. `0.4077`), while `Dual-Branch` only adds `4.06 ms`. Yet `demo/app.py`, `batch_qa.py`, `call_sim.py`, `sweep_operating_point.py`, `fairness.py`, and `invariance.py` all hardcode `Tier-0`!

### ML-08 (HIGH) — Train/Serve Streaming Parity Gaps & Out-of-Sync Training Scripts
- **Streaming missing DSP preprocessing:** [stream_engine.py](../runtime/stream_engine.py#L138-L154) never applies `sanitize_headroom_8k()` or `apply_telephony_bandpass_8k()`, unlike `batch_qa.py:L72` and `train/`.
- **RingBuffer cold-start zero-padding distorts `openSMILE`:** At `t=1 s` and `t=2 s`, `RingBuffer8k` feeds `1.5 s` / `0.5 s` of exact `0.0` digital silence into `OpenSmileEGemapsExtractor`, pulling down `loudness_sma3_amean` and `VoicedSegmentsPerSec` (visible in [cached_traces.json](../demo/cached_traces.json#L13-L32), where a calm clip reads `resigned = 0.4339, distressed = 0.1693` at `t=1 s`).
- **Offline `select_active_2_5s_window` vs. sliding `RingBuffer8k` mismatch:** Training only sees energy-centered full-speech 2.5 s spans, never partial-speech / turn-boundary windows that dominate live 1 Hz streaming.
- **Drifted training pipelines:** [run_tier0_pipeline.py](../train/run_tier0_pipeline.py) and [run_dual_branch_pipeline.py](../train/run_dual_branch_pipeline.py) were **never updated with `#D-07`** (no speaker-equalized priors, no gender/Hindi sample weights, no dual HI GRL head, no worst-group checkpointing). Running either script silently regresses the models back to the `24.4 pp` gender-biased version.

### ML-09 (MEDIUM-HIGH) — Premature Pre-Onset False Latches Dropped from Held-Out Test FAR & ROI
- **Where:** [sweep_operating_point.py](../eval/sweep_operating_point.py#L124-L163), [operating_point_sweep.json](../eval/operating_point_sweep.json#L78-L94)
- **What is wrong:** During validation sweep (`L124`), `eff_far = (fp + prem_fp) / n_val_per_cls` properly counts premature latches occurring *before* distress onset. On held-out test (`L159-L162`), **`premature_pre_onset_latch_rate = 13.33%` (`4/30` distress calls latching falsely during their non-distress first half)** is silently omitted from reported `FAR = 16.67%` and ROI!

---

## 3. CRM Staging Ambiguities, Policy Engine & Audit Bugs

There are **10 concrete architectural and state-machine bugs** across `policy_engine.py`, `dispatcher.py`, `audit_store.py`, `stream_engine.py`, and `batch_qa.py`:

| ID | Severity | File & Lines | Bug / Ambiguity Description |
|---|---|---|---|
| **CRM-01** | **CRITICAL** | [dispatcher.py](../runtime/dispatcher.py#L128-L154), [audit_store.py](../runtime/audit_store.py#L183-L188), [policy_engine.py](../runtime/policy_engine.py#L86-L102) | **Three-way DPD threshold & TTL conflict:** (1) `audit_store.py:L186` hardcodes `ctx.dpd_bucket >= 80`, ignoring `GateConfig.dpd_npa_cliff` and applying a 24h TTL to `DPD > 90` post-NPA accounts. (2) `dispatcher.py:L129-L144` uses `ctx.dpd_bucket >= dpd_npa_cliff or "24H..." in staged`; if `SafetyGate` uses a custom `dpd_npa_cliff` (e.g., 88) and `confirm_crm_action()` is called with default `80` (as in [app.py](../demo/app.py#L472)), `dispatcher` **overrides the staged action** and dispatches `24h-hardship-callback` while logging `staged_action="STAGE_7D_COOLING_OFF..."`! (3) **RBI IRACP boundary flaw:** Giving a `DPD = 75..79` borrower a 7-day cool-off pushes them to `DPD = 82..86` (into the NPA cliff); giving a `DPD = 90` borrower a 24h callback pushes them to `DPD = 91` (NPA crossing!). |
| **CRM-02** | **CRITICAL** | [dispatcher.py](../runtime/dispatcher.py#L174-L193) | **`dismiss_false_latch()` is a state lie:** It sets `cleared_uncertainty = not dec.account_locked_sqlite` — which evaluates `True` not only for `R-PERSISTENT-UNCERTAINTY`, but ALSO for `R-DEESCALATION-FAILED` (angry caller) and `R-CORRUPT-STATE` (NaN fault)! Worse, `ActionDispatcher` holds no reference to `SafetyGate` (which has no unlatch method), so **nothing is actually cleared** — the session stays latched while SQLite `agent_disputes.cleared_uncertainty_hold=1` and the UI claim the hold was cleared. |
| **CRM-03** | **CRITICAL** | [policy_engine.py](../runtime/policy_engine.py#L167-L210), [dispatcher.py](../runtime/dispatcher.py#L37-L62), [stream_engine.py](../runtime/stream_engine.py#L121-L136) | **Post-latch `R-CONSENT` / `R-HOURS` drops `latch_reason`, drops `HandoffPacket`, drops `legal_hold`, and emits crying opener for non-distress latches:** (1) `policy_engine.py` returns `reason_codes=("R-CONSENT",)` / `("R-HOURS",)` without `self.latch_reason`, causing `build_handoff_packet()` (`L58-L62`) to fall into `else` and emit the **crying distress opener** even if the call latched on `R-DEESCALATION-FAILED` or `R-CORRUPT-STATE`. (2) `stream_engine.py:L135-L136` returns `handoff_packet=None` and omits `legal_hold=dec.account_locked_sqlite` when consent is withdrawn post-latch. (3) If a lock expires mid-call and re-locks on a post-latch `R-CONSENT` step, `audit_store.py:L182` writes `"R-CONSENT"` into `locked_accounts.reason_code`. |
| **CRM-04** | **CRITICAL** | [audit_store.py](../runtime/audit_store.py#L303-L339) | **DPDP `erase_borrower()` destroys evidence under `legal_hold`:** Unlike `erase_call()` (`L293`: `if held == 0:`), `erase_borrower()` unconditionally runs `DELETE FROM agent_disputes` and `DELETE FROM confirmed_crm_events` (`L313-L320`) **even when `legal_hold = 1`**, wiping RBI Ombudsman/regulatory audit evidence of confirmed CRM actions and disputes. |
| **CRM-05** | **HIGH** | [schemas.py](../runtime/schemas.py#L94), [policy_engine.py](../runtime/policy_engine.py#L86-L102), [dispatcher.py](../runtime/dispatcher.py#L85-L154) | **Untyped prose strings for CRM staging + brittle substring routing + zero idempotency:** `crm_staged_action` mixes machine codes and UI labels (`"STAGE_7D_COOLING_OFF_AND_HARDSHIP_TICKET (1-click Agent Confirm)"`), routed via substring matching (`"HARDSHIP_OPTIONS" in staged`, `"TECH_FALLBACK" in staged`). There is **no idempotency key** (double-clicking confirm writes duplicate CRM events; repeat calls on an already-locked account re-stage duplicate 7-day cool-off tickets!) and **no CRM lifecycle state** (`STAGED -> CONFIRMED -> DISPATCHED -> RESOLVED / SUPERSEDED`). |
| **CRM-06** | **HIGH** | [policy_engine.py](../runtime/policy_engine.py#L98-L102) vs. [L364-L379](../runtime/policy_engine.py#L364-L379) | **Inconsistent hardship eligibility & single-frame `R-HARDSHIP` flicker:** `R-HARDSHIP` checks `ctx.hardship_eligible` and sets `policy_eligibility_check_required=True`, yet `R-DISTRESS` stages `HARDSHIP_TICKET` without checking `hardship_eligible` or setting `policy_eligibility_check_required=True`. Also `R-HARDSHIP` triggers on a **single 1-second window** (`p_resigned >= 0.45`, zero hysteresis) with `queue_tier="NONE"`, flickering on/off and spawning a `HandoffPacket` with `queue_tier="NONE"` on single-frame blips. |
| **CRM-07** | **HIGH** | [policy_engine.py](../runtime/policy_engine.py#L224-L233) | **`R-SILENCE-WAIT` never decays/resets streaks:** Returning early on `voiced_ratio < 0.15` leaves `_hi_streak`, `_quad_streak`, `_abstain_streak`, and `_deesc_windows` frozen indefinitely — so two unrelated spikes separated by 30 s of silence satisfy `hi_streak_req=2` as if consecutive. |
| **CRM-08** | **HIGH** | [stream_engine.py](../runtime/stream_engine.py#L207-L216), [app.py](../demo/app.py#L420-L427) | **UI anti-flicker hold can display `continue` during `R-UNCERTAIN-AUDIO` / `R-DISTRESS-CANDIDATE`:** Non-latched caution signals do NOT bypass `ui_hold_sec=5.0`. Thus `demo/app.py:L421` can display `LOW AUDIO CLARITY — Action: continue (R-UNCERTAIN-AUDIO)`, while `L422-L425` ignore `display_action` altogether. |
| **CRM-09** | **HIGH** | [batch_qa.py](../runtime/batch_qa.py#L123-L195) | **`batch_qa.py` DPDP fail-open & `agent_conduct_only` domain mismatch:** (1) When `--consent-manifest` is omitted, `L154` **silently assumes `affect_analysis=True` for every WAV** (fail-open, not fail-closed!). (2) `agent_conduct_only` runs a *borrower distress* classifier & distress `SafetyGate` on the **agent's audio leg** (an abusive agent is `angry`/shouting, not "distressed"), AND still writes `AGENT_QA_001` into `locked_accounts` (`L194` only hides it in the report dict!). (3) `n_sec = len(pcm) // SR_8K` drops up to `0.999 s` of trailing audio; `_decision_severity` ranks `R-CONSENT` and `R-HOURS` as severity `0`. |
| **CRM-10** | **MEDIUM-HIGH** | [audit_store.py](../runtime/audit_store.py#L28-L31), [benchmark_e2e_cpu.py](../eval/benchmark_e2e_cpu.py#L41) | **SQLite concurrency & capacity benchmark flaw:** `benchmark_e2e_cpu.py` benchmarks against `:memory:` SQLite, NOT disk WAL. Production `DPDPAuditStore` executes a full `commit()` at `1 Hz` per call over a single unsynchronized `sqlite3.Connection` (`check_same_thread=False`, no `threading.Lock`, no `PRAGMA busy_timeout`, no `PRAGMA synchronous=NORMAL`). At the claimed `458` concurrent calls (458 writes/sec), single-writer SQLite WAL will hit `OperationalError: database is locked` and fsync stalls. |

---

## 4. Financial & BFSI Unit-Economics Critique (FinTech VC Lens)

From [metrics.py](../eval/metrics.py#L102-L133) and [EQlizer_Report.md](../report/EQlizer_Report.md#L16-L19), a FinTech VC or Head of Collections will immediately spot four fatal flaws in the `+₹66,194 / 10k calls` claim:

1. **Constant `+₹35,000` free lunch (`L121`):** `net_value = escalation_savings + 35_000 - review_cost`. A completely broken `0% recall / 0% FAR` model receives `+₹35,000` net value (`52.9%` of the claimed `+₹66,194` ROI!). QA automation savings should be reported separately from distress-routing economics.
2. **Missing 7-day freeze roll-rate & recovery slippage cost:** At `16.67%` FAR, EQlizer freezes **1,642 non-distressed delinquent accounts per 10,000 calls** for 7 days (`POST /dialer/suppress-7d-and-hardship-ticket`). In retail collections, suppressing contact on 16.7% of the book increases SMA-0 → SMA-1 → SMA-2 → NPA roll rates. Even a conservative ₹150–₹400 expected slippage cost per wrongful freeze adds **−₹2.46L to −₹6.57L** in losses, turning ROI deeply negative.
3. **3.24% Alert Precision = Agent Abandonment:** `1,642` false handoffs vs. `55` true catches (**30 false alarms per 1 true catch**) guarantees immediate alert fatigue on a live collections floor.
4. **Omitted TP review cost & steep Ombudsman prior:** `review_cost` charges only `fp * ₹48` (omitting `tp * ₹48 = ₹2,640` and supervisor lock-resolution time), while `r_prevent = 10%` at `1.5%` prevalence assumes `15` Ombudsman complaints per 10,000 calls (far above typical NBFC Ombudsman complaint rates per 10k calls).

---

## 5. Live Demo Landmines & Cross-Document Contradictions

### Live Demo Bugs ([app.py](../demo/app.py), [prepare_demo_assets.py](../demo/prepare_demo_assets.py))
1. **`--cached` consent kill-switch corrupts chart:** `_replay_cached_trace` (`L198`) never updates `sess._t_sec` (stays `0.0`). Clicking `"Withdraw Voice Consent Now"` (`L435-L456`) appends a duplicate `t_sec = 1.0`, breaking `df.set_index("t_sec")` charts (`L495-L496`).
2. **Synthetic demo tones are BELOW the 300 Hz telephony bandpass cutoff:** `_synth_demo_call` (`L174-L188`) generates `180 Hz` and `160 Hz` sine waves — `apply_telephony_bandpass_8k` (`300–3,400 Hz`) attenuates both tones!
3. **Tab 1 vs. Tab 2 visual contradiction:** `chosen_out` selects `peak_out` (`L241, L398`), so on `calm_ptp_amrnb_babble` Tab 1 shows `LOW AUDIO CLARITY` from `t=10 s`, while Tab 2's bar chart (`L496`) plots `iloc[-1]` (`t=12 s`: `63.4% calm`).
4. **Sidebar context drift before CRM confirm:** Changing `dpd_bucket` or `hardship_eligible` in the sidebar without clicking `"Stream Call"` leaves `st.session_state.last_ctx` stale; clicking `"Confirm Staged CRM Action"` dispatches the *old* DPD bucket, not what the sidebar shows.
5. **Misleading labels & runbook mismatch:**
   - [DEMO_RUNBOOK.md](../DEMO_RUNBOOK.md#L8-L9) scripts a Hindi matched-text debt-collection pair (*"Main shukravaar tak payment kar dunga"*), whereas `--cached` replays two **North American RAVDESS actors** (`Actor 21 M` vs. `Actor 24 F`) repeating *"Kids are talking by the door"* 3×.
   - Sidebar radio option `"Held-Out RAVDESS Test Actors (21–24)"` (`L296, L305-L310`) actually reads ALL test corpora from `manifest_frozen.csv` (`CREMA-D` + `IITKGP` + `RAVDESS`) and slices `[:20]`.
   - `"Clean 8 kHz PCM"` (`L158`) skips `apply_telephony_bandpass_8k`, mismatching narrowband priors.
   - ROI preset sliders (`L509-L511`) don't reset when switching presets in Streamlit once touched (missing preset-keyed widget keys).

### Cross-Document & Reproducibility Contradictions
- **Pytest pass counts:** [README.md](../README.md#L73) (`54`) vs. [EQlizer_Report.md](../report/EQlizer_Report.md#L62) (`55/55`) vs. [P0_BUG_REPORT_LOG.md](../P0_BUG_REPORT_LOG.md#L18) (`51/51`).
- **128-d GRL ablation numbers:** [P2_BUG_REPORT_LOG.md](../P2_BUG_REPORT_LOG.md#L13) (`0.4732 -> 0.3815`, `23.52%` drop) vs. [invariance_results.json](../eval/invariance_results.json#L23-L25) (`0.4624 -> 0.4049`, `15.18%` drop).
- **Operating point (`tau, k, n`):** [P0_BUG_REPORT_LOG.md](../P0_BUG_REPORT_LOG.md#L35) (`0.40, 4/6`) vs. [operating_point_sweep.json](../eval/operating_point_sweep.json#L60-L63) (`0.45, 3/5`) vs. `GateConfig` default (`0.55, 3/5`).
- **Latency numbers:** [latency_report.json](../eval/latency_report.json#L3-L4) (`108.3 / 130.5 ms` Tier-0) vs. stale [dual_branch_results.json](../eval/dual_branch_results.json#L41-L42) (`50.2 / 71.3 ms` Dual-Branch).
- **`make reproduce` gap:** [reproduce_all.py](../eval/reproduce_all.py) does **not** run `splits.py`, training, `sweep_operating_point.py`, `eval_indian_set.py`, or `benchmark_e2e_cpu.py`; [Makefile](../Makefile#L3) hardcodes Windows `.venv/Scripts/python.exe`.
- **Hygiene:** Local Windows username paths (`C:\Users\...\`) are committed in [tier0_results.json](../eval/tier0_results.json#L20) and [dual_branch_results.json](../eval/dual_branch_results.json#L20); [scripts_en_hi.md](../data/scripts_en_hi.md#L115) hardcodes `d:\EQlizer\local_audio\meta.csv`; unused `OnnxTier1Predictor` and `transformers>=4.41` remain in the repo.

---

## 6. Actionable Improvement Blueprint (Prioritized Roadmap)

### Phase 1 — P0 ML Fixes (Eliminate Leakage & Fix Prediction Accuracy)
1. **Remove RMS-to-label circularity & add Indian speakers to `val` ([splits.py](../data/splits.py)):**
   - Do **not** split `IITKGP-SEHSC` `sad`/`fear` via raw RMS energy. Either (a) keep `IITKGP-SEHSC` in a **4-class/coarse mapping** (or map `sad` + `fear` consistently without using RMS as a labeler, e.g., using speaker-independent perceptual consensus or evaluating `IITKGP` on non-RMS coarse taxonomy + binary distress), and (b) split the 10 `IITKGP` speakers as **`4 train (2F+2M) / 2 val (1F+1M) / 4 test (2F+2M)`** so validation checkpointing, calibration, and `SafetyGate` sweeps actually include Indian Hindi speech.
2. **Add a Dedicated Binary Distress Head + Proper Calibration ([train_fusion.py](../train/train_fusion.py)):**
   - Trying to optimize 5-class UAR (with heavily constructed `stressed`/`resigned` proxies) and safety-critical `p_distressed` through the same softmax causes precision collapse (`3.24%`).
   - Add a **dedicated binary `distress_head` (`Linear(bottleneck, 1)`)** trained with unweighted/lightly-weighted BCE + **temperature + bias calibration (`fit_bias=True`)** or Platt scaling on `val` (including Hindi `val` speakers). Verify `post_distress_brier < pre_distress_brier` as a hard CI check.
3. **Train Across the Full SNR Spectrum (Clean + Noisy) + Promote Dual-Branch (or Tabular-GBDT + CNN Ensemble) to Default:**
   - In `_degrade_8k(..., "train")`, sample **30% clean `G.711`/`AMR-NB 12.2k` (`25–40 dB` SNR)**, **40% moderate noise (`12–22 dB`)**, and **30% harsh noise (`6–12 dB` modulated babble + PLC)**, PLUS random partial-speech window cropping (`1.0–2.5 s` voiced + silence) so `openSMILE` sees live `RingBuffer8k`-like windows during training.
   - Promote **`Dual-Branch` (`eGeMAPS + Native 8 kHz Log-Mel DS-CNN`)** — or ensemble `Dual-Branch` with a fast `LightGBM` / `CatBoost` ONNX model on `eGeMAPS 93-d` (tabular GBDTs almost always crush small MLPs on 93-d `eGeMAPS` and run in `< 1 ms` CPU!) — to the single active default across `demo/app.py`, `batch_qa.py`, `call_sim.py`, `sweep_operating_point.py`, and `fairness.py`.
   - Delete or thin-wrap `run_tier0_pipeline.py` and `run_dual_branch_pipeline.py` so `cache_and_train_all.py` is the **single source of truth**.
4. **Fix Streaming DSP Parity ([stream_engine.py](../runtime/stream_engine.py)):**
   - Apply `apply_telephony_bandpass_8k(sanitize_headroom_8k(chunk_8k))` on incoming chunks (or maintain causal SOS filter state `zi` across 1-second chunks via `sig.sosfilt(..., zi=...)` so chunk boundaries have zero filter transients!).
   - Gate `openSMILE` inference on `ring._filled >= WIN_SAMPLES_8K` (or slice active filled buffer during the first 2 s) so `1.5 s` of zero-padding never poisons `t = 1..2 s` predictions.
   - Never silently fall back to `StubAcousticPredictor` unless explicitly requested in tests.

### Phase 2 — P0 CRM Staging & Compliance Refactor (Eliminate Ambiguity)
1. **Replace Free-Form `crm_staged_action: str` with a Typed `CrmStageCode` Enum + Explicit Payload Contract ([schemas.py](../runtime/schemas.py), [policy_engine.py](../runtime/policy_engine.py), [dispatcher.py](../runtime/dispatcher.py)):**
   - Define `CrmStageCode = Literal["COOLING_OFF_7D_HARDSHIP", "CALLBACK_24H_NPA_CLIFF", "NPA_SPECIALIST_REVIEW", "RESTRUCTURING_OPTIONS_ELIGIBLE", "HARDSHIP_CREDIT_REVIEW", "SUPERVISOR_WARM_TRANSFER", "CALLBACK_CLEARER_LINE", "TECH_FALLBACK_INCIDENT"]` + separate human-readable `crm_display_label`.
   - Route `ActionDispatcher.confirm_crm_action()` **exclusively on `CrmStageCode`** (zero substring parsing, zero re-evaluating `dpd_bucket >= 80` in `dispatcher.py` so staged and dispatched actions can NEVER contradict each other).
   - **Fix RBI IRACP DPD math:** Use `dpd_bucket + 7 >= dpd_npa_threshold` (i.e., `DPD >= 83` or configurable `dpd_npa_cliff = 80`) for 7-day cool-off prevention, and handle **`DPD == 89..90`** with **same-day (4h) senior specialist callback** so a 24h callback cannot push a borrower over Day 90 into NPA!
   - **Add `idempotency_key = f"{call_id}:{crm_stage_code}"`** with a `UNIQUE` constraint in `confirmed_crm_events`, and if an account already has an active cross-call lock (`R-ACCOUNT-LOCK`), stage `EXISTING_LOCK_SPECIALIST_ROUTING` rather than duplicating a fresh 7-day cool-off ticket.
2. **Fix the 5 Concrete Runtime/Audit Bugs:**
   - **Post-latch `R-CONSENT` / `R-HOURS`:** Return `reason_codes=("R-CONSENT", self.latch_reason)` so `build_handoff_packet()` selects the right opener, `stream_engine.py` still emits `HandoffPacket` and sets `legal_hold=dec.account_locked_sqlite`, and `audit_store.py` never writes `"R-CONSENT"` into `locked_accounts.reason_code`.
   - **Fix `dismiss_false_latch()`:** Only allow uncertainty-hold annotation when `R-PERSISTENT-UNCERTAINTY` is present, rename the field to `qa_dispute_logged_session_still_latched=True`, and never falsely report `cleared_uncertainty_hold=True` on `R-DEESCALATION-FAILED` or `R-CORRUPT-STATE`.
   - **Fix `R-HARDSHIP` & `R-SILENCE-WAIT`:** Add `2-of-3` hysteresis to `R-HARDSHIP` so restructuring offers don't flicker on 1-second blips; decay/reset `_hi_streak` and `_quad_streak` after `>= 3` consecutive `R-SILENCE-WAIT` windows; align `policy_eligibility_check_required=True` on distress hardship tickets too.
   - **Fix `erase_borrower()` `legal_hold` bug:** Guard `DELETE FROM agent_disputes` and `DELETE FROM confirmed_crm_events` with `if held == 0:` (matching `erase_call()`).
   - **Fix `batch_qa.py`:** Fail closed if `--consent-manifest` is missing in `ivr_consented_borrower` mode (unless an explicit `--assume-all-consented-demo` flag is passed); in `agent_conduct_only` mode, run an **agent aggression/conduct monitor** (`p_angry`, high arousal, high loudness) instead of a borrower distress lock.
   - **Fix SQLite WAL concurrency:** Add a `threading.Lock`, `PRAGMA busy_timeout=5000`, `PRAGMA synchronous=NORMAL`, and benchmark `benchmark_e2e_cpu.py` against a real temp disk WAL DB (or batch audit writes per call / async queue) for honest concurrency sizing.

### Phase 3 — P1 Demo, Unit Economics & Judge-Proofing
1. **Fix all 5 Streamlit demo bugs ([app.py](../demo/app.py)):**
   - Set `sess._t_sec = float(df["t_sec"].iloc[-1])` inside `_replay_cached_trace()` so `"Withdraw Voice Consent Now"` works cleanly in `--cached` mode.
   - Change synthetic test tones from `160/180 Hz` to `450/520 Hz` (inside the `300–3,400 Hz` passband).
   - Plot Tab 2's probability bar chart from `last_out.observation.probs` (matching Tab 1's active card) and sync sidebar edits to a visual `"Context modified — click Stream Call to re-run"` banner.
   - Bypass `ui_hold_sec` on `R-UNCERTAIN-AUDIO` and `R-DISTRESS-CANDIDATE` so the UI can never show `Action: continue` under a warning banner.
   - Align [DEMO_RUNBOOK.md](../DEMO_RUNBOOK.md) with the actual `--cached` clips (or include consented/synthetic Hindi matched-text traces).
2. **Make the BFSI ROI Model VC-Proof ([metrics.py](../eval/metrics.py)):**
   - Remove the hardcoded `+₹35,000` constant QA gift from distress-routing net value (show **Phase 1 Batch QA ROI** and **Phase 2/3 Live Distress-Routing ROI** as two clean, separate rows).
   - Add `tp * ₹48` review cost and an explicit **`false_freeze_slippage_cost_inr`** slider (e.g., `₹0` for Shadow QA / soft human-in-the-loop prompt vs. `₹300` for automated 7-day dialer freeze).
   - Include `premature_pre_onset_latch_rate` transparently in the test call-level FAR table.
3. **Complete Minimum Viable Human Ground-Truth Validation & Reconcile All Docs:**
   - Run 3 teammates blindly through [annotate_cli.py](../eval/annotate_cli.py) on 40–50 stratified Indian clips (~15 min each) and record 2–4 uncut 60 s `CALL_A`/`CALL_B` role-play calls so Krippendorff's $\alpha$ and multi-turn FAR are real numbers, not "pending".
   - Honestly disclose the `31–50` age gap (`32.03 pp`) and per-corpus `IITKGP` gender gap in the Failure Register rather than hiding behind pooled averages.
   - Regenerate all JSONs + `results_summary_table.md` from one clean `reproduce_all.py` run, strip absolute local paths, remove unused `Tier-1`/`transformers` code, and reconcile test/mutant/latency numbers across `README.md`, `DECISIONS.md`, `DEMO_RUNBOOK.md`, and `EQlizer_Report.md`.
