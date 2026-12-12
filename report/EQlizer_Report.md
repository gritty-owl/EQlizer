# EQlizer: Voice-Only Affect Detection, Fail-Closed Distress Guardrail & Hardened CRM Staging

**Perfios × Techfest IIT Bombay 2026 · Theme 1 (Debt Collections) · Problem 1**  
*Offline CPU Runtime (`p50 = 35.2 ms / p95 = 37.9 ms` vs. `500 ms` SLA) · Zero-ASR Data Minimization Verified · Zero Paid APIs*

---

## 1. Problem Framing, Phased Wedge & Exact Unit Economics (`1.5%` Prevalence)

Indian outbound collections teams handle `10,000+` calls/day while manual QA audits only **2–3%** of calls. Transcript sentiment cannot distinguish a calm promise (*"Main shukravaar tak payment kar dunga"*) from the exact same sentence spoken under vocal tremor or breathy sobbing. Pushing a distressed borrower triggers **RBI Integrated Ombudsman** risk (illustrative cost: **₹15,000–₹25,000/complaint**) and breaches **RBI Responsible Business Conduct (RBC) Directions, 2025** and **MD – Regulatory Framework for Microfinance Loans, 2022**.

**EQlizer v3.3.2** is a CPU-only, offline acoustic perception and fail-closed guardrail sidecar separating two distinct economic phases:
1. **Phase 1 — Standalone Post-Call Batch QA (`+₹35,000 / 10k` calls):** Replaces 2–3% random human sampling with 100% IVR-consented acoustic QA flagging (`runtime/batch_qa.py`), delivering net QA-labor savings independent of live dialer intervention.
2. **Phase 2/3 — Soft Bot Suppression & Human-Confirmed Copilot (`₹0` Auto-Freeze Slippage):** At `1.5%` distress prevalence (`150` distress / `9,850` non-distress calls per `10k`), `r_prevent = 10%` (`₹2,000` gross / `₹1,952` net per true catch after `₹48` review), the **break-even live FAR at `₹0` slippage is `12.39%`**. Automatically writing a 7-day hard freeze at `1.79%–2.54%` precision (`₹250` wrongful-freeze slippage) loses `−₹2.84L` to `−₹4.31L / 10k`; therefore, EQlizer writes **`SOFT_BOT_SUPPRESSION`** (`24 h`, routing bot re-dials without blocking human outreach) and upgrades to hard cool-off **only on 1-click Agent Confirmation**.

| Scenario (`1.5%` prev., `r_prevent=10%`, `n=30+30` Held-Out) | Recall / FAR | Prec. | Phase 2/3 Copilot (`₹0` slip) | Phase 1 QA | Combined / 10k | Auto-Freeze (`₹250` slip) |
|---|---|---:|---:|---:|---:|---:|
| **Held-Out Exposure FAR** (`tau=0.325, k=3/5`) | `20.00%` / `11.67%` | `2.54%` | **`+₹3,384`** *(below 12.39% BE)* | `+₹35,000` | **`+₹38,384`** | `−₹2,83,990` |
| **Held-Out Full-Call FAR** (`tau=0.325, k=3/5`) | `20.00%` / `16.67%` | `1.79%` | `−₹20,256` *(above 12.39% BE)* | `+₹35,000` | **`+₹14,744`** | `−₹4,30,755` |
| **Target Production** *(illustrative)* | `80.00%` / `8.00%` | `13.22%` | **`+₹2,02,176`** | `+₹35,000` | **`+₹2,37,176`** | `−₹4,824` |

---

## 2. Corpora, Licences, Proxy Mapping & AMR-NB Codec Audit

We combine three non-commercial/public corpora on strictly speaker-disjoint `train` (`20,538` views) / `val` (`1,580`: `1,220` EN + `360` HI) / `test` (`1,937`: `1,217` EN `18` spk + `720` HI `4` spk `2F+2M`) splits (`data/splits.py`), plus `148` untouched zero-shot Indian clips (`local_audio/`, `7` spk `6M+1F`, gitignored):
- **CREMA-D** (`7,442` clips, `91` EN spk, `12` sentences) — Cao et al. (2014), Licence: **ODC-By 1.0**.
- **RAVDESS** (`1,440` speech clips, `24` EN spk, `2` sentences) — Livingstone & Russo (2018), Licence: **CC BY-NC-SA 4.0**.
- **IITKGP-SEHSC** (`4` train `2F+2M` / `2` val `1F+1M` / `4` test `2F+2M`, Hindi) — Koolagudi et al. (2011), **Academic Research Terms** (opaque `IITKGP_01..10` tokens).
- **3-Rater Blind Indian Audit (`local_audio/`, `n=148`, `eval/indian_human_rater_report.json`):** Three raters (`R1..R3`) rated all `148` clips audio-only in shuffled order (`seed=42`). An initial UI scale ambiguity on `angry` Valence (raw `α=0.4777`) was resolved via blind Pass-2 `--recheck-flagged` with calm decoys (with Pass-1 vs. Pass-2 audit provenance recorded in `eval/indian_human_rater_report.json`), reaching **Krippendorff's α**: Arousal **`0.8167`**, Binary Distressed **`0.8409`**, 5-Class **`0.6931`**, Valence **`0.6892`** (`excl. SPK_07`: `0.8365 / 0.8859 / 0.7454 / 0.7159`), with **`8/8` (`100%`)** unanimous match on contradiction prosody clips. Human agreement exposed why `resigned` fails (`42.9%` human recall vs prompts) and showed `SPK_07` (`1F`, `n=20`) had flat acting (`α_state=0.1414`); against Pass-2 human consensus, held-out `SPK_03..07` (`n=104`, 2-spk affine cal on `SPK_01..02`) reaches Arousal CCC `0.5093`, Valence CCC `0.2879`, 5-Class UAR `0.3482`, and all-148 binary distress AUROC **`0.7554`** (held-out `0.6848`).

Per `constraints.md` §2.1, `cooperative` merges into `calm_cooperative` and `evasive` is dropped (`pause_ratio > 0.45` emits a non-punitive clarity hint). Proxy targets (`stressed`, `resigned`) use `CREMA-D` `summaryTable.csv` (`VoiceVote`, `VoiceLevel` `[0,100]`) and `RAVDESS` intensity (`#D-01`), while `IITKGP-SEHSC` drops `surprise`/`sarcastic` (`4-class` leak-free eval). Train audio uses `G.711 μ-law` + `8%` `AMR-NB 12.2k`; test audio uses **unseen** `G.711 A-law` (`8–16 dB`) and `libopencore_amrnb` (`12.2k` & `4.75k` + modulated babble + `3%` burst PLC). On `60` held-out clips (`eval/codec_audit_results.json`): **HNR** (`ρ=0.864`), **F0** (`ρ=0.749`), and **Shimmer** (`ρ=0.699`) survive `AMR-NB 4.75k`, **Loudness** shifts by **`1.54σ`** (proving codec-matched priors mandatory), and **Jitter** drops to `ρ=0.282` on `G.711 A-law`.

![AMR-NB CELP Feature Distortion Audit](figs/amr_nb_distortion_audit.png)

---

## 3. Architecture, CPU Kill-Gate & Val-Only Calibration (Stage 1)

- **SSL Kill-Gate (`#D-05`):** On CPU (`i5-13450HX`, `2.5 s` ONNX FP32), **`wavlm-base` (L0–L6)** measured **`1,867.3 ms p95`** and **`distilhubert`** **`790.6 ms p95`** (both killed). We ship a **Dual-Branch 8 kHz Log-Mel DS-CNN/BiGRU + Prior-Clamped 93-d eGeMAPS (`±1.0 σ_pop` trust tube)** blended via `log_poe` with two `<1 ms` HistGBDT ONNX heads (`w_gbdt_cls=0.55`, `w_gbdt_bin=0.65`) achieving **`35.2 ms p50 / 37.9 ms p95`** (`644` concurrent calls / 64c, `PRAGMA synchronous=FULL`).
- **Paired Speaker Bootstrap (`2,000` draws, `18` unseen EN test spk, `eval/stage1_calibration_results.json`):** `Log-PoE` (`0.4822` UAR) vs `eGeMAPS+LogReg` (`0.4941` / `0.4764` traj) is a **statistical tie** (`Δ=+0.0035`, `CI [-0.0562, +0.0678]`, `p=0.953`), while `GBDT` (`0.4954`) significantly beats standalone `Dual-Branch NN` (`0.4330`, `Δ=+0.0595`, `p=0.011`).
- **Principled Probe O & Val Operating Point (`n=34/class` balanced val speakers):** Calibrated `entropy_abstain_floor=0.03` (below `min p10 = 0.0352` across 6 degraded val views) at `max_norm_entropy=0.90`, halving mean calm false-abstention on `val` (`7.35% → 3.43%`) and eliminating the `calm_ptp_amrnb_babble.wav` false latch without tuning on `local_audio` or raising `T_gbdt` (empirically shown to backfire).

![Paired Speaker Bootstrap and Phase 2/3 Break-Even ROI Diagnostics](figs/roi_and_bootstrap_diagnostics.png)

---

## 4. `SafetyGate` v3.3 & Stage 2 Hardened CRM Staging Architecture

Model scores never execute CRM actions. Instead, [policy_engine.py](../runtime/policy_engine.py) (lean kernel, zero `reset()`/`unlatch()`, **`119/119 = 100.0%` AST mutants killed**) emits `(trigger_reason, latched, ctx)` into the pure resolver [crm_policy.py](../runtime/crm_policy.py) (`POLICY_VERSION = "eqlizer-crm-policy-v1.0"`), freezing an immutable `StagedCrmSpec`:

![EQlizer v3.3.2 Zero-ASR Perception, Lean SafetyGate Kernel & Hardened CRM Staging Architecture](figs/crm_architecture_flow.png)

| Trigger | Configurable Internal NBFC Band (`dpd_days`) | Parameterized `CrmStageCode` | Lock on Agent Confirm / Endpoint (`Idempotency-Key`) |
|---|---|---|---|
| `R-DISTRESS` | `0..79` (`< effective_cliff`) | `STAGE_COOLING_OFF_AND_HARDSHIP_TICKET` | `CONFIRMED_HARD_COOLOFF` (`cooloff_days=7d`) / `POST /dialer/suppress-and-hardship-ticket` |
| `R-DISTRESS` | `80..88` (`Pre-Threshold Escalation`) | `STAGE_PRIORITY_HARDSHIP_CALLBACK` | `CONFIRMED_HARD_COOLOFF` (`<=48h`, def `24h`) / `POST /specialists/priority-hardship-callback` |
| `R-DISTRESS` | `89..90` (`Same-Day Boundary`) | `STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW` | `CONFIRMED_SAME_DAY_REVIEW` (`4h`) / `POST /specialists/same-day-hardship-review` |
| `R-DISTRESS` | `>= 91` (`Post-Threshold Governance`) | `STAGE_POST_THRESHOLD_HARDSHIP_REVIEW` | `CONFIRMED_POST_THRESHOLD_REVIEW` (`72h`) / `POST /specialists/post-threshold-hardship-review` |
| `R-ACCOUNT-LOCK` | Pre-existing active lock on re-dial | `STAGE_EXISTING_LOCK_SPECIALIST_ROUTING` | Reuses existing lock (no renewal) / `POST /specialists/route-existing-protected-account` |
| `R-HARDSHIP` | `<=90` eligible / `>90` or ineligible | `SURFACE_POLICY_APPROVED_*` / `LOG_*_CREDIT_REVIEW` | None / `POST /crm/surface-approved-...` or `POST /crm/log-hardship-credit-review` |
| Non-Distress Latch | `R-DEESCALATION-FAILED` / `R-PERSISTENT-UNCERTAINTY` / `R-CORRUPT-STATE` | `STAGE_SUPERVISOR_WARM_TRANSFER` / `*_RETRY_CLEARER_LINE` / `*_TECH_FALLBACK` | Call-scoped only (`account_locked_sqlite=False`); `Issue 2` allows 1-time `UNCERTAINTY → DISTRESS` upgrade |

- **Audit Store, Batch QA & Dispatcher Guarantees:** SQLite WAL uses `PRAGMA synchronous=FULL`, `BEGIN IMMEDIATE`, archive-safe pre-index dedupe (`locked_accounts_migration_archive`), `UNIQUE(borrower_token, source_call_id)`, one-shot `SOFT_BOT_SUPPRESSION` (`INSERT OR IGNORE`, never resurrected after `supervisor_resolve_lock()` `UPDATE`), SHA-256 business-intent `request_hash` idempotency (`CONFIRMED_LOCAL`), context drift checks on confirm, truthful `dismiss_false_latch()` (`cleared_uncertainty_hold=False`), and symmetric per-call retention under `legal_hold=1` across all 4 tables (minimal tokenized compliance retention, pending bank legal counsel sign-off) with RBI FREE-AI governance alignment. Offline [batch_qa.py](../runtime/batch_qa.py) fails closed when `--consent-manifest` is omitted in `ivr_consented_borrower` mode and evaluates isolated stereo channel 1 (`agent_conduct_only`) via dedicated `R-AGENT-*` conduct scoring without running borrower distress locks.

---

## 5. Results Summary Table (`results_summary_table.md`, `eval/*.json`)

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Test Split Used | Baseline |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | **`0.6629`** (Tier-0: `0.6429`) | Held-out EN (`n=1,217`, `18` spk, 8 kHz) | `eGeMAPS+Ridge`: `0.5570` |
| 1b | **Valence CCC** | **`0.5404`** (Tier-0: `0.4796`) | Held-out EN (`n=1,217`, `18` spk, 8 kHz) | `eGeMAPS+Ridge`: `0.3188` |
| 2 | **Discrete 5-Class UAR** | **`0.4822`** (`CI [0.4157, 0.5373]`; cold `0.4842`; Tier-0 `0.4033`; `p=0.953` tie vs LogReg; GBDT `0.4954 > DB-NN 0.4330` `p=0.011`) | EN (`n=1,217`, `18` spk) + HI 4-cls `0.3938` (`n=720`, `4` spk); `local_audio` `0.4250` (`G.711`) / `0.2866` (`AMR-NB 4.75k`) | `eGeMAPS+LogReg`: `0.4941` |
| 3 | **Content-Invariance** | Matched-text UAR **`0.4289`** (`+0.1789` vs text; Tier-0 `0.4249`); Rev-Arousal `r = 0.9167`; 12-way probe `0.5000 → 0.2083` (`70.0%` excess drop); Tier-0 128-d `z` `0.4683 → 0.3580` (`28.6%`) | `CREMA-D` matched (`n=192`, `14` spk) | Text-only: `0.2500` |
| 4 | **PTP Credibility (Stretch)** | **not attempted** *(gated per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Call FAR** | **`20.00%`** (`[9.5%, 37.3%]`) @ **`16.67%`** full FAR / **`11.67%`** exposure FAR (`4.38 s` median latch, `tau=0.325, tau_hi=0.55, k=3/5`) | `n=60` held-out calls (`30+30`, 50/50 G.711 A-law) | Unweighted frame softmax (>80% FAR) |
| 6 | **Fairness Gaps (`tau=0.325`, cold-start zero leakage)** | EN Gender UAR `Δ=0.0807`, Distress `Δ=0.2578`; Age `18–30 vs 31–50` UAR `Δ=0.1254`, Distress **`Δ=0.1990`**; HI 4-spk UAR `Δ=0.1250`, Distress `Δ=0.4500` (`low_speaker_sample_warning: true`); `local_audio` EN/HI `Δ=0.0071` | Speaker-cluster CIs (`eval/fairness_results.json`) | Reported w/ CIs + PR-AUC (`0.4245` / `0.8073` AUROC) |
| 7 | **CPU Streaming Latency** | **`p50 = 35.2 ms`, `p95 = 37.9 ms`**, `max = 41.3 ms` (`644` calls / 64c, WAL `FULL`) | `295` 1 Hz chunks on CPU | `WavLM-Base`: `1,867.3 ms p95` (killed) |

---

## 6. Top-5 Engineering Failure Register & Deferred Limitations

1. **Zero-Shot Indian Proxy & `AMR-NB 4.75k` Collapse:** On untouched `local_audio/` (`G.711`), `stressed` (`0/28`) and `resigned` (`0/28`) achieve `0.0%` recall (`R-HARDSHIP` inactive); under `AMR-NB 4.75k + 10 dB`, `angry` captures `25/32` calm clips (`UAR 0.2866`, contradiction acc `12.5%`). Requires native Indian multi-codec finetuning.
2. **Low Call-Level Recall (`20.0%`) & Full-Call FAR (`16.67%`):** Full-call FAR sits above `12.39%` live Phase 2/3 break-even (`-₹20,256/10k` at `₹0` slippage); **Phase 1 Batch QA (`+₹35,000/10k`)** + Soft Bot Suppression bridges pre-pilot rollout safely.
3. **Subgroup Sample Floors & Hindi Valence:** `IITKGP-SEHSC` test has only `4` unseen speakers (`2F+2M`, dominated by `IITKGP_10`), Hindi Valence CCC is `0.0851` (masked out of `l_av`), `local_audio/` has `n=1` female (`SPK_07`), Age `50+` has `n=1`, and Age `31–50` shows `10.0%` distress recall (`5` spk).
4. **Reproducibility & Annotation Scope:** `cache_and_train_all.py` and `reproduce_all.py` are synced to `log_poe` with cold-start zero cross-clip leakage in `fairness.py`, distinct Tier-0 vs promoted UARs in `invariance.py` (`128-d` GRL probe on standalone `Tier0EGemapsMLP`), and completed 148-clip 3-rater blind Indian Krippendorff's α (`eval/indian_human_rater_report.json`); uncut 60–90 s live conversational calls remain deferred post-hackathon.
5. **Deferred CRM Refinements (`DECISIONS.md` #D-09):** Generalized 2-axis fault/risk lattice (`R-DEESCALATION-FAILED → R-DISTRESS`), `R-HARDSHIP` `2-of-3` hysteresis, and `R-SILENCE-WAIT` streak decay remain explicitly logged for post-hackathon hardening.
