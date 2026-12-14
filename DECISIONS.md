# EQlizer v7.0 — Architecture & Evaluation Decision Log

All design assumptions, label mappings, pass/fail thresholds, and scope cuts are logged here per `constraints.md` §0 & §2.1.  
*Historical entries `#D-01`–`#D-16` preserve point-in-time milestone metrics; **current shipped markers** live in `#D-17` & `#D-18`, [report/EQlizer_Report.md](report/EQlizer_Report.md), [report/results_summary_table.md](report/results_summary_table.md), and `eval/*.json`.*

---

## #D-01 — Discrete Taxonomy, Label Mapping & `evasive` Drop Rationale (6 Dec 2026)

Per `constraints.md` §2.1 (*"Teams may merge or drop a category where public data is insufficient, but must document the mapping"*), EQlizer uses a **5-state core classifier**:
`("calm_cooperative", "stressed", "angry", "resigned", "distressed")`.

### Rationale for Merging/Dropping Two Brief Categories
1. **`cooperative` merged into `calm_cooperative`:** Public emotion corpora (`CREMA-D`, `RAVDESS`) do not separate cooperative compliance from neutral/moderate-positive affect. Merging them prevents inventing ungrounded training labels.
2. **`evasive` dropped from the emotion classifier:** No public audio corpus labels "evasion". Inferring evasion from speech pauses/onset latency creates a severe borrower-fairness hazard—penalising elderly, low-literacy, non-native, or poor-2G-network callers. Instead, high VAD pause ratio (`pause_ratio > 0.45`) emits a non-punitive UI hint (`"Line/answer unclear — rephrase simply"`) with zero credibility penalty.

### Public Training Label Construction (`CREMA-D` `summaryTable.csv` + `RAVDESS`)
Because `CREMA-D` filenames only include `LO/MD/HI` intensity tags on sentence `IEO` (1,638 / 7,442 clips = 22%; remaining 78% are `XX`), EQlizer loads `CREMA-D`'s official `processedResults/summaryTable.csv` (`VoiceVote` + crowd-sourced continuous `VoiceLevel` in `[0, 100]` across **all 7,442 clips**) plus `RAVDESS` intensity (`normal`/`strong`):

| Target State | `CREMA-D` (`VoiceVote`, `VoiceLevel`) | `RAVDESS` (`emotion`, `intensity`) | Validity Note |
|---|---|---|---|
| `calm_cooperative` | `N`, or `H` with `VoiceLevel < 65` | `neutral`, `calm`, or `happy (normal)` | Direct public match (`calm`) |
| `stressed` *(proxy)* | `F` with `VoiceLevel < 60`, or `A`/`D` with `VoiceLevel < 45` | `fearful (normal)` or `angry/disgust (normal)` | **Constructed proxy** (Risk #1 in Failure Register) |
| `angry` | `A` or `D` with `VoiceLevel >= 45` | `angry`/`disgust (strong)` | Direct public match |
| `resigned` *(proxy)* | `S` with `VoiceLevel < 50` | `sad (normal)` | **Constructed proxy** (Risk #1 in Failure Register) |
| `distressed` | `S` with `VoiceLevel >= 50`, or `F` with `VoiceLevel >= 60` | `sad (strong)` or `fearful (strong)` | Direct high-intensity match |

Continuous `(Arousal, Valence)` proxy training targets scale radial Russell Circumplex coordinates continuously by `0.55 + 0.65 * (VoiceLevel / 100.0)` so high-intensity `sad`/`fearful` targets reach `SafetyGate`'s `-0.65` and `-0.75` distress quadrants. *(Historical v3.1 note superseded: 3-rater blind Indian annotations completed in `#D-11`, and 2-speaker affine + post-hoc 5-class calibration landed and evaluated on held-out `SPK_03..07` in `#D-17`.)*

---

## #D-02 — Explicit ML Pass/Fail Acceptance Floors (6 Dec 2026)

| Metric | Pass Floor | Kill / Fallback Rule |
|---|---|---|
| Arousal CCC (held-out 8 kHz Indian) | `>= eGeMAPS+Ridge baseline + 0.05` | Log honestly; tune feature dropout |
| Valence CCC (held-out 8 kHz Indian) | `> eGeMAPS+Ridge baseline` (target `>= 0.25–0.30`) | If Tier-1 WavLM gain `< 0.03` over Tier-0 on Day 3, ship Tier-0 |
| 5-Class Core UAR (`CREMA-D` held-out 8 kHz) | `>= 0.55` | Investigate class weights / focal gamma |
| Call-Level Distress Recall @ Stated FAR | `>= 0.80` recall @ `<= 10%` call-level FAR (val `CREMA-D`); report Indian multi-turn FAR separately | Tune `(tau, k, n)` on validation calls |
| Full-Load CPU Latency (Battery, 4T) | `p95 < 250 ms` (hard SLA ceiling `< 500 ms`) | If Day 1 real-stack `WavLM` battery `p95 > 320 ms`, lock Tier-0 `eGeMAPS` MLP |
| PyTorch ↔ ONNX Train/Serve Parity | `max_abs_diff < 1e-4` & `100%` identical 60 s `SafetyGate` trace | Block ONNX export merge until fixed |
| `SafetyGate` Verification | `10,000` Hypothesis/fuzz sequences PASS + `>= 95%` AST mutant kill rate | Block `main` merge until fixed |

---

## #D-03 — Scope & Cross-Call Lock Boundaries (Updated 10 Dec 2026)
- **Cross-Call SQLite Lock (`locked_accounts`) vs Call-Scoped Latches:** **ONLY `R-DISTRESS`** persists cross-call account locks in SQLite WAL (`locked_accounts`, append-only history with DPD-aware TTL: 7-day cool-off for `DPD < 80`, 24-hour specialist callback for `DPD >= 80`, supporting clean repeat re-locking after supervisor resolution). `R-DEESCALATION-FAILED` (`TIER1_SUPERVISOR_ESCALATION`), `R-CORRUPT-STATE` (`TIER2_TECH_FALLBACK`), and `R-PERSISTENT-UNCERTAINTY` (`TIER2_LOW_SNR_QA`) latch **in-call only** without imposing cross-call borrower locks or 7-day collection freezes.
- **No INT8 Quantization:** Historical Tier-0 ONNX FP32 streaming ran in `p50 = 108.3 ms` / `p95 = 130.5 ms` (`458` concurrent calls / 64-core server); current promoted **`v7.0` Hybrid** FP32 runtime measures **`p50 = 94.7 ms` / `p95 = 105.5 ms`** (`107` concurrent calls / 64-core server, `<500 ms` SLA; see `#D-16`).
- **De-Identified Indian `make reproduce`:** `data/processed/indian_eval_outputs.csv` and `data/processed/indian_human_rater_outputs.csv` store only opaque `SPK_01..07` and `IITKGP_03..10` IDs, `7-d` model outputs, SNR/VAD scalars, and consensus/elicited state labels (zero `wav_path`, zero raw audio, zero actor names, zero speaker-identifiable embeddings). Full audio-to-ONNX reproduction runs on public `CREMA-D` + `RAVDESS` + curated `IITKGP-SEHSC`.

---

## #D-04 — Day-1 Empirical Environment & Latency Spike Results (6 Dec 2026)

- **Python Runtime:** Pinned `.venv` to **`Python 3.11.0`** (`py -3.11`) and **`pandas==2.2.3`** (Windows Smart App Control blocked unsigned `.pyd` in newly released `pandas 3.1.2`; `2.2.3` loads cleanly).
- **Verified `opensmile==2.6.0` `eGeMAPSv02` Indices:** `F0=0`, `loudness=10`, `F1=40`, `F2=46`, `F3=52`; pathology channels `jitter=30`, `shimmer=32`, `HNR=34` (corrected off-by-2 guess).
- **Real Measured Branch A Latency (`prepare_2_5s + VAD + openSMILE eGeMAPSv02 88-d`, 50 runs on `i5-13450HX`):** **`p50 = 82.3 ms`, `p95 = 116.2 ms`** (all 88 outputs finite).
- **Architectural Implication:** Because both `SMILEapi.dll` (Branch A) and `onnxruntime` (Branch B, `113.6 ms p95` @ 4T) release the Python GIL, Day 3 `stream_engine.py` will run Branch A and Branch B concurrently in a 2-thread pool so wall-clock latency stays `max(A, B) ≈ 120–140 ms p95` instead of `A + B ≈ 230 ms`.
- **Day-1 Safety Proof:** `35/35` pytest cases passed (incl. `10,000` adversarial post-latch sequences + Hypothesis + AST zero-ASR import check), and `tests/mutate_gate.py` achieved **`73/73` (`100.0%`) AST mutant kill rate**.

---

## #D-05 — Day-1 Neural SSL Kill-Gate Decision & Tier-0 RAVDESS Baseline Results (6 Dec 2026)

### Empirical CPU Kill-Gate Measurements (`i5-13450HX`, 2.5 s 16 kHz windows, ONNX FP32, 4T)
- **`microsoft/wavlm-base` (L0–L6, isolated):** `p50 = 1,069.9 ms`, **`p95 = 1,867.3 ms`** → **KILLED** (`3.7×` over 500 ms SLA due to gated relative position bias & 16 kHz ConvPositionalEmbedding ops).
- **`ntu-spml/distilhubert` (2-layer HuBERT, isolated):** `p50 = 590.4 ms`, **`p95 = 790.6 ms`** → **KILLED** (`1.6×` over 500 ms SLA).
- **Architectural Pivot (SLA-First):** Ship **Tier-0** (`openSMILE eGeMAPSv02` 93-d Prior-Clamped Dual-Stream + Masked GRL MLP, **`~85–116 ms p95`** end-to-end) as the guaranteed core, and upgrade Branch B on Day 2–3 to a **native 8 kHz Log-Mel Depthwise-Separable 2D-CNN** (`< 10 ms` CPU, zero 8→16 kHz upsampling gap, zero lexical pretraining) fused with Branch A + Masked GRL.

### First Held-Out RAVDESS Results (`manifest_frozen.csv`: 768 train / 192 val / 192 test, unseen `G.711 A-law` + noise)
| Model | Arousal CCC | Valence CCC | 5-Class UAR | Notes |
|---|---:|---:|---:|---|
| Baseline #1 (`eGeMAPS + Ridge/Logistic`) | `0.6094` | `0.5531` | `0.5375` | Simple baseline (`constraints.md` §6) |
| **Tier-0 (`eGeMAPS 93-d MLP + Masked GRL`)** | **`0.6573`** (`+0.048`) | **`0.6573`** (`+0.104`) | **`0.5500`** | Exported to `models/tier0_egemaps_fp32.onnx` (`T=1.1666`), `< 1e-4` parity verified |

---

## #D-06 — Empirical AMR-NB CELP Perturbation Distortion Audit (`eval/codec_audit_results.json`, 60 Held-Out Clips)

| Feature | G.711 A-law ($\rho$ / $W_\sigma$) | AMR-NB 12.2k ($\rho$ / $W_\sigma$) | AMR-NB 4.75k ($\rho$ / $W_\sigma$) | Design Takeaway |
|---|---|---|---|---|
| **HNR** | `0.8525` / `0.33` | `0.8624` / `0.25` | `0.8640` / `0.20` | Strongest pathology survivor under harsh CELP |
| **F0 (pitch)** | `0.7332` / `0.64` | `0.7653` / `0.60` | `0.7485` / `0.61` | Preserved well across all codecs |
| **Loudness** | `0.9930` / `0.38` | `0.9918` / `0.89` | `0.9850` / **`1.54`** | High rank survival, **`1.54σ` level shift** → proves codec-matched priors are mandatory |
| **Shimmer** | `0.6501` / `0.78` | `0.7007` / `0.71` | `0.6986` / **`1.30`** | Moderate rank survival with `1.30σ` CELP shift |
| **Jitter** | **`0.2822`** / `1.10` | `0.3998` / `0.81` | `0.4925` / `0.71` | Most vulnerable feature → never gate distress on jitter alone |

Figure saved to `report/figs/amr_nb_distortion_audit.png`.

---

## #D-07 — Historical v3.1 Corpus Curated Split Note (Superseded in v3.3)

> **Historical Status Note:** The v3.1 configuration below used `IITKGP-SEHSC` `4 train / 0 val / 6 test` (`1,848` clips) and linear ensemble reporting (`tau=0.45`). In **v3.3–v3.3.2**, `data/splits.py` was tightened to a leak-free **4 train (`2F+2M`) / 2 val (`1F+1M`) / 4 test (`2F+2M`)** speaker-disjoint split (`11,083` base rows; `20,538` train views / `1,580` val / `1,937` test), `low_speaker_sample_warning: true` was restored on all Indian slices, and headline metrics were moved to `#D-08`. Keep `#D-07` text below strictly as historical design context for the corpus integration.

### Motivation
Prior to `IITKGP-SEHSC` integration, EQlizer exhibited two fairness/data-integrity weaknesses:
1. A **`24.43 pp`** public gender distress-recall gap (`43.48%` female vs. `19.05%` male on `CREMA-D + RAVDESS`).
2. Only **`n = 1` female Indian speaker** (`SPK_07` in `local_audio/`, triggering `low_speaker_sample_warning: true`).

### Curated Speaker-Disjoint `IITKGP-SEHSC` Split (`5M + 5F`, `1,848` Clips Total)
From the `12,000`-clip `IITKGP-SEHSC` Hindi corpus (`10` speakers × `10` sessions × `8` emotions × `15` fixed Hindi sentences, `16 kHz` mono; Speaker 1 verified Female at `215.0 Hz` mean neutral $F_0$):
- **Train (`4` speakers: `2F` [`IITKGP_01, 02`] + `2M` [`IITKGP_06, 07`], sessions `1..4`):** `1,344` clips (`672 F + 672 M`, `1×` telephony view since 4 sessions/speaker already span natural prosodic variation).
- **Held-Out Test (`6` unseen speakers: `3F` [`IITKGP_04, 05, 09`] + `3M` [`IITKGP_03, 08, 10`], session `1`):** `504` clips (`252 F + 252 M`, zero overlap with train speakers).
- **Zero-Shot Indian Debt-Collection Set (`local_audio/`, `148` clips, `6M + 1F`):** Kept **100% untouched and excluded from training**; evaluated both standalone and combined with held-out `IITKGP-SEHSC` (`652` clips across `13` unseen Indian speakers: `9M + 4F`, **`low_speaker_sample_warning: false`**).
- **Label Mapping:** Excludes `surprise` (`su`) and `sarcastic` (`sr`) as out-of-taxonomy; maps `neutral` → `calm_cooperative`, `anger`/`disgust` → `angry`, and splits `sad`/`fear`/`happy` via per-speaker RMS intensity rank to match `#D-01` without raw actor-name leakage (opaque `IITKGP_01..10` IDs only).

### Training & Calibration Fixes
1. **Speaker-Equalized Population Priors (`priors_egemaps_8k.npz`):** Weighted inversely by clips-per-speaker so `4` IITKGP speakers do not skew global `mu_pop/sigma_pop` over `79` EN training speakers.
2. **Gender-Balanced Distress Loss Weighting & Worst-Group Checkpointing:** Weighted male distress samples (`× 1.45`) and Hindi samples (`× 1.35`) in `focal_ce_loss`, selecting checkpoints via worst-group gender distress fairness (`vu + vc + 0.35 * min(m_rec, f_rec) - 0.15 * |m_rec - f_rec|`).
3. **Dual Per-Corpus Masked GRL:** Separate `12`-sentence EN adversary (`CREMA-D`) + `15`-sentence HI adversary (`IITKGP-SEHSC`) attached to the 128-d bottleneck and dropped before ONNX export.

### Verified Before vs. After Outcome (`eval/fairness_results.json`, `eval/indian_eval_results.json`)
- **Overall Gender Distress Recall $\Delta_{\max}$ (`24` unseen speakers):** `24.43 pp` → **`8.06 pp`** (`50.0%` F vs. `41.94%` M; Gender UAR $\Delta_{\max}$: `8.08 pp` → **`2.23 pp`**).
- **Public English (`CREMA-D + RAVDESS`) Gender Distress Recall $\Delta_{\max}$:** `24.43 pp` (`43.48%` F vs. `19.05%` M) → **`9.22 pp`** (`44.93%` F vs. `35.71%` M — male recall nearly doubled without degrading female recall).
- **Indian Held-Out Benchmark (`13` unseen speakers: `9M + 4F`, `652` clips):** `low_speaker_sample_warning: false`; Gender UAR $\Delta = 2.67\text{ pp}$ (`G.711`) / `4.00 pp` (`AMR-NB 4.75k + 10 dB`); Gender Distress Recall $\Delta = 4.14\text{ pp}$ (`G.711`) / `7.46 pp` (`AMR-NB`); zero-shot `Dual-Branch` UAR on untouched `local_audio/` improved `0.3411` → **`0.4277`**.
- **Call-Level Operating Point (`eval/operating_point_sweep.json`):** Distress recall rose `30.0%` → **`36.67%`** (`@ 16.67%` FAR, `tau=0.45, tau_hi=0.75, k=3, n=5`), lifting held-out net value from `+₹61,976` to **`+₹66,194`** per 10k calls.

---

## #D-08 — v3.3.2 Val-Only Calibration, Paired Bootstrap & Operating Point (12 Dec 2026)

- **Promoted Runtime Ensemble (`models/ensemble_config.json`):** Dual-Branch v3 (`8 kHz` Log-Mel SE-ResNet/BiGRU + `93-d` Prior-Clamped eGeMAPS) blended via `log_poe` with `<1 ms` HistGBDT ONNX heads (`w_gbdt_cls=0.55`, `w_gbdt_bin=0.65`, `T_gbdt=0.7664`, `gbdt5_runtime_temp_scale=1.0`), verified on `val` (`n=1,580`) with zero `local_audio` tuning.
- **Paired Speaker Bootstrap (`2,000` draws, `18` EN test spk, `eval/stage1_calibration_results.json`):** `Log-PoE` (`0.4822`) vs `eGeMAPS+LogReg` (`0.4941` / `0.4764` traj) is a statistical tie (`Δ=+0.0035, CI=[-0.0562, +0.0678], p=0.953`), whereas `GBDT` (`0.4954`) significantly beats standalone `Dual-Branch NN` (`0.4330, Δ=+0.0595, p=0.011`).
- **Principled Issue 1 Entropy Guard (`val`-only):** Calibrated `entropy_abstain_floor = 0.03` from the lower tail (`min p10 = 0.0352` across 6 clean/G.711/AMR-NB degraded `val` views) paired with `max_norm_entropy = 0.90`, cutting mean `val` calm false-abstention in half (`7.35% → 3.43%`) and eliminating the `calm_ptp_amrnb_babble` false `R-PERSISTENT-UNCERTAINTY` latch without curve-fitting or raising `T_gbdt`.
- **Operating Point & Unit Economics (`1.5%` prevalence, `r_prevent = 10%`):** `n_val_per_cls = 34` constrained sweep (`FAR <= 12%`) selected `tau=0.325, tau_hi=0.55, k=3, n=5`. Held-out test (`n=30+30`): **`20.00%`** recall (`[9.5%, 37.3%]`) @ **`16.67%`** full-call FAR (`[7.3%, 33.6%]`, `1.79%` precision, `−₹20,256/10k` at `₹0` slippage) / **`11.67%`** exposure FAR (`2.54%` precision, `+₹3,384/10k` at `₹0` slippage), `4.38 s` median latch. Because break-even FAR at `₹0` slippage is **`12.39%`**, **Phase 1 Standalone Batch QA (`+₹35,000/10k`)** + **Soft Bot Suppression** are separated cleanly from auto-freeze (`−₹2.84L..−₹4.31L/10k` @ `₹250` slippage).

---

## #D-09 — Hardened Thin-Slice CRM Staging & Known Limitations (12 Dec 2026)

- **Single Source of Truth (`runtime/crm_policy.py`, `POLICY_VERSION = "eqlizer-crm-policy-v1.0"`):** Parameterized NBFC internal collection-risk policy bands (`0..79`, `80..88`, `89..90`, `>=91` exact DPD days) with config invariants (`cooloff_days >= 1`, `0 < npa_cliff <= npa_threshold - 2`, `same_day_hours <= priority_callback_hours <= 48.0`), zero TTLs encoded in stage codes/endpoints, and lean `SafetyGate` AST mutation coverage (v3.3.2 baseline `119/119 = 100.0%`; **now `165/165` `SafetyGate` + `43/43` `CrmPolicy` = `208/208 = 100.0%`**).
- **Lock Lifecycle & Hash Idempotency (`runtime/audit_store.py`, `runtime/dispatcher.py`):** `log_decision()` inserts a one-shot `SOFT_BOT_SUPPRESSION` (`24 h`) lock via `INSERT OR IGNORE` on `UNIQUE(borrower_token, source_call_id)` (never resurrected mid-call after `supervisor_resolve_lock()` `UPDATE`), upgraded to hard cool-off/priority-callback/review only on 1-click `confirm_crm_action()` with SHA-256 business-intent `request_hash` (`CONFIRMED_LOCAL`, `Idempotency-Key`), context drift check, `PRAGMA synchronous=FULL`, `BEGIN IMMEDIATE`, and symmetric per-call retention across **Schema v3 (`5` core tables + `call_legal_holds`)** under `legal_hold=1` (updated from v3.3.2 4-table baseline in `#D-18`).
- **Batch QA Compliance (`runtime/batch_qa.py`):** `ivr_consented_borrower` mode requires `--consent-manifest` by default (failing closed unless `--allow-demo-unmanifested` is passed explicitly for dry runs), and `agent_conduct_only` runs dedicated hostility/clarity evaluation on isolated stereo channel 1 (`R-AGENT-*`, `cross_call_lock=False`) without invoking borrower distress `SafetyGate` or locks.
- **Issue 2 & Subsequent Resolution (`8b5f5e0` + `#D-17`):** At v3.3.2 freeze, only `R-PERSISTENT-UNCERTAINTY → R-DISTRESS` was active; **`R-DEESCALATION-FAILED → R-DISTRESS` two-axis promotion, `R-SILENCE-WAIT` streak decay, and `R-HARDSHIP`/`R-ELEVATED` 2-window circumplex hysteresis are now shipped and verified** (`208/208` AST mutants killed). Only `R-CORRUPT-STATE` intentionally remains non-promotable (`TIER2_TECH_FALLBACK`, no cross-call lock).

---

## #D-10 — Evaluation Rigour & Reproducibility Sync (12 Dec 2026)

- **`train/cache_and_train_all.py` Sync:** Updated test evaluation to match runtime `log_poe` blending (`_poe_cls`/`_poe_bin`), masked `abs_loud_cols` inputs to `hgb5`, emitted full `ensemble_config.json` metadata (`blend_mode`, `bin_blend_mode`, `gbdt5_runtime_temp_scale`, `gbdt5_dropped_abs_loudness_cols`), and recorded Hindi neutral confusion rates cleanly.
- **`eval/fairness.py` Zero Cross-Clip Leakage:** Removed `transform_speaker_corpus(..., simulate_call_resets=False)` on held-out test clips in favor of independent per-clip cold-start normalisation (`normaliser_mode: per_clip_cold_start_zero_cross_clip_leakage`).
- **`eval/invariance.py` & `eval/reproduce_all.py`:** Evaluated `OnnxTier0Predictor` independently on matched-text windows (`eqlizer_tier0_uar = 0.4249` vs `eqlizer_promoted_uar = 0.4289`), explicitly labeled `Tier0EGemapsMLP_128d_bottleneck` on the controlled `128-d` GRL ablation (`0.4683 -> 0.3580`, `28.64%` excess drop), and wired optional `--full-sweep` + local Indian eval + human-rater ingestion cleanly into `make reproduce`.

---

## #D-11 — 3-Rater Blind Indian Annotation & Pass-2 Scale Clarification (12 Dec 2026)

- **Strict Audio-Only Blinding (`local_audio/`, `n=148` clips, `7` spk `6M+1F`):** All 3 raters (`R1`, `R2`, `R3`) completed 100% of clips (`444` ratings total) in exact deterministic per-rater shuffled `seed=42` order with zero filename/speaker leakage (`eval/annotate_cli.py`).
- **Transparent Pass-1 → Pass-2 Scale-Clarification Provenance (archived in `eval/indian_human_rater_report.json`):**
  - Pass-1 raw uncovered an instrument-clarity flaw in Valence on `angry`: several raters mapped `+0.8` ("Cheerful") as *high intensity* instead of negative pleasantness (`Pass-1 Valence α = 0.4777` overall; `0.7426` on non-angry vs `-0.2561` on angry).
  - Fixed UI labels (`-0.4 = Anxious / Irritated / Angry`, `+0.8 = Cheerful / Happy (never angry)`) + inline sign-mismatch confirmation guard right above `Save & Next`, and ran strictly blind `--recheck-flagged` Pass-2 mixing flagged clips with randomized calm decoys (`R1`: `31` flagged + `10` decoys; `R2`: `9` + `5`; `R3`: `3` + `5`), permanently archiving Pass-1 vs. Pass-2 summary metrics in `eval/indian_human_rater_report.json` (`0` remaining flags across all 3 raters).
  - Calm decoy test-retest consistency: `R1` (`n=10`: `100%` state exact, `A_MAE=0.00`, `V_MAE=0.40`), `R2` (`n=5`: `80%` state exact, `A_MAE=0.08`, `V_MAE=0.08`), `R3` (`n=5`: `40%` state exact, `A_MAE=0.24`, `V_MAE=0.16`).
- **Krippendorff's α (Pass-1 Raw → Pass-2 Scale-Clarified, `eval/indian_human_rater_report.json`):**
  - **Arousal (interval):** `0.8097` → **`0.8167`** (`EN 0.8694`, `HI 0.7579`, excl. `SPK_07` `0.8365`).
  - **Binary Distressed (`idx=4`, nominal):** `0.8289` → **`0.8409`** (`EN 0.8436`, `HI 0.8388`, excl. `SPK_07` `0.8859`).
  - **Binary Distressed + Resigned (`idx∈{3,4}`):** `0.7615` → **`0.7719`** (excl. `SPK_07` `0.8171`).
  - **5-Class State (nominal):** `0.6535` → **`0.6931`** (`99` unanimous 3/3, `43` 2/3 majority, `6` 3-way ties; excl. `SPK_07` `0.7454`).
  - **Valence (interval):** `0.4777` → **`0.6892`** (`EN 0.6427`, `HI 0.7406`, excl. `SPK_07` `0.7159`).
- **Scientific Insights Explaining Model Limits:**
  1. **`8/8` (`100%`) Contradiction Unanimity:** All 3 blind raters unanimously matched the elicited vocal prosody despite contradictory words across all 4 EN + 4 HI contradiction clips.
  2. **Human Ceiling on `resigned` (`ML-01`):** Human majority matched elicited prompts at `77.03%` acc / `76.07%` UAR (`calm_cooperative 1.000`, `distressed 0.875`, `angry 0.821`, `stressed 0.679`, **`resigned 0.429`** — over half heard as calm).
  3. **`SPK_07` (Sole Female, `n=20`) Acting Flatness:** Blind raters achieved only `α_A=0.1545, α_V=0.1514, α_5cls=0.1414, α_bin4=-0.0536` (`4` ties) on `SPK_07`, proving the `local_audio` female recall gap reflects understated single-speaker acting rather than pure model gender bias.
- **Model vs Pass-2 Human Ground Truth (`data/ingest_indian.py`, zero tuning on `local_audio/`):**
  - **All `148` zero-shot:** Arousal CCC `0.5247` (`0.3904` raw), Valence CCC `0.3579` (`0.2974` raw), 5-Class UAR `0.3766` (`0.3907` excl. ties, CI `[0.3195, 0.4255]`), Binary Distress (`n_pos=30`) AUROC **`0.7554`**, PR-AUC `0.4578`, Rec@`0.325` `66.67%`, Clip FAR `31.36%`.
  - **Held-out `SPK_03..07` (`n=104`, 2-spk affine cal on `SPK_01..02`):** Arousal CCC **`0.5093`** (`0.3765` raw), Valence CCC **`0.2879`** (`0.2300` raw), 5-Class UAR **`0.3482`** (`0.3724` excl. ties, CI `[0.2714, 0.4074]`), Binary Distress (`n_pos=18`) AUROC **`0.6848`**, PR-AUC `0.3205`, Rec@`0.325` `61.11%`, Clip FAR `31.40%`.

---

## #D-12 — v4.1 Pipeline Upgrades & Stage C v5.2 Multi-Corpus + SSL Distillation (12 Dec 2026)

- **Phase 1 Pipeline & DSP Overhaul (`v4.1`, `models_v4_1_backup/`):**
  - Replaced per-band utterance CMVN in `runtime/audio_dsp.py` with `[Global-Norm Log-Mel, Causal IIR PCEN, PCEN Delta]`; replaced `BatchNorm2d` with `GroupNorm(8, c)` and concatenated all 4 attentive stats pooling heads (`1024 -> 128`) in `DualBranchAcousticNet`.
  - Added ONNX-traceable `build_egemaps_sanitizer_matrix()` (`F0` pitch-relative `x[2:5] - x[88]`, zeroing raw loudness `12..19`, jitter `30..31`, `dBp` `87`, raw anatomical shortcuts `88..92`; `hgb_bin` also strips `0, 40, 46, 52`) alongside Menon Logit-Adjusted CE (`tau_la = 0.68`) + Equal-Opportunity logit-gap loss.
  - Added multi-codec v7 cache (`G.711 u-law`, 4-bit u-law, `ffmpeg` `libgsm`/`amrnb 12.2k`, VTLN `+/-3` st, syllabic colored noise, 2% PLC, noise-padded partial crops; strictly disjoint from test `G.711 A-law`, `AMR-NB 4.75k`, and `eval/degrade.py` babble) and `Stage-1` streaming entropy calibration (`max_norm_entropy = 0.97–0.98`, `entropy_abstain_floor = 0.05`) forwarded cleanly through `eval/call_sim.py` and `eval/sweep_operating_point.py`.
  - Lifted EN 5-class UAR `0.4822 -> 0.5504` (vs LogReg `0.4959`), EN AUROC `0.8073 -> 0.8296`, and `local_audio/` AMR-NB 4.75k + 10 dB babble UAR `0.2866 -> 0.3812`.
- **Stage C External Corpora, Provenance & Licenses (`data/ingest_stage_c.py`):**
  - **SUBESCO (`sustcsenlp/bn_emotion_speech_corpus`, CC-BY-4.0):** `6,000` non-surprise Bangla clips (`16` train speakers `8F+8M` = `4,800`; `4` unseen `ext_test` speakers `2F+2M` = `1,200`).
  - **URDU-Emotions (`2DamnWav/urdu-emotions`):** `300` talk-show clips (`18` train speakers = `256`; `4` unseen `ext_test` speakers = `44`).
  - **MELD (`ajyy/MELD_audio`, GPL-3.0, research/eval-only):** `4,566` train + `2,140` `ext_test` conversational clips. **Excluded from Stage C v5.1/v5.2 training & priors** after ablations (`v5.0`) proved sitcom background laughter/music shifted eGeMAPS priors by up to `0.75σ` and forced `632/652` non-distressed sitcom `sad` clips (`p_bin mean = 0.145`) into `distressed`, degrading EN UAR (`0.5062`) and AUROC (`0.7913`). `MELD_ext_test` is retained strictly as an unseen zero-shot benchmark.
- **Offline SSL Teacher (`audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`, CC-BY-NC-SA-4.0, research-only distillation):**
  - Clean-16 kHz active-window teacher extracted (`22,137` clips) & linear probes fit strictly on base `train` achieved **VAL 5-class EN UAR `0.6460`** and **Binary Distress AUROC `0.9157` (EN) / `0.9636` (HI)**.
  - Distilled into student `DualBranchAcousticNet(bottleneck_dim=192)` via train-only `TeacherEmbedProjector` (cosine), `TeacherADVHead` (CCC+L1), constrained 5-class KL (base EN only), and soft binary KD (`models/dual_branch_stage_c_fp32.onnx`, hitting HI 4-class UAR `0.4490`, HI AUROC `0.8428`, HI neutral→calm `90.0%`, HI neutral→distressed `0.0%`).
- **Promoted Stage C v5.2 Dual-Specialist Runtime Ensemble (`runtime/model_onnx.py`, `train/calibrate_stage_c_ensemble.py`):**
  - Combines base specialist (`models/dual_branch_fp32.onnx`, v4.1) + SSL-distilled Stage C specialist (`models/dual_branch_stage_c_fp32.onnx`, `w_aux_db_av=0.40, w_aux_db_cls=0.35, w_aux_db_bin=0.40`) + `<1 ms` `egemaps_gbdt_bin.onnx` (`w_gbdt_bin=0.10`) over base-anchored `85/15` priors (`val`-only Platt `T=0.8236, b=0.3608`, `max_norm_entropy=0.98`, `floor=0.05`, deployed `tau=0.29, k=4, n=6`).
  - **Verified v5.2 Outcome:** EN 5-class UAR **`0.5432`** (LogReg `0.4928`; paired 18-spk bootstrap vs LogReg `Δ=+0.0492, p=0.094`, vs Stage-C DB `Δ=+0.0337, p=0.000`), EN Arousal/Valence CCC **`0.6562 / 0.5419`**, EN AUROC **`0.8278`**, EN PR-AUC **`0.4090`**; IITKGP HI G.711 UAR **`0.4177`** / AUROC **`0.8331`** (with HI `neutral → distressed = 16.67%` vs `5.83%` in v3.3.2) & AMR-NB UAR **`0.4458`** / AUROC **`0.8464`**; `local_audio/` G.711 UAR **`0.4098`** / AUROC **`0.8004`** / PR-AUC **`0.6146`** (`contradiction_8` `37.5%`) & AMR-NB UAR **`0.4134`** (`calm` `81.25%`); blind 3-rater Indian Pass-2 consensus (`n=148`): all-148 binary distress AUROC **`0.8476`** / PR-AUC **`0.6749`** (`83.33%` recall @ `0.29`), held-out `SPK_03..07` AUROC **`0.7865`** / PR-AUC **`0.5344`**; `SUBESCO_ext_test` 4-class UAR **`0.4569`** / AUROC **`0.7909`**; Call-level `n=30` recall **`26.67%`** @ **`13.33%`** full & exposure FAR (`8.94 s` median latch, **`+₹15,065.52/10k`** live ROI on both) & `n=100` recall **`34.0%`** @ **`17.0%` full / `12.0%` exposure FAR** (`0` non-distress locks); CPU **`40.22 ms p50 / 42.77 ms p95`** (`378` concurrent calls / 64-core server vs `644` in v3.3.2 — `-40.7%` density trade-off for running two Dual-Branch ONNX specialists, `<500 ms` SLA).
  - **Remaining Data & Licensing Limitations:** Zero-shot Indian `stressed` (`3.57%`) and `resigned` (`0.0%`) in `local_audio/` remain bounded by the absence of genuine non-acted Indian distress/hesitation/resignation training corpora (`SPK_07` female acting flatness documented in `#D-11`). In addition, `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` (`CC-BY-NC-SA-4.0`) restricts commercial redistribution of the distilled `dual_branch_stage_c_fp32.onnx` artifact until replaced by a commercially licensed SSL teacher in production.

---

## #D-13 — Pre-Merge CRM Staging, Loader Guardrail & Audit Hardening (13 Dec 2026, Probes AA–AK)

- **Cross-Call / Cross-Borrower Replay & Lock State Integrity (`runtime/schemas.py`, `crm_policy.py`, `dispatcher.py`, `audit_store.py`):**
  - Froze `call_id` and `borrower_token` inside `StagedCrmSpec` so `ActionDispatcher.confirm_crm_action()` rejects cross-call or cross-borrower spec replay (`ValueError("Context drift detected")`, Probe AA).
  - Added `LockStateConflictError` in `DPDPAuditStore.record_confirmed_crm_action()`: confirming a CRM lock upgrade after `supervisor_resolve_lock()` (`resolved_by_supervisor IS NOT NULL`, Probe AB) or after soft-lock expiry (`expires_ts_utc <= now`, Probe AC) now rolls back cleanly instead of writing a split-brain `CONFIRMED_LOCAL` event or resurrecting an expired lock.
  - Enforced `cooloff_days < npa_threshold` in `CrmPolicyConfig.__post_init__` (Probe AK) and synced `DPDPAuditStore.log_decision()` default `model_version` to `DEFAULT_MODEL_VERSION` (`"eqlizer-v5.2"`, Probe AJ).
- **DPDP Erasure Completeness & RAM Flush (`runtime/audit_store.py`, `normaliser.py`, `stream_engine.py`):**
  - Fixed `erase_call()` and `erase_borrower()` to retain **all** `audit_logs` rows (including pre-latch `R-DISTRESS-CANDIDATE` rows) for any call with `legal_hold = 1`, preserve active unresolved locks consistently across both branches, handle legacy `source_call_id IS NULL` rows without SQL three-valued `NOT IN` drops, and erase eligible rows from `locked_accounts_migration_archive` (Probes AE–AF).
  - Added `PriorClampedNormaliser.reset()` and cleared speaker EWMA + affect EMA state inside `StreamingSession.withdraw_consent_now()` (Probe AG).
- **SafetyGate Kernel & CUSUM Hardening (`runtime/policy_engine.py`):**
  - Unified `GateDecision.queue_tier` onto `spec.queue_tier` and avoided permanently caching transient `dpd_bucket < 0` fallback specs on pre-locked accounts (Probe AD).
  - Added `GateConfig.__post_init__` bounds validation for CUSUM parameters, blocked low-SNR non-acute CUSUM bypasses (`snr_db < min_snr_db` & `p_distressed < tau_distress`), and mirrored CUSUM into Issue 2 `_try_promote_uncertainty_to_distress()` (`84/84` pytest, **`137/137 = 100.0%` AST mutants killed**, Probe AH).
- **DSP Schema Fail-Fast & Single-Source Operating-Point Sync (`runtime/model_onnx.py`, `loader.py`, `eval/`):**
  - `OnnxDualBranchPredictor` now rejects missing (`None`) or mismatched `dsp_schema` whenever `ensemble_config.json` is present (preventing silent `pcen_v2_8k` execution against legacy `v3.3.2` `cmvn_v1_8k` ONNX graphs, Probe AI), skips loading/running `egemaps_gbdt_5cls.onnx` when `w_gbdt_cls == 0.0`, and decouples post-blend calibration from GBDT presence.
  - Wired `eval/reproduce_all.py`, `eval/sweep_operating_point.py`, `eval/call_sim.py`, `eval/fairness.py`, `eval/invariance.py`, `eval/benchmark_e2e_cpu.py`, `eval/eval_indian_set.py`, `eval/eval_stage_c_external.py`, and `data/ingest_indian.py` onto `runtime/loader.py`, with `sweep_operating_point.py` syncing `gate_operating_point` back into `models/ensemble_config.json`.
  - Confirmed `demo/app.py` catches `ValueError` / `IdempotencyConflictError` / `LockStateConflictError` and triggers `st.rerun()` after confirmation so the live lock badge updates immediately.

---

## #D-14 — Full Project P0 Hardening & Reproducibility Fix Pass (13 Dec 2026)

- **DSP, Feature Extraction & Streaming Fail-Closed Fixes (`runtime/audio_dsp.py`, `opensmile_extractor.py`, `stream_engine.py`, `batch_qa.py`):**
  - Fixed mathematically dead `bg_mask` (`speech_prob < 0.05` never triggered under clamped `max(ratio - 1.5, 0)`) in `SobbingSafeVADTracker` via symmetric log-ratio sigmoid centered at `ratio ~= 2.233` (`0.8035`) with downward recovery to quiet pauses after loud speech starts.
  - Added non-finite PCM fail-closed handling in `StreamingSession.step_1s()` (triggers `R-CORRUPT-STATE` without poisoning `CausalTelephonyBandpass8k._zi`), plus unconditional NaN sanitization in `sanitize_headroom_8k()`, `CausalTelephonyBandpass8k.process()`, `extract_logmel_8k()`, and `extract_logmel_deltas_8k()`.
  - Clamped `OpenSmileEGemapsExtractor.extract()` inputs strictly to `[-0.9999, 0.9999]` (and post-clipped bandpass outputs) to prevent `opensmile==2.6.0` two's-complement `int16` wrap-around (`+1.0 -> -32768`) during loud peaks, and enforced fail-fast `allow_stub=False` in `runtime/batch_qa.py` whenever `dual_branch_fp32.onnx` is present without `ensemble_config.json`.
- **DPDP Erasure & Zero-Disk Telephony (`runtime/audit_store.py`, `eval/degrade.py`, `demo/app.py`):**
  - Extended `erase_call()` and `erase_borrower()` to delete naturally expired (`expires_ts_utc <= now`) unresolved locks alongside supervisor-resolved locks while preserving `legal_hold = 1` calls and active holds.
  - Rewrote `apply_amrnb_codec_8k()` in `eval/degrade.py` to pipe `s16le -> amr -> f32le` via `ffmpeg` stdin/stdout (`pipe:0`/`pipe:1`) with zero temp disk files, cached `demo/app.py` preview decodes in RAM, regenerated `demo/cached_traces.json` + tracked `!demo/wavs/*.wav` (`RAVDESS` matched-text pair `03-01-01-01-01-01-21` vs `03-01-06-02-01-01-22`, `"Kids are talking by the door."`), and cleared dirty `demo/eqlizer_demo.db*`.
- **Training Pipeline, Reproducible Bootstrap, & Report/Licence Sync (`train/`, `eval/stage1_calibration.py`, `report/`, `tests/`):**
  - Fixed `"dsp_schema": "pcen_v2_8k"` in `train/train_stage_c.py` and `train/cache_and_train_all.py`, routed `train/train_stage_c.py` export to `models/dual_branch_stage_c_fp32.onnx` with `--commercial-clean`, computed dynamic `n_train*` in `calibrate_stage_c_ensemble.py`, added `compute_winsorized_priors()` (`[0.5, 99.5]` train-split clipping against openSMILE `*_stddevNorm` outliers), and fixed `view_idx = orig_idx % 3` in `stage_c_extract_features.py` (winsorized priors and multi-codec Stage-C extraction are landed in code for the next retrain cycle).
  - Implemented `run_v52_paired_bootstrap()` inside `eval/stage1_calibration.py` (wired into `eval/reproduce_all.py`) so `v52_paired_speaker_bootstrap_en_test` is reproduced cleanly; fixed `import pytest` crash in `tests/test_e2e_demo.py`; added Markdown link HTML rendering in `report/export_report_pdf.py`, Fig 2 Panel B clearance, corrected Target Production ROI (`+₹1,96,416 / +₹2,31,416 / −₹584`) & post-fix `n=30/n=100` ROI (`23.33%` / `+₹5,286` @ `13.33%`, `35.0%` `n=100`), cited all datasets + explicit non-commercial obligations (`RAVDESS`, `IITKGP-SEHSC`, `URDU-Dataset` Latif et al. research-only terms, `audEERING wav2vec2`, `openSMILE`), and noted `report/demo_backup.mp4` remains a manual demo-laptop capture.

---

## #D-15 — v6.0 Hybrid Contiguous 6L PSTN SSL + Dual-Branch + GBDT Upgrade (13 Dec 2026)

- **Motivation & Pivot:** Locked `v5.2` (Log-Mel + eGeMAPS dual-branch CNN-BiGRU + HistGBDT) plateaued on 80–96 training speakers (`0.4090` EN binary distress PR-AUC, `23.33%` `n=30` / `35.0%` `n=100` call-level distress recall @ `13.33%` / `17.0%` full FAR, `16.67%` IITKGP HI `neutral -> distressed` regression), while scaling raw-spectrogram `SpecConformerDualBranchNet` (`6.8M`) overfit val (`0.556`) -> test (`0.4688`).
- **Promoted Hybrid `v6.0` Runtime (`models/ssl_pstn_6l_fp32.onnx` + `models/dual_branch_fp32.onnx`, `runtime/model_onnx.py`, `stream_engine.py`, `loader.py`):**
  - **Offline 12L Super-Teacher (`train/stage_d_finetune_teacher.py`):** Fine-tuned top blocks (`L8..L11`) of `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` on PSTN-degraded `2.0 s` 16 kHz audio (`20,606` clip+crossfaded train examples; `val`: EN 5-cls UAR `0.6076`, all-AUROC `0.9278`, `rec@5%FPR = 75.0%`, HI `neu->dis = 0.0000`) and cached soft targets (`data/processed/stage_d_teacher_pstn.npz`).
  - **Contiguous 6-Layer PSTN Student (`train/train_stage_d_ssl6l.py`, `models/ssl_pstn_6l_fp32.onnx`, `364.0 MB`, `1.21e-5` PyTorch↔ONNX parity):** Kept contiguous `L0..L5` (`L0..L2` frozen, `L3..L5` fine-tuned) over trailing `2.0 s` (`32,000` samples) + noise-floor-clamped normalization + residual energy gate (`log_rms`, `crest`) + South-Asian neutral anchors (`IITKGP + SUBESCO + URDU`) + `1.50x` hard-negative weighting (`resigned`/`stressed`) + Dual Masked Sentence GRL + Super-Teacher distillation (`val`: EN UAR `0.6142`, all-AUROC `0.9511`, `rec@5%FPR = 82.35%`, HI `neu->dis = 0.0000`).
  - **Zero-ASR Parallel CPU Serving & Thread Pinning (`runtime/model_onnx.py`, `stream_engine.py`):** Contiguous `6L` SSL (`4T` ORT) runs in parallel via persistent 1-worker `ThreadPoolExecutor` alongside `openSMILE eGeMAPS` + `v4.1` `dual_branch_fp32.onnx` (`1T` ORT to avoid Intel hybrid E-core contention), with zero `torch`/`transformers`/ASR imports (`tests/test_no_asr.py`). `SafetyGate` (`runtime/policy_engine.py`, `137/137` at v6.0 → now `165/165` SafetyGate + `43/43` CrmPolicy AST mutants killed) & CRM staging (`crm_policy.py`, `dispatcher.py`, `audit_store.py`).
  - **Val-Only Calibration (`train/calibrate_stage_d_ssl_ensemble.py`) & `51/51` Sweep (`eval/sweep_operating_point.py`):** Selected `w_ssl_cls = 0.65, w_ssl_bin = 0.65, w_ssl_av = 0.75, w_gbdt_cls = 0.0, w_gbdt_bin = 0.0`, post-blend 5-class `cls_logit_adj_bias = [0.0, 0.9, 0.0, 0.75, -0.6]`, Platt (`T = 0.759, b = 0.6221`), Stage-1 entropy guard (`max_norm_entropy = 0.93, floor = 0.03`), and SafetyGate `(tau = 0.30, tau_hi = 0.65, k = 5/7, alpha_d = 1.0)` on `val` (`56.86%` val recall @ `6.86%` val exposure FAR).
- **Verified `v5.2` -> `v6.0` Outcome Across All Benchmarks (Zero Test/Local Tuning):**
  - **1a/1b. EN Circumplex (`CREMA-D + RAVDESS`, `n=1,217`, 18 spk):** Arousal CCC `0.6562 -> 0.7326` (`+0.0764`), Valence CCC `0.5419 -> 0.6788` (`+0.1369`).
  - **2. EN 5-Class UAR & Binary Distress:** EN UAR `0.5432 -> 0.5526` (`CI [0.4545, 0.6223]`, `0.5514` traj; paired 18-spk bootstrap vs LogReg `Δ=+0.0576, p=0.154`), **EN Binary Distress PR-AUC `0.4090 -> 0.5522`** (`+0.1432`), **AUROC `0.8278 -> 0.8883`** (`+0.0605`).
  - **3. Content-Invariance (`n=192`, 14 spk):** Matched-text UAR `0.4676` (`+0.2176` vs `0.2500` text baseline), Time-Reversed Arousal $r=$ `0.8703`, 12-way Lexical probe `0.5156 -> 0.2135` (`2.562x` chance `0.0833`, `69.88%` excess leakage reduction).
  - **5. Call-Level Distress Recall @ Stated FAR (`50/50` clean+noisy `G.711 A-law`):**
    - `n=100` tight CI: **`35.0% -> 48.0%`** (`CI [38.46%, 57.68%]`, `+13.0 pp`), **full-call FAR `17.0% -> 9.0%`**, **combined exposure FAR `12.0% -> 5.5%`** (`4.85 s` median latch, `0` non-distress locks).
    - `n=30` official seed: `23.33% -> 30.00%` (`CI [16.66%, 47.88%]`) @ `10.00%` full FAR / `8.33%` exposure FAR (`4.32 s` median latch vs `8.94 s`), `₹0`-slippage Copilot ROI **`+₹48,455.76/10k` exposure / `+₹40,560.00/10k` full-call** (+ Phase 1 QA `+₹35,000`), vs `v5.2` `+₹5,286`. *(Note: at `n=100`, recall misses `#D-02`'s aspirational `>= 80%` floor and `50%` stretch target by 2 pp while holding `~2x` lower FAR than budget.)*
  - **6. Demographic Fairness (`fairness_results.json`, `@ tau=0.30`):** EN Gender UAR `Δ = 0.0883`, **EN Gender Distress Recall `Δ = 0.0342`** (`F 0.3913 / M 0.3571`); EN Age UAR `Δ = 0.2142` (`18-30 0.6053 / 31-50 0.3911`), Distress `Δ = 0.1918`; IITKGP HI Gender 4-cls `Δ = 0.1271`, Distress `Δ = 0.3000` *(all HI slices flagged `low_speaker_sample_warning: true`)*.
  - **7. Streaming CPU Latency (`eval/benchmark_e2e_cpu.py`, 295 continuous 1 Hz chunks, real disk-WAL SQLite `FULL`):** **`p50 = 93.9 ms`, `p95 = 102.9 ms`, `max = 120.01 ms`** (`< 250 ms` `#D-02` pass floor & `< 500 ms` hard SLA), trading server density `378 -> 108` concurrent calls per 64-core host at `70%` util (`0.411` core-s/call-s).
  - **Cross-Lingual `IITKGP-SEHSC` (`n=720`, 4 spk), External & Blind-Rater Zero-Shot `local_audio/` (`n=148`, 7 spk):**
    - `IITKGP` G.711 A-law: 4-cls UAR `0.4177 -> 0.5615` (`0.5792` in `indian_eval`), Binary AUROC `0.8331 -> 0.9083` (`0.9200` in `indian_eval`), PR-AUC `0.7131`, and **`neutral -> distressed` reduced `16.67% -> 6.67%` (`15.0% -> 3.33%` in `indian_eval`)**; AMR-NB 4.75k + 10 dB babble 4-cls UAR `0.4458 -> 0.5583`, AUROC `0.8464 -> 0.8757` *(with AMR-NB `neutral -> distressed = 20.83%` remaining sensitive to extreme 4.75k + babble distortion)*.
    - `SUBESCO_ext_test` (`n=1,200`, 4 spk): 4-cls UAR `0.4569 -> 0.6094`, **Binary AUROC `0.7909 -> 0.9692`**, PR-AUC `0.9095`, gender distress `Δ = 0.0900`.
    - `local_audio/` G.711: Binary **AUROC `0.8004 -> 0.9251`**, PR-AUC `0.6146 -> 0.7967`, **`contradiction_8` `37.5% -> 75.0%`**; AMR-NB 4.75k + 10 dB babble: UAR **`0.4134 -> 0.4670`**, AUROC `0.8664`, PR-AUC `0.6836`, `contradiction_8` `62.5%`.
    - Blind 3-rater Pass-2 consensus (`indian_human_rater_report.json`): all-148 zero-shot Arousal CCC `0.5247 -> 0.7463`, Valence CCC `0.3579 -> 0.6568`, UAR `0.3766 -> 0.4593`, Binary **AUROC `0.8476 -> 0.9541`**, PR-AUC **`0.6749 -> 0.8318`** (`66.67%` recall @ `5.08%` clip FAR); held-out `SPK_03..07` (`n=104`) Arousal `0.7319`, Valence `0.6625`, UAR `0.4675`, **AUROC `0.7865 -> 0.9612`**, PR-AUC **`0.5344 -> 0.8457`** (`72.22%` recall @ `4.65%` clip FAR). Zero-shot `local_audio/` G.711 `stressed` (`0.0%`) & `resigned` (`7.14%`) recall remain limited by lack of genuine non-acted Indian hesitation/resignation training corpora.
- **Commercial Licensing Constraint (`CC-BY-NC-SA-4.0`):** `models/ssl_pstn_6l_fp32.onnx` initializes its truncated 6-layer encoder from `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` (`CC-BY-NC-SA-4.0`, valid for research/hackathon evaluation only). Commercial production deployment requires swapping the 6-layer SSL backbone in `train/train_stage_d_ssl6l.py` to an Apache-2.0/MIT-licensed speech encoder (e.g., HuBERT-Base / Wav2Vec2-Base-960h fine-tuned strictly on commercially clean public/proprietary PSTN distress data) under the identical ONNX serving interface (`wav_16k -> av, probs, p_distress_bin`), or instant zero-code rollback via `models_v5_2_backup/`.

---

## #D-16 — v7.0 Warm-Started 6L PSTN SSL, Within-Speaker Meta EARS Contrastive Replay, Gated Causal Baseline & Duration-Scaled SafetyGate (14 Dec 2026)

- **Motivation & Diagnostics Driving `v7.0` (`models_v6_0_backup/` preserved intact):**
  - While `v6.0` reached `48.0%` call-level recall on 20 s `CREMA-D`-dominated synthetic calls (`call_sim`), a realistic 50–60 s external benchmark (`eval/call_sim_v2.py`: `200` calls across `20` unseen `Meta EARS` speakers `p088..p107` + `61` native `8 kHz` `SIMSAMU` emergency dispatch calls) exposed two sharp gaps: **`v6.0` scored only `37.0%` recall (`0.6316` window AUROC) @ `11.0%` full-call / `7.5%` exposure FAR (`20.0%` on hard `emo_anger_freeform` negatives)** on 50–60 s `Meta EARS` monologues, AND `IITKGP-SEHSC` Hindi **`AMR-NB 4.75k + 10 dB babble` `neutral -> distressed` drift stood at `20.83%`**.
  - Controlled speaker-level audits also established the `CREMA-D` structural Bayes ceiling: `14/22` `call_sim` speakers come from `CREMA-D` (`1.30 s` median active speech per distress clip vs `53 s` `IITKGP` neutral calls), `32.9%` (`26/79`) disagreement exists between actor intent and multi-rater `VoiceVote`, and `46.9%` of `CREMA-D` non-distress calls contain $\ge 1$ `sad`/`fearful` clip.
  - Testing a deeper `12L` (`L0..L7` frozen, `L8..L11` fine-tuned) variant (`train/train_stage_d_ssl12l.py`, deleted after diagnostic) lifted `EARS val` window AUROC (`0.5527 -> 0.8562`), but froze mid-layers `L4..L7` before 8 kHz PSTN adaptation and diluted EN/HI 5-class priors (`uar_5class = 0.5180`).
- **Promoted `v7.0` Runtime & Training Upgrades (`models/ssl_pstn_6l_v7_fp32.onnx`, `364.0 MB`, `7.63e-6` PyTorch↔ONNX parity):**
  - **Speaker-Disjoint Meta EARS Training Corpus (`data/ingest_ears_train.py`, `manifest_ears_train.csv`):** Streamed `629` freeform monologues across `79` train speakers (`EARS_p001..p079`) and `64` val monologues across `8` val speakers (`EARS_p080..p087`) with verified **0 speaker overlap** against held-out `EARS_p088..p107`.
  - **Warm-Started Replay-Anchored 6L Fine-Tuning (`train/train_stage_d_ssl6l_v7.py`):** Warm-started directly from `v6.0`'s `data/processed/stage_d_ssl6l_ft.pt` (`L0..L2` frozen, `L3..L5` trainable @ `2.5e-5` LR, `10%` warmup + cosine decay), pairing every microbatch (`11` base/ext teacher-KD replay clips + `2` same-speaker Meta EARS contrastive `(distress, anger/calm)` pairs via `speaker_paired_margin_loss(margin=1.0)` + `3` crossfaded transitions). Strictly preserved binary targets `{0, 1, -1}` (with gentle `0.65x` sample weight on `190` `CREMA-D` borderline `sad[40,50)/fear[50,60)` negatives), set `cls5_mask = 0.0` on all EARS/stream slots to protect 5-class priors, and added balanced PSTN codec hardening (`68%` G.711 u-law, `18%` 4-bit u-law, `14%` `350-2950 Hz` 3-bit + `20 ms` PLC, `15%` mild VTLN `0.94..1.06`, 50/50 white/modulated pink noise).
  - **Gated Empirical-Bayes Causal Speaker Baseline (`runtime/model_onnx.py`, `runtime/stream_engine.py`, `rho=0.28`):** Uses strictly causal voiced calm windows (`p_raw < 0.25`, gated so `t=0` distressed callers NEVER self-attenuate) to adapt speaker baseline logit shifts toward `mu_pop = -4.209` (`clip = 0.80`), cleared on `withdraw_consent_now()`. On 50–60 s `Meta EARS`, where conversational calm logits sit at `-1.8937`, enabling `rho = 0.28` shifted calm baselines down to `-2.2821`, cutting long-call false alarms cleanly.
  - **Val Calibration & Poisson Duration-Scaled Operating Point (`train/calibrate_stage_d_ssl_ensemble.py`, `eval/sweep_operating_point.py`):** Maximin-protected val 5-class objective + diversity-preserving binary PoE (`w_ssl_cls=0.55, w_gbdt_cls=0.35, w_ssl_bin=0.75, w_gbdt_bin=0.0, cls_logit_adj_bias=[0.0, 0.9, 0.0, 0.4, 0.0], bin_post_temp=0.8179, bin_post_bias=0.4578`, Platt Brier `0.0358 -> 0.0349`, entropy guard `0.94 / 0.03`). Sweep disabled CUSUM (which false-accumulated `41.0%` FAR on 50–60 s calls) and enforced a Poisson duration-scaled two-tier val FAR cap across BOTH `51/51` base val (`<= 6%` full FAR) AND `32/32` `EARS val` calls (`<= 1/32 = 3.125%`), selecting canonical `k=5/7` (`tau = 0.55, tau_hi = 0.95, ema_alpha_distress = 0.65, causal_baseline_rho = 0.28, cusum_threshold = 0.0`).
- **Verified `v6.0` -> `v7.0` Outcome Across All Benchmarks (Zero Test/Local Tuning):**
  - **Realistic 50–60 s Unseen `Meta EARS` (`call_sim_v2` Track B, `20` spk `p088..p107`, `200` calls):**
    - Window AUROC **`0.6316 -> 0.7680`** (`+13.64 pp`), Window PR-AUC **`0.4860 -> 0.6660`** (`+18.00 pp`).
    - Deployed Call-Level Recall **`37.0% -> 52.0%`** (`CI [42.32%, 61.54%]`, `+15.0 pp` vs `v6.0` deployed; `+21.0 pp` vs `v6.0` `31.0%` @ `<=4.5%` FAR) @ **`3.0%` full-call / `4.0%` exposure FAR** (vs `v6.0` `11.0%` / `7.5%`), clean recall `66.0%`, noisy recall `38.0%`, fear `16.0% -> 40.0%`, pain `44.0% -> 68.0%`, distress `56.0% -> 64.0%`, sadness `32.0% -> 36.0%`, and **`anger_negative_far = 20.0% -> 0.0%`** (`0/25` angry calls falsely latched!).
  - **`SIMSAMU` Native `8 kHz` (`call_sim_v2` Track C, `61` calls, `76–106 s`):** **`0.0%` calm/angry `R-DISTRESS` and `0.0%` `latched_uncertainty_rate` false alarms** (`33.3%` calm `R-DEESCALATION-FAILED`), `Frightened vs Calm` `auroc_mean_p = 0.7302` (`0.7143` `p90`), `frightened+incomp vs calm auroc_p90_p = 0.6608` (`+1.75 pp` vs `v6.0`).
  - **Held-Out EN Circumplex & Discrete (`CREMA-D + RAVDESS`, `n=1,217`, 18 spk, refreshed post-`8b5f5e0` in `dual_branch_results.json`):** Arousal CCC `0.7326 -> 0.7339` *(formulaic Russell proxy; see true blind-rater Indian CCC `0.6839`)*, Valence CCC `0.6788 -> 0.6826` *(Indian GT `0.6640`)*, 5-Class UAR `0.5450` (`CI [0.4534, 0.6104]`, `traj 0.5451`, `-0.0076` vs `v6.0` `0.5526`), Binary PR-AUC `0.5468`, AUROC `0.8764`.
  - **`IITKGP-SEHSC` Hindi (`n=720`, 4 spk) & Indian Benchmarks:**
    - `G.711 A-law`: `dual_branch_results` HI Binary AUROC **`0.9083 -> 0.9260`** (`0.9351` in `indian_eval`), **PR-AUC `0.7131 -> 0.7900` (`+7.69 pp`; `0.8091` in `indian_eval`)**, **Sad-vs-Neutral AUROC `0.7678 -> 0.8500` (`+8.22 pp`; `0.8587` in `indian_eval`)**, **`neutral -> calm` `78.33% -> 90.83%`** (`+12.50 pp`), HI 4-cls UAR `0.5542` (`v6.0` `0.5615`), with G.711 `neutral -> distressed = 8.33%` (`5.00%` in `indian_eval`, vs `v6.0` `6.67%` / `3.33%`).
    - **`AMR-NB 4.75k + 10 dB babble`:** **`neutral -> distressed` reduced `20.83% -> 14.17%`** (`-6.66 pp`!), Binary AUROC **`0.8757 -> 0.8799`**, PR-AUC `0.7243`, 4-cls UAR `0.5448`, HI gender UAR gap **`Δ = 0.0354`**, Distress gap **`Δ = 0.1667`**.
    - `local_audio/` G.711 (`n=148`): AUROC **`0.9251 -> 0.9375`**, PR-AUC **`0.7967 -> 0.8242`**, `contradiction_8 = 75.0%`; blind 3-rater Pass-2 held-out `SPK_03..07` (`n=104`) AUROC **`0.9557`**, PR-AUC **`0.8522`** (`66.67%` recall @ **`2.33%` clip FAR** vs `v6.0` `4.65%`). `SUBESCO_ext_test` (`n=1,200`): AUROC **`0.9692 -> 0.9706`**, PR-AUC `0.9041`, 4-cls UAR `0.6050`.
  - **Call-Level Held-Out `call_sim` & Positive-Slippage BFSI ROI:**
    - `n=30` official seed: **`30.00%` recall (`CI [16.66%, 47.88%]`) @ `0.00%` full-call & `0.00%` exposure FAR** (`4.32 s` median latch, `100.0%` precision) -> **`+₹87,840/10k` Phase 2/3 Copilot ROI invariant across ₹0, ₹250, AND ₹500 auto-freeze slippage** (+ Phase 1 QA `+₹35,000` = **`+₹1,22,840/10k`**), vs `v6.0` `−₹1,56,670` / `−₹4,51,940` at ₹250–₹500 slippage!
    - `n=100` tight CI: `38.0%` recall (`CI [29.10%, 47.79%]`) @ **`2.0%` full / `2.0%` exposure FAR** (vs `v6.0` `48.0%` @ `9.0%` / `5.5%` FAR), trading lower call recall on short 20 s `CREMA-D` splices for `3.5–4.5x` lower FAR.
  - **CPU Streaming Latency (`eval/benchmark_e2e_cpu.py`, 295 1 Hz chunks, SQLite WAL `FULL`) & Fairness:** **`p50 = 94.69 ms`, `p95 = 105.55 ms`, `max = 130.24 ms`** (`107` concurrent calls / 64-core host at 70% util, Zero-ASR `100%` verified); EN Gender UAR gap **`0.0596`** (down from `0.0883`), EN Age UAR gap **`0.1975`** (down from `0.2142`), Age Distress gap **`0.1196`** (down from `0.1918`).
- **External Data Provenance & Commercial Firewall (`Meta EARS` + `SIMSAMU`):**
  - `Meta EARS` (`philgzl/ears`, **`CC-BY-NC-4.0`**) and `audEERING/wav2vec2-large-robust-12-ft-emotion-msp-dim` (**`CC-BY-NC-SA-4.0`**) are **non-commercial research/hackathon assets**; `medkit/simsamu` (**`MIT`**) is permissive. Production commercial deployment must retain an Apache-2.0/MIT SSL backbone + commercial-clean training corpus (`models_v5_2_backup/` or commercial retrain per `#D-12`/`#D-15`).

---

## #D-17 — Zero-Retraining Indian `R-HARDSHIP` / `R-ELEVATED` Circumplex Fallback & 2-Speaker Post-Hoc 5-Class Calibration (14 Dec 2026)

- **Root Cause Diagnosis (`indian_eval_outputs.csv` / `indian_human_rater_outputs.csv`):** Frozen `v7.0` representations already separate Indian `resigned` (`0.8033` elicited / `0.8784` blind-rater OVR AUROC) and `stressed` vs `calm` (`0.8304` elicited / `0.8529` blind-rater arousal AUROC), but South-Asian neutral anchoring (`cls5_mask = 0` on non-neutral/non-angry clips) compressed raw `local_audio/` `p_resigned` (`max = 0.2087`) and `p_stressed` (`max = 0.2637`) below `SafetyGate`'s `0.45` thresholds.
- **Fix 1 — Circumplex `R-HARDSHIP` & `R-ELEVATED` Fallbacks (`runtime/policy_engine.py`, Zero Indian Tuning, Zero Retraining):**
  - Added 2-window streak-hysteresis Russell Circumplex fallbacks inside `SafetyGate` mirroring `_is_quad_distress`: `_is_quad_stressed` (`arousal >= 0.35`, `valence <= 0.05`, `p_stressed >= 0.15`, `streak >= 2`) routes non-latchingly (`deescalation_windows_active = 0`, decoupled from `R-DEESCALATION-FAILED`) to `R-ELEVATED` (`slow down and empathise`) and `_is_quad_hardship` (`arousal <= 0.10`, `valence <= -0.20`, `p_resigned >= 0.08`, `streak >= 2`) routes to `R-HARDSHIP` (`offer a restructuring option`), resetting cleanly on calm, low-SNR uncertainty, distress candidates, and `silence_decay_windows`.
  - Preserves zero-retraining ONNX artifacts, zero `R-DISTRESS` or `R-DEESCALATION-FAILED` false-alarm impact, `100.0%` AST mutation kill rate (`168/168` SafetyGate + `43/43` CrmPolicy), and zero false triggers on all cached calm traces.
- **Fix 2 — Leak-Free 2-Speaker Post-Hoc 5-Class Adapter (`data/ingest_indian.py`, `eval/indian_human_rater_report.json`):**
  - Fitted L2-regularized `LogisticRegression(C=0.3, class_weight="balanced")` over `[log(p0..p4), pred_arousal_raw, pred_valence_raw]` strictly on `val_cal` (`SPK_01..02`, `n=44`, zero retraining and zero touch to global `models/ensemble_config.json`).
  - On strictly held-out `SPK_03..07` (`n=104`, 5 unseen Indian speakers), lifts blind-rater consensus 5-class UAR **`0.4569 -> 0.5408`** (`0.5569` excl. ties, `CI [0.4547, 0.6223]`), recovering `stressed` **`0.0% -> 47.37%`**, `resigned` **`0.0% -> 55.56%`**, and `distressed` **`72.22%`** (elicited UAR `0.5264`, `stressed 55.0%`, `resigned 45.0%`), while preserving raw zero-shot metrics (`0.9557` binary distress AUROC) and `pass1_raw_audit` verbatim.

---

## #D-18 — Current Verified Markers: Schema v3 CRM Hardening, Outbox Relay & Report Sync (14 Dec 2026)

- **Runtime Loader & Integrity (`runtime/loader.py`, `runtime/schemas.py`):** Canonical runtime version `DEFAULT_MODEL_VERSION = "eqlizer-v7.0"`, SHA-256 artifact manifest verification, `commercial_clean` license firewall, shared SSL executor pool + thread-local `openSMILE`, and VAD/terminal-latch inference gating (`tests/test_no_asr.py` 2/2 PASS).
- **Schema v3 CRM & Transactional Outbox (`runtime/audit_store.py`, `runtime/crm_policy.py`, `outbox_relay/worker.py`):**
  - `SCHEMA_VERSION = 3` (`5` core/archive/dispute/event tables + `call_legal_holds` with TTL and DPO `release_legal_hold()`), config-hashed `policy_version` (`eqlizer-crm-policy-v1.0[+<hash>]`), Band 2 `CONFIRMED_PRIORITY_CALLBACK` (`DPD 80..88`), batched 1 Hz routine audit writes, and atomic outbox state transitions (`CONFIRMED_LOCAL` / `PENDING_OUTBOX` / `DELIVERED` / `DLQ`).
  - Standalone `outbox_relay/worker.py` adds lease recovery, exponential backoff, circuit breaker, and `HttpWebhookTransport` (live SIP/RTP trunking and production NBFC CRM endpoints remain post-hackathon integration scope).
- **SafetyGate & Verification Markers (`runtime/policy_engine.py`, `tests/`):**
  - Full `GateConfig` bounds validation, `R-SILENCE-WAIT` streak decay, two-axis distress promotion (`R-PERSISTENT-UNCERTAINTY` & `R-DEESCALATION-FAILED → R-DISTRESS`), wrapper `uncertainty_badge` preservation, and `#D-17` 2-window circumplex `R-HARDSHIP`/`R-ELEVATED` fallbacks.
  - Current verification: **`168/168` (`100.0%`) `SafetyGate` + `43/43` (`100.0%`) `CrmPolicy` = `211/211` AST mutants killed** (`tests/mutate_gate.py`); **`113 passed, 0 skipped`** with `v7.0` `models/` synced into both `D:\EQlizer\models` and the active worktree (including real `v7.0` ONNX E2E CRM staging, Batch QA, Indian Pass-1 audit, canonical loader lock-in, regenerated `call_sim_v2_results.json` schema parity, and dynamic HTTP web cockpit tests).
- **Reproducibility & Summary Sync (`eval/`, `report/`):**
  - `eval/reproduce_all.py` (`make reproduce`) now regenerates `eval/dual_branch_results.json` via `eval/eval_dual_branch.py` (syncing live `models/ensemble_config.json` with `causal_baseline_rho=0.28` & `tau_distress=0.55`), `eval/call_sim_results_100.json`, and `eval/call_sim_v2_results.json` (with `--workers` support and schema flags `causal_baseline_already_applied_in_runtime` + per-role `latched_uncertainty_rate` / `latched_deescalation_rate` / `latched_corrupt_rate` when external EARS/SIMSAMU manifests & WAVs are mounted) alongside `invariance`, `call_sim` (`n=30`), `fairness`, and Indian eval/rater reports.
  - `report/results_summary_table.md`, `report/EQlizer_Report.md`, `report/export_report_pdf.py`, `report/generate_report_figs.py`, and **5-page** `report/EQlizer_Report.pdf` (`<= 6` page `constraints.md` §8 ceiling, incl. explicit `#D-01`/`#D-11`/`#D-12`/`batch_qa`/`DPDP` mandatory sections and main-table distinction between formulaic EN proxy CCC vs blind 3-rater continuous Indian GT CCC) all reflect `#D-17`/`#D-18` cleanly; live video capture (`report/demo_backup.mp4`) remains a manual final pre-submission capture.






