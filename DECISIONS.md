# EQlizer v3.1 — Architecture & Evaluation Decision Log

All design assumptions, label mappings, pass/fail thresholds, and scope cuts are logged here per `constraints.md` §0 & §2.1.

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

Continuous `(Arousal, Valence)` proxy training targets scale radial Russell Circumplex coordinates continuously by `0.55 + 0.65 * (VoiceLevel / 100.0)` so high-intensity `sad`/`fearful` targets reach `SafetyGate`'s `-0.65` and `-0.75` distress quadrants. Two-speaker affine calibration (`data/ingest_indian.py`) is implemented and unit-tested, awaiting completion of 3-rater blind Indian human annotations (current Indian evaluation in `eval/indian_eval_results.json` evaluates zero-shot against elicited states across 7 consented speakers `SPK_01..07`).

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
- **No INT8 Quantization:** Full end-to-end Tier-0 ONNX FP32 streaming runs in `p50 = 108.3 ms` / `p95 = 130.5 ms` (`458` concurrent calls / 64-core server, `<500 ms` SLA) on host `i5-13450HX`.
- **De-Identified Indian `make reproduce`:** `data/processed/indian_eval_outputs.csv` stores only opaque `SPK_01..07` and `IITKGP_03..10` IDs, `7-d` model outputs, SNR/VAD scalars, and elicited state labels (zero raw audio, zero actor names, zero speaker-identifiable `WavLM` embeddings). Full audio-to-ONNX reproduction runs on public `CREMA-D` + `RAVDESS` + curated `IITKGP-SEHSC`.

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

- **Single Source of Truth (`runtime/crm_policy.py`, `POLICY_VERSION = "eqlizer-crm-policy-v1.0"`):** Parameterized NBFC internal collection-risk policy bands (`0..79`, `80..88`, `89..90`, `>=91` exact DPD days) with config invariants (`cooloff_days >= 1`, `0 < npa_cliff <= npa_threshold - 2`, `same_day_hours <= priority_callback_hours <= 48.0`), zero TTLs encoded in stage codes/endpoints, and lean `SafetyGate` AST mutation coverage (`119/119 = 100.0%`).
- **Lock Lifecycle & Hash Idempotency (`runtime/audit_store.py`, `runtime/dispatcher.py`):** `log_decision()` inserts a one-shot `SOFT_BOT_SUPPRESSION` (`24 h`) lock via `INSERT OR IGNORE` on `UNIQUE(borrower_token, source_call_id)` (never resurrected mid-call after `supervisor_resolve_lock()` `UPDATE`), upgraded to hard cool-off/review only on 1-click `confirm_crm_action()` with SHA-256 business-intent `request_hash` (`CONFIRMED_LOCAL`, `Idempotency-Key`), context drift check, `PRAGMA synchronous=FULL`, `BEGIN IMMEDIATE`, and symmetric per-call retention across all 4 tables under `legal_hold=1`.
- **Batch QA Compliance (`runtime/batch_qa.py`):** `ivr_consented_borrower` mode requires `--consent-manifest` by default (failing closed unless `--allow-demo-unmanifested` is passed explicitly for dry runs), and `agent_conduct_only` runs dedicated hostility/clarity evaluation on isolated stereo channel 1 (`R-AGENT-*`, `cross_call_lock=False`) without invoking borrower distress `SafetyGate` or locks.
- **Issue 2 & Deferred Scope:** Narrow one-time `R-PERSISTENT-UNCERTAINTY → R-DISTRESS` promotion implemented (`R-CORRUPT-STATE` remains absorbing); generalized two-axis fault/risk lattice (`R-DEESCALATION-FAILED → R-DISTRESS`), `R-HARDSHIP` 2-of-3 hysteresis (`DPD > 90` credit-review guard is active), and `R-SILENCE-WAIT` streak decay are deferred post-freeze and documented as known limitations.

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


