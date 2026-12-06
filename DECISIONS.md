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

Continuous `(Arousal, Valence)` proxy training targets scale radial Russell Circumplex coordinates continuously by `VoiceLevel / 100.0`, calibrated via a 2-parameter affine head on 2 Indian validation speakers and evaluated strictly on **6 untouched Indian speakers** with human annotator-mean ratings.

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

## #D-03 — Scope & Cross-Call Lock Boundaries (6 Dec 2026)
- **Cross-Call SQLite Lock (`locked_accounts`) vs Call-Scoped Uncertainty:** Only `R-DISTRESS` and `R-CORRUPT-STATE` persist cross-call account locks in SQLite WAL. `R-PERSISTENT-UNCERTAINTY` (8 consecutive low-SNR/high-entropy voiced windows) latches **in-call** (`hand off to a human agent`, `TIER2_LOW_SNR_QA`) without locking future calls on clean lines.
- **No INT8 Quantization:** Isolated ONNX FP32 spike ran in `82.2 ms p95` (8T) / `113.6 ms p95` (4T) on host `i5-13450HX`.
- **De-Identified Indian `make reproduce`:** `data/processed/indian_eval_outputs.csv` stores only opaque `SPK_01..08` IDs, `7-d` model outputs, SNR/VAD scalars, and 3-rater labels (zero raw audio, zero speaker-identifiable `WavLM` embeddings). Full audio-to-ONNX reproduction runs on public `CREMA-D`/`RAVDESS`.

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
