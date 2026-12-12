# EQlizer v3.3.2 — Voice-Only Affect Detection & Fail-Closed Distress Guardrail

**Perfios × Techfest IIT Bombay 2026 · Theme 1 (Debt Collections) · Problem 1: Paralinguistic State Detection from Voice, Not Transcript**

EQlizer is an offline, CPU-only, zero-paid-API acoustic perception and guardrail sidecar for narrowband (`8 kHz`) Indian debt-collection telephony calls (**`p50 = 35.2 ms / p95 = 37.9 ms`** full end-to-end on CPU vs. `500 ms` SLA, including `SafetyGate` v3.3 and real disk SQLite WAL `PRAGMA synchronous=FULL`; **`644` concurrent calls / 64-core server**). **Zero-ASR is implemented as DPDP data minimization (zero lexical/transcript capture or retention)**; because paralinguistic affect inference still carries DPDP consent, purpose-limitation, and erasure obligations, every decision flows through a deterministic, mutation-tested `SafetyGate` (**`119/119 = 100.0%` AST mutants killed**) and a pure parameterized policy resolver (`runtime/crm_policy.py`) enforcing granular EN/HI IVR consent, live RAM-flushing withdrawal, loan-type calling windows, soft bot suppression with 1-click agent-confirmed hard cool-off/review upgrades, and hash-checked idempotency persisted in SQLite WAL.

---

## Teammate Setup Guide (5 Minutes on a Fresh Device)

### 1. Prerequisites
- **Python 3.11** *(Required — verified on `3.11.0`; do not use Python 3.13/3.14 for `opensmile` / `pandas==2.2.3`).*
- **Git** & **FFmpeg with `libopencore_amrnb`** *(needed for AMR-NB CELP codec tests & `eval/codec_audit.py`)*:
  - **Windows:** `winget install --id Gyan.FFmpeg -e`
  - **macOS:** `brew install ffmpeg`
  - **Linux:** `sudo apt install ffmpeg`
  - Verify: `ffmpeg -encoders | findstr amr` (Windows) or `ffmpeg -encoders | grep amr` (macOS/Linux).

### 2. Clone & Install Dependencies

```powershell
# Windows PowerShell
git clone https://github.com/gritty-owl/EQlizer.git
cd EQlizer
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```bash
# macOS / Linux
git clone https://github.com/gritty-owl/EQlizer.git
cd EQlizer
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Windows Note:** `requirements.txt` pins `pandas==2.2.3` intentionally (avoids Windows Smart App Control blocks on newer wheels) and includes `onnx>=1.16` for HistGBDT ONNX export.

### 3. Verify Your Setup Immediately (Zero Datasets Needed!)
```powershell
# Windows PowerShell
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe tests/mutate_gate.py
```

**Expected output:** **`77 passed`** (including 10,000 adversarial post-latch fuzz sequences, Hypothesis post-latch and CRM DPD-band property tests, AST zero-ASR import check, raw-PCM-to-ONNX Tier-0 / Dual-Branch / HistGBDT `< 1e-4` parity, all 6 `--cached` trace replays, archive-safe SQLite migration, hash-checked idempotency, symmetric DPDP erasure retention, blind `--recheck-flagged` Pass-2 & ingestion audit, and Issue 1/2 safety boundaries) and **`SafetyGate AST Mutation Report: 119/119 killed (100.0%)`**.

### 4. Run the Live Dashboard Immediately
```powershell
# Emergency / no-model cached mode (works out of the box on a clean clone!)
.\.venv\Scripts\python.exe -m streamlit run demo/app.py -- --cached

# Live CPU inference mode (supports WAV/FLAC upload, live browser mic, EN/HI clips & synthetic stress)
.\.venv\Scripts\python.exe -m streamlit run demo/app.py
```

---

### 5. Syncing Datasets & Pretrained ONNX Models (Not Stored in Git)

Per DPDP privacy and GitHub file-size rules, raw audio (`*.wav`), volunteer recordings (`local_audio/`), feature caches (`*.npz`), SQLite demo DB (`*.db`), and trained ONNX models (`models/*.onnx`) are **gitignored**.

1. **Promoted Ensemble Models (`models/` — 6 files required for full Dual-Branch + HistGBDT parity):**
   - `models/dual_branch_fp32.onnx` *(8 kHz Log-Mel DS-CNN/SE-ResNet-BiGRU + eGeMAPS fusion)*
   - `models/egemaps_gbdt_5cls.onnx` *(5-class HistGBDT ONNX, temperature-scaled)*
   - `models/egemaps_gbdt_bin.onnx` *(binary distress HistGBDT ONNX, Platt-calibrated)*
   - `models/ensemble_config.json` *(`log_poe` blend weights `w_gbdt_cls=0.55, w_gbdt_bin=0.65`, Stage 1 val-calibrated `(entropy_abstain_floor=0.03, max_norm_entropy=0.90)`)*
   - `models/priors_egemaps_8k.npz` *(speaker-equalized codec-matched training priors)*
   - `models/tier0_egemaps_fp32.onnx` *(standalone Tier-0 eGeMAPS fallback model)*
2. **Public / Academic Datasets (citations & licences — zero paid external APIs used):**
   - **CREMA-D** (`data/raw/cremad/`, 7,442 clips, 91 EN speakers): Cao et al. (2014), *IEEE Trans. Affective Computing* — Licence: **ODC-By 1.0**.
   - **RAVDESS** (`data/raw/ravdess/`, 1,440 speech clips, 24 EN speakers): Livingstone & Russo (2018), *PLOS ONE* — Licence: **CC BY-NC-SA 4.0**.
   - **IITKGP-SEHSC** (`data/raw/iitkgp_sehsc/`, Hindi corpus): Koolagudi et al. (2011), IIT Kharagpur — **Academic Research Terms** (`4` train `2F+2M` / `2` val `1F+1M` / `4` unseen test `2F+2M`, opaque `IITKGP_01..10` tokens).
   - Rebuild splits & re-evaluate:
     ```powershell
     $env:PYTHONPATH = (Get-Location).Path
     .\.venv\Scripts\python.exe data/splits.py
     .\.venv\Scripts\python.exe eval/reproduce_all.py
     ```
3. **Volunteer Indian Recordings (Team A only — NEVER push to Git):**
   - Print/sign [data/consent_form.md](data/consent_form.md) and follow [data/scripts_en_hi.md](data/scripts_en_hi.md).
   - Save WAVs + `meta.csv` in `local_audio/` (`148` clips across `7` untouched zero-shot speakers `6M + 1F`, gitignored).
   - Completed 3-rater blind Pass-1 + `--recheck-flagged` Pass-2 scale check (`python -m eval.annotate_cli --audio-dir local_audio --rater R1..R3 --ui`) and ingested via `python -m data.ingest_indian` → [`eval/indian_human_rater_report.json`](eval/indian_human_rater_report.json) (`α_A=0.8167`, `α_dis=0.8409`, `α_5cls=0.6931`, `α_V=0.6892` from raw `0.4777`; `8/8` contradiction unanimity; held-out `SPK_03..07` Arousal/Valence CCC `0.5093 / 0.2879`, all-148 distress AUROC `0.7554`).

---

## Reproducibility & Sample-Size Boundaries (`constraints.md` §8)
- `make reproduce` evaluates frozen speaker-independent splits: `n_train = 20,538` views, `n_val = 1,580` (`1,220` EN + `360` HI), `n_test = 1,937` (`1,217` EN `CREMA-D + RAVDESS` across `18` unseen speakers + `720` HI `IITKGP-SEHSC` across `4` unseen speakers `2F+2M`).
- Every Indian test split (`local_audio/` `7` speakers `6M+1F`, and `IITKGP-SEHSC` test `4` speakers `2M+2F`) carries **`low_speaker_sample_warning: true`** because unseen Hindi speaker count per subgroup is `n = 2` (or `n = 1` female in `local_audio/`). All subgroup fairness gaps are reported with speaker-cluster bootstrap CIs (`eval/fairness_results.json`, `eval/indian_eval_results.json`).
- **Statistical parity note:** Across `18` EN test speakers (`eval/stage1_calibration_results.json`), `Log-PoE` (`0.4822` UAR) and `eGeMAPS+LogReg` (`0.4941` / `0.4764` traj) are **statistically tied** (`p = 0.953`), while `GBDT` (`0.4954`) significantly outperforms standalone `Dual-Branch NN` (`0.4330`, `Δ = +0.0595, p = 0.011`).

## Key Project Files
- [DECISIONS.md](DECISIONS.md) — Taxonomy (`#D-01`), ML floors (`#D-02`), lock policy (`#D-03`), Day-1/2 kill-gates (`#D-04`–`#D-06`), Stage 1 calibration (`#D-08`), Stage 2 CRM hardening (`#D-09`), eval sync (`#D-10`), & 3-rater Indian audit (`#D-11`)
- [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md) — 20-minute `constraints.md` §9 presentation & live-demo choreography
- [report/EQlizer_Report.md](report/EQlizer_Report.md), [report/EQlizer_Report.pdf](report/EQlizer_Report.pdf), [report/results_summary_table.md](report/results_summary_table.md) — ≤ 6-page Technical Report, PDF, & 7-metric summary table
- `runtime/crm_policy.py` — Pure parameterized NBFC collection-risk CRM policy resolver (`POLICY_VERSION`, `CrmPolicyConfig`, `resolve_crm_spec`)
- `runtime/policy_engine.py` — Lean deterministic `SafetyGate` v3.3 kernel (`Issue 1` entropy floor, `Issue 2` one-time uncertainty→distress promotion, zero `reset()`/`unlatch()` methods)
- `runtime/audit_store.py` & `runtime/dispatcher.py` — SQLite WAL (`synchronous=FULL`, `BEGIN IMMEDIATE`), archive-safe unique indexes, one-shot `SOFT_BOT_SUPPRESSION` → confirmed upgrade, SHA-256 intent hash idempotency, symmetric per-call compliance retention
- `eval/stage1_calibration.py` — Paired speaker bootstrap, val-only blend audit, and degraded `val` true-distress lower-tail `entropy_abstain_floor` calibration
