# EQlizer v3.1 — Voice-Only Affect Detection & Fail-Closed Distress Guardrail

**Perfios × Techfest IIT Bombay 2026 · Theme 1 (Debt Collections) · Problem 1: Paralinguistic State Detection from Voice, Not Transcript**

EQlizer is an offline, CPU-only acoustic perception and guardrail sidecar for narrowband (`8 kHz`) Indian debt-collection telephony calls (`p50 = 108.3 ms / p95 = 130.5 ms` full end-to-end on laptop CPU vs. `500 ms` SLA, `458` concurrent calls / 64-core server). **Zero-ASR is implemented as DPDP data minimization (zero lexical/transcript capture or retention)**; because paralinguistic affect inference still carries DPDP consent, purpose-limitation, and erasure obligations, every decision flows through a deterministic, mutation-tested `SafetyGate` (`89/89` = `100.0%` AST mutants killed) enforcing granular EN/HI IVR consent, live RAM-flushing withdrawal, loan-type RBI calling windows, decoupled Tier-1/Tier-2 queues, and a TTL-bounded cross-call distress protection lock persisted in SQLite WAL (`locked_accounts` append-only history).

---

## Teammate Setup Guide (5 Minutes on a Fresh Device)

### 1. Prerequisites
- **Python 3.11** *(Required — do NOT use Python 3.13/3.14; `opensmile` / `torch` / `pandas==2.2.3` are verified on 3.11).*
  - Windows: install Python 3.11 from python.org or `winget install Python.Python.3.11`
  - macOS: `brew install python@3.11`
  - Linux: `sudo apt install python3.11 python3.11-venv`
- **Git**
- **FFmpeg with `libopencore_amrnb`** *(needed for AMR-NB CELP codec tests & `eval/codec_audit.py`)*:
  - **Windows:** `winget install --id Gyan.FFmpeg -e` *(restart terminal after install)*
  - **macOS:** `brew install ffmpeg`
  - **Linux:** `sudo apt install ffmpeg`
  - Verify: `ffmpeg -encoders | findstr amr` (Windows) or `ffmpeg -encoders | grep amr` (macOS/Linux) — should list `libopencore_amrnb`.

---

### 2. Clone & Install Dependencies

#### Windows (PowerShell)
```powershell
git clone https://github.com/gritty-owl/EQlizer.git
cd EQlizer

py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(Optional — only if you have an NVIDIA GPU and want fast local training on Team A):*
```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
```

#### macOS / Linux (bash/zsh)
```bash
git clone https://github.com/gritty-owl/EQlizer.git
cd EQlizer

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Windows Note:** `requirements.txt` pins `pandas==2.2.3` intentionally — newer `pandas 3.x` wheels can be blocked by Windows Smart App Control. Do not upgrade `pandas` past `2.2.3` on Windows.

---

### 3. Verify Your Setup Immediately (Zero Datasets Needed!)
Run the full test suite and AST mutation harness right after installing:

```powershell
# Windows PowerShell
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe tests/mutate_gate.py
```

```bash
# macOS / Linux
PYTHONPATH=. pytest tests/ -v
PYTHONPATH=. python tests/mutate_gate.py
```

**Expected output:** `54 passed` (including 10,000 adversarial post-latch fuzz sequences, Hypothesis invariants, AST zero-ASR import check, raw-PCM-to-ONNX Tier-0 & Dual-Branch `< 1e-4` parity, Mel filterbank & 10 dB babble VAD SNR checks, `--cached` replay, IVR consent manifest gating, and lock→resolve→re-lock CRM tests) and **`SafetyGate AST Mutation Report: 89/89 killed (100.0%)`**.

---

### 4. Run the Live Dashboard Immediately
```powershell
# Emergency / no-model cached mode (works out of the box on a clean clone!)
.\.venv\Scripts\python.exe -m streamlit run demo/app.py -- --cached

# Live CPU inference mode (after placing models/*.onnx into models/)
.\.venv\Scripts\python.exe -m streamlit run demo/app.py
```

---

### 5. Syncing Datasets & Pretrained ONNX Models (Not Stored in Git)

Per DPDP privacy and GitHub file-size rules, raw audio (`*.wav`), volunteer recordings (`local_audio/`), feature caches (`*.npz`), and trained ONNX models (`models/*.onnx`) are **gitignored**.

1. **Trained Models (`models/`):** Copy these 3 files from the team's shared Drive/USB into `models/`:
   - `models/tier0_egemaps_fp32.onnx` *(active default — `CREMA-D + RAVDESS + IITKGP-SEHSC` `n=1,721`: Arousal CCC `0.5616`, Valence CCC `0.4077`, 5-Class UAR `0.4624`, Gender Distress $\Delta = 8.06\text{ pp}$)*
   - `models/dual_branch_fp32.onnx` *(DS-CNN + eGeMAPS fusion — Arousal CCC `0.5535`, Valence CCC `0.4748`, 5-Class UAR `0.4694`, ECE `0.0464`, zero-shot `local_audio` UAR `0.4277`)*
   - `models/priors_egemaps_8k.npz` *(speaker-equalized codec-matched training priors)*
2. **Public / Academic Datasets (Only needed if retraining or running full `make reproduce`):**
   - **RAVDESS:** Extract WAVs into `data/raw/ravdess/`
   - **CREMA-D:** Extract `AudioWAV/*.wav`, `summaryTable.csv`, and `VideoDemographics.csv` into `data/raw/cremad/`
   - **IITKGP-SEHSC (Hindi, 5M + 5F):** Link or extract into `data/raw/iitkgp_sehsc/` (`data/splits.py` automatically curates a speaker-disjoint `2F+2M` train / `3F+3M` held-out test split with opaque `IITKGP_01..10` tokens)
   - Rebuild the frozen speaker-independent manifest & retrain/re-evaluate:
     ```powershell
     $env:PYTHONPATH = (Get-Location).Path
     .\.venv\Scripts\python.exe data/splits.py
     .\.venv\Scripts\python.exe train/cache_and_train_all.py
     .\.venv\Scripts\python.exe eval/reproduce_all.py
     ```
3. **Volunteer Indian Recordings (Team A only — NEVER push to Git):**
   - Print/sign [data/consent_form.md](data/consent_form.md) and follow [data/scripts_en_hi.md](data/scripts_en_hi.md).
   - Save WAVs + `meta.csv` in `local_audio/` (gitignored).
   - Run 3 blind raters: `python -m eval.annotate_cli --audio-dir local_audio --rater R1`
   - Ingest & export privacy-safe `data/processed/indian_eval_outputs.csv` via `data/ingest_indian.py`.

---

## Team Collaboration & Branching Rules

| Team | Branch Name | Owned Folders (Zero Merge Conflicts) |
|---|---|---|
| **Team A** *(Data, Indian Eval & Tuning)* | `team-a/indian-eval` | `data/`, `train/`, `eval/` |
| **Team B** *(Demo UI, Report PDF & Video)* | `team-b/demo-report` | `demo/`, `report/`, `DEMO_RUNBOOK.md`, `README.md` |

- **Frozen Contracts:** Do not modify `runtime/schemas.py` or `runtime/policy_engine.py` without syncing first and confirming `pytest tests/` + `python tests/mutate_gate.py` (`100%` kill rate).
- **Never commit raw audio, `.db`, `.onnx`, or `.npz` files** — `.gitignore` blocks them automatically.

---

## Reproducibility Boundary (`constraints.md` §8)
- `make reproduce` executes the full audio-to-ONNX pipeline and evaluation metrics end-to-end on **`CREMA-D`** (`summaryTable.csv`, 7,442 clips), **`RAVDESS`**, and the curated speaker-disjoint **`IITKGP-SEHSC`** Hindi split (`4` train `2F+2M` / `6` unseen test `3F+3M`, opaque `IITKGP_01..10` IDs).
- To protect volunteer privacy under DPDP Act 2023 (and avoid publishing speaker-identifiable audio or raw neural embeddings), raw Indian volunteer WAVs (`local_audio/`, `148` clips across `7` untouched zero-shot speakers `SPK_01..07`) are never committed to git and never enter training. Combined Indian held-out metrics (`652` clips across `13` unseen Indian speakers: `9M + 4F`, `low_speaker_sample_warning: false`, evaluated under `G.711 A-law` and `AMR-NB 4.75k + 10 dB babble`) are exported to `data/processed/indian_eval_outputs.csv` and `eval/indian_eval_results.json`. Blind 3-rater human annotation (`eval/annotate_cli.py`) and Krippendorff's $\alpha$ ingestion (`data/ingest_indian.py`) are implemented and tested end-to-end, pending completion of multi-rater labeling.

## Key Project Files
- [DECISIONS.md](DECISIONS.md) — Label mapping (`#D-01`), ML floors (`#D-02`), cross-call lock scope (`#D-03`), Day-1/Day-2 empirical benchmarks (`#D-04`–`#D-06`)
- [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md) — 20-minute `constraints.md` §9 presentation & live-demo choreography
- [report/EQlizer_Report.md](report/EQlizer_Report.md) & [report/results_summary_table.md](report/results_summary_table.md) — ≤ 6-page Technical Report & 7-metric summary table
- `runtime/policy_engine.py` — Deterministic `SafetyGate` v3.1 (zero `reset()` method)
- `runtime/audio_dsp.py` — Shared `prepare_2_5s_window()` enforcing train/serve parity
- `runtime/normaliser.py` — Prior-Clamped Dual-Stream normaliser (`±1.0 σ_pop` trust tube preserving `t=0` crying)
- `runtime/audit_store.py` & `runtime/dispatcher.py` — SQLite WAL cross-call lock, DPDP `/erase` w/ `legal_hold`, DPD-aware 1-click CRM staging
