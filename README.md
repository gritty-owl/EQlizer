# EQlizer v3.3 — Voice-Only Affect Detection & Fail-Closed Distress Guardrail

**Perfios × Techfest IIT Bombay 2026 · Theme 1 (Debt Collections) · Problem 1: Paralinguistic State Detection from Voice, Not Transcript**

EQlizer v3.3 is an offline, CPU-only acoustic perception and guardrail sidecar for narrowband (`8 kHz`) Indian debt-collection telephony calls (`p50 = 83.9 ms / p95 = 95.6 ms` full end-to-end on `AMD Ryzen 7 7735HS` CPU vs. `500 ms` SLA, `294` concurrent calls / 64-core server). **Zero-ASR is implemented as DPDP data minimization (zero lexical/transcript capture or retention)**. Its val-calibrated `OnnxEnsemblePredictor` (`DualBranchAcousticNet` 3-ch Log-Mel+Deltas SE-ResNet+BiGRU + `Tier-0` eGeMAPS MLP, `+0.18 ms` p95 ONNX overhead, `temp_ens=0.7449`, `prior_alpha=0.65`, `w_dis=0.40`) achieves **Arousal/Valence CCC `0.6427 / 0.5355`**, **EN 5-class UAR `0.5463`** (`ECE = 0.0368`), **EN `0.8117` / HI AMR-NB `0.8115` Binary Distress AUROC**, and **`16.67%` Call Recall @ `0.00%` FAR** (`+₹85,010 / 10k calls`), while every routing decision flows through a deterministic, mutation-tested `SafetyGate` (**`58/58` pytest**, **`93/93` = `100.0%` AST mutants killed**).

---

## Quick Setup Guide (5 Minutes on a Fresh Device)

### 1. Prerequisites
- **Python 3.11** *(Required — do NOT use Python 3.13/3.14; `opensmile`, `torch`, `streamlit>=1.36`, and `pandas==2.2.3` are verified on 3.11).*
  - Windows: install Python 3.11 from python.org or `winget install Python.Python.3.11`
  - macOS: `brew install python@3.11`
  - Linux: `sudo apt install python3.11 python3.11-venv`
- **Git**
- **FFmpeg with `libopencore_amrnb`** *(needed for AMR-NB CELP codec tests & `eval/codec_audit.py`)*:
  - **Windows:** `winget install --id Gyan.FFmpeg -e` *(restart terminal after install)*
  - **macOS:** `brew install ffmpeg`
  - **Linux:** `sudo apt install ffmpeg`
  - Verify: `ffmpeg -encoders | findstr amr` (Windows) or `ffmpeg -encoders | grep amr` (macOS/Linux) — should list `libopencore_amrnb`.

### 2. Clone & Install Dependencies

#### Windows (PowerShell)
```powershell
git clone https://github.com/gritty-owl/EQlizer.git
cd EQlizer

py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(Optional — only if you have an NVIDIA GPU and want fast local `WavLM` distillation retraining):*
```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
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

**Expected output:** **`58 passed`** (including 10,000 adversarial post-latch fuzz sequences, Hypothesis invariants, AST zero-ASR import check, raw-PCM-to-ONNX Tier-0 & Dual-Branch `< 1e-4` parity, Mel filterbank & 10 dB babble VAD SNR checks, `--cached` replay, IVR consent manifest gating, and lock→resolve→re-lock CRM tests) and **`SafetyGate AST Mutation Report: 93/93 killed (100.0%)`**.

---

### 4. Run the Live Dashboard or Drop-In WAV CLI
```powershell
# Live CPU ensemble inference mode (requires models/*.onnx + models/ensemble_calibration.json)
.\.venv\Scripts\python.exe -m streamlit run demo/app.py

# Zero-CPU cached replay mode (works out of the box on a clean clone!)
.\.venv\Scripts\python.exe -m streamlit run demo/app.py -- --cached

# Quick CLI WAV inspection tool (prints A/V, 5-class probs, DistressBin & SafetyGate trace)
.\.venv\Scripts\python.exe demo/predict_wav.py demo/wavs/ --model both
```

---

### 5. Syncing Datasets & Pretrained ONNX Models (Not Stored in Git)

Per DPDP privacy and GitHub file-size rules, raw audio (`*.wav`), volunteer recordings (`local_audio/`), feature caches (`*.npz`), and trained ONNX weights (`models/*.onnx`) are **gitignored**.

1. **Trained v3.3 Models (`models/`):** Copy these 4 files into `models/`:
   - `models/dual_branch_fp32.onnx` (`1.74 MiB` — 3-ch Log-Mel+Deltas SE-ResNet+BiGRU + gated eGeMAPS + Platt distress head)
   - `models/tier0_egemaps_fp32.onnx` (`467 KiB` — Residual gated 93-d eGeMAPS MLP + Platt distress head)
   - `models/priors_egemaps_8k.npz` (`1.2 KB` — speaker-equalized codec-matched training priors)
   - `models/ensemble_calibration.json` — strictly `val`-fitted ensemble calibration (`w_av=0.5`, `w_cls=0.8`, `temp_ens=0.7449`, `prior_alpha=0.65`, `w_dis=0.4`)
2. **Public / Academic Datasets (Only needed if retraining or running full `make reproduce`):**
   - **RAVDESS:** Extract WAVs into `data/raw/ravdess/`
   - **CREMA-D:** Extract `AudioWAV/*.wav`, `summaryTable.csv`, and `VideoDemographics.csv` into `data/raw/cremad/`
   - **IITKGP-SEHSC (Hindi, 5M + 5F):** Extract into `data/raw/iitkgp_sehsc/` (`data/splits.py` automatically curates a zero-RMS speaker-disjoint `4` train [`2F+2M`, sessions 1..6] / `2` val [`1F+1M`, sessions 1..2] / `4` test [`2F+2M`, sessions 1..2] split with opaque `IITKGP_01..10` tokens)
   - Rebuild the frozen manifest & reproduce/retrain:
     ```powershell
     $env:PYTHONPATH = (Get-Location).Path
     .\.venv\Scripts\python.exe -m data.splits
     .\.venv\Scripts\python.exe -m train.cache_and_train_all
     .\.venv\Scripts\python.exe -m eval.reproduce_all
     ```
3. **Volunteer Indian Recordings (Consent-Gated Host — NEVER push to Git):**
   - Print/sign [data/consent_form.md](data/consent_form.md) and follow [data/scripts_en_hi.md](data/scripts_en_hi.md).
   - Save WAVs + `meta.csv` in `local_audio/` (gitignored) and run `python -m eval.eval_indian_set`.
   - Run 3 blind raters: `python -m eval.annotate_cli --audio-dir local_audio --rater R1`, then ingest privacy-safe outputs via `data/ingest_indian.py`.

---

## Reproducibility & Branching Rules

- **Frozen Contracts:** Do not modify `runtime/schemas.py` or `runtime/policy_engine.py` without verifying `pytest tests/ -v` (**`58 passed`**) and `python tests/mutate_gate.py` (**`93/93` = `100.0%` killed**).
- **Never commit raw audio, `.db`, `.onnx`, or `.npz` files** — `.gitignore` blocks them automatically.
- **`local_audio/` DPDP Boundary:** Raw Indian volunteer WAVs (`148` clips across `SPK_01..07`) stay strictly off-Git; `eval/iitkgp_hindi_benchmark.json` benchmarks the reproducible `720`-clip unseen `IITKGP-SEHSC` `2M+2F` split, while `eval/indian_eval_results.json` awaits re-run with v3.3 weights on the host holding `local_audio/`.

## Key Project Files
- [DECISIONS.md](DECISIONS.md) — Label mapping (`#D-01`), ML floors (`#D-02`), cross-call lock scope (`#D-03`), Day-1/Day-2 empirical benchmarks (`#D-04`–`#D-07`)
- [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md) — 20-minute `constraints.md` §9 presentation & live-demo choreography
- [report/EQlizer_Report.md](report/EQlizer_Report.md) & [report/results_summary_table.md](report/results_summary_table.md) — Technical Report & 7-metric summary table
- `runtime/model_onnx.py` — `OnnxEnsemblePredictor`, `OnnxDualBranchPredictor`, and `OnnxTier0Predictor` (Zero-ASR CPU ONNX FP32)
- `runtime/policy_engine.py` — Deterministic `SafetyGate` (zero `reset()` method; `93/93` AST mutants killed)
- `runtime/audio_dsp.py` — Shared `prepare_2_5s_window()`, causal bandpass & 3-channel Log-Mel+Deltas extractor
- `runtime/normaliser.py` — Prior-Clamped Dual-Stream normaliser (`±1.0 σ_pop` trust tube preserving `t=0` crying)
- `runtime/audit_store.py` & `runtime/dispatcher.py` — SQLite WAL cross-call lock, DPDP `/erase` w/ `legal_hold`, DPD-aware 1-click CRM staging
