# EQlizer v7.0 — Setup & Model Integration Guide

## 1. Prerequisites
- **Python 3.11** *(Required — `opensmile==2.6.0`, `torch>=2.2`, and `pandas==2.2.3` are verified on 3.11; do NOT use Python 3.13/3.14).*
  - **Windows:** `winget install Python.Python.3.11` (or python.org)
  - **macOS:** `brew install python@3.11`
  - **Linux:** `sudo apt install python3.11 python3.11-venv`
- **Git**
- **FFmpeg with `libopencore_amrnb`** *(needed for AMR-NB CELP codec tests & `eval/codec_audit.py`)*:
  - **Windows:** `winget install --id Gyan.FFmpeg -e` *(restart terminal after install)*
  - **macOS:** `brew install ffmpeg`
  - **Linux:** `sudo apt install ffmpeg`
  - Verify: `ffmpeg -encoders | findstr amr` (Windows) or `ffmpeg -encoders | grep amr` (macOS/Linux) — should list `libopencore_amrnb`.

---

## 2. Clone & Install Dependencies

### Windows (PowerShell)
```powershell
git clone https://github.com/gritty-owl/EQlizer.git
cd EQlizer

py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Windows Note:** `requirements.txt` pins `pandas==2.2.3` intentionally — newer `pandas 3.x` wheels can be blocked by Windows Smart App Control. Do not upgrade `pandas` past `2.2.3` on Windows.

*(Optional — only if you have an NVIDIA GPU and want fast local retraining):*
```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### macOS / Linux (bash/zsh)
```bash
git clone https://github.com/gritty-owl/EQlizer.git
cd EQlizer

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 3. Download & Verify Pretrained v7.0 Models (`219.47 MiB` Download / `354.8 MiB` Unpacked)

Per DPDP privacy and GitHub's `100 MB` per-file Git push limit (`ssl_pstn_6l_v7_fp32.onnx` is `364.0 MB`), `models/` artifacts are **gitignored** and hosted via **[GitHub Releases (`v7.0-models`)](https://github.com/gritty-owl/EQlizer/releases/tag/v7.0-models)** with SHA-256 checksums pinned in `models_manifest.json`:

```powershell
# Windows PowerShell (downloads, extracts, and SHA-256-verifies all 8 files into models/)
.\.venv\Scripts\python.exe scripts\fetch_models.py
```

```bash
# macOS / Linux (or: make models)
python3 scripts/fetch_models.py
```

For offline/airgapped transfers where you already downloaded `eqlizer-v7.0-models.tar.gz` from the **[`v7.0-models` Release page](https://github.com/gritty-owl/EQlizer/releases/tag/v7.0-models)**, install and verify it cleanly into `models/` in one command:
```powershell
.\.venv\Scripts\python.exe scripts\fetch_models.py --from-archive <path_to_eqlizer-v7.0-models.tar.gz>
# or from an extracted folder:
.\.venv\Scripts\python.exe scripts\fetch_models.py --from-dir <path_to_extracted_folder>
```

Expected **8 files** installed into `<repo>/models/`:
- `models/ssl_pstn_6l_v7_fp32.onnx` (~364.0 MB) — Contiguous 6-layer `L0..L5` PSTN SSL specialist warm-started from `v6.0` with Meta EARS contrastive pairs & PSTN codec hardening
- `models/dual_branch_fp32.onnx` (~2.28 MB) — Primary 8 kHz `pcen_v2_8k` orthogonal CNN-BiGRU Dual-Branch NN (fail-fast `dsp_schema` checked at load time)
- `models/dual_branch_stage_c_fp32.onnx` (~2.33 MB) — Stage-C Dual-Branch ONNX checkpoint
- `models/egemaps_gbdt_5cls.onnx` (~2.67 MB) — HistGBDT 5-class ONNX head (`w_gbdt_cls=0.35`)
- `models/egemaps_gbdt_bin.onnx` (~253 KB) — HistGBDT binary distress ONNX head (`w_gbdt_bin=0.0`)
- `models/ensemble_config.json` (~1.67 KB) — Calibrated `eqlizer-v7.0` ensemble weights (`w_ssl_av=0.75, w_ssl_cls=0.55, w_ssl_bin=0.75`), `causal_baseline_rho=0.28`, `ema_alpha_distress=0.65`, and duration-scaled `gate_operating_point` (`tau_distress=0.55, tau_hi=0.95, k_hits=5, n_window=7`)
- `models/tier0_egemaps_fp32.onnx` (~513 KB) — Fallback `eGeMAPS`-only model
- `models/priors_egemaps_8k.npz` (~1.2 KB) — Speaker-equalized `pcen_v2_8k` population priors *(must match the `v7.0` ONNX weights — do not mix with older `v3.x`/`v5.x`/`v6.0` priors!)*

---

## 4. Verify Setup, Reproducibility & Model Loading

### A. Run the Zero-Corpus Judge Reproducibility Check (Recommended)
```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe scripts\verify_reproducibility.py --full
```

```bash
# macOS / Linux (or: make judge-check)
python3 scripts/verify_reproducibility.py --full
```

### B. Run the Full Test Suite & SafetyGate / CrmPolicy AST Mutation Harness
```powershell
# Windows PowerShell
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe -m pytest tests/ -q
.\.venv\Scripts\python.exe tests/mutate_gate.py
```

```bash
# macOS / Linux
PYTHONPATH=. pytest tests/ -q
PYTHONPATH=. python tests/mutate_gate.py
```

### C. Verify Canonical `v7.0` Runtime Stack Loads Cleanly
```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -c "import numpy as np; from runtime.loader import load_runtime_stack; s = load_runtime_stack('models'); out = s.predictor.predict(np.zeros(32000, np.float32), np.empty(0, np.float32), np.zeros(93, np.float32)); print('OK -> version:', s.model_version, 'schema:', s.dsp_schema, 'av:', round(out[0],3), round(out[1],3), 'p_distress_bin:', round(out[3],4))"
```

```bash
# macOS / Linux
PYTHONPATH=. python -c "import numpy as np; from runtime.loader import load_runtime_stack; s = load_runtime_stack('models'); out = s.predictor.predict(np.zeros(32000, np.float32), np.empty(0, np.float32), np.zeros(93, np.float32)); print('OK -> version:', s.model_version, 'schema:', s.dsp_schema, 'av:', round(out[0],3), round(out[1],3), 'p_distress_bin:', round(out[3],4))"
```

---

## 5. Run the Cockpit, Dashboard & Batch QA

```powershell
# Dynamic Animated Web Cockpit (live v7.0 ONNX + outbox relay)
.\.venv\Scripts\python.exe -m demo.web_server --port 8080

# Dynamic Web Cockpit (zero-CPU cached replay mode, works even without models/)
.\.venv\Scripts\python.exe -m demo.web_server --port 8080 --cached

# Classic Streamlit Dashboard (live CPU inference mode)
.\.venv\Scripts\python.exe -m streamlit run demo/app.py

# Classic Streamlit Dashboard (zero-CPU cached replay mode)
.\.venv\Scripts\python.exe -m streamlit run demo/app.py -- --cached

# Post-call DPDP-clean Batch QA CLI (consented WAV folder)
.\.venv\Scripts\python.exe -m runtime.batch_qa <path_to_wav_folder> --mode ivr_consented_borrower --consent-manifest <consent.csv>
```
