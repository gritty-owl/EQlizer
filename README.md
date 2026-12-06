# EQlizer v3.1 — Voice-Only Affect Detection & Fail-Closed Distress Guardrail

**Perfios × Techfest IIT Bombay 2026 · Theme 1 (Debt Collections) · Problem 1: Paralinguistic State Detection from Voice, Not Transcript**

EQlizer is an offline, CPU-only, zero-ASR acoustic perception and guardrail sidecar for narrowband (`8 kHz`) Indian debt-collection telephony calls (`p50 = 46.8 ms / p95 = 55.5 ms` full end-to-end on laptop CPU vs. `500 ms` SLA). Model scores never pick actions directly; every decision flows through a deterministic, mutation-tested `SafetyGate` (`75/75` = `100%` AST mutants killed) enforcing granular DPDP consent, loan-type RBI calling windows, and an irreversible distress protection lock persisted across calls in SQLite WAL.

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

**Expected output:** `47 passed` (including 10,000 adversarial post-latch fuzz sequences, Hypothesis invariants, AST zero-ASR import check, PyTorch↔ONNX `< 1e-4` parity) and **`SafetyGate AST Mutation Report: 75/75 killed (100.0%)`**.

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
   - `models/tier0_egemaps_fp32.onnx` *(active default — Arousal CCC `0.5804`, Valence CCC `0.4498`)*
   - `models/dual_branch_fp32.onnx` *(optional DS-CNN branch)*
   - `models/priors_egemaps_8k.npz` *(codec-matched training priors)*
2. **Public Datasets (Only needed if retraining or running full `make reproduce`):**
   - **RAVDESS:** Extract WAVs into `data/raw/ravdess/`
   - **CREMA-D:** Extract `AudioWAV/*.wav`, `summaryTable.csv`, and `VideoDemographics.csv` into `data/raw/cremad/`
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
- `make reproduce` executes the full audio-to-ONNX pipeline and evaluation metrics end-to-end on public **`CREMA-D`** (`summaryTable.csv`, 7,442 clips) and **`RAVDESS`** held-out speaker-independent splits.
- To protect volunteer privacy under DPDP Act 2023 (and avoid publishing speaker-identifiable audio or raw neural embeddings), raw Indian volunteer WAVs are never committed to git. Indian held-out metrics, Krippendorff's $\alpha$, abstention rates, and fairness bootstrap CIs reproduce from `data/processed/indian_eval_outputs.csv` (de-identified `SPK_01..08` `7-d` outputs + 3-rater labels, shared with explicit written consent).

## Key Project Files
- [DECISIONS.md](DECISIONS.md) — Label mapping (`#D-01`), ML floors (`#D-02`), cross-call lock scope (`#D-03`), Day-1/Day-2 empirical benchmarks (`#D-04`–`#D-06`)
- [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md) — 20-minute `constraints.md` §9 presentation & live-demo choreography
- [report/EQlizer_Report.md](report/EQlizer_Report.md) & [report/results_summary_table.md](report/results_summary_table.md) — ≤ 6-page Technical Report & 7-metric summary table
- `runtime/policy_engine.py` — Deterministic `SafetyGate` v3.1 (zero `reset()` method)
- `runtime/audio_dsp.py` — Shared `prepare_2_5s_window()` enforcing train/serve parity
- `runtime/normaliser.py` — Prior-Clamped Dual-Stream normaliser (`±1.0 σ_pop` trust tube preserving `t=0` crying)
- `runtime/audit_store.py` & `runtime/dispatcher.py` — SQLite WAL cross-call lock, DPDP `/erase` w/ `legal_hold`, DPD-aware 1-click CRM staging
