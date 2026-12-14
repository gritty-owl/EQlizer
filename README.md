# EQlizer v7.0 — Voice-Only Affect Detection & Fail-Closed Distress Guardrail

**Perfios × Techfest IIT Bombay 2026 · Theme 1 (Debt Collections) · Problem 1: Paralinguistic State Detection from Voice, Not Transcript**

EQlizer is an offline, CPU-only, zero-paid-API acoustic perception and guardrail sidecar for narrowband (`8 kHz`) Indian debt-collection telephony calls (**`p50 = 94.7 ms / p95 = 105.5 ms`** full end-to-end on CPU vs. `500 ms` SLA, including `SafetyGate` and real disk SQLite WAL `PRAGMA synchronous=FULL`; **`107` concurrent calls / 64-core server**). **Zero-ASR is implemented as DPDP data minimization (zero lexical/transcript capture or retention)**; every decision flows through a deterministic, mutation-tested `SafetyGate` (**`165/165 = 100.0%` `SafetyGate` + `43/43 = 100.0%` `crm_policy.py` = `208/208` AST mutants killed**, incl. `#D-17` 2-window circumplex `R-HARDSHIP`/`R-ELEVATED` fallbacks) and a pure parameterized policy resolver (`runtime/crm_policy.py`) enforcing granular EN/HI IVR consent, live RAM-flushing withdrawal (including speaker baseline, normaliser & affect EMA reset), loan-type calling windows, soft bot suppression with 1-click agent-confirmed hard cool-off/priority-callback/review upgrades, transactional outbox relay (`outbox_relay/worker.py`), and hash-checked idempotency persisted in SQLite WAL Schema v3.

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

**Expected output (with `models/` synced):** **`113 passed` (`0` skipped)** (clean clone without gitignored `models/` skips 4 model-dependent tests without crashing, running `109 passed`; includes 10,000 adversarial post-latch fuzz sequences, Hypothesis post-latch and CRM DPD-band property tests, AST zero-ASR import check, raw-PCM-to-ONNX Tier-0 / Dual-Branch / Stage-C Dual-Branch / HistGBDT / SSL `< 1e-4` parity, gated Empirical-Bayes causal speaker baseline + DPDP flush verification, all 6 `--cached` matched-text trace replays, all 5 dynamic web cockpit scenarios + HTTP outbox tests, Schema v3 legal holds & archive-safe SQLite migration, hash-checked idempotency, lock-state conflict guards, symmetric DPDP erasure retention, `SobbingSafeVADTracker` downward recovery, fail-closed NaN PCM & openSMILE int16 clamp guards, RAM-piped AMR-NB, `#D-17` non-latching circumplex `R-HARDSHIP`/`R-ELEVATED` fallbacks + 2-speaker Indian calibration, `call_sim_v2_results.json` schema parity, and Issue 1/2 guards) and **`SafetyGate AST Mutation Report: 168/168 killed (100.0%)`** + **`CrmPolicy AST Mutation Report: 43/43 killed (100.0%)`**.

### 4. Run the Live Dashboard Immediately
```powershell
# Dynamic Animated Web Cockpit (zero-CDN local HTML/JS + real v7.0 ONNX & outbox relay)
.\.venv\Scripts\python.exe -m demo.web_server --port 8080

# Dynamic Animated Web Cockpit (zero-CPU cached 5-scenario Hinglish fallback)
.\.venv\Scripts\python.exe -m demo.web_server --port 8080 --cached

# Classic Streamlit Cockpit — Emergency / no-model cached mode (clean clone safe)
.\.venv\Scripts\python.exe -m streamlit run demo/app.py -- --cached

# Classic Streamlit Cockpit — Live CPU ONNX mode (WAV upload, live mic, EN/HI clips)
.\.venv\Scripts\python.exe -m streamlit run demo/app.py
```

---

### 5. Syncing Datasets & Pretrained ONNX Models (Not Stored in Git)

Per DPDP privacy and GitHub file-size rules, raw audio (`*.wav`), volunteer recordings (`local_audio/`), feature caches (`*.npz`), SQLite demo DB (`*.db`), and trained ONNX models (`models/*.onnx`) are **gitignored**. See [setup.md](setup.md) to download the pretrained `v7.0` artifacts from [Google Drive (`EQlizer_v7.0_Models`)](https://drive.google.com/drive/folders/1zDqMq4cFQsuWvwXxkCMeh96ZxmCGbGW4).

1. **Promoted `v7.0` Hybrid Ensemble Models (`models/` — gitignored; `models_v5_2_backup/` & `models_v6_0_backup/` preserved for rollback):**
   - `models/ssl_pstn_6l_v7_fp32.onnx` *(Contiguous 6-layer `L0..L5` PSTN SSL warm-started from `v6.0` with Meta EARS contrastive pairs & PSTN codec hardening; `364.0 MB`, `7.63e-6` PyTorch↔ONNX parity)*
   - `models/dual_branch_fp32.onnx` *(8 kHz `pcen_v2_8k` orthogonal CNN-BiGRU Dual-Branch NN — fail-fast DSP schema checked at load time)*
   - `models/egemaps_gbdt_5cls.onnx` & `models/egemaps_gbdt_bin.onnx` *(HistGBDT ONNX heads; `w_gbdt_cls=0.35`, `w_gbdt_bin=0.0`)*
   - `models/ensemble_config.json` *(calibrated `eqlizer-v7.0` weights `w_ssl_av=0.75, w_ssl_cls=0.55, w_ssl_bin=0.75`, `causal_baseline_rho=0.28`, `ema_alpha_distress=0.65`, `(floor=0.03, max_norm_entropy=0.94)`, Poisson duration-scaled `gate_operating_point`: `tau=0.55, tau_hi=0.95, k=5/7, cusum_threshold=0.0`)*
   - `models/priors_egemaps_8k.npz` & `models/tier0_egemaps_fp32.onnx` *(priors & Tier-0 eGeMAPS fallback)*
2. **Public / Academic Datasets (citations & licences — zero paid external APIs used):**
   - **CREMA-D** (`data/raw/cremad/`, 7,442 clips, 91 EN speakers): Cao et al. (2014) — **ODC-By 1.0**.
   - **RAVDESS** (`data/raw/ravdess/`, 1,440 speech clips, 24 EN speakers): Livingstone & Russo (2018) — **CC BY-NC-SA 4.0** *(non-commercial)*.
   - **IITKGP-SEHSC** (`data/raw/iitkgp_sehsc/`, Hindi): Koolagudi et al. (2011) — **Academic Research Terms** *(opaque `IITKGP_01..10` tokens)*.
   - **Stage C & v7.0 Corpora (`data/ingest_stage_c.py`, `data/ingest_ears_train.py`, `data/ingest_call_sim_v2.py`):** **SUBESCO** (**CC-BY-4.0**, `4,800` train / `1,200` `ext_test`), **URDU-Dataset** (**Research-Only**, `256` train / `44` `ext_test`), **MELD** (**GPL-3.0**, eval-only), **Meta EARS** (`philgzl/ears`, **CC-BY-NC-4.0**, `629` train `p001..p079` / `64` val `p080..p087` / `240` held-out eval `p088..p107`), **SIMSAMU** (`medkit/simsamu`, **MIT**, `61` native `8 kHz` dispatch calls), **audEERING wav2vec2** (**CC-BY-NC-SA-4.0**), and **openSMILE** (non-commercial binary license). Commercial rollout requires swapping non-commercial models/corpora/DSP per `DECISIONS.md #D-12 / #D-16`.
   - Rebuild splits & re-evaluate:
     ```powershell
     $env:PYTHONPATH = (Get-Location).Path
     .\.venv\Scripts\python.exe data/splits.py
     .\.venv\Scripts\python.exe eval/reproduce_all.py
     .\.venv\Scripts\python.exe eval/call_sim_v2.py
     ```
3. **Volunteer Indian Recordings (Team A only — NEVER push to Git):**
   - Save WAVs + `meta.csv` in `local_audio/` (`148` clips across `7` untouched zero-shot speakers `6M + 1F`, gitignored).
   - Blind 3-rater Pass-2 ingestion → [`eval/indian_human_rater_report.json`](eval/indian_human_rater_report.json): **all-148 binary distress AUROC `0.9493`, PR-AUC `0.8311`**, `contradiction_8 = 75.0%`; held-out `SPK_03..07` **AUROC `0.9557`, PR-AUC `0.8522`** (`66.67%` recall @ `2.33%` clip FAR), raw 5-class UAR `0.4569` → `#D-17` leak-free 2-speaker post-hoc calibration (`SPK_01..02` → `SPK_03..07`): UAR **`0.5408`** (`stressed 47.4%`, `resigned 55.6%`, `distressed 72.2%`).

---

## Reproducibility & `v7.0` Benchmark Summary (`constraints.md` §8)
- `make reproduce` (`eval/reproduce_all.py`, now regenerating `dual_branch_results.json`, `invariance_results.json`, `call_sim_results.json`, `call_sim_results_100.json`, `call_sim_v2_results.json` when mounted, `fairness_results.json`, Indian eval/rater reports, & `report/results_summary_table.md`) verifies locked `eqlizer-v7.0` (`tau=0.55, k=5/7, causal_baseline_rho=0.28, ema_alpha_distress=0.65`) across unseen speakers and 50–106 s telephony calls:
  - **50–60 s Unseen `Meta EARS` (`20` spk `p088..p107`, `200` calls):** Window AUROC **`0.7680`** (+`13.64 pp` vs `v6.0`), Window PR-AUC **`0.6660`** (+`18.00 pp`), Deployed Recall **`52.0%`** @ **`3.0%` full / `4.0%` exposure FAR** & **`0.0%` anger FAR** (vs `v6.0` `37.0% @ 11.0% / 7.5%` FAR & `20.0%` anger FAR).
  - **`SIMSAMU` (`61` native `8 kHz` calls, `76–106 s`):** **`0.0%`** calm/angry `R-DISTRESS` & **`0.0%`** `latched_uncertainty_rate` false alarms (`33.3%` calm `R-DEESCALATION-FAILED`), `Frightened vs Calm` `auroc_mean_p = 0.7302` / `auroc_p90_p = 0.7143`.
  - **EN Held-Out (`n=1,217`, `18` spk) & Indian Continuous GT (`SPK_03..07`, `n=104`):** Arousal CCC **`0.7339`** *(EN Russell proxy)* / **`0.6839`** *(Indian 3-rater GT)*, Valence CCC **`0.6826`** *(EN Russell proxy)* / **`0.6640`** *(Indian 3-rater GT)*, EN 5-class UAR **`0.5450`** (`LogReg 0.4928`), Binary PR-AUC **`0.5468`**, AUROC **`0.8764`**.
  - **Hindi `IITKGP-SEHSC` (`n=720`, `4` spk `low_speaker_sample_warning: true`):** G.711 AUROC **`0.9260`** (`0.9351` `indian_eval`), **PR-AUC `0.7900`** (`+7.69 pp` vs `v6.0`), `AMR-NB 4.75k` `neutral -> distressed = 14.17%` (`-6.66 pp` vs `v6.0` `20.83%`).
  - **`call_sim` & BFSI Copilot ROI (`n=30 / n=100`):** `n=30` **`30.00%` recall @ `0.00%` FAR** (`+₹87,840/10k` routing ROI invariant through `₹500` auto-freeze slippage + `₹35,000` Phase 1 QA); `n=100` **`38.0%` recall @ `2.0%` full & exposure FAR**.

## Key Project Files
- [DECISIONS.md](DECISIONS.md) — Taxonomy through `v7.0` (`#D-01`–`#D-18`)
- [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md) — 20-minute `constraints.md` §9 presentation & live-demo choreography
- [report/EQlizer_Report.md](report/EQlizer_Report.md), [report/EQlizer_Report.pdf](report/EQlizer_Report.pdf), [report/results_summary_table.md](report/results_summary_table.md) — ≤ 6-page Technical Report, PDF, & 7-metric summary table
- `demo/web_server.py`, `demo/web/`, `demo/dynamic_scenarios.py`, `demo/dynamic_cached_traces.json` — Zero-CDN Dynamic Animated Web Cockpit (5 multi-phase Hinglish scenarios + live HTTP outbox relay & circuit breaker)
- `demo/app.py` & `demo/cached_traces.json` — Classic Streamlit Dashboard & 6 pre-computed `v7.0` fallback traces
- `outbox_relay/worker.py` — Standalone transactional CRM outbox relay (lease recovery, backoff, circuit breaker, HTTP webhook transport)
- `runtime/crm_policy.py` & `runtime/policy_engine.py` — Pure NBFC policy resolver (`43/43` mutants) + deterministic `SafetyGate` (`168/168` mutants; `211/211` total)
- `runtime/audit_store.py`, `runtime/dispatcher.py`, `runtime/stream_engine.py` — SQLite WAL Schema v3 (`synchronous=FULL`, legal holds), `StagedCrmSpec` binding, Gated EB Causal Baseline + DPDP RAM flush
- `runtime/loader.py` & `runtime/model_onnx.py` — Canonical artifact loader & Zero-ASR ONNX ensemble runtime (`6L-v7 SSL + Base DB + HistGBDT`)
- `tests/test_dynamic_web_demo.py` & `tests/mutate_gate.py` — Full dynamic HTTP cockpit E2E tests & `211/211` AST mutation test harness
