# EQlizer v3.1 — P0 Critical Safety, CRM, Demo & Documentation Bug-Report Log

**Date:** 2026-12-10  
**Scope:** Priority-0 (P0) Critical Pre-Judging Fixes across SQLite Cross-Call Locks & DPDP Erasure (`runtime/audit_store.py`), `SafetyGate` Queue Decoupling & RBI IRACP CRM Staging (`runtime/schemas.py`, `runtime/policy_engine.py`, `runtime/dispatcher.py`, `runtime/stream_engine.py`), Batch QA DPDP Isolation (`runtime/batch_qa.py`), Live Streamlit Demo Landmines (`demo/app.py`, `demo/prepare_demo_assets.py`), and Cross-Doc Metric Reconciliation.

---

## Summary Matrix of Resolved P0 Bugs

| ID | Severity | Subsystem | File(s) Modified | Root Bug Summary | Verification |
|---|---|---|---|---|---|
| **P0-01** | **CRITICAL** | SQLite Cross-Call Lock | `runtime/audit_store.py` | `locked_accounts` used `borrower_token TEXT PRIMARY KEY` + `INSERT OR IGNORE`, so once a supervisor resolved a lock, the borrower could **NEVER be cross-call locked again** on repeat distress; no lock TTL expiry existed; and `confirmed_crm_events` were lost on restart. | `tests/test_runtime_modules.py::test_sqlite_cross_call_lock_erase_and_dispatcher` |
| **P0-02** | **CRITICAL** | CRM Staging & Dispatch | `runtime/dispatcher.py`, `runtime/policy_engine.py`, `runtime/stream_engine.py` | `ActionDispatcher.confirm_crm_action` ignored `dec.crm_staged_action` / `dec.reason_codes` and dispatched `POST /callbacks/retry-clearer-line` for `R-HARDSHIP` (and even `R-NORMAL`!), hardcoded `dpd_bucket >= 80` (ignoring `cfg.dpd_npa_cliff` and post-NPA `DPD > 90`), and dropped `confirmed_by` on non-locked calls. | `tests/test_runtime_modules.py`, `tests/test_safety_fuzz.py` (`89/89` mutants killed) |
| **P0-03** | **CRITICAL** | Queue Conflation & Moral Hazard | `runtime/schemas.py`, `runtime/policy_engine.py`, `runtime/dispatcher.py` | `R-CORRUPT-STATE` (NaN bug) and `R-DEESCALATION-FAILED` (angry caller) were conflated into `TIER1_URGENT_DISTRESS` + cross-call lock + 7-day collection freeze + crying empathy opener, creating collections moral hazard and polluting the distress queue. | `tests/test_safety_fuzz.py`, `tests/mutate_gate.py` (`89/89` = `100.0%`) |
| **P0-04** | **CRITICAL** | Pre-Latch Fallthrough & Post-Latch Context | `runtime/policy_engine.py` | Pre-latch acute distress hits (`p_distressed >= tau_distress` before `k_hits`) fell through to Step 10 emitting `action="continue"` (`R-NORMAL`) and wiping `_deesc_windows`; post-latch consent/hours dropped `queue_tier` & `crm_staged_action`; and `R-UNCERTAIN-AUDIO` preserved stale `_hi_streak`/`_quad_streak` across noisy gaps. | `tests/test_safety_fuzz.py`, `tests/mutate_gate.py` (`89/89` = `100.0%`) |
| **P0-05** | **HIGH** | DPDP Erasure & Batch QA Leak | `runtime/audit_store.py`, `runtime/batch_qa.py` | `erase_call()` left dangling rows in `agent_disputes`/`confirmed_crm_events` and lacked `erase_borrower()`; `batch_qa.py` silently scored unconsented mono borrower audio in `agent_conduct_only` mode, silently fell back to toy `StubAcousticPredictor` when ONNX was absent, and only reported the final second. | `tests/test_r2_telephony_and_batch.py::test_batch_qa_cli_runs_and_formats_markdown` |
| **P0-06** | **CRITICAL** | Live Demo Landmines | `demo/app.py`, `demo/prepare_demo_assets.py`, `demo/cached_traces.json` | `--cached` never loaded `cached_traces.json`; `"AMR-NB 4.75k + 10 dB Babble"` faked AMR-NB with G.711 + white noise; all 3 `distressed_ptp` cached traces never latched; `"Withdraw Voice Consent Now"` didn't step or log `R-CONSENT`; `R-HARDSHIP` bypassed `ActionDispatcher`; and ROI FAR slider was capped at `0.15`. | Regenerated `demo/cached_traces.json` (3/3 calm unlatched, 3/3 distressed latch in 3–6 s, 10 dB babble SNR `9.7–19.7 dB`) |
| **P0-07** | **HIGH** | Report & Doc Contradictions | `README.md`, `DECISIONS.md`, `DEMO_RUNBOOK.md`, `report/EQlizer_Report.md`, `report/results_summary_table.md` | Conflicting latency (`46.8` vs `50.2` vs `104.8 ms`), call sizing (`958` vs `200–250` vs `481`), test/mutant counts (`35/45/47` vs `51`, `73/75` vs `89`), fictional ROI vs measured `FAR`, undisclosed `SPK_01..07` (`n=1` female, 0 rater labels yet), and undisclosed public gender distress-recall gap. | Reconciled 100% verbatim against `eval/*.json` + `pytest` (`51/51`) + `mutate_gate` (`89/89`) |

---

## Key Applied Solutions

1. **Append-Only Cross-Call Lock History & TTL (`runtime/audit_store.py`):**
   - Migrated `locked_accounts` to `id INTEGER PRIMARY KEY AUTOINCREMENT` with automatic legacy-table migration, `expires_ts_utc` (`7d` for `DPD < 80`, `24h` for `DPD >= 80`), `get_active_lock()`, `confirmed_crm_events` persistence, cross-table `erase_call()`, and Data Principal `erase_borrower()`.
2. **Decoupled `SafetyGate` Queues & RBI IRACP Staging (`runtime/schemas.py`, `runtime/policy_engine.py`, `runtime/dispatcher.py`):**
   - `R-DISTRESS` / `R-ACCOUNT-LOCK` → `TIER1_URGENT_DISTRESS` + cross-call lock (`DPD < 80` 7d cool-off; `DPD 80..90` 24h specialist callback; `DPD > 90` post-NPA hardship review; respects `cfg.dpd_npa_cliff` and preserves `prior_lock_reason`).
   - `R-DEESCALATION-FAILED` → `TIER1_SUPERVISOR_ESCALATION` (in-call warm transfer, `account_locked_sqlite=False`).
   - `R-CORRUPT-STATE` → `TIER2_TECH_FALLBACK` (in-call fail-closed human handoff, `account_locked_sqlite=False`).
   - `R-PERSISTENT-UNCERTAINTY` → `TIER2_LOW_SNR_QA` (in-call callback retry, resets `_hi_streak`/`_quad_streak`).
   - Pre-latch distress hits return `"slow down and empathise"` (`R-DISTRESS-CANDIDATE`) immediately; post-latch `R-CONSENT` / `R-HOURS` retain latched `queue_tier` and `crm_staged_action`; and `ActionDispatcher.confirm_crm_action` routes explicitly by reason/staged action (including `R-HARDSHIP`) and persists to SQLite.
3. **DPDP-Clean Batch QA (`runtime/batch_qa.py`):**
   - Enforces stereo isolation (`ValueError` on mono WAVs in `agent_conduct_only`), isolates agent QA tokens from borrower locks, fails loudly (`FileNotFoundError`) if ONNX is missing unless `allow_stub=True`, and reports call-level peak severity.
4. **Honest Live & `--cached` Demo (`demo/app.py`, `demo/prepare_demo_assets.py`):**
   - Genuine zero-CPU replay of `demo/cached_traces.json` through live `SafetyGate` + SQLite under `--cached`, real `libopencore_amrnb` 4.75k + modulated babble codec, val-tuned `GateConfig` (`tau=0.40, tau_hi=0.75, k=4, n=6`), live consent kill-switch stepping `R-CONSENT` to SQLite, `ActionDispatcher`-routed CRM confirmations, expanded ROI FAR slider (`0.02–0.50`) with Measured vs Target presets, and live SQLite Audit/CRM tables in Tab 2.
5. **Verification:** `pytest tests/ -v` passes **`51/51`** (`0 failed`) and `python tests/mutate_gate.py` achieves **`89/89` (`100.0%`)** AST mutant kill rate.
