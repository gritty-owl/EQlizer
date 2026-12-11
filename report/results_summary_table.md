# EQlizer v3.3 — Results Summary Table (`constraints.md` §5 & §8)

*Generated reproducibly via `make reproduce` on frozen speaker-independent held-out splits (`CREMA-D + IITKGP-SEHSC + RAVDESS`, unseen `G.711 A-law` + noise).*

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Test Set Used | Baseline Value |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | **Ensemble 0.6427** (DB: `0.6241`, T0: `0.6050`) | Held-out `CREMA-D + IITKGP-SEHSC + RAVDESS` (`n=1937`, 22 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `0.5691` |
| 1b | **Valence CCC** | **Ensemble 0.5355** (DB: `0.5239`, T0: `0.4757`) | Held-out `CREMA-D + IITKGP-SEHSC + RAVDESS` (`n=1937`, 22 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `0.3274` |
| 2 | **Discrete 5-Class UAR** | **Ensemble 0.5463** (CI `[0.4579, 0.6151]`, ECE `0.0368`) / DB `0.4800` | Held-out `CREMA-D + IITKGP-SEHSC + RAVDESS` (`n=1937`, 22 unseen speakers, 8 kHz) | `eGeMAPS+LogReg`: `0.4819` |
| 3 | **Content-Invariance Ablation** | Matched-text UAR **0.4850** (`+0.2350` vs text); Reversed-speech Arousal $r=$ **`0.8649`**; 12-way Lexical probe pre-GRL `0.5052` -> `0.2031` vs `0.0833` chance (`2.438x`); 128-d `z` ablation: No-GRL `0.4654` -> GRL `0.3951` (`18.4%` excess drop) | Matched-text held-out clips (`n=192`) | Text-only baseline: `0.2500` |
| 4 | **PTP Commitment Credibility (Stretch)** | **not attempted** *(gated behind Core-Complete per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Stated Call-Level FAR** | **16.67%** recall @ **0.00%** call-level FAR (median latch: `5.4s`, abstention: `4.61%`) | Crossfaded held-out calls (`n=60`, `tau=0.4`) | Unweighted frame softmax (1-frame latches >80% FAR) |
| 6 | **Demographic Fairness Gaps ($\Delta_{\max}$ UAR)** | Gender $\Delta_{\max} =$ **`0.0404`** (Distress Recall $\Delta =$ `0.1489`); EN (`CREMA-D+RAVDESS`) Distress $\Delta =$ `0.1460`; Hindi (`IITKGP-SEHSC` 2M+2F) UAR $\Delta =$ `0.0396`, Distress $\Delta =$ `0.1333`, Age (`18–30 / 31–50 / 50+`) $\Delta_{\max} =$ **`0.2542`** | `CREMA-D + IITKGP-SEHSC + RAVDESS` held-out speakers (22 speakers, speaker-cluster bootstrap CIs) | Reported with 95% CIs |
| 7 | **Streaming CPU Latency (1 Hz vs `<500 ms` SLA)** | **`p50 = 83.9 ms`, `p95 = 95.6 ms`** | 295 continuous 1 Hz 8 kHz chunks on `AMD Ryzen 7 7735HS with Radeon Graphics` CPU | Real `WavLM-Base` L0–L6 FP32: `1,867.3 ms p95` (killed) |
