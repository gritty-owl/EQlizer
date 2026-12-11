# EQlizer v3.1 — Results Summary Table (`constraints.md` §5 & §8)

*Generated reproducibly via `make reproduce` on frozen speaker-independent held-out splits (`CREMA-D + IITKGP-SEHSC + RAVDESS`, unseen `G.711 A-law` + noise).*

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Test Set Used | Baseline Value |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | **0.6050** (Dual-Branch: `0.6241`) | Held-out `CREMA-D + IITKGP-SEHSC + RAVDESS` (`n=1937`, 22 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `0.5691` |
| 1b | **Valence CCC** | **0.4757** (Dual-Branch: `0.5239`) | Held-out `CREMA-D + IITKGP-SEHSC + RAVDESS` (`n=1937`, 22 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `0.3274` |
| 2 | **Discrete 5-Class UAR** | **Dual-Branch `0.4800`** (CI `[0.4214, 0.5353]`) / Tier-0 `0.4437` | Held-out `CREMA-D + IITKGP-SEHSC + RAVDESS` (`n=1937`, 22 unseen speakers, 8 kHz) | `eGeMAPS+LogReg`: `0.4819` |
| 3 | **Content-Invariance Ablation** | Matched-text UAR **0.4595** (`+0.2095` vs text); Reversed-speech Arousal $r=$ **`0.6212`**; 12-way Lexical probe pre-GRL `0.5052` -> `0.2135` vs `0.0833` chance (`2.562x`); 128-d `z` ablation: No-GRL `0.4654` -> GRL `0.3951` (`18.4%` excess drop) | Matched-text held-out clips (`n=192`) | Text-only baseline: `0.2500` |
| 4 | **PTP Commitment Credibility (Stretch)** | **not attempted** *(gated behind Core-Complete per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Stated Call-Level FAR** | **13.33%** recall @ **3.33%** call-level FAR (median latch: `5.5s`, abstention: `9.78%`) | Crossfaded held-out calls (`n=60`, `tau=0.5`) | Unweighted frame softmax (1-frame latches >80% FAR) |
| 6 | **Demographic Fairness Gaps ($\Delta_{\max}$ UAR)** | Gender $\Delta_{\max} =$ **`0.0487`** (Distress Recall $\Delta =$ `0.1624`); EN (`CREMA-D+RAVDESS`) Distress $\Delta =$ `0.2381`; Hindi (`IITKGP-SEHSC` 3M+3F) UAR $\Delta =$ `0.0020`, Distress $\Delta =$ `0.0500`, Age (`18–30 / 31–50 / 50+`) $\Delta_{\max} =$ **`0.1855`** | `CREMA-D + IITKGP-SEHSC + RAVDESS` held-out speakers (22 speakers, speaker-cluster bootstrap CIs) | Reported with 95% CIs |
| 7 | **Streaming CPU Latency (1 Hz vs `<500 ms` SLA)** | **`p50 = 61.7 ms`, `p95 = 91.4 ms`** | 295 continuous 1 Hz 8 kHz chunks on `i5-13450HX` CPU | Real `WavLM-Base` L0–L6 FP32: `1,867.3 ms p95` (killed) |
