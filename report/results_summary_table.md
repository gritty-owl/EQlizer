# EQlizer v3.1 — Results Summary Table (`constraints.md` §5 & §8)

*Generated reproducibly via `make reproduce` on frozen speaker-independent held-out splits (`CREMA-D + IITKGP-SEHSC + RAVDESS`, unseen `G.711 A-law` + noise).*

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Test Set Used | Baseline Value |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | **0.5616** (Dual-Branch: `0.5535`) | Held-out `CREMA-D + IITKGP-SEHSC + RAVDESS` (`n=1721`, 24 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `0.5272` |
| 1b | **Valence CCC** | **0.4077** | Held-out `CREMA-D + IITKGP-SEHSC + RAVDESS` (`n=1721`, 24 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `0.3452` |
| 2 | **Discrete 5-Class UAR** | **0.4624** (95% spk CI: `[0.4113, 0.5031]`) | Held-out `CREMA-D + IITKGP-SEHSC + RAVDESS` (`n=1721`, 24 unseen speakers, 8 kHz) | `eGeMAPS+LogReg`: `0.4650` |
| 3 | **Content-Invariance Ablation** | Matched-text UAR **0.3328** (`+0.0828` vs text); Reversed-speech Arousal $r=$ **`0.9262`**; 12-way Lexical probe pre-GRL `0.4896` -> `0.2031` vs `0.0833` chance (`2.438x`); 128-d `z` ablation: No-GRL `0.4624` -> GRL `0.4049` (`15.2%` excess drop) | Matched-text held-out clips (`n=192`) | Text-only baseline: `0.2500` |
| 4 | **PTP Commitment Credibility (Stretch)** | **not attempted** *(gated behind Core-Complete per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Stated Call-Level FAR** | **36.67%** recall @ **16.67%** call-level FAR (median latch: `7.68s`, abstention: `10.29%`) | Crossfaded held-out calls (`n=60`, `tau=0.45`) | Unweighted frame softmax (1-frame latches >80% FAR) |
| 6 | **Demographic Fairness Gaps ($\Delta_{\max}$ UAR)** | Gender $\Delta_{\max} =$ **`0.0223`** (Distress Recall $\Delta =$ `0.0806`); EN (`CREMA-D+RAVDESS`) Distress $\Delta =$ `0.0922`; Hindi (`IITKGP-SEHSC` 3M+3F) UAR $\Delta =$ `0.0271`, Distress $\Delta =$ `0.0980`, Age (`18–30 / 31–50 / 50+`) $\Delta_{\max} =$ **`0.0599`** | `CREMA-D + IITKGP-SEHSC + RAVDESS` held-out speakers (24 speakers, speaker-cluster bootstrap CIs) | Reported with 95% CIs |
| 7 | **Streaming CPU Latency (1 Hz vs `<500 ms` SLA)** | **`p50 = 108.3 ms`, `p95 = 130.5 ms`** | 295 continuous 1 Hz 8 kHz chunks on `i5-13450HX` CPU | Real `WavLM-Base` L0–L6 FP32: `1,867.3 ms p95` (killed) |
