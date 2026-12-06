# EQlizer v3.1 — Results Summary Table (`constraints.md` §5 & §8)

*Generated reproducibly via `make reproduce` on frozen speaker-independent held-out splits (`CREMA-D + RAVDESS`, unseen `G.711 A-law` + noise).*

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Test Set Used | Baseline Value |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | **0.5804** (Dual-Branch: `0.5940`) | Held-out `CREMA-D + RAVDESS` (`n=1217`, 18 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `0.4996` |
| 1b | **Valence CCC** | **0.4498** | Held-out `CREMA-D + RAVDESS` (`n=1217`, 18 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `0.3196` |
| 2 | **Discrete 5-Class UAR** | **0.4499** (95% spk CI: `[0.3908, 0.4969]`) | Held-out `CREMA-D + RAVDESS` (`n=1217`, 18 unseen speakers, 8 kHz) | `eGeMAPS+LogReg`: `0.4666` |
| 3 | **Content-Invariance Ablation** | Matched-text UAR **0.4559** (`+0.2449` vs text); Reversed-speech Arousal $r=$ **`0.8726`**; 12-way Lexical probe `0.2031` vs `0.0833` chance (`2.438x`) | Matched-text held-out clips (`n=192`) | Text-only baseline: `0.2110` |
| 4 | **PTP Commitment Credibility (Stretch)** | **not attempted** *(gated behind Core-Complete per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Stated Call-Level FAR** | **50.00%** recall @ **33.33%** call-level FAR (median latch: `1.35s`, abstention: `22.25%`) | Crossfaded held-out calls (`n=24`, `tau=0.45`) | Unweighted frame softmax (1-frame latches >80% FAR) |
| 6 | **Demographic Fairness Gaps ($\Delta_{\max}$ UAR)** | Gender $\Delta_{\max} =$ **`0.0474`**, Age (`18–30 / 31–50 / 50+`) $\Delta_{\max} =$ **`0.0677`** | `CREMA-D + RAVDESS` held-out speakers (speaker-cluster bootstrap CIs) | Reported with 95% CIs |
| 7 | **Streaming CPU Latency (1 Hz vs `<500 ms` SLA)** | **`p50 = 50.2 ms`, `p95 = 71.3 ms`** (ONNX+LogMel: `4.1 ms`) | 50 continuous 2.5 s 8 kHz chunks on `i5-13450HX` CPU | Real `WavLM-Base` L0–L6 FP32: `1,867.3 ms p95` (killed) |
