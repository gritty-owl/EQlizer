# EQlizer v3.1 — Results Summary Table (`constraints.md` §5 & §8)

*Generated reproducibly via `make reproduce` on frozen speaker-independent held-out splits (`CREMA-D + RAVDESS + IITKGP-SEHSC Hindi`, unseen `G.711 A-law` + noise).*

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Test Set Used | Baseline Value |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | **Tier-0 `0.5330`** / Dual-Branch `0.4990` | Held-out `CREMA-D + RAVDESS + IITKGP-SEHSC` (`n=2717`, 20 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `0.3915` |
| 1b | **Valence CCC** | **Dual-Branch `0.5380`** / Tier-0 `0.5080` | Held-out `CREMA-D + RAVDESS + IITKGP-SEHSC` (`n=2717`, 20 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `0.3795` |
| 2 | **Discrete 5-Class UAR** | **Dual-Branch `0.5087`** (95% spk CI: `[0.4415, 0.5691]`) / Tier-0 `0.4747` | Held-out `CREMA-D + RAVDESS + IITKGP-SEHSC` (`n=2717`, 20 unseen speakers, 8 kHz) | `eGeMAPS+LogReg`: `0.4550` |
| 3 | **Content-Invariance Ablation** | Matched-text UAR **0.5861** (`+0.3751` vs text); Reversed-speech Arousal $r=$ **`0.9216`**; 12-way Lexical probe `0.1927` vs `0.0833` chance (`2.313x`) | Matched-text held-out clips (`n=192`) | Text-only baseline: `0.2110` |
| 4 | **PTP Commitment Credibility (Stretch)** | **not attempted** *(gated behind Core-Complete per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Stated Call-Level FAR** | **29.17%** recall @ **0.00%** call-level FAR (median latch: `6.45s`, abstention: `18.17%`) | Crossfaded held-out calls (`n=48`, `tau=0.4`) | Unweighted frame softmax (1-frame latches >80% FAR) |
| 6 | **Demographic Fairness Gaps ($\Delta_{\max}$ UAR)** | Gender $\Delta_{\max} =$ **`0.1100`**, Age (`18–30 / 31–50 / 50+`) $\Delta_{\max} =$ **`0.1972`** | `CREMA-D + RAVDESS + IITKGP-SEHSC` held-out speakers (speaker-cluster bootstrap CIs) | Reported with 95% CIs |
| 7 | **Streaming CPU Latency (1 Hz vs `<500 ms` SLA)** | **`p50 = 137.1 ms`, `p95 = 147.5 ms`** (ONNX+LogMel: `6.5 ms`) | 50 continuous 2.5 s 8 kHz chunks on laptop CPU | Real `WavLM-Base` L0–L6 FP32: `1,867.3 ms p95` (killed) |
