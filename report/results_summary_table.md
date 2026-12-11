# EQlizer v3.3 — Results Summary Table (`constraints.md` §5 & §8)

*Generated reproducibly via `make reproduce` on frozen speaker-independent held-out splits (`CREMA-D + IITKGP-SEHSC + RAVDESS`, 50/50 clean+noisy unseen `G.711 A-law`). Promoted runtime: Dual-Branch v3 + `<1 ms` HistGBDT ONNX Ensemble.*

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Test Set Used | Baseline Value |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | **0.6629** (Tier-0: `0.6429`) | Held-out EN `CREMA-D + RAVDESS` (`n=1217`, 18 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `0.5570` |
| 1b | **Valence CCC** | **0.5404** (Tier-0: `0.4796`) | Held-out EN `CREMA-D + RAVDESS` (`n=1217`, 18 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `0.3188` |
| 2 | **Discrete 5-Class UAR** | **0.4822** (95% spk CI: `[0.4157, 0.5373]`; cold: `0.4842`; Tier-0: `0.4033`) | Held-out EN (`n=1217`, 18 spk) + HI 4-cls UAR `0.3938` (`n=720`, 4 spk) | `eGeMAPS+LogReg`: `0.4941` |
| 3 | **Content-Invariance Ablation** | Matched-text UAR **0.4289** (`+0.1789` vs text); Reversed-speech Arousal $r=$ **`0.9167`**; 12-way Lexical probe pre-GRL `0.5000` -> `0.2083` vs `0.0833` chance (`2.5x`); 128-d `z` ablation: No-GRL `0.4820` -> GRL `0.3385` (`36.0%` excess drop) | Matched-text held-out clips (`n=192`) | Text-only baseline: `0.2500` |
| 4 | **PTP Commitment Credibility (Stretch)** | **not attempted** *(gated behind Core-Complete per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Stated Call-Level FAR** | **26.67%** (CI95 `[0.1418, 0.4445]`) recall @ **20.00%** (CI95 `[0.0951, 0.3731]`) non-distress FAR / **13.33%** combined exposure FAR (median latch: `6.77s`, abstention: `7.24%`) | Crossfaded held-out calls (`n=60`, `tau=0.25`, 50/50 clean+noisy G.711 A-law) | Unweighted frame softmax (1-frame latches >80% FAR) |
| 6 | **Demographic Fairness Gaps ($\Delta_{\max}$ UAR)** | EN Gender $\Delta_{\max} =$ **`0.0529`** (Distress Recall@0.25 $\Delta =$ `0.2402`); EN (`CREMA-D+RAVDESS`) Distress $\Delta =$ `0.2402`; Hindi (`IITKGP-SEHSC` 2M+2F) 4-cls UAR $\Delta =$ `0.1313`, Distress $\Delta =$ `0.4500`, Age (`18–30 / 31–50`, `n_spk>=2`) $\Delta_{\max} =$ **`0.1195`** | `CREMA-D + IITKGP-SEHSC + RAVDESS` held-out speakers (22 speakers, speaker-cluster bootstrap CIs, evaluated at deployed `tau=0.25`) | Reported with 95% CIs + PR-AUC/AUROC |
| 7 | **Streaming CPU Latency (1 Hz vs `<500 ms` SLA)** | **`p50 = 50.1 ms`, `p95 = 56.2 ms`** (incl. SafetyGate + real disk-WAL SQLite) | 295 continuous 1 Hz 8 kHz chunks on CPU | Real `WavLM-Base` L0–L6 FP32: `1,867.3 ms p95` (killed) |
