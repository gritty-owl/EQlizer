"""Mandatory Pre/Post AMR-NB CELP Perturbation Distortion Audit (EQlizer v3.1, T5).

Measures Spearman rank correlation (rho) and Wasserstein distribution shift of
F0 (idx 0), Loudness (idx 10), Jitter (idx 30), Shimmer (idx 32), and HNR (idx 34)
across Clean 8 kHz -> G.711 A-law -> AMR-NB 12.2k -> AMR-NB 4.75k on real RAVDESS clips.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr, wasserstein_distance

from eval.degrade import apply_amrnb_codec_8k, has_amrnb_encoder
from runtime.audio_dsp import SR_8K, apply_telephony_bandpass_8k, g711_alaw_codec, prepare_2_5s_window
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from train.run_tier0_pipeline import _load_wav_8k

AUDIT_FEATURES: dict[str, int] = {
    "F0 (pitch)": 0,
    "Loudness": 10,
    "Jitter": 30,
    "Shimmer": 32,
    "HNR": 34,
}


def run_codec_audit(manifest_csv: Path, out_json: Path, out_fig: Path, n_clips: int = 60) -> dict:
    if not has_amrnb_encoder():
        raise RuntimeError("libopencore_amrnb not available in ffmpeg; install Gyan.FFmpeg first.")

    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"][:n_clips]

    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    conditions = ["clean_8k", "g711_alaw", "amrnb_12.2k", "amrnb_4.75k"]
    feats: dict[str, list[np.ndarray]] = {c: [] for c in conditions}

    print(f"Running AMR-NB CELP distortion audit on {len(rows)} real held-out clips...")
    for r in rows:
        x8 = _load_wav_8k(r["wav_path"])
        bp = apply_telephony_bandpass_8k(x8)
        variants = {
            "clean_8k": x8,
            "g711_alaw": g711_alaw_codec(bp),
            "amrnb_12.2k": apply_amrnb_codec_8k(bp, bitrate="12.2k"),
            "amrnb_4.75k": apply_amrnb_codec_8k(bp, bitrate="4.75k"),
        }
        for cname, sig_x in variants.items():
            w8, _ = prepare_2_5s_window(sig_x)
            feats[cname].append(np.nan_to_num(ext.extract(w8), nan=0.0))

    mat = {c: np.stack(v, axis=0) for c, v in feats.items()}
    report: dict[str, dict] = {"n_clips": len(rows), "metrics": {}}

    for fname, idx in AUDIT_FEATURES.items():
        clean_v = mat["clean_8k"][:, idx]
        std_c = max(float(np.std(clean_v)), 1e-6)
        report["metrics"][fname] = {}
        for cname in ("g711_alaw", "amrnb_12.2k", "amrnb_4.75k"):
            deg_v = mat[cname][:, idx]
            rho = float(spearmanr(clean_v, deg_v).statistic)
            w_dist_norm = float(wasserstein_distance(clean_v, deg_v) / std_c)
            report["metrics"][fname][cname] = {
                "spearman_rho": round(rho, 4),
                "norm_wasserstein": round(w_dist_norm, 4),
            }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save concise grouped bar chart for the 6-page Technical Report
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fnames = list(AUDIT_FEATURES.keys())
    x = np.arange(len(fnames))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for i, (cname, label) in enumerate(
        [("g711_alaw", "G.711 A-law"), ("amrnb_12.2k", "AMR-NB 12.2k"), ("amrnb_4.75k", "AMR-NB 4.75k (CELP)")]
    ):
        vals = [report["metrics"][fn][cname]["spearman_rho"] for fn in fnames]
        ax.bar(x + (i - 1) * w, vals, width=w, label=label)
    ax.axhline(0.25, color="red", linestyle="--", linewidth=1.0, label="Feature-dropout threshold (rho=0.25)")
    ax.set_xticks(x)
    ax.set_xticklabels(fnames)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Spearman Rank Correlation vs Clean 8 kHz")
    ax.set_title("Acoustic Feature Survival Under Narrowband Indian Telephony Codecs")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)

    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    run_codec_audit(
        root / "data" / "processed" / "manifest_frozen.csv",
        root / "eval" / "codec_audit_results.json",
        root / "report" / "figs" / "amr_nb_distortion_audit.png",
        n_clips=60,
    )
