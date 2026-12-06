"""Prior-Clamped Dual-Stream Causal Normaliser for EQlizer v3.1.

Solves Round 1's t=0 crying washout WITHOUT a model-output feedback loop:
- Population priors (mu_0, sigma_0) are computed ONLY on codec-degraded training speech.
- Anatomical channels (F0, loudness, F1-F3 indices) maintain a slow causal EWMA
  clamped inside [mu_0 - 1.0*sigma_0, mu_0 + 1.0*sigma_0], AND concatenate the raw
  codec-matched global z-score alongside it ([z_bounded, z_global]).
- Vocal pathology channels (jitter, shimmer, HNR) use codec-matched global z-scores ONLY
  (never per-caller EWMA and never t=0..3 subtraction).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Verified exact feature indices in opensmile==2.6.0 eGeMAPSv02 (88-d):
# 0=F0semitoneFrom27.5Hz_sma3nz_amean, 10=loudness_sma3_amean,
# 40=F1frequency_sma3nz_amean, 46=F2frequency_sma3nz_amean, 52=F3frequency_sma3nz_amean
DEFAULT_ANATOMICAL_INDICES: tuple[int, ...] = (0, 10, 40, 46, 52)
# Verified vocal-pathology indices (kept strictly global codec-matched, never per-caller EWMA):
# 30=jitterLocal_sma3nz_amean, 32=shimmerLocaldB_sma3nz_amean, 34=HNRdBACF_sma3nz_amean
PATHOLOGY_INDICES: tuple[int, ...] = (30, 32, 34)


@dataclass
class NormaliserPriors:
    mu_pop: np.ndarray       # shape (88,) computed on codec-degraded training set
    sigma_pop: np.ndarray    # shape (88,) floored at 1e-4
    anatomical_indices: tuple[int, ...] = DEFAULT_ANATOMICAL_INDICES

    @classmethod
    def identity(cls, dim: int = 88) -> "NormaliserPriors":
        return cls(
            mu_pop=np.zeros(dim, dtype=np.float32),
            sigma_pop=np.ones(dim, dtype=np.float32),
        )


class PriorClampedNormaliser:
    """Zero-feedback causal speaker normaliser preserving t=0 distress signals."""

    def __init__(
        self,
        priors: NormaliserPriors | None = None,
        alpha: float = 0.04,
        shrink_windows: int = 5,
        max_drift_sigma: float = 1.0,
        z_clip: float = 4.0,
    ) -> None:
        self.priors = priors or NormaliserPriors.identity(88)
        self.alpha = float(alpha)
        self.shrink_windows = max(int(shrink_windows), 1)
        self.max_drift_sigma = float(max_drift_sigma)
        self.z_clip = float(z_clip)
        self._anat_idx = np.array(self.priors.anatomical_indices, dtype=np.int64)
        self._mu_ewma = self.priors.mu_pop[self._anat_idx].astype(np.float32).copy()
        self._voiced_steps: int = 0

    @property
    def output_dim(self) -> int:
        return len(self.priors.mu_pop) + len(self._anat_idx)  # 88 + 5 = 93-d

    def transform(self, feat_88: np.ndarray, is_voiced: bool = True) -> np.ndarray:
        x = np.asarray(feat_88, dtype=np.float32).reshape(-1)
        mu0 = self.priors.mu_pop
        sig0 = np.maximum(self.priors.sigma_pop, 1e-4)

        # Global codec-matched z-score for all 88 features (keeps jitter/shimmer/HNR global)
        z_global = np.clip((x - mu0) / sig0, -self.z_clip, self.z_clip)
        z_out = z_global.copy()

        # Prior-clamped causal EWMA for anatomical channels only
        x_anat = x[self._anat_idx]
        mu0_anat = mu0[self._anat_idx]
        sig0_anat = sig0[self._anat_idx]

        if is_voiced:
            self._voiced_steps += 1
            self._mu_ewma = (1.0 - self.alpha) * self._mu_ewma + self.alpha * x_anat

        w_shrink = min(1.0, self._voiced_steps / float(self.shrink_windows))
        eff_mu = w_shrink * self._mu_ewma + (1.0 - w_shrink) * mu0_anat
        eff_mu_clamped = np.clip(
            eff_mu,
            mu0_anat - self.max_drift_sigma * sig0_anat,
            mu0_anat + self.max_drift_sigma * sig0_anat,
        )
        z_bounded_anat = np.clip((x_anat - eff_mu_clamped) / sig0_anat, -self.z_clip, self.z_clip)
        z_out[self._anat_idx] = z_bounded_anat

        # Dual-stream concatenation: 88-d (bounded anat + global pathology) + 5-d (raw global anat) = 93-d
        z_global_anat = z_global[self._anat_idx]
        return np.concatenate([z_out, z_global_anat], axis=0).astype(np.float32)
