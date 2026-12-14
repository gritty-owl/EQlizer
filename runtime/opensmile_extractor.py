"""openSMILE eGeMAPSv02 (88-d) acoustic feature extractor wrapper for EQlizer v7.0."""
from __future__ import annotations

import threading

import numpy as np
import opensmile

from runtime.audio_dsp import SR_8K


class OpenSmileEGemapsExtractor:
    """Thread-safe extractor yielding 88 eGeMAPSv02 functionals from a 2.5 s 8 kHz window."""

    def __init__(self, sample_rate: int = SR_8K) -> None:
        self.sample_rate = sample_rate
        self._local = threading.local()

    def _get_smile(self) -> opensmile.Smile:
        smile = getattr(self._local, "smile", None)
        if smile is None:
            smile = opensmile.Smile(
                feature_set=opensmile.FeatureSet.eGeMAPSv02,
                feature_level=opensmile.FeatureLevel.Functionals,
            )
            self._local.smile = smile
        return smile

    @property
    def feature_names(self) -> list[str]:
        return list(self._get_smile().feature_names)

    def extract(self, win_8k: np.ndarray) -> np.ndarray:
        x = np.asarray(win_8k, dtype=np.float32)
        if x.ndim == 2:
            x = x[:, 0]
        x = x.reshape(-1)
        if len(x) == 0:
            return np.zeros(88, dtype=np.float32)
        x = np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -0.9999, 0.9999)
        df = self._get_smile().process_signal(x, self.sample_rate)
        vec = df.to_numpy(dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(vec)):
            vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        return vec
