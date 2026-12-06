"""openSMILE eGeMAPSv02 (88-d) acoustic feature extractor wrapper for EQlizer v3.1."""
from __future__ import annotations

import numpy as np
import opensmile

from runtime.audio_dsp import SR_8K


class OpenSmileEGemapsExtractor:
    """Extracts 88 eGeMAPSv02 functionals from a 2.5 s 8 kHz float32 window."""

    def __init__(self, sample_rate: int = SR_8K) -> None:
        self.sample_rate = sample_rate
        self._smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )

    @property
    def feature_names(self) -> list[str]:
        return list(self._smile.feature_names)

    def extract(self, win_8k: np.ndarray) -> np.ndarray:
        x = np.asarray(win_8k, dtype=np.float32).reshape(-1)
        df = self._smile.process_signal(x, self.sample_rate)
        vec = df.to_numpy(dtype=np.float32).reshape(-1)
        return vec
