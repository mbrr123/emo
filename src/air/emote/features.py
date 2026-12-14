"""Which features the heads see, built the same way in training and live.

Live, the front end puts eGeMAPS window statistics in ``Observation.features`` (``<LLD>__<stat>``)
and their z-scores against the caller's own baseline as ``<LLD>__<stat>__bz``. Offline, CREMA-D
clips have no call baseline, so ``offline_baseline_z`` builds the same z-scores from the speaker's
other neutral clips: a stand-in for "the first calm seconds of the call", using the same robust
median / MAD formula, scale floor and clip as ``air.audio.baseline``.

Window-level timing features (voiced ratio, pauses, silence run, response latency, SNR) are not in
the heads: on single acted clips they measure the padding, not the speaker. Silence and latency
reach the controller and the confidence score instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from air.audio.config import BaselineConfig

STATS = ("mean", "std", "p20", "p50", "p80")
EXTRA = ("speech_rate", "voicing_fraction")
W2V2_DIMS = ("w2v2_arousal", "w2v2_dominance", "w2v2_valence")


def egemaps_columns(available: list[str]) -> list[str]:
    """Window statistics present in a training table (column order is the model's input order)."""
    cols = [c for c in available if c.count("__") == 1 and c.rsplit("__", 1)[1] in STATS]
    return sorted(cols) + [c for c in EXTRA if c in available]


def _has_live_bz(col: str) -> bool:
    # air.audio.frontend z-scores every window statistic and speech_rate, nothing else
    return "__" in col or col == "speech_rate"


def bz_columns(egemaps_cols: list[str]) -> list[str]:
    """Names of the baseline z-score columns that the live front end also produces."""
    return [f"{c}__bz" for c in egemaps_cols if _has_live_bz(c)]


def offline_baseline_z(df: pd.DataFrame, cols: list[str], speaker: str = "speaker",
                       reference: pd.Series | None = None) -> pd.DataFrame:
    """Robust z of each clip against the same speaker's *other* reference (neutral) clips."""
    cfg = BaselineConfig()
    floor, zclip = cfg.feature_scale_floor, cfg.z_clip
    ref = reference if reference is not None else pd.Series(True, index=df.index)
    cols = [c for c in cols if _has_live_bz(c)]
    out = np.full((len(df), len(cols)), np.nan)
    X = df[cols].to_numpy(dtype=float)
    pos = {ix: i for i, ix in enumerate(df.index)}
    for _, g in df.groupby(speaker):
        rows = np.array([pos[ix] for ix in g.index])
        ref_rows = rows[ref.loc[g.index].to_numpy()]
        for r in rows:
            others = ref_rows[ref_rows != r]  # a clip never normalises itself
            if others.size < 3:
                continue
            m = X[others]
            with np.errstate(all="ignore"):
                med = np.nanmedian(m, axis=0)
                mad = np.nanmedian(np.abs(m - med), axis=0) * 1.4826
            scale = np.maximum(np.nan_to_num(mad, nan=1.0), floor)
            out[r] = np.clip((X[r] - med) / scale, -zclip, zclip)
    return pd.DataFrame(out, index=df.index, columns=bz_columns(cols))


def reference_delta(X: np.ndarray, speakers: np.ndarray, reference: np.ndarray,
                    min_ref: int = 3) -> np.ndarray:
    """Each row minus the median of the same speaker's *other* reference rows (NaN if too few).

    Used for the wav2vec2 outputs (A/D/V and the embedding). A difference rather than a z-score: a
    few calm seconds give a usable centre but too noisy a spread. Live, ``EmoteTracker`` keeps the
    same median over the ticks the front end accepted into its baseline.
    """
    X = np.asarray(X, dtype=float)
    out = np.full_like(X, np.nan)
    for s in np.unique(speakers):
        rows = np.flatnonzero(speakers == s)
        ref_rows = rows[reference[rows]]
        for r in rows:
            others = ref_rows[ref_rows != r]  # a clip never normalises itself
            if others.size >= min_ref:
                out[r] = X[r] - np.nanmedian(X[others], axis=0)
    return out


def observation_vector(features: dict[str, float], cols: list[str]) -> np.ndarray:
    """Live: the same columns (plus their ``__bz``) from an ``Observation.features`` dict."""
    return np.array([features.get(c, np.nan) for c in cols], dtype=float)
