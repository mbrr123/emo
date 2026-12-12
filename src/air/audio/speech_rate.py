"""Transcript-free speech rate by syllable-nuclei detection (de Jong & Wempe, 2009).

Peaks in the intensity contour that (1) sit in VAD speech, (2) are loud enough relative to the
window, (3) are separated from the previous nucleus by an intensity dip of at least ``min_dip_db``
and (4) are voiced, count as syllable nuclei. Rate = nuclei / seconds of speech in the window,
i.e. articulation rate, so pauses do not drag it down (pauses are tracked separately).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from air.audio.config import SpeechRateConfig


def count_nuclei(
    intensity_db: np.ndarray,
    speech: np.ndarray,
    voiced: np.ndarray,
    cfg: SpeechRateConfig,
    frame_s: float = 0.01,
) -> int:
    """Count syllable nuclei: intensity peaks in speech, next to voicing, separated by a dip (de Jong & Wempe 2009)."""
    n = min(len(intensity_db), len(speech), len(voiced))
    if n < 5 or not speech[:n].any():
        return 0
    x = np.convolve(intensity_db[:n], np.ones(3) / 3, mode="same")  # light smoothing
    sp, vo = speech[:n], voiced[:n]
    floor = max(np.median(x[sp]) + cfg.peak_above_median_db, np.percentile(x[sp], 99) - 25.0)
    peaks, _ = find_peaks(x, distance=max(1, int(cfg.min_peak_gap_s / frame_s)))
    count, prev = 0, None
    for p in peaks:
        if not sp[p] or x[p] < floor:
            continue
        lo, hi = max(0, p - 2), min(n, p + 3)
        if not vo[lo:hi].any():
            continue
        if prev is not None and x[p] - x[prev:p].min() < cfg.min_dip_db:
            if x[p] > x[prev]:
                prev = p  # same syllable, keep the higher peak as reference
            continue
        count += 1
        prev = p
    return count


def speech_rate(
    intensity_db: np.ndarray,
    speech: np.ndarray,
    voiced: np.ndarray,
    cfg: SpeechRateConfig,
    frame_s: float = 0.01,
    min_speech_s: float = 0.5,
) -> float | None:
    """Syllable nuclei per second of detected speech, or None if there is too little speech."""
    speech_s = float(np.sum(speech)) * frame_s
    if speech_s < min_speech_s:
        return None
    return count_nuclei(intensity_db, speech, voiced, cfg, frame_s) / speech_s
