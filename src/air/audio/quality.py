"""Audio quality flags and the 0..1 ``audio_reliability`` score.

Reliability judges the *signal*, not whether the borrower is talking: a quiet pause is not bad
audio (silence is reported through ``is_speech`` / ``silence_run_s``). It drops for low SNR,
clipping, a high background-noise floor (which also catches a noisy line on which the VAD finds
no speech at all), an unstable pitch track and, to zero, for a digital-silence dropout.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from air.audio.config import QualityConfig
from air.contracts import QualityFlags


@dataclass
class QualityResult:
    """Quality flags for one window plus the combined 0..1 audio reliability."""
    flags: QualityFlags
    reliability: float
    dropout: bool
    noise_floor_db: float | None = None


def _lin(x: float, bad: float, good: float) -> float:
    return float(np.clip((x - bad) / (good - bad), 0.0, 1.0))


def snr_db(intensity_db: np.ndarray, speech: np.ndarray) -> float | None:
    """Mean speech-frame power over noise power, in dB. Noise = median non-speech frame (robust to
    speech onsets the VAD has not confirmed yet), or the 10th percentile frame when there are too
    few non-speech frames."""
    n = min(len(intensity_db), len(speech))
    if n == 0:
        return None
    p = 10 ** (intensity_db[:n] / 10)
    sp = speech[:n]
    if sp.sum() < 10:
        return None
    noise = np.median(p[~sp]) if (~sp).sum() >= 20 else np.percentile(p, 10)
    return float(10 * np.log10(p[sp].mean() / max(noise, 1e-12)))


def f0_confidence(f0_st: np.ndarray, speech: np.ndarray) -> float | None:
    """Pitch-tracker trust on speech frames: voicing share (normalised to 50 %, typical for
    speech) times the share of voiced-to-voiced steps without an octave-style jump (> 1.5 st)."""
    f = f0_st[speech]
    if f.size < 10:
        return None
    v = f > 0
    voicing = min(1.0, v.mean() / 0.5)
    pairs = v[1:] & v[:-1]
    if pairs.sum() == 0:
        return 0.0
    steps = np.abs(np.diff(f))[pairs]
    continuity = float(np.mean(steps < 1.5))
    return float(voicing * continuity)


def assess(
    window: np.ndarray,
    last_hop: np.ndarray,
    intensity_db: np.ndarray,
    speech_frames: np.ndarray,
    f0_st: np.ndarray,
    voiced_ratio: float,
    cfg: QualityConfig,
) -> QualityResult:
    """Score the window's audio quality; a pause is not bad audio, a dead stream is reliability 0."""
    clip = float(np.mean(np.abs(window) >= cfg.clip_level)) if window.size else 0.0
    hop_rms = float(np.sqrt(np.mean(last_hop.astype(np.float64) ** 2))) if last_hop.size else 0.0
    dropout = hop_rms < cfg.digital_silence_rms
    snr = snr_db(intensity_db, speech_frames)
    f0c = f0_confidence(f0_st, speech_frames)
    floor = float(np.percentile(intensity_db, 10)) if len(intensity_db) else None
    flags = QualityFlags(
        voiced_ratio=float(np.clip(voiced_ratio, 0, 1)),
        clipping_fraction=float(np.clip(clip, 0, 1)),
        snr_db=snr,
        f0_confidence=f0c,
    )
    if dropout:
        return QualityResult(flags, 0.0, True, floor)
    r = 1.0 - _lin(clip, 0.0, cfg.clip_bad_fraction)
    if floor is not None:
        r *= _lin(-floor, -cfg.noise_floor_bad_db, -cfg.noise_floor_good_db)
    if snr is not None:
        r *= _lin(snr, cfg.snr_bad_db, cfg.snr_good_db)
    if f0c is not None:
        r *= 0.5 + 0.5 * f0c
    return QualityResult(flags, float(np.clip(r, 0, 1)), False, floor)
