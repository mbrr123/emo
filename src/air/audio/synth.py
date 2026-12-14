"""Synthetic voice-like audio for tests and demos. Not speech: no words, just a source-filter vowel.

A glottal pulse train with a controllable F0 contour, jitter and shimmer is passed through three
vowel formant resonators, then amplitude-modulated into "syllables" at a chosen rate with optional
pauses. It is good enough to exercise VAD, eGeMAPS, syllable-nuclei speech rate and the baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

SR = 16_000


@dataclass
class Segment:
    """One stretch of audio. ``speech=False`` gives (noisy) silence of ``dur`` seconds."""

    dur: float
    speech: bool = True
    f0: float = 140.0  # Hz, mean
    f0_slope: float = 0.0  # Hz per second
    syl_rate: float = 4.0  # syllables per second
    level: float = 0.25  # peak amplitude
    jitter: float = 0.005  # relative period perturbation (SD)
    shimmer: float = 0.04  # relative pulse amplitude perturbation (SD)
    formants: tuple[float, ...] = field(default=(700.0, 1220.0, 2600.0))


def _resonator(x: np.ndarray, freq: float, bw: float, sr: int) -> np.ndarray:
    r = np.exp(-np.pi * bw / sr)
    theta = 2 * np.pi * freq / sr
    a = [1.0, -2 * r * np.cos(theta), r * r]
    return signal.lfilter([1 - r], a, x)


def voiced(seg: Segment, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Synthesise one voiced segment (glottal pulse train through a simple vocal tract) for tests."""
    n = int(round(seg.dur * sr))
    src = np.zeros(n)
    t = 0.0
    while True:
        f0 = max(50.0, seg.f0 + seg.f0_slope * t)
        period = (1.0 / f0) * (1 + rng.normal(0, seg.jitter))
        t += period
        i = int(t * sr)
        if i >= n:
            break
        src[i] = 1.0 + rng.normal(0, seg.shimmer)
    # Rosenberg-ish glottal shaping and lip radiation
    src = signal.lfilter([1.0], [1.0, -0.97], src)
    src = np.diff(src, prepend=0.0)
    y = src
    for k, f in enumerate(seg.formants):
        y = _resonator(y, f, 80.0 + 40.0 * k, sr)
    # Syllable envelope: raised-cosine bumps at syl_rate with ~70 % duty
    tt = np.arange(n) / sr
    phase = (tt * seg.syl_rate) % 1.0
    env = np.where(phase < 0.7, np.clip(np.sin(np.pi * phase / 0.7), 0, 1) ** 1.5, 0.0)
    y = y * env
    peak = np.max(np.abs(y)) or 1.0
    return seg.level * y / peak


def synth(
    segments: list[Segment], noise_db: float = -60.0, seed: int = 0, sr: int = SR
) -> np.ndarray:
    """Concatenate segments and add white noise at ``noise_db`` dBFS RMS."""
    rng = np.random.default_rng(seed)
    parts = [
        voiced(s, rng, sr) if s.speech else np.zeros(int(round(s.dur * sr))) for s in segments
    ]
    y = np.concatenate(parts) if parts else np.zeros(0)
    y = y + rng.normal(0, 10 ** (noise_db / 20), size=y.shape)
    return y.astype(np.float32)
