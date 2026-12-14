"""Training-time audio augmentation, so the heads stop keying on studio quirks of acted corpora.

Each clip gets one random chain (seeded by its id, so re-runs give the same audio):

- speed perturbation 0.9-1.1x (p 0.5; shifts pitch and tempo together, the usual Kaldi recipe)
- synthetic room reverb, RT60 0.2-0.7 s (p 0.5)
- additive noise at 5-20 dB SNR (p 0.8): pink noise or babble of 3-5 LibriSpeech dev-clean talkers
- telephone band (p 0.3, ``air.emote.benchmark.telephone``)
- gain -6..+6 dB

Augmented copies go to training rows only; calibration and every test stay as recorded.

    python -m air.emote.augment --out data/interim/emote_aug --meld-frac 0.3
"""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

SR = 16_000


def _pink(n: int, rng: np.random.Generator) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1 / SR)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.sqrt(np.maximum(f, 20.0))
    x = np.fft.irfft(spec, n)
    return x / (np.std(x) + 1e-9)


def _rir(rng: np.random.Generator) -> np.ndarray:
    rt60 = rng.uniform(0.2, 0.7)
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    h = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)  # -60 dB at rt60
    h[: int(0.003 * SR)] = 0.0
    h[0] = 1.0
    return h / np.sqrt((h**2).sum())


class Augmenter:
    def __init__(self, babble_paths: list[str]):
        self.babble_paths = babble_paths
        self._cache: dict[str, np.ndarray] = {}

    def _talker(self, rng: np.random.Generator, n: int) -> np.ndarray:
        from air.emote.extract import load_audio

        p = self.babble_paths[rng.integers(len(self.babble_paths))]
        if p not in self._cache:
            if len(self._cache) > 300:
                self._cache.pop(next(iter(self._cache)))
            self._cache[p] = load_audio(p)
        x = self._cache[p]
        if len(x) < n:
            x = np.tile(x, n // max(1, len(x)) + 1)
        s = rng.integers(0, len(x) - n + 1)
        y = x[s : s + n]
        return y / (np.std(y) + 1e-9)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        from scipy.signal import fftconvolve, resample

        from air.emote.benchmark import telephone

        # seeded by the audio itself: eGeMAPS and wav2vec2 extraction see the same augmented copy
        rng = np.random.default_rng(zlib.crc32(np.ascontiguousarray(x).tobytes()))
        x = x.astype(np.float64)
        rms = np.sqrt(np.mean(x**2)) + 1e-9
        if rng.random() < 0.5:
            x = resample(x, max(1, int(round(len(x) / rng.uniform(0.9, 1.1)))))
        if rng.random() < 0.5:
            x = fftconvolve(x, _rir(rng))[: len(x)]
            x *= rms / (np.sqrt(np.mean(x**2)) + 1e-9)
        if rng.random() < 0.8:
            n = len(x)
            if rng.random() < 0.5 and self.babble_paths:
                noise = sum(self._talker(rng, n) for _ in range(rng.integers(3, 6)))
                noise = noise / (np.std(noise) + 1e-9)
            else:
                noise = _pink(n, rng)
            snr = rng.uniform(5, 20)
            x = x + noise * rms / (10 ** (snr / 20))
        if rng.random() < 0.3:
            x = telephone(x.astype(np.float32)).astype(np.float64)[: len(x)]
        x *= 10 ** (rng.uniform(-6, 6) / 20)
        peak = np.max(np.abs(x)) + 1e-9
        if peak > 0.99:
            x *= 0.99 / peak
        return x.astype(np.float32)


def table(crema_root: Path, meld_root: Path, meld_frac: float, seed: int = 0) -> pd.DataFrame:
    """CREMA-D train + calibration actors (never test or locked actors) and a random share of MELD train."""
    from air import holdout
    from air.emote.labels import load_crema, load_meld, speaker_split

    crema = load_crema(crema_root)
    split = speaker_split(crema.speaker, seed=0)
    ok = (split.train | split.calib) & ~crema.speaker.isin(holdout.speakers()).to_numpy()
    crema = crema[ok]
    meld = load_meld(meld_root, "train")
    meld = meld.sample(frac=meld_frac, random_state=seed) if meld_frac < 1 else meld
    return pd.concat([crema, meld], ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    from air.emote.benchmark import clean, extract

    ap = argparse.ArgumentParser()
    ap.add_argument("--crema", type=Path, default=Path("data/raw/crema-d"))
    ap.add_argument("--meld", type=Path, default=Path("data/raw/meld"))
    ap.add_argument("--babble", type=Path, default=Path("data/raw/librispeech/LibriSpeech/dev-clean"))
    ap.add_argument("--meld-frac", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=Path("data/interim/emote_aug"))
    a = ap.parse_args(argv)
    t = table(a.crema, a.meld, a.meld_frac)
    aug = Augmenter(sorted(str(p) for p in a.babble.rglob("*.flac")))
    # the augmented copy keeps the clip id (train.py suffixes it) so labels join as usual
    for name in ("crema", "meld"):
        d = t[t.speaker.str.startswith(f"{name}_")]
        extract({name: d}, a.out, lambda x: aug(clean(x)))


if __name__ == "__main__":
    main()
