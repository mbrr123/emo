"""eGeMAPSv02 low-level descriptors, computed incrementally, and their 5 s window statistics.

openSMILE's functionals are not used: they cannot be restricted to VAD speech frames and would
recompute the whole window every second. Instead each 1 s hop is run through openSMILE with a
short left context, the hop's 10 ms LLD frames are kept, and we aggregate the trailing window
ourselves (mean, std, 20th/50th/80th percentile) over speech frames. ``*_sma3nz`` descriptors
(F0, jitter, shimmer, HNR, formants...) only use voiced speech frames (F0 > 0).
"""

from __future__ import annotations

from collections import deque

import numpy as np

LLD_HOP_S = 0.01
F0_COL = "F0semitoneFrom27.5Hz_sma3nz"
LOUD_COL = "Loudness_sma3"
STATS = ("mean", "std", "p20", "p50", "p80")
MIN_FRAMES = 10  # 100 ms of frames before a statistic is reported


class LldExtractor:
    """Runs openSMILE eGeMAPSv02 LLDs on each hop and keeps the last ``keep_s`` of frames."""

    def __init__(self, sample_rate: int = 16_000, context_s: float = 0.5, keep_s: float = 5.0):
        import opensmile

        self.sr = sample_rate
        self._smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
        )
        self.columns: list[str] = list(self._smile.feature_names)
        self.context = int(context_s * sample_rate)
        self.keep_frames = int(round(keep_s / LLD_HOP_S))
        self._tail = np.zeros(0, dtype=np.float32)  # last ``context`` samples of the stream
        self._pos = 0  # absolute samples consumed
        self._times: deque[float] = deque(maxlen=self.keep_frames)
        self._rows: deque[np.ndarray] = deque(maxlen=self.keep_frames)

    def reset(self) -> None:
        self._tail = np.zeros(0, dtype=np.float32)
        self._pos = 0
        self._times.clear()
        self._rows.clear()

    def push(self, hop: np.ndarray) -> None:
        hop = np.asarray(hop, dtype=np.float32)
        x = np.concatenate([self._tail, hop])
        x_start = self._pos - len(self._tail)  # absolute sample index of x[0]
        hop_start_s = self._pos / self.sr
        if len(x) >= int(0.06 * self.sr):  # openSMILE needs at least one 60 ms F0 frame
            df = self._smile.process_signal(x, self.sr)
            starts = df.index.get_level_values("start").total_seconds().to_numpy()
            abs_t = x_start / self.sr + starts
            keep = abs_t >= hop_start_s - 1e-9
            vals = df.to_numpy(dtype=np.float64)[keep]
            for t, row in zip(abs_t[keep], vals, strict=True):
                self._times.append(float(t))
                self._rows.append(row)
        self._pos += len(hop)
        self._tail = x[-self.context :] if self.context else np.zeros(0, dtype=np.float32)

    def window(self, start_s: float) -> tuple[np.ndarray, np.ndarray]:
        """(times, frames[n, n_lld]) for frames that start at or after ``start_s``."""
        if not self._times:
            return np.zeros(0), np.zeros((0, len(self.columns)))
        t = np.fromiter(self._times, float)
        m = np.stack(self._rows)
        sel = t >= start_s - 1e-9
        return t[sel], m[sel]


def _stats(v: np.ndarray, prefix: str, out: dict[str, float]) -> None:
    if v.size < MIN_FRAMES:
        return
    p20, p50, p80 = np.percentile(v, [20, 50, 80])
    out[f"{prefix}__mean"] = float(v.mean())
    out[f"{prefix}__std"] = float(v.std())
    out[f"{prefix}__p20"] = float(p20)
    out[f"{prefix}__p50"] = float(p50)
    out[f"{prefix}__p80"] = float(p80)


def aggregate(columns: list[str], frames: np.ndarray, speech: np.ndarray) -> dict[str, float]:
    """Window statistics of every LLD over speech (and, for *nz LLDs, voiced) frames."""
    out: dict[str, float] = {}
    if frames.size == 0:
        return out
    f0 = frames[:, columns.index(F0_COL)]
    voiced = speech & (f0 > 0)
    for j, name in enumerate(columns):
        mask = voiced if name.endswith("nz") else speech
        _stats(frames[mask, j], name, out)
    return out


def semitone_to_hz(st: float) -> float:
    """Convert openSMILE's F0 in semitones above 27.5 Hz back to Hz."""
    return 27.5 * 2 ** (st / 12.0)


def frame_intensity_db(x: np.ndarray, sr: int = 16_000, win_s: float = 0.025,
                       hop_s: float = LLD_HOP_S) -> np.ndarray:
    """Short-time intensity (dB re full scale) on the same 10 ms grid as the LLDs."""
    win, hop = int(win_s * sr), int(hop_s * sr)
    if len(x) < win:
        return np.zeros(0)
    frames = np.lib.stride_tricks.sliding_window_view(x.astype(np.float64), win)[::hop]
    return 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
