"""Voice activity detection on 32 ms chunks (512 samples at 16 kHz).

``SileroVad`` is the default. ``EnergyVad`` tracks the noise floor and needs no torch; it is the
fallback if Silero cannot load and the deterministic choice for tests on synthetic audio (Silero,
correctly, stops calling a synthetic vowel "speech" after a second or two).

``SpeechSegmenter`` turns chunk probabilities into speech runs with hysteresis, a minimum speech
length and a hangover, and tracks the silence run and the borrower's response latency.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

from air.audio.config import VadConfig

CHUNK = 512  # samples at 16 kHz -> 32 ms, the size Silero expects


class _ChunkedVad:
    """Buffers arbitrary-length input into fixed chunks; subclasses score one chunk."""

    def __init__(self, sample_rate: int = 16_000):
        if sample_rate != 16_000:
            raise ValueError("VAD expects 16 kHz input")
        self.sr = sample_rate
        self._rem = np.zeros(0, dtype=np.float32)

    @property
    def chunk_s(self) -> float:
        return CHUNK / self.sr

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Return one speech probability per completed chunk."""
        x = np.concatenate([self._rem, np.asarray(samples, dtype=np.float32)])
        n = len(x) // CHUNK
        self._rem = x[n * CHUNK :]
        return np.array([self._score(x[i * CHUNK : (i + 1) * CHUNK]) for i in range(n)])

    def _score(self, chunk: np.ndarray) -> float:  # pragma: no cover - abstract
        raise NotImplementedError

    def reset(self) -> None:
        self._rem = np.zeros(0, dtype=np.float32)


class SileroVad(_ChunkedVad):
    """Silero VAD on 32 ms chunks (the default backend)."""
    def __init__(self, sample_rate: int = 16_000):
        super().__init__(sample_rate)
        import torch
        from silero_vad import load_silero_vad

        self._torch = torch
        self._model = load_silero_vad()

    def _score(self, chunk: np.ndarray) -> float:
        with self._torch.no_grad():
            return float(self._model(self._torch.from_numpy(chunk), self.sr))

    def reset(self) -> None:
        super().reset()
        self._model.reset_states()


class EnergyVad(_ChunkedVad):
    """Energy above a tracked noise floor, squashed to a pseudo-probability."""

    def __init__(self, sample_rate: int = 16_000, margin_db: float = 12.0):
        super().__init__(sample_rate)
        self.margin_db = margin_db
        self._hist: deque[float] = deque(maxlen=int(10 / (CHUNK / sample_rate)))  # ~10 s

    def _score(self, chunk: np.ndarray) -> float:
        db = 10 * np.log10(np.mean(chunk.astype(np.float64) ** 2) + 1e-12)
        self._hist.append(db)
        floor = np.percentile(self._hist, 10) if len(self._hist) >= 8 else min(self._hist)
        floor = min(floor, -50.0) if len(self._hist) < 8 else floor
        return float(1 / (1 + np.exp(-(db - floor - self.margin_db) / 2.0)))

    def reset(self) -> None:
        super().reset()
        self._hist.clear()


def make_vad(cfg: VadConfig, sample_rate: int = 16_000) -> _ChunkedVad:
    """Build the configured VAD; falls back to the energy VAD if torch or the Silero model is missing."""
    if cfg.backend == "energy":
        return EnergyVad(sample_rate, cfg.energy_margin_db)
    try:
        return SileroVad(sample_rate)
    except Exception:  # torch / model missing: degrade rather than die
        return EnergyVad(sample_rate, cfg.energy_margin_db)


@dataclass
class ChunkDecision:
    """VAD output for one chunk: start time, speech probability and the hysteresis decision."""
    t0: float  # chunk start, seconds since call start
    prob: float
    speech: bool


class SpeechSegmenter:
    """Hysteresis + min-speech + hangover over chunk probabilities. Keeps the last ``keep_s``."""

    def __init__(self, cfg: VadConfig, chunk_s: float, keep_s: float = 6.0):
        self.cfg = cfg
        self.chunk_s = chunk_s
        self.chunks: deque[ChunkDecision] = deque(maxlen=int(np.ceil(keep_s / chunk_s)) + 2)
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.chunks.clear()
            self._n = 0  # chunks seen
            self.in_speech = False
            self._cand = 0  # consecutive above-on chunks while not in speech
            self._quiet = 0  # consecutive below-off chunks while in speech
            self.last_speech_end: float | None = None  # confirmed end of the last speech run
            self.onsets: list[float] = []
            self._pending_agent_end: float | None = None
            self.last_response_latency: float | None = None

    # --- agent turn bookkeeping -------------------------------------------------------
    def mark_agent_turn_end(self, t: float) -> None:
        with self._lock:
            if self.in_speech:  # borrower already talking (barge-in / overlap)
                self.last_response_latency = 0.0
                self._pending_agent_end = None
            else:
                self._pending_agent_end = t

    def awaiting_response_s(self, now: float) -> float | None:
        with self._lock:
            return None if self._pending_agent_end is None else max(0.0, now - self._pending_agent_end)

    # --- streaming --------------------------------------------------------------------
    def push(self, probs: np.ndarray) -> None:
        c = self.cfg
        need_on = max(1, int(round(c.min_speech_s / self.chunk_s)))
        need_off = max(1, int(np.ceil(c.hangover_s / self.chunk_s)))
        with self._lock:
            for p in probs:
                t0 = self._n * self.chunk_s
                self._n += 1
                d = ChunkDecision(t0, float(p), False)
                self.chunks.append(d)
                if not self.in_speech:
                    self._cand = self._cand + 1 if p >= c.threshold_on else 0
                    if self._cand >= need_on:
                        self.in_speech = True
                        onset = t0 - (self._cand - 1) * self.chunk_s
                        for k in range(1, min(self._cand, len(self.chunks)) + 1):
                            self.chunks[-k].speech = True
                        self._on_onset(onset)
                        self._cand = 0
                        self._quiet = 0
                else:
                    d.speech = True  # provisional; undone if this turns out to be the run's end
                    self._quiet = self._quiet + 1 if p < c.threshold_off else 0
                    if self._quiet >= need_off:
                        self.in_speech = False
                        for k in range(1, min(self._quiet, len(self.chunks)) + 1):
                            self.chunks[-k].speech = False
                        self.last_speech_end = t0 - (self._quiet - 1) * self.chunk_s
                        self._quiet = 0

    def _on_onset(self, onset: float) -> None:
        self.onsets.append(onset)
        if len(self.onsets) > 64:
            del self.onsets[:-64]
        if self._pending_agent_end is not None and onset >= self._pending_agent_end - 1e-9:
            self.last_response_latency = onset - self._pending_agent_end
            self._pending_agent_end = None

    def silence_run_s(self, now: float) -> float:
        with self._lock:
            if self.in_speech:  # includes the hangover: a pause is not silence until confirmed
                return 0.0
            if self.last_speech_end is None:
                return now  # nobody has spoken yet this call
            return max(0.0, now - self.last_speech_end)

    def speech_mask(self, times: np.ndarray) -> np.ndarray:
        """Speech decision for arbitrary times (s since call start), via the chunk they fall in."""
        with self._lock:
            if not self.chunks:
                return np.zeros(len(times), dtype=bool)
            t_first = self.chunks[0].t0
            flags = np.array([c.speech for c in self.chunks], dtype=bool)
        idx = np.floor((np.asarray(times) - t_first) / self.chunk_s).astype(int)
        ok = (idx >= 0) & (idx < len(flags))
        out = np.zeros(len(idx), dtype=bool)
        out[ok] = flags[idx[ok]]
        return out
