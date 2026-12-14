"""Half-duplex gate: the borrower channel is ignored while the assistant speaks, and for a hold-off after.

With a live mic and TTS on speakers, the assistant's voice and its room echo reach the borrower
channel. The VAD would call it borrower speech, so it would pollute the features, the personal
baseline and EMOTE. The gate replaces those samples before the front end sees them.

Muted samples become very low-level comfort noise (default RMS 1e-4, about -80 dBFS), not zeros.
Zeros would trip the front end's digital-silence dropout check (``audio_reliability`` 0, and after
10 s a fail-safe handoff), and skipping the hop entirely would starve the safety controller of
updates (stale after 2.5 s, fail-safe handoff). Comfort noise reads as an ordinary pause: the VAD says
silence, the baseline is frozen, EMOTE holds its last estimate and lets confidence decay.

Times are sample positions in the call (``pos / sample_rate`` = call seconds), so the same gate works
for file replay (a schedule of agent turns) and live mic (``agent_start()`` / ``agent_end()`` called by
the assistant when TTS starts and stops).

Trade-offs, stated: a borrower who barges in while the assistant talks is not heard until the
hold-off ends, and ``response_latency_s`` can never be shorter than the hold-off plus the VAD's minimum
speech length.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np


class HalfDuplexGate:
    """Replaces mic audio with comfort noise while the assistant speaks (plus a short hold-off).

    The VAD hears a pause, so the baseline stays frozen and EMOTE holds its last estimate.
    """
    def __init__(
        self,
        sample_rate: int = 16_000,
        holdoff_s: float = 0.3,
        comfort_rms: float = 1e-4,
        position: Callable[[], int] | None = None,
        seed: int = 0,
        enabled: bool = True,
    ) -> None:
        """``position`` returns the current capture position in samples (live mode: the mic ring's
        ``written``). It is used when ``agent_start`` / ``agent_end`` are called without a position."""
        self.sr = sample_rate
        self.holdoff = int(round(holdoff_s * sample_rate))
        self.comfort_rms = comfort_rms
        self.position = position
        self.enabled = enabled
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()
        self._turns: list[list[int | None]] = []  # [start, end or None while speaking]
        self._ends_pending: list[int] = []  # agent turn ends not yet delivered to the front end

    # ------------------------------------------------------------------ hooks
    def _pos(self, pos: int | None) -> int:
        if pos is not None:
            return int(pos)
        if self.position is None:
            raise ValueError("no position given and the gate has no position source")
        return int(self.position())

    def agent_start(self, pos: int | None = None) -> None:
        """TTS started playing (sample position, default: now)."""
        with self._lock:
            p = self._pos(pos)
            if self._turns and self._turns[-1][1] is None:
                return  # already speaking
            self._turns.append([p, None])

    def agent_end(self, pos: int | None = None) -> None:
        """TTS finished. Input stays muted for ``holdoff_s`` more; the front end is told the turn ended."""
        with self._lock:
            p = self._pos(pos)
            if not self._turns or self._turns[-1][1] is not None:
                self._turns.append([p, p])  # end without a start: treat as a zero-length turn
            else:
                self._turns[-1][1] = max(p, int(self._turns[-1][0]))
            self._ends_pending.append(p)

    def add_turn(self, start_s: float, end_s: float) -> None:
        """File replay: an agent turn known in advance (call seconds)."""
        a, b = int(round(start_s * self.sr)), int(round(end_s * self.sr))
        if b < a:
            raise ValueError(f"agent turn ends before it starts: {start_s} > {end_s}")
        with self._lock:
            self._turns.append([a, b])
            self._turns.sort(key=lambda x: x[0])
            self._ends_pending.append(b)
            self._ends_pending.sort()

    @property
    def agent_speaking(self) -> bool:
        with self._lock:
            return bool(self._turns) and self._turns[-1][1] is None

    # ------------------------------------------------------------------ per hop
    def mute_mask(self, start: int, n: int) -> np.ndarray:
        m = np.zeros(n, dtype=bool)
        if not self.enabled:
            return m
        with self._lock:
            for a, b in self._turns:
                hi = start + n if b is None else int(b) + self.holdoff
                lo, hi = max(int(a), start), min(hi, start + n)
                if lo < hi:
                    m[lo - start : hi - start] = True
        return m

    def turn_ends_before(self, pos: int) -> list[float]:
        """Agent turn ends (call seconds) at or before ``pos``; each is returned once."""
        with self._lock:
            due = [p for p in self._ends_pending if p <= pos]
            self._ends_pending = [p for p in self._ends_pending if p > pos]
        return [p / self.sr for p in due]

    def apply(self, hop: np.ndarray, start: int) -> tuple[np.ndarray, float]:
        """Return the hop with muted samples replaced by comfort noise, and the muted fraction."""
        m = self.mute_mask(start, len(hop))
        if not m.any():
            return hop, 0.0
        out = np.array(hop, dtype=np.float32, copy=True)
        out[m] = (self._rng.standard_normal(int(m.sum())) * self.comfort_rms).astype(np.float32)
        return out, float(m.mean())


def load_turns(path: str | Path) -> list[tuple[float, float]]:
    """Agent turns from a CSV with ``start,end`` columns in call seconds (header optional)."""
    rows: list[tuple[float, float]] = []
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    for line in lines:
        parts = [p.strip() for p in line.strip().split(",")]
        if len(parts) < 2 or not parts[0]:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue  # header
    return rows
