"""A simulated borrower for rehearsing the voice agent without a person (and for tests).

``SimBorrower`` stands in for the microphone: it writes room noise into the call's ring buffer in real
time and, each time the agent has finished a line and paused, "answers" with the next recorded borrower
turn. While the agent talks it also leaks a quiet copy of the agent's voice into the mic, as laptop
speakers would, so the half-duplex gate is exercised too.

Borrower turns come from a recording plus its ``.labels.csv`` (one turn per labelled segment, merged
when consecutive segments share a state), e.g. the stitched CREMA-D tuning calls in
``runner/sample``. Never use the locked demo calls (``demo_calls/``) here.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

SR = 16_000


def turns_from_labels(audio: np.ndarray, labels: list[tuple[float, float, str]], sr: int = SR,
                      merge: bool = True) -> list[tuple[str, np.ndarray]]:
    """Cut a recording into borrower turns (state, samples) at its label boundaries."""
    segs: list[list] = []
    for a, b, st in labels:
        if merge and segs and segs[-1][2] == st and abs(segs[-1][1] - a) < 0.05:
            segs[-1][1] = b
        else:
            segs.append([a, b, st])
    return [(st, audio[int(a * sr): int(b * sr)].astype(np.float32)) for a, b, st in segs if b - a > 0.5]


def load_turns(wav: str | Path, labels: str | Path | None = None) -> list[tuple[str, np.ndarray]]:
    from air.audio.sources import load_audio
    from air.pipeline.run import load_labels

    wav = Path(wav)
    x = load_audio(wav, SR)
    lab = load_labels(labels or wav.with_suffix(".labels.csv"))
    return turns_from_labels(x, lab)


class SimBorrower:
    """Mic replacement: room noise, agent echo, and recorded borrower turns after each agent line."""

    def __init__(self, ring, agent, turns: list[tuple[str, np.ndarray]], gap_s: float = 0.8,  # noqa: ANN001
                 noise_rms: float = 3e-4, echo_gain: float = 0.25, tail_s: float = 15.0, block_s: float = 0.05,
                 seed: int = 0) -> None:
        self.ring, self.agent, self.turns = ring, agent, list(turns)
        self.gap_s, self.noise_rms, self.echo_gain, self.tail_s = gap_s, noise_rms, echo_gain, tail_s
        self.block = int(block_s * SR)
        self.rng = np.random.default_rng(seed)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.log: list[tuple[float, str, float]] = []  # (call s, state, seconds) per borrower turn

    def start(self) -> SimBorrower:
        self._thread = threading.Thread(target=self._run, name="sim-borrower", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.ring.close()

    def _noise(self, n: int) -> np.ndarray:
        return (self.rng.standard_normal(n) * self.noise_rms).astype(np.float32)

    def _run(self) -> None:
        t0 = time.monotonic()
        written = 0
        cur: np.ndarray | None = None
        cur_i = 0
        quiet_since: float | None = None
        done_at: float | None = None
        echo_pos = 0
        last_turn = -1
        while not self._stop.is_set():
            due = t0 + written / SR
            d = due - time.monotonic()
            if d > 0:
                time.sleep(d)
            n = self.block
            out = self._noise(n)
            speaking = self.agent.state == "speaking"
            clip = getattr(self.agent, "clip16", None)
            if speaking and clip is not None:
                if self.agent.turn != last_turn:
                    last_turn, echo_pos = self.agent.turn, 0
                seg = clip[echo_pos: echo_pos + n]
                out[: len(seg)] += self.echo_gain * seg
                echo_pos += n
            if cur is not None:
                seg = cur[cur_i: cur_i + n]
                out[: len(seg)] += seg
                cur_i += n
                if cur_i >= len(cur):
                    cur = None
            elif not speaking and self.agent.turn > 0 and self.agent.state == "listening":
                now = written / SR
                quiet_since = now if quiet_since is None else quiet_since
                if now - quiet_since >= self.gap_s and self.turns:
                    st, cur = self.turns.pop(0)
                    cur_i = 0
                    self.log.append((round(now, 2), st, round(len(cur) / SR, 2)))
            if speaking or cur is not None:
                quiet_since = None
            if cur is None and (not self.turns or self.agent.state in ("handed_off", "ended")):
                done_at = done_at if done_at is not None else written / SR
                if written / SR - done_at >= self.tail_s:
                    break
            self.ring.write(out)
            written += n
        self.ring.close()
