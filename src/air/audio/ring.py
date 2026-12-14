"""Single-producer / single-consumer ring buffer of 16 kHz mono float32 samples.

Both input paths (file replay and microphone) write here; the front end reads whatever arrived
since its last read. Positions are absolute sample counts since the call started, so the reader
always knows the call clock (``position / sample_rate``) and can detect overruns.
"""

from __future__ import annotations

import threading

import numpy as np


class Overrun(RuntimeError):
    """The reader fell more than the buffer length behind the writer."""


class RingBuffer:
    """Thread-safe float32 ring buffer shared by the file replayer and the microphone callback."""
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._buf = np.zeros(capacity, dtype=np.float32)
        self._cap = capacity
        self._written = 0  # absolute samples ever written
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._closed = False

    @property
    def capacity(self) -> int:
        return self._cap

    @property
    def written(self) -> int:
        with self._lock:
            return self._written

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def write(self, samples: np.ndarray) -> None:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size > self._cap:  # only the newest capacity samples can survive anyway
            with self._lock:
                self._written += x.size - self._cap
            x = x[-self._cap :]
        with self._cond:
            start = self._written % self._cap
            first = min(x.size, self._cap - start)
            self._buf[start : start + first] = x[:first]
            self._buf[: x.size - first] = x[first:]
            self._written += x.size
            self._cond.notify_all()

    def close(self) -> None:
        """Mark end of stream (file finished, mic stopped). Wakes any waiting reader."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def read(self, start: int, end: int) -> np.ndarray:
        """Samples in absolute range [start, end). Raises Overrun if they were overwritten."""
        with self._lock:
            if end > self._written:
                raise ValueError(f"end {end} is past written {self._written}")
            if start < self._written - self._cap:
                raise Overrun(f"samples from {start} were overwritten (written={self._written})")
            n = end - start
            out = np.empty(n, dtype=np.float32)
            s = start % self._cap
            first = min(n, self._cap - s)
            out[:first] = self._buf[s : s + first]
            out[first:] = self._buf[: n - first]
            return out

    def wait_for(self, position: int, timeout: float | None = None) -> bool:
        """Block until ``position`` samples have been written or the stream closed.

        Returns True if the samples are available, False on timeout or close before reaching it.
        """
        with self._cond:
            ok = self._cond.wait_for(lambda: self._written >= position or self._closed, timeout)
            return ok and self._written >= position
