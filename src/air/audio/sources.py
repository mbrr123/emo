"""Audio inputs. Both write 16 kHz mono float32 into a RingBuffer.

FileSource replays a recording at real time (or as fast as possible for evaluation), so the demo
and live microphone exercise exactly the same downstream code path.
"""

from __future__ import annotations

import threading
import time
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from air.audio.ring import RingBuffer


def to_mono_16k(x: np.ndarray, sr: int, target_sr: int = 16_000) -> np.ndarray:
    """Down-mix to mono and resample with a polyphase filter."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != target_sr:
        g = gcd(int(sr), int(target_sr))
        x = resample_poly(x, target_sr // g, int(sr) // g).astype(np.float32)
    return x


def load_audio(path: str | Path, target_sr: int = 16_000) -> np.ndarray:
    """Read any soundfile-supported file and return 16 kHz mono float32."""
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return to_mono_16k(x, sr, target_sr)


class FileSource:
    """Feed a file (or array) into a ring buffer in blocks, paced at real time by default."""

    def __init__(
        self,
        ring: RingBuffer,
        audio: str | Path | np.ndarray,
        sample_rate: int = 16_000,
        realtime: bool = True,
        block_s: float = 0.1,
        speed: float = 1.0,
    ):
        self.ring = ring
        self.sr = sample_rate
        self.audio = audio if isinstance(audio, np.ndarray) else load_audio(audio, sample_rate)
        self.realtime = realtime
        self.block = max(1, int(block_s * sample_rate))
        self.speed = speed
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sr

    def run(self) -> None:
        """Write the whole file, then close the ring. Blocking."""
        t0 = time.monotonic()
        for i in range(0, len(self.audio), self.block):
            if self._stop.is_set():
                break
            if self.realtime:
                due = t0 + (i / self.sr) / self.speed
                delay = due - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            self.ring.write(self.audio[i : i + self.block])
        self.ring.close()

    def start(self) -> FileSource:
        self._thread = threading.Thread(target=self.run, name="file-source", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)


class MicSource:
    """Live microphone via sounddevice. Opens at 16 kHz, or at the device rate and resamples."""

    def __init__(self, ring: RingBuffer, sample_rate: int = 16_000, device: int | str | None = None,
                 block_s: float = 0.05):
        self.ring = ring
        self.sr = sample_rate
        self.device = device
        self.block_s = block_s
        self._stream = None
        self.status_errors = 0  # PortAudio over/underflow count; feeds the quality monitor
        self.device_sr = sample_rate

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            self.status_errors += 1
        x = indata[:, 0] if indata.ndim == 2 else indata
        if self.device_sr != self.sr:
            x = to_mono_16k(x, self.device_sr, self.sr)
        self.ring.write(x)

    def start(self) -> MicSource:
        import sounddevice as sd

        try:
            self._open(sd, self.sr)
        except Exception:  # device cannot do 16 kHz natively: capture at its rate and resample
            info = sd.query_devices(self.device, "input")
            self._open(sd, int(info["default_samplerate"]))
        return self

    def _open(self, sd, rate: int) -> None:  # noqa: ANN001
        self.device_sr = rate
        self._stream = sd.InputStream(
            samplerate=rate, channels=1, dtype="float32", device=self.device,
            blocksize=int(self.block_s * rate), callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self.ring.close()
