"""Glue: source -> RingBuffer -> FrontEnd -> Observations, one per hop.

    for obs in run_file("call.wav", call_id="demo-1", realtime=True):
        ...
    for obs in run_mic(call_id="live"):
        ...
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from air.audio.config import FrontEndConfig, load_config
from air.audio.frontend import FrontEnd
from air.audio.ring import Overrun, RingBuffer
from air.audio.sources import FileSource, MicSource
from air.contracts import Observation


def stream_observations(
    ring: RingBuffer, fe: FrontEnd, stall_timeout_s: float = 3.0
) -> Iterator[Observation]:
    """Read one hop at a time from the ring as it fills. Ends when the source closes.

    If the source stalls for ``stall_timeout_s`` the stream ends too; the safety controller's
    staleness rule takes it from there. A reader overrun skips ahead to the newest audio.
    """
    hop = int(fe.cfg.hop_s * fe.sr)
    pos = 0
    while True:
        if not ring.wait_for(pos + hop, timeout=stall_timeout_s):
            return  # closed (a trailing partial hop is dropped) or stalled
        try:
            samples = ring.read(pos, pos + hop)
        except Overrun:
            pos = ring.written - hop
            continue
        pos += hop
        yield fe.process_hop(samples)


def run_file(
    audio: str | Path | np.ndarray,
    call_id: str = "file",
    realtime: bool = False,
    cfg: FrontEndConfig | None = None,
    frontend: FrontEnd | None = None,
) -> Iterator[Observation]:
    """Yield one Observation per hop for a recording, optionally paced at real time."""
    cfg = cfg or load_config()
    fe = frontend or FrontEnd(call_id, cfg)
    ring = RingBuffer(int(cfg.ring_buffer_s * cfg.sample_rate))
    src = FileSource(ring, audio, cfg.sample_rate, realtime=realtime)
    if realtime:
        src.start()
        try:
            yield from stream_observations(ring, fe)
        finally:
            src.stop()
    else:  # evaluation: no pacing, no thread
        hop = int(cfg.hop_s * cfg.sample_rate)
        x = src.audio
        for i in range(0, len(x) - hop + 1, hop):
            yield fe.process_hop(x[i : i + hop])


def run_mic(
    call_id: str = "live",
    cfg: FrontEndConfig | None = None,
    device: int | str | None = None,
    frontend: FrontEnd | None = None,
) -> Iterator[Observation]:
    """Yield one Observation per hop from the live microphone."""
    cfg = cfg or load_config()
    fe = frontend or FrontEnd(call_id, cfg)
    ring = RingBuffer(int(cfg.ring_buffer_s * cfg.sample_rate))
    mic = MicSource(ring, cfg.sample_rate, device).start()
    try:
        yield from stream_observations(ring, fe)
    finally:
        mic.stop()
