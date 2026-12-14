"""Live call cold start: a slow audio device must not latch a fail-safe handoff before the call begins,
and a device that never delivers audio must still end in one."""

import threading
import time

import numpy as np
import pytest
from test_pipeline import StubTracker

from air.audio import config as audio_config
from air.pipeline.run import LiveCall

KW = {"tracker": StubTracker(), "forecast": False, "audio_cfg": audio_config.load_config(vad={"backend": "energy"})}


class _SlowSource:
    def __init__(self, ring, delay_s, seconds):
        self.ring, self.delay_s, self.seconds = ring, delay_s, seconds
        self._stop = threading.Event()

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def _run(self):
        if self._stop.wait(self.delay_s):
            return
        rng = np.random.default_rng(0)
        t0 = time.monotonic()
        n = 0
        while not self._stop.is_set() and n < self.seconds * 16_000:
            time.sleep(max(0.0, t0 + n / 16_000 - time.monotonic()))
            self.ring.write((rng.standard_normal(800) * 3e-4).astype(np.float32))
            n += 800
        self.ring.close()

    def stop(self):
        self._stop.set()
        self.ring.close()


def _run(delay_s, seconds, wall_s):
    live = LiveCall("cold", out_dir=None, **KW,
                    source_factory=lambda ring: _SlowSource(ring, delay_s, seconds))
    with live:
        live._stop.wait(wall_s)
    return live.sink.records


@pytest.mark.slow
def test_slow_device_open_does_not_hand_off():
    recs = _run(delay_s=6.0, seconds=5, wall_s=11.5)
    ticks = [r for r in recs if r.get("kind") == "tick"]
    assert ticks, "no ticks"
    assert all(r["mode"] != "handoff" for r in recs if r.get("mode")), [r.get("reason") for r in recs]


@pytest.mark.slow
def test_device_that_never_delivers_still_hands_off():
    live = LiveCall("dead", out_dir=None, **KW,
                    source_factory=lambda ring: _SlowSource(ring, 999, 0))
    with live:
        time.sleep(LiveCall.WATCHDOG_ARM_AFTER_S + 1.0)
        d = live.pipeline.controller.last_decision
    assert d is not None and d.mode.value == "handoff" and d.rule.value in ("1_failsafe", "handoff_latched")
