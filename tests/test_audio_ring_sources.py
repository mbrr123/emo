import threading
import time

import numpy as np
import pytest

from air.audio.ring import Overrun, RingBuffer
from air.audio.sources import FileSource, to_mono_16k


def test_ring_wraps_and_reads_absolute_ranges():
    r = RingBuffer(10)
    r.write(np.arange(7))
    r.write(np.arange(7, 15))  # wraps
    assert r.written == 15
    np.testing.assert_array_equal(r.read(5, 15), np.arange(5, 15, dtype=np.float32))


def test_ring_overrun_and_future_reads_raise():
    r = RingBuffer(10)
    r.write(np.arange(25))
    with pytest.raises(Overrun):
        r.read(0, 5)
    with pytest.raises(ValueError):
        r.read(20, 30)


def test_ring_oversize_write_keeps_newest():
    r = RingBuffer(4)
    r.write(np.arange(10))
    assert r.written == 10
    np.testing.assert_array_equal(r.read(6, 10), [6, 7, 8, 9])


def test_ring_wait_for_wakes_on_write_and_close():
    r = RingBuffer(100)
    threading.Timer(0.05, lambda: r.write(np.zeros(10))).start()
    assert r.wait_for(10, timeout=2)
    threading.Timer(0.05, r.close).start()
    assert not r.wait_for(50, timeout=2)
    assert r.closed


def test_to_mono_16k_downmixes_and_resamples():
    x = np.random.default_rng(0).normal(size=(44_100, 2)).astype(np.float32)
    y = to_mono_16k(x, 44_100)
    assert y.ndim == 1 and abs(len(y) - 16_000) <= 1


def test_file_source_fast_writes_everything_and_closes():
    r = RingBuffer(48_000)
    FileSource(r, np.ones(40_000, np.float32), realtime=False).run()
    assert r.written == 40_000 and r.closed


@pytest.mark.slow
def test_file_source_replays_at_real_time():
    r = RingBuffer(48_000)
    t0 = time.monotonic()
    FileSource(r, np.ones(16_000, np.float32), realtime=True).run()
    assert 0.85 <= time.monotonic() - t0 <= 1.5
