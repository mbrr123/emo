"""Rise fast, fall slowly once the baseline is ready (MBRR 2026-12-14)."""

from air.emote.model import TrackerConfig


def _blend(prev, d, ready, c=TrackerConfig()):
    if ready:
        a = c.smooth_rise if d >= prev else c.smooth_fall
    else:
        a = c.smooth
    return a * d + (1 - a) * prev


def test_rise_fast_fall_slow_numbers():
    c = TrackerConfig()
    assert c.smooth_rise >= 0.5 and c.smooth_fall <= 0.1
    p = 0.05
    p = _blend(p, 0.9, True)
    assert p > 0.5  # one strong reading lifts it past half at once
    p = 0.8
    n = 0
    while p >= 0.3:
        p = _blend(p, 0.0, True)
        n += 1
    assert 10 <= n <= 14  # ~12 s of calm speech to fall from 0.8 below 0.3
