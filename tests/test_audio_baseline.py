import pytest

from air.audio.baseline import AdaptiveBaseline
from air.audio.config import BaselineConfig
from air.contracts import GAUGES

D = BaselineConfig().commit_delay_ticks  # accepted ticks join the baseline this many ticks later
NORMAL = {"f0": 30.0, "loudness": 0.5, "speech_rate": 4.0, "jitter": 0.01, "shimmer": 1.0, "hnr": 8.0}


def g(**kw):
    return {**NORMAL, **kw}


def feed(b, n, gauges=None, **kw):
    args = dict(voiced_ratio=0.8, speech_s_new=1.0, reliability=0.9, is_speech=True) | kw
    return [b.update(gauges or g(), {}, **args) for _ in range(n)]


def test_ready_after_ten_voiced_seconds_not_before():
    b = AdaptiveBaseline(BaselineConfig())
    ups = feed(b, 10 + D)
    assert not ups[8 + D].ready and ups[9 + D].ready


def test_z_none_until_provisional_then_centered():
    b = AdaptiveBaseline(BaselineConfig())
    ups = feed(b, 4 + D)
    assert ups[0].gauge_z["f0"] is None and ups[2 + D].gauge_z["f0"] is None
    assert ups[3 + D].gauge_z["f0"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "kw,reason",
    [
        ({"is_speech": False}, "silence"),
        ({"voiced_ratio": 0.1}, "silence"),
        ({"reliability": 0.3}, "bad_audio"),
    ],
)
def test_freeze_rules_stop_learning(kw, reason):
    b = AdaptiveBaseline(BaselineConfig())
    feed(b, 5 + D)
    up = feed(b, 1, **kw)[0]
    assert up.frozen and reason in up.reasons
    assert b.n_ticks == 5 and b.voiced_s == 5.0 and not up.committed_t


def test_distress_feedback_freezes():
    b = AdaptiveBaseline(BaselineConfig())
    feed(b, 5)
    b.set_distress_prob(0.8)
    assert feed(b, 1)[0].reasons == ["distress_feedback"]
    b.set_distress_prob(0.1)
    rel = feed(b, BaselineConfig().distress_release_ticks)
    assert all(u.reasons == ["distress_release"] for u in rel)
    assert not feed(b, 1)[0].frozen


def test_distress_rolls_back_ticks_still_pending():
    # the onset of an episode is accepted before EMOTE's (one tick late) feedback flags it
    b = AdaptiveBaseline(BaselineConfig())
    feed(b, 12 + D)
    n = b.n_ticks
    feed(b, D, g(f0=31.0))  # onset: not yet atypical, not yet flagged
    b.set_distress_prob(0.9)
    up = feed(b, 1)[0]
    assert up.rolled_back == D and b.n_ticks == n + D  # only the normal ticks queued before it
    assert all(r["f0"] == 30.0 for r in b._gauges)


def test_quiet_shift_with_moderate_distress_never_reanchors():
    # a long subdued episode EMOTE only half-flags (0.3..0.5) must not become the new normal
    b = AdaptiveBaseline(BaselineConfig())
    feed(b, 12 + D)
    b.set_distress_prob(0.4)
    ups = feed(b, 60, g(f0=26.0, loudness=0.2, speech_rate=2.5))
    assert all(u.frozen for u in ups)


def test_atypical_speech_is_scored_but_not_absorbed():
    b = AdaptiveBaseline(BaselineConfig())
    feed(b, 12 + D)
    center = b.stats()["f0"][0]
    ups = feed(b, 15, g(f0=36.0, loudness=0.9, speech_rate=6.0))  # +6 st, louder, faster
    assert all(u.frozen and "atypical_speech" in u.reasons for u in ups)
    assert ups[-1].gauge_z["f0"] > 2.5 and ups[-1].gauge_z["loudness"] > 2.5
    assert b.stats()["f0"][0] == center


def test_slow_drift_is_followed():
    b = AdaptiveBaseline(BaselineConfig())
    feed(b, 12)
    for k in range(60):  # +0.05 st per tick, never more than ~1 SD from the rolling median
        up = feed(b, 1, g(f0=30.0 + 0.05 * k))[0]
        assert not up.frozen
    assert b.stats()["f0"][0] > 31.0


def test_single_gauge_excursion_does_not_freeze():
    b = AdaptiveBaseline(BaselineConfig())
    feed(b, 12)
    assert not feed(b, 1, g(f0=36.0))[0].frozen


def test_scale_floor_prevents_blowup_on_constant_input():
    b = AdaptiveBaseline(BaselineConfig())
    feed(b, 12)
    z = feed(b, 1, g(jitter=0.011))[0].gauge_z["jitter"]
    assert abs(z) <= 1.0


def test_z_clipped():
    b = AdaptiveBaseline(BaselineConfig())
    feed(b, 12)
    assert feed(b, 1, g(f0=100.0))[0].gauge_z["f0"] == 6.0


def test_reset_clears_everything():
    b = AdaptiveBaseline(BaselineConfig())
    feed(b, 12)
    b.reset()
    assert not b.ready and b.n_ticks == 0 and all(z is None for z in feed(b, 1)[0].gauge_z.values())
    assert set(feed(b, 1)[0].gauge_z) == set(GAUGES)


def test_persistent_shift_reanchors_unless_emote_reports_distress():
    # nervous opening, then the caller settles: lower, quieter, slower for good
    b = AdaptiveBaseline(BaselineConfig())
    feed(b, 12 + D, g(f0=34.0, loudness=0.8, speech_rate=5.0))
    settled = g(f0=30.0, loudness=0.5, speech_rate=4.0)
    ups = feed(b, 60, settled)
    assert all(u.frozen for u in ups[:20]) and not ups[20].frozen
    assert abs(ups[-1].gauge_z["f0"]) < 1.0

    # same shift while EMOTE says distress: stays frozen however long it lasts
    b = AdaptiveBaseline(BaselineConfig())
    feed(b, 12 + D, g(f0=34.0, loudness=0.8, speech_rate=5.0))
    b.set_distress_prob(0.9)
    assert all(u.frozen for u in feed(b, 60, settled))
