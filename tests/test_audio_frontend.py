import numpy as np
import pytest

pytest.importorskip("opensmile")

from audio_helpers import SR, energy_cfg, run  # noqa: E402

from air.audio.frontend import FrontEnd  # noqa: E402
from air.audio.synth import Segment, synth  # noqa: E402
from air.contracts import GAUGES, Observation  # noqa: E402


def last_speech(obs):
    return [o for o in obs if o.is_speech][-1]


@pytest.mark.parametrize("f0", [110.0, 220.0])
def test_f0_gauge_tracks_pitch(f0):
    _, obs = run(synth([Segment(6, f0=f0)]))
    assert obs[-1].gauges["f0"] == pytest.approx(f0, rel=0.05)


@pytest.mark.parametrize("rate", [3.0, 4.5, 6.0])
def test_speech_rate_from_syllable_nuclei(rate):
    _, obs = run(synth([Segment(7, syl_rate=rate)]))
    assert obs[-1].gauges["speech_rate"] == pytest.approx(rate, rel=0.15)


def test_speech_rate_orders_slow_below_fast():
    slow = run(synth([Segment(6, syl_rate=3.0)]))[1][-1].gauges["speech_rate"]
    fast = run(synth([Segment(6, syl_rate=6.0)]))[1][-1].gauges["speech_rate"]
    assert fast > slow * 1.5


def test_all_six_gauges_and_window_features_present_during_speech():
    _, obs = run(synth([Segment(6)]))
    o = obs[-1]
    assert all(o.gauges[g] is not None for g in GAUGES)
    assert "F0semitoneFrom27.5Hz_sma3nz__mean" in o.features
    assert "Loudness_sma3__p80" in o.features
    assert all(np.isfinite(v) for v in o.features.values())


def test_silence_run_grows_and_gauges_drop_out():
    _, obs = run(synth([Segment(4), Segment(8, speech=False)], noise_db=-60))
    tail = obs[-3:]
    assert not any(o.is_speech for o in tail)
    runs = [o.silence_run_s for o in tail]
    assert runs[1] - runs[0] == pytest.approx(1.0, abs=0.05)
    assert obs[-1].silence_run_s == pytest.approx(8.0, abs=0.4)
    assert all(v is None for v in obs[-1].gauges.values())
    # a quiet pause is not bad audio
    assert obs[-1].audio_reliability > 0.5


def test_response_latency_reported_after_agent_turn_end():
    x = synth([Segment(3), Segment(4, speech=False), Segment(3)])
    fe = FrontEnd("t", energy_cfg())
    obs = []
    for i in range(10):
        obs.append(fe.process_hop(x[i * SR : (i + 1) * SR]))
        if i == 4:  # after second 5: assistant finished speaking at t = 5.0
            fe.mark_agent_turn_end(5.0)
    assert obs[5].features["awaiting_response_s"] == pytest.approx(1.0, abs=0.01)
    assert obs[-1].response_latency_s == pytest.approx(2.0, abs=0.1)


def test_dropout_gives_zero_reliability():
    x = np.concatenate([synth([Segment(4)]), np.zeros(2 * SR, np.float32)])
    _, obs = run(x)
    assert obs[-1].audio_reliability == 0.0
    assert obs[-1].features["dropout"] == 1.0
    assert obs[2].audio_reliability > 0.8


def test_clipping_lowers_reliability():
    clean = run(synth([Segment(5, level=0.5)]))[1][-1]
    hot = np.clip(synth([Segment(5, level=0.5)]) * 6, -1, 1)
    clipped = run(hot)[1][-1]
    assert clipped.quality.clipping_fraction > 0.02
    assert clean.quality.clipping_fraction == 0.0
    assert clipped.audio_reliability < 0.1
    assert clean.audio_reliability > 0.8


def test_noise_lowers_snr_and_reliability():
    clean = run(synth([Segment(6)], noise_db=-60))[1][-1]
    noisy = run(synth([Segment(6)], noise_db=-40))[1][-1]
    assert clean.quality.snr_db > noisy.quality.snr_db + 10
    assert noisy.audio_reliability < 0.8 < clean.audio_reliability


def test_loud_noise_with_no_detected_speech_is_unreliable():
    o = run(synth([Segment(6)], noise_db=-28))[1][-1]
    assert o.quality.snr_db is None  # VAD found no speech in it
    assert o.audio_reliability < 0.5


def test_observation_contract_fields():
    _, obs = run(synth([Segment(4)]), call_id="c1")
    assert [o.seq for o in obs] == [0, 1, 2, 3]
    assert [o.t for o in obs] == [1.0, 2.0, 3.0, 4.0]
    o = obs[-1]
    assert o.call_id == "c1" and set(o.gauges) == set(GAUGES) == set(o.gauge_z)
    assert Observation.model_validate_json(o.model_dump_json()) == o
    assert 0 <= o.quality.f0_confidence <= 1 and o.quality.f0_confidence > 0.8


def test_reset_starts_a_fresh_call():
    fe, _ = run(synth([Segment(14)]))
    assert fe.baseline.ready
    fe.reset("next")
    o = fe.process_hop(synth([Segment(1)]))
    assert o.call_id == "next" and o.seq == 0 and o.t == 1.0 and not o.baseline_ready
