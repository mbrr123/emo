"""End-to-end: baseline behaviour through the real front end, and the per-tick latency budget."""

import time

import numpy as np
import pytest

pytest.importorskip("opensmile")

from audio_helpers import energy_cfg, run  # noqa: E402

from air.audio.config import load_config  # noqa: E402
from air.audio.runner import run_file  # noqa: E402
from air.audio.synth import Segment, synth  # noqa: E402

LATENCY_BUDGET_MS = 500.0


def test_baseline_learns_then_flags_raised_pitch_and_loudness():
    x = synth([Segment(15, f0=130, level=0.15), Segment(6, f0=190, level=0.6, syl_rate=6)])
    fe, obs = run(x)
    calm = obs[13]
    assert calm.baseline_ready and not calm.baseline_frozen
    assert abs(calm.gauge_z["f0"]) < 1.5
    hot = obs[-1]
    assert hot.gauge_z["f0"] > 2.5 and hot.gauge_z["loudness"] > 2.5
    assert hot.baseline_frozen and "atypical_speech" in fe.last_freeze_reasons
    assert "F0semitoneFrom27.5Hz_sma3nz__mean__bz" in hot.features


def test_baseline_frozen_through_silence():
    x = synth([Segment(12), Segment(5, speech=False), Segment(2)])
    _, obs = run(x)
    silent = [o for o in obs if not o.is_speech]
    assert silent and all(o.baseline_frozen for o in silent)


def _latencies(cfg, seconds=30):
    x = synth([Segment(10), Segment(3, speech=False), Segment(seconds - 13, f0=180)])
    fe, _ = run(x, cfg=cfg)
    return np.array(fe.tick_ms), fe


def test_per_tick_latency_energy_vad():
    ms, fe = _latencies(energy_cfg())
    assert np.percentile(ms, 95) < LATENCY_BUDGET_MS, fe.latency_summary()


def test_per_tick_latency_silero_vad():
    pytest.importorskip("silero_vad")
    ms, fe = _latencies(load_config(vad={"backend": "silero"}))
    from air.audio.vad import SileroVad

    assert isinstance(fe.vad, SileroVad)
    assert np.percentile(ms, 95) < LATENCY_BUDGET_MS, fe.latency_summary()
    assert set(fe.last_stage_ms) >= {"vad", "opensmile", "features", "baseline", "total"}


def test_run_file_offline_matches_hop_count():
    obs = list(run_file(synth([Segment(4.5)]), cfg=energy_cfg()))
    assert len(obs) == 4  # trailing partial hop dropped


@pytest.mark.slow
def test_run_file_realtime_paces_ticks():
    t0 = time.monotonic()
    obs = list(run_file(synth([Segment(3)]), cfg=energy_cfg(), realtime=True))
    assert len(obs) == 3
    assert time.monotonic() - t0 >= 2.8
