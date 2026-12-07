import numpy as np

from air.audio.config import VadConfig
from air.audio.vad import CHUNK, EnergyVad, SpeechSegmenter

CH = CHUNK / 16_000  # 32 ms


def seg(pattern: list[tuple[float, float]], **cfg) -> SpeechSegmenter:
    """pattern: [(seconds, prob), ...]"""
    s = SpeechSegmenter(VadConfig(**cfg), CH)
    for dur, p in pattern:
        s.push(np.full(int(round(dur / CH)), p))
    return s


def test_silence_before_anyone_speaks_counts_from_call_start():
    s = seg([(2.0, 0.0)])
    assert s.silence_run_s(2.0) == 2.0 and not s.in_speech


def test_speech_then_silence_run_measured_from_speech_end():
    s = seg([(1.0, 0.0), (2.0, 0.9), (1.5, 0.0)])
    assert not s.in_speech
    assert abs(s.last_speech_end - 3.0) < 2 * CH
    assert abs(s.silence_run_s(4.5) - 1.5) < 2 * CH


def test_short_burst_and_short_gap_are_ignored():
    s = seg([(1.0, 0.0), (0.04, 0.9), (1.0, 0.0)])  # 40 ms click
    assert s.onsets == []
    s = seg([(1.0, 0.9), (0.15, 0.0), (1.0, 0.9)])  # 150 ms gap < 300 ms hangover
    assert len(s.onsets) == 1 and s.in_speech
    assert s.silence_run_s(2.15) == 0.0


def test_hysteresis_keeps_speech_between_off_and_on_thresholds():
    s = seg([(1.0, 0.9), (1.0, 0.4)])  # 0.4 >= threshold_off 0.35
    assert s.in_speech


def test_response_latency_from_agent_turn_end_to_onset():
    s = SpeechSegmenter(VadConfig(), CH)
    s.push(np.zeros(int(2.0 / CH)))
    s.mark_agent_turn_end(1.0)
    assert abs(s.awaiting_response_s(2.0) - 1.0) < 1e-9
    s.push(np.full(int(1.0 / CH), 0.9))
    assert abs(s.last_response_latency - (2.0 - 1.0)) < 2 * CH
    assert s.awaiting_response_s(3.0) is None


def test_barge_in_gives_zero_latency():
    s = seg([(1.0, 0.9)])
    s.mark_agent_turn_end(0.9)
    assert s.last_response_latency == 0.0


def test_speech_mask_maps_times_to_chunks():
    s = seg([(1.0, 0.0), (1.0, 0.9)])
    m = s.speech_mask(np.array([0.5, 1.5, 99.0]))
    assert m.tolist() == [False, True, False]


def test_energy_vad_separates_tone_from_noise_floor():
    rng = np.random.default_rng(0)
    v = EnergyVad()
    noise = rng.normal(0, 1e-3, 16_000).astype(np.float32)
    tone = (0.3 * np.sin(2 * np.pi * 200 * np.arange(16_000) / 16_000)).astype(np.float32)
    p_noise = v.process(noise)
    p_tone = v.process(tone)
    assert p_noise[-10:].max() < 0.2 and p_tone.min() > 0.8
