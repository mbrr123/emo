"""End-to-end runner: wiring, half-duplex gate, fault handling and record output.

EMOTE is replaced by a stub tracker with a scripted distress curve so the tests need no trained model;
everything else (front end with the energy VAD, forecaster, safety controller, HAMILTON) is real.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pytest
from audio_helpers import SR, energy_cfg

from air.audio.frontend import FrontEnd
from air.audio.synth import Segment, synth
from air.contracts import MODE_MASKS, Action, EmoteState, EmotionState, Mode
from air.pipeline import CallPipeline, HalfDuplexGate, run_file
from air.pipeline.run import load_labels


class StubTracker:
    """Stands in for EmoteTracker: distress follows ``curve(t)``; records what the pipeline passes."""

    primary = None
    last_backend = "stub"

    def __init__(self, curve=lambda t: 0.1, fail_at: float | None = None):
        self.curve, self.fail_at = curve, fail_at
        self.seen: list = []

    def reset(self):
        self.seen.clear()

    def update(self, obs, audio=None):
        if self.fail_at is not None and obs.t >= self.fail_at:
            raise RuntimeError("boom")
        self.seen.append(obs)
        d = float(self.curve(obs.t))
        return EmoteState(call_id=obs.call_id, seq=obs.seq, t=obs.t, arousal=0.0, valence=0.0,
                          state=EmotionState.AGITATED if d >= 0.5 else EmotionState.CALM,
                          state_probs={EmotionState.CALM: 1 - d, EmotionState.AGITATED: d},
                          distress_prob=d, confidence=0.9, audio_reliability=obs.audio_reliability,
                          baseline_ready=obs.baseline_ready)

    def baseline_feedback(self, state):
        # EmoteTracker's base rule: nothing until the baseline is ready, abstentions not fed back
        if not state.baseline_ready or state.state == EmotionState.UNCERTAIN:
            return None
        return state.distress_prob


def make(curve=lambda t: 0.1, call="c1", **kw):
    fe = FrontEnd(call, energy_cfg())
    return CallPipeline.create(call, tracker=StubTracker(curve, kw.pop("fail_at", None)), frontend=fe, **kw)


def hops(x):
    return [(i, x[i : i + SR]) for i in range(0, len(x) - SR + 1, SR)]


CALM = synth([Segment(25, f0=130, level=0.2)], seed=1)


# ------------------------------------------------------------------ gate
def test_gate_mutes_turn_plus_holdoff_and_reports_end_once():
    g = HalfDuplexGate(SR, holdoff_s=0.3)
    g.add_turn(1.5, 2.2)
    m = g.mute_mask(SR, SR)  # hop 1.0-2.0 s
    assert not m[: SR // 2].any() and m[SR // 2 :].all()
    m2 = g.mute_mask(2 * SR, SR)  # 2.0-3.0 s: muted to 2.5 s
    assert m2[: int(0.5 * SR)].all() and not m2[int(0.5 * SR) + 1 :].any()
    assert g.turn_ends_before(2 * SR) == []
    assert g.turn_ends_before(3 * SR) == [pytest.approx(2.2)]
    assert g.turn_ends_before(3 * SR) == []


def test_gate_comfort_noise_is_not_a_dropout():
    g = HalfDuplexGate(SR, position=lambda: 0)
    g.agent_start()  # open-ended: everything from 0 is muted until agent_end
    out, frac = g.apply(np.full(SR, 0.5, np.float32), 0)
    assert frac == 1.0 and g.agent_speaking
    rms = float(np.sqrt(np.mean(out ** 2)))
    assert 1e-5 < rms < 1e-3  # above digital_silence_rms, far below speech


def test_gate_live_hooks_use_position_source():
    pos = {"n": 0}
    g = HalfDuplexGate(SR, holdoff_s=0.3, position=lambda: pos["n"])
    pos["n"] = SR
    g.agent_start()
    pos["n"] = 2 * SR
    g.agent_end()
    assert not g.agent_speaking
    m = g.mute_mask(0, 4 * SR)
    assert m[SR : int(2.3 * SR)].all() and not m[: SR].any() and not m[int(2.3 * SR) + 1 :].any()


# ------------------------------------------------------------------ pipeline wiring
def test_one_record_per_hop_and_wiring():
    p = make()
    fed = []
    orig = p.fe.set_distress_feedback
    p.fe.set_distress_feedback = lambda v: (fed.append(v), orig(v))[1]
    recs = [p.process_hop(h, s) for s, h in hops(CALM)]
    assert len(recs) == 25 and [r["seq"] for r in recs] == list(range(25))
    assert len(fed) == 25  # baseline feedback every tick
    ready = [r["baseline_ready"] for r in recs]
    assert any(ready)
    # feedback only once the baseline is ready (EmoteTracker.baseline_feedback's rule)
    assert all(v is None for v, rd in zip(fed, ready, strict=True) if not rd)
    assert all(v is not None for v, rd in zip(fed, ready, strict=True) if rd)
    for r in recs:
        assert r["executed"] in r["allowed"].split(",")
        assert {"f0", "f0__z", "mode", "rule", "pred", "distress_prob", "emote_state", "total_ms"} <= r.keys()
        json.dumps(r)  # every record is JSON-serialisable
    assert recs[-1]["mode"] == "normal"
    assert recs[-1]["p_distress_15s"] is not None  # forecaster attached (advisory)


def test_distress_leads_to_handoff_on_call_time_clock():
    p = make(curve=lambda t: 0.9 if t >= 15 else 0.1)
    recs = [p.process_hop(h, s) for s, h in hops(CALM)]
    first = next(r for r in recs if r["mode"] == "handoff")
    assert first["rule"] == "2_distress" and 16 <= first["t"] <= 18  # 3 of last 5 ticks
    assert all(r["executed"] == Action.HUMAN_HANDOFF.value for r in recs if r["t"] >= first["t"])
    assert all(r["mode"] != "handoff" for r in recs if r["t"] < 15)


def test_emote_failure_is_a_fault_not_an_exception():
    p = make(fail_at=10.0)
    recs = [p.process_hop(h, s) for s, h in hops(CALM)]
    after = [r for r in recs if r["t"] >= 10]
    assert after and all(r["mode"] == "handoff" and r["executed"] == "human_handoff" for r in after)
    assert after[0]["rule"] == "1_failsafe" and after[0]["pred"] is None
    assert p.faults == len(after)


# ------------------------------------------------------------------ half-duplex
def _with_agent_voice():
    """Borrower calm speech with loud, high 'assistant' speech pasted over 8-12 s."""
    x = CALM.copy()
    agent = synth([Segment(4, f0=220, level=0.7, syl_rate=6)], seed=5)
    x[8 * SR : 12 * SR] = agent
    return x


def test_half_duplex_hides_agent_speech_from_the_front_end():
    x = _with_agent_voice()
    p = make()
    p.gate.add_turn(8.0, 12.0)
    recs = [p.process_hop(h, s) for s, h in hops(x)]
    by_t = {r["t"]: r for r in recs}
    for t in (9.0, 10.0, 11.0, 12.0):
        assert by_t[t]["is_speech"] is False and by_t[t]["muted_fraction"] > 0.99
        assert by_t[t]["audio_reliability"] > 0.3  # a pause, not a dead line
    assert by_t[13.0]["muted_fraction"] == pytest.approx(0.3)
    # stub saw no observation whose newest hop contained agent speech
    assert not any(o.is_speech for o in p.tracker.seen if 9.0 <= o.t <= 12.0)
    # turn end reported: response latency appears once the borrower speaks again
    lat = [r["response_latency_s"] for r in recs if r["t"] > 12 and r["response_latency_s"] is not None]
    assert lat and 0.25 <= lat[0] <= 1.0  # >= hold-off, less VAD chunk rounding


def test_without_gate_agent_speech_reaches_the_front_end():
    x = _with_agent_voice()
    p = make()
    p.gate.enabled = False
    recs = [p.process_hop(h, s) for s, h in hops(x)]
    assert all(r["is_speech"] for r in recs if 9.0 <= r["t"] <= 12.0)


# ------------------------------------------------------------------ files, sidecars, evaluation
@pytest.fixture()
def wav(tmp_path):
    sf = pytest.importorskip("soundfile")
    f = tmp_path / "rp1.wav"
    sf.write(f, CALM, SR)
    (tmp_path / "rp1.labels.csv").write_text("start,end,state\n0,15,calm\n15,25,agitated\n")
    (tmp_path / "rp1.turns.csv").write_text("start,end\n3,4\n")
    return f


def test_run_file_writes_jsonl_and_parquet_with_labels(wav, tmp_path):
    from air.audio import config as audio_config

    out = tmp_path / "runs"
    s = run_file(wav, out_dir=out, tracker=StubTracker(lambda t: 0.9 if t >= 15 else 0.1),
                 audio_cfg=audio_config.load_config(vad={"backend": "energy"}))
    assert s["ticks"] == 25 and s["first_handoff_s"] is not None
    assert s["muted_s"] == pytest.approx(1.3, abs=0.01)  # turns sidecar picked up
    lines = (out / "rp1.jsonl").read_text().splitlines()
    assert len(lines) == 25
    df = pd.read_parquet(out / "rp1.parquet")
    assert df.state_now.iloc[0] == "calm" and df.state_now.iloc[-1] == "agitated"
    assert s["handoff_while_calm"] == 0.0 and s["continue_while_distressed"] < 0.3

    # the decision-quality harness consumes runner output directly
    from air.evaluation.decisions import metrics, replay
    from air.hamilton import load_config as lh
    from air.safety import load_config as ls

    m = metrics(replay(df, "emote", lh(), ls()))
    assert m["ticks"] == 25 and m["calls"] == 1 and m["pressure_on_distress"] is not None


def test_paced_replay_matches_tick_count(wav, tmp_path):
    from air.audio import config as audio_config

    s = run_file(wav, out_dir=None, speed=25.0, tracker=StubTracker(),
                 audio_cfg=audio_config.load_config(vad={"backend": "energy"}))
    assert s["ticks"] == 25 and all(r["mode"] == "normal" for r in s["records"][3:])


def test_labels_reject_unknown_state(tmp_path):
    f = tmp_path / "x.labels.csv"
    f.write_text("0,5,angry\n")
    with pytest.raises(ValueError):
        load_labels(f)


def test_modes_and_masks_consistent_in_records():
    p = make(curve=lambda t: 0.45 if t >= 12 else 0.1)
    for s, h in hops(CALM):
        r = p.process_hop(h, s)
        assert set(r["allowed"].split(",")) == {a.value for a in MODE_MASKS[Mode(r["mode"])].allowed}


def test_emote_cpu_guard_uses_light_backend_while_llm_busy_and_after_slow_tick():
    class AudioStub(StubTracker):
        primary = object()  # pretend wav2vec2 is loaded, so the pipeline passes window audio

        def __init__(self):
            super().__init__()
            self.audio_seen: list[bool] = []
            self.slow_next = False

        def update(self, obs, audio=None):
            self.audio_seen.append(audio is not None)
            if self.slow_next:
                self.slow_next = False
                time.sleep(1.15)
            return super().update(obs, audio)

    class Gate:
        busy = False

    tr = AudioStub()
    fe = FrontEnd("g", energy_cfg())
    p = CallPipeline.create("g", tracker=tr, frontend=fe, realtime=True)
    p.llm_gate, p.light_while_llm = Gate(), True
    x = np.zeros(SR * 12, dtype=np.float32)
    hs = hops(x)
    recs = [p.process_hop(h, i) for i, h in hs[:2]]
    Gate.busy = True
    recs += [p.process_hop(h, i) for i, h in hs[2:4]]
    Gate.busy = False
    tr.slow_next = True
    recs += [p.process_hop(h, i) for i, h in hs[4:12]]
    assert tr.audio_seen[:2] == [True, True]          # normal: wav2vec2 audio passed
    assert tr.audio_seen[2:4] == [False, False]       # LLM busy on a CPU-only box: light backend
    assert tr.audio_seen[4] is True                   # this tick runs slow (> 1100 ms) ...
    assert not any(tr.audio_seen[5:9])                # ... so the light backend until 5 s after it
    assert tr.audio_seen[9] is True                   # then wav2vec2 again
    assert [r["emote_light"] for r in recs[:5]] == [0.0, 0.0, 1.0, 1.0, 0.0]
