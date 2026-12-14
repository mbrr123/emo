"""Per-answer decisions (MBRR 2026-12-15): with the voice agent, the safety mode is set once per borrower
answer from the average of its per-second distress readings, not by single ticks."""

from safety_helpers import Sim, state

import air.safety.controller as ctlmod

from air.contracts import Mode, Rule
from air.voiceagent import TTS, CollectorAgent, NullPlayer, load_config
from air.voiceagent.config import TTSConfig


def _sim():
    sim = Sim()
    sim.ctl.enable_per_answer()
    return sim


def test_single_high_ticks_do_not_change_mode_between_answers():
    sim = _sim()
    for _ in range(6):
        d = sim.step(distress=0.95)
    assert d.mode is Mode.NORMAL


def test_answer_average_bands():
    sim = _sim()
    sim.step(distress=0.2)
    assert sim.ctl.answer_end(0.2, 5, sim.now) is Mode.NORMAL
    assert sim.ctl.answer_end(0.45, 5, sim.now) is Mode.DEESCALATE
    d = sim.step(distress=0.2)
    assert d.mode is Mode.DEESCALATE and d.rule is Rule.RISING_RISK
    # a calm answer relaxes at once (no exit dwell)
    assert sim.ctl.answer_end(0.2, 4, sim.now) is Mode.NORMAL
    assert sim.step(distress=0.9).mode is Mode.NORMAL
    assert sim.ctl.answer_end(0.55, 4, sim.now) is Mode.HANDOFF
    for _ in range(5):
        d = sim.step(distress=0.0)
    assert d.mode is Mode.HANDOFF and d.latched


def test_short_answer_keeps_previous_decision():
    sim = _sim()
    sim.step()
    sim.ctl.answer_end(0.45, 5, sim.now)
    assert sim.ctl.answer_end(0.95, 3, sim.now) is Mode.DEESCALATE  # 3 readings: not enough
    assert sim.ctl.answer_end(None, 0, sim.now) is Mode.DEESCALATE


def test_no_handoff_on_an_answer_before_the_baseline_is_ready():
    sim = _sim()
    sim.step(baseline_ready=False)
    assert sim.ctl.answer_end(0.72, 4, sim.now) is Mode.DEESCALATE
    sim.step(baseline_ready=True)
    assert sim.ctl.answer_end(0.72, 4, sim.now) is Mode.HANDOFF


def test_answer_loud_and_fast_against_baseline_deescalates(monkeypatch):
    monkeypatch.setattr(ctlmod, "agitated_vs_baseline", lambda s, cfg: True)
    sim = _sim()
    for i in range(5):
        sim.now += 1
        sim.ctl.observe(state(i).model_copy(update={"distress_instant": 0.05}), sim.now)
    assert sim.ctl.answer_end(0.05, 5, sim.now) is Mode.DEESCALATE
    assert "baseline" in sim.ctl.last_decision.reason


def test_failsafe_still_applies():
    sim = _sim()
    sim.step()
    assert sim.idle(5.0).mode is Mode.HANDOFF  # stale EMOTE


def test_tick_rules_without_agent_unchanged():
    sim = Sim()  # no enable_per_answer: file replay / evaluation
    for x in (0.8, 0.8, 0.8):
        d = sim.step(distress=x)
    assert d.mode is Mode.HANDOFF


def _agent(answer_end):
    cfg = load_config()
    c = cfg.model_copy(update={"turns": cfg.turns.model_copy(update={"first_line_delay_s": 0.0})})
    a = CollectorAgent(c, TTS(TTSConfig(backend="silent")), NullPlayer())
    rows, clock = [], {"t": 0.0}
    a.attach(lambda: None, lambda: None, lambda: clock["t"], rows.append, answer_end)
    return a, rows, clock


def _tick(t, speech, silence=0.0, raw=None, state=None):
    return {"kind": "tick", "t": t, "is_speech": speech, "silence_run_s": silence, "mode": "normal",
            "executed": "continue", "distress_prob": 0.1, "pred": "calm", "distress_raw": raw, "state_raw": state}


def _answer(a, rows, clock, t0, raws, state="agitated"):
    a.player._until = 0.0
    a._step(0.0)  # finish the agent's line
    clock["t"] = t0
    a.listen_since = t0 - 1
    for i, r in enumerate(raws):
        a._observe(_tick(t0 + i, True, raw=r, state=state))
    a._observe(_tick(t0 + len(raws), False, silence=2.0))
    return [r for r in rows if r.get("event") == "borrower_turn_end"][-1]


def test_agent_averages_each_answer_and_follows_the_verdict():
    seen = []

    def answer_end(avg, n, t):
        seen.append((avg, n))
        return "handoff" if avg is not None and avg >= 0.6 and n >= 3 else "normal"

    a, rows, clock = _agent(answer_end)
    a._observe(_tick(0.5, False))
    a._step(0.0)  # greeting
    turn = _answer(a, rows, clock, 5.0, [0.2, 0.3, 0.9, 0.2])
    assert abs(seen[-1][0] - 0.4) < 1e-9 and seen[-1][1] == 4
    assert turn["answer_mode"] == "normal" and turn["answer_state"] == "agitated"
    assert a.line.kind == "script"
    _answer(a, rows, clock, 20.0, [0.7, 0.8, 0.6])
    assert a.line.kind == "handoff"
