"""Fault injection: every failure must end in handoff within 3 s."""

import threading
import time

import pytest
from safety_helpers import CFG, Sim, state

from air.contracts import Action, EmoteState, Mode, Rule
from air.safety import SafetyConfig, SafetyController, SafetyLoop

MAX_HANDOFF_S = 3.0


def time_to_handoff(sim: Sim, dt: float = CFG.watchdog_interval_s) -> float:
    t0 = sim.now
    while sim.now - t0 < 30:
        if sim.idle(dt).mode is Mode.HANDOFF:
            return sim.now - t0
    raise AssertionError("never handed off")


def test_emote_dies_handoff_within_3s():
    sim = Sim()
    for _ in range(20):
        sim.step()
    assert time_to_handoff(sim) <= MAX_HANDOFF_S
    assert sim.ctl.last_decision.rule is Rule.FAILSAFE


def test_no_first_update_hands_off_after_grace():
    sim = Sim()
    t = time_to_handoff(sim)
    assert CFG.startup_grace_s < t <= CFG.startup_grace_s + CFG.watchdog_interval_s


def test_stuck_seq_does_not_refresh_watchdog():
    sim = Sim()
    sim.step()
    frozen = state(0)
    for _ in range(12):
        sim.now += 0.25
        sim.ctl.observe(frozen, sim.now)
        d = sim.ctl.tick(sim.now)
    assert d.mode is Mode.HANDOFF


@pytest.mark.parametrize("field,value", [
    ("distress_prob", float("nan")),
    ("confidence", float("inf")),
    ("arousal", 3.0),
    ("audio_reliability", None),
])
def test_bad_values_hand_off_immediately(field, value):
    sim = Sim()
    sim.step()
    bad = EmoteState.model_construct(**{**state(5).__dict__, field: value})
    sim.now += 1
    sim.ctl.observe(bad, sim.now)
    d = sim.ctl.tick(sim.now)
    assert d.mode is Mode.HANDOFF and d.rule is Rule.FAILSAFE and field in d.reason


@pytest.mark.parametrize("junk", [None, {"distress_prob": 0.1}, "calm", 42])
def test_wrong_types_hand_off(junk):
    sim = Sim()
    sim.step()
    sim.ctl.observe(junk, sim.now)
    assert sim.ctl.tick(sim.now).mode is Mode.HANDOFF


def test_call_id_mismatch_hands_off():
    sim = Sim()
    sim.step()
    sim.ctl.observe(state(9, call_id="other"), sim.now)
    assert sim.ctl.tick(sim.now).mode is Mode.HANDOFF


def test_reported_exception_hands_off():
    sim = Sim()
    sim.step()
    sim.ctl.report_fault("RuntimeError in forecaster")
    d = sim.ctl.tick(sim.now)
    assert d.mode is Mode.HANDOFF and "forecaster" in d.reason


def test_bad_audio_for_10s_hands_off():
    sim = Sim()
    for i in range(10):
        d = sim.step(reliability=0.1)
        assert d.mode is not Mode.HANDOFF, i
    d = sim.step(reliability=0.1)
    assert d.mode is Mode.HANDOFF and d.rule is Rule.FAILSAFE


def test_silence_spells_of_bad_audio_reset():
    sim = Sim()
    for _ in range(3):
        for _ in range(9):
            sim.step(reliability=0.1)
        d = sim.step(reliability=0.9)
    assert d.mode is Mode.NORMAL


def test_internal_controller_error_hands_off(monkeypatch):
    sim = Sim()
    sim.step()

    def boom(now):
        raise ZeroDivisionError("bug")

    monkeypatch.setattr(sim.ctl, "_rules", boom)
    d = sim.ctl.tick(sim.now + 1)
    assert d.mode is Mode.HANDOFF and d.mask.strictest() is Action.HUMAN_HANDOFF


def test_real_thread_worker_killed_hands_off_within_3s():
    """End to end with real time: a producer thread feeds the loop, then dies."""
    ctl = SafetyController(SafetyConfig(), call_id="c", now=time.monotonic())
    stop = threading.Event()
    decisions = []

    with SafetyLoop(ctl, on_decision=decisions.append) as loop:
        def producer():
            seq = 0
            while not stop.is_set():
                loop.submit(state(seq))
                seq += 1
                stop.wait(0.2)

        th = threading.Thread(target=producer)
        th.start()
        time.sleep(1.0)
        assert loop.latest.mode is Mode.NORMAL
        stop.set()
        th.join()
        killed = time.monotonic()
        while loop.latest.mode is not Mode.HANDOFF and time.monotonic() - killed < 5:
            time.sleep(0.05)
        elapsed = time.monotonic() - killed
    assert loop.latest.mode is Mode.HANDOFF
    assert elapsed <= MAX_HANDOFF_S, elapsed


def test_broken_consumer_does_not_stop_watchdog():
    ctl = SafetyController(SafetyConfig(startup_grace_s=0.3), call_id="c", now=time.monotonic())

    def bad(_):
        raise RuntimeError("dashboard crashed")

    with SafetyLoop(ctl, on_decision=bad, interval_s=0.05) as loop:
        time.sleep(0.6)
    assert loop.consumer_errors > 3
    assert ctl.last_decision.mode is Mode.HANDOFF
