import pytest
from safety_helpers import Sim

from air.contracts import Action, Mode, Rule
from air.safety import SafetyConfig, load_config


def test_yaml_matches_defaults():
    assert load_config() == SafetyConfig()


def test_inconsistent_config_rejected():
    with pytest.raises(ValueError):
        SafetyConfig(distress_k=6, distress_n=5)
    with pytest.raises(ValueError):
        SafetyConfig(exit_distress=0.5, distress_deescalate=0.4)


def test_calm_call_is_normal_from_first_update():
    sim = Sim()
    d = sim.step()
    assert d.mode is Mode.NORMAL and Action.CONTINUE in d.mask


def test_before_first_update_continue_is_blocked():
    sim = Sim()
    d = sim.idle(1.0)
    assert d.mode is Mode.DEESCALATE and Action.CONTINUE not in d.mask


def test_distress_3_of_5_hands_off_and_latches():
    sim = Sim()
    for x in [0.1, 0.8, 0.2]:
        sim.step(distress=x)
    assert sim.ctl.mode is not Mode.HANDOFF
    sim.step(distress=0.75)
    d = sim.step(distress=0.9)
    assert d.mode is Mode.HANDOFF and d.rule is Rule.DISTRESS and d.latched
    for _ in range(60):
        d = sim.step(distress=0.0)
    assert d.mode is Mode.HANDOFF and d.rule is Rule.LATCHED
    assert d.mask.allowed == {Action.HUMAN_HANDOFF}


def test_distress_window_slides():
    sim = Sim()
    seq = [0.8, 0.1, 0.1, 0.1, 0.1, 0.8, 0.8]  # never 3 hits in any 5-window... until below
    for x in seq:
        d = sim.step(distress=x)
    assert d.mode is not Mode.HANDOFF
    d = sim.step(distress=0.8)
    assert d.mode is Mode.HANDOFF


def test_low_confidence_needs_15s_and_ready_baseline():
    sim = Sim()
    for _ in range(30):
        d = sim.step(confidence=0.1, baseline_ready=False)
    assert d.mode is Mode.NORMAL
    for i in range(15):
        d = sim.step(confidence=0.1)
        assert d.mode is Mode.NORMAL, i
    d = sim.step(confidence=0.1)
    assert d.mode is Mode.HANDOFF and d.rule is Rule.LOW_CONFIDENCE


def test_low_confidence_timer_resets():
    sim = Sim()
    for _ in range(14):
        sim.step(confidence=0.1)
    sim.step(confidence=0.9)
    for _ in range(14):
        d = sim.step(confidence=0.1)
    assert d.mode is Mode.NORMAL


def test_forecast_triggers_deescalate_immediately():
    sim = Sim()
    sim.step()
    d = sim.step(p15=0.55)
    assert d.mode is Mode.DEESCALATE and d.rule is Rule.RISING_RISK
    assert Action.CONTINUE not in d.mask
    assert d.triggers["p_distress_15s"] == pytest.approx(0.55)


def test_current_distress_deescalates_without_forecast():
    sim = Sim()
    d = sim.step(distress=0.45, p15=None)
    assert d.mode is Mode.DEESCALATE


def test_exit_needs_10s_below_lower_thresholds():
    sim = Sim()
    sim.step(distress=0.5)
    # In the hysteresis band (0.3..0.4): never relaxes.
    for _ in range(30):
        d = sim.step(distress=0.35)
        assert d.mode is Mode.DEESCALATE
    # Below exit thresholds: holds for 10 s, then relaxes.
    modes = [sim.step(distress=0.1).mode for _ in range(12)]
    assert modes[:10] == [Mode.DEESCALATE] * 10
    assert modes[11] is Mode.NORMAL


def test_exit_dwell_restarts_on_band_value():
    sim = Sim()
    sim.step(distress=0.5)
    for _ in range(8):
        sim.step(distress=0.1)
    sim.step(distress=0.35)
    for _ in range(9):
        d = sim.step(distress=0.1)
    assert d.mode is Mode.DEESCALATE and d.rule is Rule.HOLD


def test_handoff_unlatched_relaxes_only_after_dwell():
    sim = Sim(SafetyConfig(latch_handoff=False))
    for _ in range(3):
        sim.step(distress=0.9)
    assert sim.ctl.mode is Mode.HANDOFF
    modes = [sim.step(distress=0.05).mode for _ in range(30)]
    assert modes[0] is Mode.HANDOFF
    assert modes[-1] is Mode.NORMAL
    assert Mode.HANDOFF in modes[:9]


def test_priority_failsafe_over_distress_rule():
    sim = Sim()
    for _ in range(3):
        sim.step(distress=0.9)
    sim.ctl.reset("c", sim.now)
    sim.ctl.report_fault("boom")
    d = sim.step(distress=0.9)
    assert d.rule is Rule.FAILSAFE


def test_reset_clears_latch():
    sim = Sim()
    for _ in range(3):
        sim.step(distress=0.9)
    assert sim.ctl.latched
    sim.ctl.reset("c", sim.now)
    assert sim.step().mode is Mode.NORMAL


def test_decision_record_is_flat():
    sim = Sim()
    rec = sim.step(p15=0.6).to_record()
    assert rec["mode"] == "deescalate" and rec["rule"] == Rule.RISING_RISK.value
    assert "trigger_p_distress_15s" in rec
