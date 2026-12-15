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


def test_advisory_forecast_is_logged_but_never_changes_the_mode():
    sim = Sim()
    sim.step()
    d = sim.step(p15=0.95)
    assert d.mode is Mode.NORMAL and Action.CONTINUE in d.mask
    assert d.triggers["p_distress_15s"] == pytest.approx(0.95)


def test_advisory_forecast_does_not_hold_deescalate():
    sim = Sim()
    sim.step(distress=0.5)
    modes = [sim.step(distress=0.1, p15=0.45).mode for _ in range(12)]
    assert modes[-1] is Mode.NORMAL


def test_forecast_triggers_deescalate_when_policy_allows():
    sim = Sim(SafetyConfig(forecast_policy="deescalate_only"))
    sim.step()
    d = sim.step(p15=0.55)
    assert d.mode is Mode.DEESCALATE and d.rule is Rule.RISING_RISK
    assert Action.CONTINUE not in d.mask
    assert d.triggers["p_distress_15s"] == pytest.approx(0.55)


@pytest.mark.parametrize("policy", ["advisory", "deescalate_only"])
def test_malformed_forecast_is_ignored_not_a_failsafe(policy):
    from safety_helpers import state

    from air.contracts import Forecast

    sim = Sim(SafetyConfig(forecast_policy=policy))
    sim.step()
    bad = Forecast.model_construct(p_distress_5s=float("nan"), p_distress_15s=7.0, p_distress_30s=None)
    s = state(sim.seq).model_copy(update={"forecast": bad})
    sim.now += 1.0
    sim.ctl.observe(s, sim.now)
    d = sim.ctl.tick(sim.now)
    assert d.mode is Mode.NORMAL and "p_distress_15s" not in d.triggers


def test_current_distress_deescalates_without_forecast():
    sim = Sim()
    d = sim.step(distress=0.45, p15=None, baseline_ready=False)  # release-1 band before the baseline
    assert d.mode is Mode.DEESCALATE
    assert Sim().step(distress=0.55, p15=None).mode is Mode.DEESCALATE  # 0.5-0.6 band once ready


def test_exit_needs_10s_below_lower_thresholds():
    sim = Sim()
    sim.step(distress=0.5, baseline_ready=False)
    # In the hysteresis band (0.3..0.4): never relaxes.
    for _ in range(30):
        d = sim.step(distress=0.35, baseline_ready=False)
        assert d.mode is Mode.DEESCALATE
    # Below exit thresholds: holds for 10 s, then relaxes.
    modes = [sim.step(distress=0.1, baseline_ready=False).mode for _ in range(12)]
    assert modes[:10] == [Mode.DEESCALATE] * 10
    assert modes[11] is Mode.NORMAL


def test_exit_dwell_restarts_on_band_value():
    sim = Sim()
    sim.step(distress=0.5, baseline_ready=False)
    for _ in range(8):
        sim.step(distress=0.1, baseline_ready=False)
    sim.step(distress=0.35, baseline_ready=False)
    for _ in range(9):
        d = sim.step(distress=0.1, baseline_ready=False)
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
    rec = sim.step(distress=0.5, p15=0.6).to_record()
    assert rec["mode"] == "deescalate" and rec["rule"] == Rule.RISING_RISK.value
    assert "trigger_p_distress_15s" in rec


def test_unsure_reading_before_baseline_does_not_deescalate():
    sim = Sim()
    d = sim.step(distress=0.6, confidence=0.3, baseline_ready=False, p15=None)
    assert d.mode is Mode.NORMAL
    # Confident enough, or once the baseline is ready: rule 4 as before.
    assert sim.step(distress=0.6, confidence=0.4, baseline_ready=False, p15=None).mode is Mode.DEESCALATE
    sim2 = Sim()
    assert sim2.step(distress=0.6, confidence=0.3, baseline_ready=True, p15=None).mode is Mode.DEESCALATE


def test_unsure_reading_at_handoff_level_still_deescalates_and_counts_for_rule_2():
    sim = Sim()
    assert sim.step(distress=0.75, confidence=0.1, baseline_ready=False, p15=None).mode is Mode.DEESCALATE
    sim.step(distress=0.75, confidence=0.1, baseline_ready=False, p15=None)
    d = sim.step(distress=0.75, confidence=0.1, baseline_ready=False, p15=None)
    # 2026-12-15: before the baseline is ready distress only de-escalates; the hits still count once it is
    assert d.mode is Mode.DEESCALATE
    d = sim.step(distress=0.75, confidence=0.1, baseline_ready=True, p15=None)
    assert d.mode is Mode.HANDOFF and d.rule is Rule.DISTRESS


def test_held_value_counts_once_for_rule_2():
    """2026-12-15 09:13 run: one 0.89 reading held for 3 s handed off. Only fresh readings count."""
    from safety_helpers import state

    sim = Sim()
    def upd(inst):
        sim.now += 1.0
        sim.ctl.observe(state(sim.seq, distress=0.89).model_copy(update={"distress_instant": inst}), sim.now)
        sim.seq += 1
        return sim.ctl.tick(sim.now)
    modes = [upd(0.89).mode, upd(None).mode, upd(None).mode, upd(None).mode]
    assert Mode.HANDOFF not in modes


def _agitated(sim, z, ready=True, distress=0.1):
    from safety_helpers import state

    from air.contracts import AcousticIndicators, Indicator

    ind = AcousticIndicators(loudness=Indicator(value=0.5, z=z), speech_rate=Indicator(value=5.0, z=z),
                             f0=Indicator(value=200.0, z=0.5))
    s = state(sim.seq, distress=distress, baseline_ready=ready, p15=None).model_copy(update={"indicators": ind})
    sim.now += 1.0
    sim.ctl.observe(s, sim.now)
    sim.seq += 1
    return sim.ctl.tick(sim.now)


def test_voice_far_above_baseline_deescalates_after_3_of_5():
    sim = Sim()
    modes = [_agitated(sim, 3.0).mode for _ in range(3)]
    assert modes == [Mode.NORMAL, Mode.NORMAL, Mode.DEESCALATE]
    d = _agitated(sim, 3.0)
    assert d.rule is Rule.RISING_RISK and "baseline" in d.reason


def test_agitation_rule_needs_ready_baseline_and_never_hands_off():
    sim = Sim()
    assert all(_agitated(sim, 5.0, ready=False).mode is Mode.NORMAL for _ in range(6))
    sim2 = Sim()
    assert all(_agitated(sim2, 6.0).mode is not Mode.HANDOFF for _ in range(30))


def test_cause_names_what_started_the_mode_and_survives_the_hold():
    sim = Sim()
    for _ in range(3):
        _agitated(sim, 3.0)
    assert sim.ctl.cause[0] == "acoustic"
    started = sim.ctl.cause[2]
    for _ in range(3):  # voice back to baseline: holding, cause still the acoustic trigger
        d = _agitated(sim, 0.0)
    assert d.mode is Mode.DEESCALATE and d.rule is Rule.HOLD
    assert sim.ctl.cause == ("acoustic", sim.ctl.cause[1], started) and "baseline" in d.reason


def test_latched_handoff_keeps_its_cause():
    sim = Sim()
    for _ in range(4):
        _agitated(sim, 0.0, distress=0.95)
    assert sim.ctl.latched and sim.ctl.cause[0] == "model_distress"


def _inst(sim, distress, instant, ready=True):
    from safety_helpers import state

    s = state(sim.seq, distress=distress, baseline_ready=ready, p15=None).model_copy(
        update={"distress_instant": instant})
    sim.now += 1.0
    sim.ctl.observe(s, sim.now)
    sim.seq += 1
    return sim.ctl.tick(sim.now)


def test_ready_bands_deescalate_from_0_4_and_hand_off_at_0_5_on_four_of_five_readings():
    """MBRR 2026-12-15 08:15: below 0.4 normal, 0.4-0.5 de-escalate, 0.5+ hand off (4 of last 5 readings)."""
    sim = Sim()
    assert _inst(sim, 0.1, 0.1).mode is Mode.NORMAL
    assert _inst(sim, 0.35, 0.35).mode is Mode.NORMAL           # below 0.4: normal
    assert _inst(sim, 0.45, 0.9).mode is Mode.DEESCALATE        # 0.4-0.5 band
    assert _inst(sim, 0.52, 0.45).mode is Mode.DEESCALATE       # 0.45 < 0.5 does not count
    assert _inst(sim, 0.55, 0.6).mode is Mode.DEESCALATE        # two of five
    assert _inst(sim, 0.58, 0.7).mode is Mode.DEESCALATE        # three of five
    d = _inst(sim, 0.6, 0.65)                                   # four of last five, smoothed >= 0.5
    assert d.mode is Mode.HANDOFF and d.rule is Rule.DISTRESS


def test_one_blip_held_up_by_slow_decay_does_not_hand_off():
    sim = Sim()
    _inst(sim, 0.1, 0.1)
    modes = [_inst(sim, 0.7, 0.95).mode]                        # single spike
    modes += [_inst(sim, p, i).mode for p, i in ((0.68, 0.05), (0.65, 0.02), (0.62, 0.01), (0.6, None))]
    assert Mode.HANDOFF not in modes and modes[0] is Mode.DEESCALATE


def test_before_baseline_ready_release1_rules_still_apply():
    sim = Sim()
    assert _inst(sim, 0.6, 0.6, ready=False).mode is Mode.DEESCALATE
    assert _inst(sim, 0.6, 0.6, ready=False).mode is Mode.DEESCALATE  # 0.5 rule not used yet
    assert _inst(sim, 0.35, 0.35, ready=False).mode is Mode.DEESCALATE  # held (exit at 0.3, dwell)
    sim2 = Sim()
    assert _inst(sim2, 0.35, 0.35, ready=False).mode is Mode.NORMAL     # 0.35 < 0.4 pre-baseline


def test_ready_exit_needs_distress_below_0_4():
    sim = Sim()
    _inst(sim, 0.55, 0.55)
    for _ in range(15):
        d = _inst(sim, 0.45, None)
    assert d.mode is Mode.DEESCALATE  # 0.45 is inside the 0.4-0.5 hysteresis band
