"""HAMILTON ranker: stays inside the mask, deterministic, sensible orderings, < 1 ms."""

import math
import time

import pytest
from hypothesis import given
from hypothesis import strategies as st

from air.contracts import (
    ACTION_STRICTNESS,
    MODE_MASKS,
    Action,
    ActionMask,
    EmoteState,
    EmotionState,
    Forecast,
    Mode,
    Rule,
    SafetyDecision,
    enforce,
)
from air.hamilton import SCRIPT_STEPS, Hamilton, extract_features, load_config, rank
from air.hamilton.ranker import Features

CFG = load_config()

masks = st.frozensets(st.sampled_from(list(Action)), min_size=1).map(lambda s: ActionMask(allowed=s))
unit = st.floats(0.0, 1.0)
steps = st.one_of(st.none(), st.sampled_from(SCRIPT_STEPS))


def state(distress: float, p15: float | None = None, t: float = 1.0) -> EmoteState:
    return EmoteState(
        call_id="c", seq=0, t=t, arousal=0.0, valence=0.0, state=EmotionState.CALM,
        distress_prob=distress, confidence=0.9, audio_reliability=0.9,
        forecast=None if p15 is None else Forecast(p_distress_5s=p15, p_distress_15s=p15, p_distress_30s=p15),
        evidence={"f0": 1.8, "loudness": -0.2, "speech_rate": -1.1},
    )


def decision(mode: Mode, t: float = 1.0, mask: ActionMask | None = None) -> SafetyDecision:
    return SafetyDecision(call_id="c", t=t, mode=mode, mask=mask or MODE_MASKS[mode], rule=Rule.NORMAL, reason="r")


@given(masks, unit, unit, st.one_of(st.none(), st.floats(0, 1e6)), steps)
def test_ranking_only_contains_mask_actions(mask, d, p15, since, step):
    r = rank(mask, extract_features(state(d, p15), since, step, CFG), CFG)
    assert set(r.ordered) == set(mask.allowed)
    assert r.best in mask
    assert all(math.isfinite(s) for s in r.scores.values())


@given(masks, unit, unit, st.one_of(st.none(), st.floats(0, 1e6)), steps, st.sampled_from(list(Mode)))
def test_agent_executes_only_allowed_actions(mask, d, p15, since, step, mode):
    h = Hamilton(CFG, use_configured_backend=False)
    out = h.step(decision(mode, mask=mask), state(d, p15), step)
    assert out.executed in mask
    assert out.executed == enforce(mask, out.proposed)


@given(masks, unit, unit, steps)
def test_deterministic(mask, d, p15, step):
    f = extract_features(state(d, p15), 5.0, step, CFG)
    assert rank(mask, f, CFG) == rank(mask, f, CFG)


def test_ties_go_to_stricter_action():
    flat = CFG.model_copy(update={"weights": {a: CFG.weights[a].model_copy(
        update={"bias": 0.0, "distress": 0.0, "forecast_rise": 0.0, "recency": 0.0, "step": {}}) for a in Action}})
    r = rank(MODE_MASKS[Mode.NORMAL], Features(0.5, 0.0, 0.0, None), flat)
    assert r.ordered == tuple(sorted(Action, key=ACTION_STRICTNESS.__getitem__, reverse=True))


def test_calm_caller_continues():
    assert rank(MODE_MASKS[Mode.NORMAL], extract_features(state(0.05, 0.05), None, "reminder", CFG), CFG).best \
        is Action.CONTINUE


def test_rising_distress_moves_away_from_continue():
    calm = rank(MODE_MASKS[Mode.NORMAL], extract_features(state(0.1, 0.1), None, "reminder", CFG), CFG)
    rising = rank(MODE_MASKS[Mode.NORMAL], extract_features(state(0.35, 0.7), None, "reminder", CFG), CFG)
    assert calm.best is Action.CONTINUE and rising.best is not Action.CONTINUE


def test_deescalate_mode_prefers_restructuring_during_payment_talk_unless_just_deescalated():
    m = MODE_MASKS[Mode.DEESCALATE]
    assert rank(m, extract_features(state(0.4, 0.4), None, "payment_discussion", CFG), CFG).best \
        is Action.OFFER_RESTRUCTURING
    assert rank(m, extract_features(state(0.4, 0.4), 0.0, "payment_discussion", CFG), CFG).best \
        is Action.SLOW_DOWN


def test_missing_state_is_pessimistic():
    f = extract_features(None, None, None, CFG)
    assert f.distress == CFG.missing_state_distress
    assert rank(MODE_MASKS[Mode.NORMAL], f, CFG).best is not Action.CONTINUE


def test_recency_decays():
    a = extract_features(state(0.2), 0.0, None, CFG).recency
    b = extract_features(state(0.2), CFG.recency_tau_s, None, CFG).recency
    assert a == pytest.approx(1.0) and b == pytest.approx(math.exp(-1))
    assert extract_features(state(0.2), None, None, CFG).recency == 0.0


def test_ranker_failure_falls_back_to_strictest(monkeypatch):
    from air.hamilton import agent

    monkeypatch.setattr(agent, "rank", lambda *a, **k: 1 / 0)
    out = Hamilton(CFG, use_configured_backend=False).step(decision(Mode.NORMAL), state(0.1))
    assert out.proposed is None and out.executed is Action.HUMAN_HANDOFF


def test_rank_under_1ms():
    m = MODE_MASKS[Mode.NORMAL]
    f = extract_features(state(0.3, 0.5), 4.0, "negotiation", CFG)
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        rank(m, f, CFG)
    per_call_ms = (time.perf_counter() - t0) * 1000 / n
    assert per_call_ms < 1.0, per_call_ms


def test_config_rejects_unknown_step_and_missing_action(tmp_path):
    from pydantic import ValidationError

    from air.hamilton.config import HamiltonConfig

    data = CFG.model_dump(mode="json")
    data["weights"]["continue"]["step"]["smalltalk"] = 1.0
    with pytest.raises(ValidationError):
        HamiltonConfig(**data)
    data = CFG.model_dump(mode="json")
    del data["weights"]["human_handoff"]
    with pytest.raises(ValidationError):
        HamiltonConfig(**data)
