"""Fail-safe paths through the whole pipeline, not just the controller.

Each test breaks one component on purpose and checks that the call still ends in a safe place:
the executed action is always inside the controller's mask, upstream failures become a handoff,
and the optional parts (forecaster, ranker, LLM explanations) can fail without changing a decision.
The controller-level fault tests are in ``test_safety_faults.py``.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from audio_helpers import SR, energy_cfg
from test_pipeline import CALM, StubTracker, hops

from air.audio.frontend import FrontEnd
from air.contracts import ACTION_STRICTNESS, Action, EmoteState, Forecast, Mode
from air.forecast import GuardedForecaster
from air.pipeline import CallPipeline


def make(curve=lambda t: 0.1, **kw) -> CallPipeline:
    fe = FrontEnd("c1", energy_cfg())
    return CallPipeline.create("c1", tracker=StubTracker(curve), frontend=fe, **kw)


def run(p: CallPipeline, x: np.ndarray = CALM) -> list[dict]:
    return [p.process_hop(h, s) for s, h in hops(x)]


def assert_executed_in_mask(recs: list[dict]) -> None:
    for r in recs:
        if r is not None:
            assert r["executed"] in r["allowed"].split(",")


# ------------------------------------------------------------------ audio front end
def test_front_end_crash_is_a_fault_and_hands_off():
    """A front end that starts raising mid-call must lead to a handoff, never an exception."""
    p = make()
    orig = p.fe.process_hop

    def flaky(hop):
        if p.fe.t >= 8.0:
            raise RuntimeError("sound card gone")
        return orig(hop)

    p.fe.process_hop = flaky
    recs = run(p)
    assert all(r is not None for r in recs[:8])
    assert all(r is None for r in recs[8:])  # no record for a hop the front end failed on
    assert p.faults == len(recs) - 8
    # with no new EMOTE state, the controller (whose clock keeps running) must already be in handoff
    d = p.controller.tick(p.now(25.0))
    assert d.mode is Mode.HANDOFF and d.mask.strictest() is Action.HUMAN_HANDOFF


# ------------------------------------------------------------------ EMOTE
@pytest.mark.parametrize("bad", [float("nan"), 1.7, -0.2])
def test_out_of_range_distress_from_emote_hands_off(bad):
    """A broken model output (NaN or outside 0..1) must never read as "calm"."""

    class BadTracker(StubTracker):
        def update(self, obs, audio=None):
            s = super().update(obs, audio)
            if obs.t >= 10:
                # bypass pydantic validation, as a buggy model or a corrupted message could
                return EmoteState.model_construct(**{**s.__dict__, "distress_prob": bad})
            return s

    fe = FrontEnd("c1", energy_cfg())
    p = CallPipeline.create("c1", tracker=BadTracker(), frontend=fe)
    recs = run(p)
    after = [r for r in recs if r["t"] >= 10]
    assert after and all(r["mode"] == Mode.HANDOFF.value for r in after)
    assert all(r["executed"] == Action.HUMAN_HANDOFF.value for r in after)
    assert_executed_in_mask(recs)


# ------------------------------------------------------------------ HAMILTON
def test_ranker_crash_falls_back_to_strictest_allowed_action(monkeypatch):
    """If the ranker raises, enforce() picks the strictest action the mask allows; the call goes on."""
    import air.hamilton.agent as agent

    def boom(*a, **k):
        raise RuntimeError("ranker bug")

    monkeypatch.setattr(agent, "rank", boom)
    p = make()
    recs = run(p)
    assert len(recs) == len(hops(CALM))
    for r in recs:
        assert r["proposed"] is None
        allowed = [Action(a) for a in r["allowed"].split(",")]
        strictest = max(allowed, key=ACTION_STRICTNESS.__getitem__)
        assert r["executed"] == strictest.value
    # in normal mode the strictest allowed action is still a protective one, never CONTINUE
    assert all(r["executed"] != Action.CONTINUE.value for r in recs)


def test_slow_llm_never_delays_a_tick():
    """Explanations are requested on a mode change but never awaited on the tick."""

    class SlowBackend:
        def complete(self, system, user, timeout_s):
            time.sleep(2.0)
            return {"explanation": "x", "suggested_line": "y"}

    p = make(curve=lambda t: 0.9 if t >= 12 else 0.1)
    p.hamilton.explainer.backend = SlowBackend()
    recs = run(p)
    assert any(r["mode"] == Mode.HANDOFF.value for r in recs)
    assert max(r["hamilton_ms"] for r in recs) < 500
    assert all(r["explanation"] for r in recs if r["mode"] == Mode.HANDOFF.value)  # template at once


@pytest.mark.parametrize("kind", ["down", "junk", "slow"])
def test_broken_llm_agent_changes_no_decision(kind):
    """The Qwen3 agents are optional: a dead, nonsensical or slow model must leave every decision as the
    ranker-only pipeline makes it, and the deterministic handoff brief still appears."""
    from air.hamilton.llm import ChatReply

    class Agent:
        model = "fake"

        def chat(self, messages, tools, schema, timeout_s, max_tokens, cancel=None):
            if kind == "down":
                raise ConnectionError("ollama not running")
            if kind == "slow":
                time.sleep(min(timeout_s, 0.3))
                raise TimeoutError
            return ChatReply('{"action": "continue", "script_line": "Pay now.", "offer_plan_id": "x"}')

    curve = lambda t: 0.9 if t >= 14 else (0.6 if t >= 8 else 0.1)  # noqa: E731
    ref = run(make(curve=curve))
    p = make(curve=curve)
    from air.hamilton import Hamilton

    p.hamilton = Hamilton(p.hamilton.cfg, use_configured_backend=False, agent_backend=Agent())
    recs = run(p)
    p.close()
    assert [r["executed"] for r in recs] == [r["executed"] for r in ref]
    assert all(r["proposal_source"] == "ranker" for r in recs)
    assert max(r["hamilton_ms"] for r in recs) < 200
    assert any(r.get("handoff_brief") for r in recs if r["mode"] == Mode.HANDOFF.value)
    assert_executed_in_mask(recs)


# ------------------------------------------------------------------ forecaster
class _Crashing:
    def reset(self) -> None:
        pass

    def update(self, state, t):
        raise RuntimeError("forecaster bug")


class _Garbage:
    def reset(self) -> None:
        pass

    def update(self, state, t):
        return Forecast.model_construct(p_distress_5s=float("nan"), p_distress_15s=2.0, p_distress_30s=-1.0)


@pytest.mark.parametrize("inner", [_Crashing(), _Garbage()], ids=["crashing", "garbage"])
def test_broken_forecaster_changes_no_decision(inner):
    """The forecast is advisory: a crashing or nonsensical forecaster must not change any decision."""
    curve = lambda t: 0.9 if 12 <= t < 18 else 0.1  # noqa: E731
    ref = run(make(curve=curve, forecast=False))
    p = make(curve=curve, forecast=False)
    p.forecaster = GuardedForecaster(inner)
    recs = run(p)
    keys = ("mode", "rule", "executed", "distress_prob")
    assert [tuple(r[k] for k in keys) for r in recs] == [tuple(r[k] for k in keys) for r in ref]
    assert not p.forecaster.active  # disabled itself after repeated failures


# ------------------------------------------------------------------ whole call
def test_every_tick_executes_an_allowed_action_under_random_faults():
    """Random EMOTE crashes over a call: every record still executes an action from its own mask."""
    rng = np.random.default_rng(0)
    fail = set(rng.choice(np.arange(5, 25), size=6, replace=False).tolist())

    class Flaky(StubTracker):
        def update(self, obs, audio=None):
            if int(obs.t) in fail:
                raise RuntimeError("intermittent")
            return super().update(obs, audio)

    fe = FrontEnd("c1", energy_cfg())
    p = CallPipeline.create("c1", tracker=Flaky(), frontend=fe)
    recs = run(p)
    assert_executed_in_mask(recs)
    first_fault = min(fail)
    assert all(r["mode"] == Mode.HANDOFF.value for r in recs if r["t"] >= first_fault)  # handoff latches


def test_audio_dropout_for_the_rest_of_the_call_hands_off():
    """A dead line (digital silence) is a quality failure, not a quiet caller."""
    x = CALM.copy()
    x[12 * SR :] = 0.0
    recs = run(make(), x)
    assert recs[-1]["mode"] == Mode.HANDOFF.value
    assert_executed_in_mask(recs)
