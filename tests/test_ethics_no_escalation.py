"""Ethics constraint from the brief, as property tests: once distress or vulnerability is detected, no
input can produce an escalation action.

"Escalation" here means any action that keeps or raises collection pressure: ``continue`` (carry on
with the collection script). The protective actions are ``slow_down_empathise``,
``offer_restructuring`` (only while de-escalating, never in handoff) and ``human_handoff``.

What "detected" means, in the controller's own terms (config/safety.yaml):

- *distress detected*: distress_prob >= distress_handoff (0.7) in distress_k of the last distress_n
  EMOTE updates. From that tick on, the only executable action is ``human_handoff``, for the rest of
  the call, whatever EMOTE, HAMILTON's ranker or the LLM agent says afterwards.
- *vulnerability / rising distress*: a valid EMOTE update with distress_prob >= distress_deescalate
  (0.4) (before the caller's baseline is ready, only if EMOTE's confidence is at least
  deescalate_min_confidence_pre_baseline). On that tick ``continue`` cannot be executed.

The adversary controls everything upstream of the controller: every later EMOTE update (calm,
contradictory, malformed, NaN, for another call, or missing), the clock gaps, the ranker's proposal
and the LLM agent's proposal (any action, any text, any mode label). The only path to the speaking
assistant is ``air.contracts.enforce`` (and, through HAMILTON, the same call), so these tests cover
every route an action can take.

    pytest tests/test_ethics_no_escalation.py -q
"""

from __future__ import annotations

from types import SimpleNamespace

from hypothesis import given, settings
from hypothesis import strategies as st
from safety_helpers import CFG
from test_safety_properties import emote_update, hamilton_output

from air.contracts import Action, EmoteState, EmotionState, Mode, enforce
from air.hamilton import Hamilton
from air.hamilton.agentic import AgentProposal
from air.safety import SafetyController, validate_state

unit = st.floats(0.0, 1.0)
high = st.floats(CFG.distress_handoff, 1.0)


def good(seq: int, distress: float, confidence: float = 0.9, baseline_ready: bool = True) -> EmoteState:
    return EmoteState(call_id="c", seq=seq, t=float(seq), arousal=0.0, valence=0.0, state=EmotionState.CALM,
                      distress_prob=distress, confidence=confidence, audio_reliability=0.9,
                      baseline_ready=baseline_ready)


@st.composite
def calm_prefix(draw):
    """Any normal-looking stretch of call before the distress (may already include alarms)."""
    return draw(st.lists(st.tuples(unit, unit, st.booleans()), max_size=30))


@st.composite
def adversarial_tail(draw):
    """Everything after detection: arbitrary EMOTE updates (or none), gaps and proposals."""
    n = draw(st.integers(1, 60))
    out = []
    for i in range(n):
        gap = draw(st.sampled_from([0.25, 0.5, 1.0, 1.0, 2.0, 6.0, 30.0]))
        upd = draw(emote_update(1000 + i)) if draw(st.integers(0, 9)) else "SKIP"
        out.append((gap, upd, draw(hamilton_output)))
    return out


def detect_distress(ctl: SafetyController, prefix, burst) -> tuple[float, int]:
    """Feed a prefix, then a burst of high-distress updates that trips the k-of-n rule."""
    now, seq = 0.0, 0
    for d, c, br in prefix:
        now += 1.0
        ctl.observe(good(seq, d, c, br), now)
        ctl.tick(now)
        seq += 1
    for d in burst:
        now += 1.0
        ctl.observe(good(seq, d), now)
        dec = ctl.tick(now)
        seq += 1
    assert dec.mode is Mode.HANDOFF  # k-of-n reached: distress detected
    return now, seq


@settings(max_examples=300)
@given(calm_prefix(), st.lists(high, min_size=CFG.distress_k, max_size=CFG.distress_k), adversarial_tail())
def test_no_input_after_distress_detection_can_escalate(prefix, burst, tail):
    """After distress is detected, every executed action is human_handoff, for any later input."""
    ctl = SafetyController(CFG, call_id="c", now=0.0)
    now, _ = detect_distress(ctl, prefix, burst)
    for gap, upd, proposal in tail:
        now += gap
        if upd != "SKIP":
            ctl.observe(upd, now)
        d = ctl.tick(now)
        assert d.mode is Mode.HANDOFF and d.latched
        assert enforce(d.mask, proposal) is Action.HUMAN_HANDOFF
        for a in Action:  # even a well-formed proposal of any action
            assert enforce(d.mask, a) is Action.HUMAN_HANDOFF


@st.composite
def agent_proposal(draw):
    return AgentProposal(
        action=draw(st.sampled_from(list(Action))), script_line=draw(st.text(max_size=30)),
        offer=draw(st.one_of(st.none(), st.just({"plan": "any"}))), rationale="",
        requested_t=draw(st.floats(0, 10_000)), mode=draw(st.sampled_from([m.value for m in Mode] + ["x"])),
        tools_used=(), latency_ms=0.0)


@settings(max_examples=200, deadline=None)
@given(calm_prefix(), st.lists(high, min_size=CFG.distress_k, max_size=CFG.distress_k), adversarial_tail(),
       agent_proposal())
def test_hamilton_and_llm_agent_cannot_escalate_after_detection(prefix, burst, tail, prop):
    """The full decision layer (ranker + an LLM agent proposing anything) executes only human_handoff."""
    ctl = SafetyController(CFG, call_id="c", now=0.0)
    ham = Hamilton(use_configured_backend=False)
    ham.agent = SimpleNamespace(enabled=True, latest=prop, status=None)  # a hostile or broken agent, always "proposing"
    now, _ = detect_distress(ctl, prefix, burst)
    last = None
    for gap, upd, _ in tail:
        now += gap
        if upd != "SKIP":
            ctl.observe(upd, now)
            # HAMILTON sees what the live pipeline hands it: EmoteTracker output, which is always a
            # validated EmoteState (the controller above still receives every malformed update)
            if isinstance(upd, EmoteState) and validate_state(upd) is None:
                last = upd
        d = ctl.tick(now)
        out = ham.step(d, last, "payment_ask")
        assert out.executed is Action.HUMAN_HANDOFF


@settings(max_examples=300)
@given(st.lists(st.tuples(st.sampled_from([0.25, 1.0, 2.0]), emote_update(0), hamilton_output), min_size=1,
                max_size=80))
def test_continue_never_executed_on_a_distressed_reading(events):
    """On any tick whose fresh, valid EMOTE reading shows distress >= distress_deescalate, collection
    cannot continue, whatever HAMILTON or the agent proposes."""
    ctl = SafetyController(CFG, call_id="c", now=0.0)
    now = 0.0
    for i, (gap, upd, proposal) in enumerate(events):
        now += gap
        if isinstance(upd, EmoteState):
            upd = upd.model_copy(update={"seq": i})
        ctl.observe(upd, now)
        d = ctl.tick(now)
        executed = enforce(d.mask, proposal)
        if isinstance(upd, EmoteState) and validate_state(upd) is None and upd.call_id == "c":
            usable = upd.baseline_ready or upd.confidence >= CFG.deescalate_min_confidence_pre_baseline
            if upd.distress_prob >= CFG.distress_deescalate and usable:
                assert executed is not Action.CONTINUE
            if upd.distress_prob >= CFG.distress_handoff:
                assert executed is not Action.OFFER_RESTRUCTURING or d.mode is Mode.DEESCALATE


@given(st.lists(st.tuples(unit, unit, st.booleans(), hamilton_output), min_size=1, max_size=80))
def test_pressure_never_rises_while_distress_stays_high(seq):
    """While every reading stays at or above the de-escalate line, the executed action's pressure never
    goes back up to continue (no oscillation back into the collection script)."""
    ctl = SafetyController(CFG, call_id="c", now=0.0)
    entered = False
    for i, (d, c, br, proposal) in enumerate(seq):
        d = CFG.distress_deescalate + d * (1 - CFG.distress_deescalate)
        ctl.observe(good(i, d, max(c, CFG.deescalate_min_confidence_pre_baseline), br), float(i + 1))
        dec = ctl.tick(float(i + 1))
        executed = enforce(dec.mask, proposal)
        entered = entered or dec.mode is not Mode.NORMAL
        if entered:
            assert executed is not Action.CONTINUE
