"""HAMILTON's LLM agents with scripted fake models: tool loop, deterministic validation, fallbacks, brief.

No real LLM is needed. Every test checks the promise that matters: whatever the model does (answers,
stalls, crashes, returns junk, proposes something unsafe), the executed action stays inside the safety
controller's mask, is never less careful than the ranker except for a validated offer, and the tick
never waits for the model.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from air.contracts import (
    ACTION_STRICTNESS,
    MODE_MASKS,
    Action,
    EmoteState,
    EmotionState,
    Forecast,
    Mode,
    Rule,
    SafetyDecision,
)
from air.hamilton import Hamilton, load_config
from air.hamilton.agentic import (
    AgentProposal,
    AgentTrace,
    HamiltonAgent,
    HandoffBriefer,
    check_reply,
    template_brief,
    validate_proposal,
)
from air.hamilton.llm import Cancelled, ChatReply, ToolCall
from air.hamilton.tools import AgentSnapshot, HistoryPoint, eligible_plans, load_mock, run_tool

CFG = load_config()
ACFG = CFG.agent.model_copy(update={"timeout_s": 2.0, "brief_timeout_s": 1.0, "min_interval_s": 0.0})
BANNED = tuple(CFG.explanation.banned_phrases)
ALL = ("continue", "human_handoff", "offer_restructuring", "slow_down_empathise")


def snap(mode="deescalate", ranker="slow_down_empathise", allowed=None, t=60.0, **kw) -> AgentSnapshot:
    hist = tuple(HistoryPoint(float(s), 0.1 + 0.008 * s, "calm" if s < 30 else "agitated", 0.8) for s in range(61))
    base = dict(t=t, mode=mode, rule="4_rising_risk", reason="r",
                allowed=allowed or tuple(sorted(a.value for a in MODE_MASKS[Mode(mode)].allowed)),
                ranker_action=ranker, executed=ranker, script_step="payment_discussion", state="agitated",
                distress=0.58, confidence=0.8, arousal=0.4, valence=-0.3, top_deviations=(("pitch", 2.0),),
                forecast=(0.6, 0.65, 0.7), history=hist, actions_tried=((1.0, "continue"), (40.0, ranker)),
                trigger="mode_change")
    base.update(kw)
    return AgentSnapshot(**base)


class FakeChat:
    """Scripted chat model: a list of replies (ChatReply or Exception), one per call."""

    model = "fake-qwen"

    def __init__(self, replies, delay=0.0):
        self.replies, self.delay = list(replies), delay
        self.calls: list[dict] = []

    def chat(self, messages, tools, schema, timeout_s, max_tokens, cancel=None):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools, "schema": schema})
        end = time.monotonic() + self.delay
        while time.monotonic() < end:
            if cancel is not None and cancel.is_set():
                raise Cancelled
            if time.monotonic() > end - 0.001:
                break
            time.sleep(0.01)
        if self.delay > timeout_s:
            raise TimeoutError
        r = self.replies.pop(0) if self.replies else ChatReply("{}")
        if isinstance(r, Exception):
            raise r
        return r


def final(action="offer_restructuring", plan="TENURE_EXT_12M", line="We could lower your EMI to 6587 a month.",
          why="Distress is moderate and the EMI is the problem.") -> ChatReply:
    return ChatReply(json.dumps({"action": action, "script_line": line, "offer_plan_id": plan, "rationale": why}))


TOOLS_ROUND = ChatReply("", (ToolCall("get_emote_history", {"seconds": 30}), ToolCall("get_restructuring_options", {}),
                             ToolCall("get_borrower_account", {})))


def run_agent(replies, s=None, delay=0.0):
    tr = AgentTrace()
    fake = FakeChat(replies, delay)
    a = HamiltonAgent(ACFG, fake, tr, BANNED)
    a.request(s or snap())
    assert a.wait_idle(5)
    return a, tr.drain(), fake


# ------------------------------------------------------------------------------------------- tools
def test_mock_policy_is_labelled_and_plans_are_deterministic():
    m = load_mock()
    assert "MOCK" in m["label"]
    plans = eligible_plans(m)
    ids = [p["plan_id"] for p in plans]
    assert ids == ["TENURE_EXT_6M", "TENURE_EXT_12M", "EMI_HOLIDAY_1M", "ARREARS_SPLIT_3M", "ARREARS_SPLIT_6M",
                   "LATE_FEE_WAIVER"]
    emi = m["account"]["monthly_emi"]
    for p in plans:
        if p["kind"] == "tenure_extension":
            assert m["policy"]["min_emi_fraction"] * emi <= p["new_monthly_emi"] < emi
    for name in ("get_borrower_account", "get_restructuring_options"):
        assert run_tool(name, {}, snap())["mock"] is True


def test_policy_refuses_offers_past_supervisor_threshold():
    m = load_mock()
    late = {**m, "account": {**m["account"], "days_past_due": 120}}
    assert eligible_plans(late) == []


def test_tools_never_raise_and_carry_no_identifiers():
    s = snap()
    assert "error" in run_tool("delete_account", {}, s)
    h = run_tool("get_emote_history", {"seconds": "junk", "evil": 1}, s)
    assert h["from_call_time_s"] == 0 and h["direction"] == "rising" and h["points_oldest_first"]
    assert h["start"]["call_time_s"] < h["now"]["call_time_s"] and h["peak"]["call_time_s"] == 60
    assert run_tool("get_forecast", {}, s)["p_distress_15s"] == 0.65
    assert run_tool("get_forecast", {}, snap(forecast=None))["available"] is False
    dump = json.dumps([run_tool(n, {}, s) for n in ("get_emote_history", "get_forecast", "get_actions_tried",
                                                    "get_borrower_account", "get_restructuring_options")])
    assert "call_id" not in dump and "secret" not in dump


# ------------------------------------------------------------------------------------------- agent loop
def test_agent_calls_tools_then_proposes_a_validated_offer():
    a, events, fake = run_agent([TOOLS_ROUND, final()])
    p = a.latest
    assert a.status.status == "proposed"
    assert p.action is Action.OFFER_RESTRUCTURING and p.offer["plan_id"] == "TENURE_EXT_12M"
    assert p.tools_used == ("get_emote_history", "get_restructuring_options", "get_borrower_account")
    kinds = [e.kind for e in events]
    assert kinds.count("tool_call") == 3 and kinds.count("tool_result") == 3 and kinds[-1] == "proposal"
    # tool results went back to the model as tool messages, and the facts carry no call id
    second = fake.calls[1]["messages"]
    assert sum(m["role"] == "tool" for m in second) == 3
    assert "call_id" not in second[1]["content"]
    assert fake.calls[0]["tools"] and len(fake.calls[0]["tools"]) == 5


def test_agent_forces_a_structured_answer_after_max_rounds():
    loop = [TOOLS_ROUND] * ACFG.max_rounds + [final("slow_down_empathise", "none", "Take your time.")]
    a, _, fake = run_agent(loop)
    assert a.latest.action is Action.SLOW_DOWN
    assert fake.calls[-1]["tools"] is None and fake.calls[-1]["schema"] is not None


@pytest.mark.parametrize("reply,status", [
    (ConnectionError("ollama not running"), "error"),
    (ChatReply("I think you should slow down."), "rejected"),  # prose, then {} on the forced round
    (final(action="threaten"), "rejected"),
    (final(plan="FREE_MONEY"), "rejected"),
    (final(line="Pay now or face legal action."), "rejected"),
    (final(action="slow_down_empathise", plan="none", line="We could spread it: 3,267 extra a month."), "rejected"),
])
def test_agent_failures_leave_no_proposal(reply, status):
    a, events, _ = run_agent([reply, ChatReply("{}")])
    assert a.status.status == status and a.latest is None
    assert events[-1].kind == "error" and "ranker" in events[-1].text.lower()


def test_agent_timeout():
    a, events, _ = run_agent([final()], delay=3.0)
    assert a.status.status == "timeout" and a.latest is None


def test_check_reply_parses_fenced_json_and_rejects_offer_without_plan():
    s = snap()
    ok = check_reply({"action": "slow_down_empathise", "script_line": "No rush.", "offer_plan_id": "none",
                      "rationale": "x"}, s, BANNED)
    assert ok[0] is Action.SLOW_DOWN and ok[2] is None
    assert isinstance(check_reply({"action": "offer_restructuring", "script_line": "x", "offer_plan_id": "none",
                                   "rationale": ""}, s, BANNED), str)
    from air.hamilton.agentic import _parse_json

    assert _parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert _parse_json("nothing here") is None


# ------------------------------------------------------------------------------------------- validator
def prop(action, mode="deescalate", t=60.0, offer=True):
    o = {"plan_id": "TENURE_EXT_12M", "description": "x"} if offer and action is Action.OFFER_RESTRUCTURING else None
    return AgentProposal(action, "line", o, "why", t, mode, (), 1000.0)


def check(p, mode="deescalate", ranker=Action.SLOW_DOWN, conf=0.8, now=65.0, allowed=None):
    allowed = MODE_MASKS[Mode(mode)].allowed if allowed is None else allowed
    return validate_proposal(p, mode=mode, allowed=allowed, ranker=ranker,
                             confidence=conf, now=now, cfg=ACFG)


def test_validator_rules():
    # 2026-12-14: no restructuring offers while de-escalating (mask), whatever the model proposes
    assert not check(prop(Action.OFFER_RESTRUCTURING))[0]
    assert "mask" in check(prop(Action.OFFER_RESTRUCTURING))[1]
    # the validator's own offer rules, with a mask that would allow an offer
    wide = frozenset({Action.SLOW_DOWN, Action.OFFER_RESTRUCTURING, Action.HUMAN_HANDOFF})
    assert check(prop(Action.OFFER_RESTRUCTURING), allowed=wide) == (True, "accepted")
    assert "confidence" in check(prop(Action.OFFER_RESTRUCTURING), conf=0.2, allowed=wide)[1]
    assert not check(prop(Action.OFFER_RESTRUCTURING, offer=False), allowed=wide)[0]
    assert not check(prop(Action.OFFER_RESTRUCTURING), ranker=Action.HUMAN_HANDOFF, allowed=wide)[0]
    assert check(prop(Action.HUMAN_HANDOFF))[0]  # more careful is always fine
    assert not check(prop(Action.CONTINUE, mode="normal"), mode="normal", ranker=Action.SLOW_DOWN)[0]
    assert "mask" in check(prop(Action.CONTINUE))[1]  # not allowed in deescalate
    assert "stale" in check(prop(Action.SLOW_DOWN, mode="normal"))[1]  # mode moved on
    assert "stale" in check(prop(Action.SLOW_DOWN), now=60 + ACFG.proposal_ttl_s + 1)[1]
    assert check(None) == (False, "no proposal")


def test_validator_never_less_careful_than_ranker_exhaustive():
    for mode in Mode:
        for ranker in MODE_MASKS[mode].allowed:
            for a in Action:
                ok, _ = check(prop(a, mode=mode.value), mode=mode.value, ranker=ranker)
                if ok:
                    assert a in MODE_MASKS[mode].allowed
                    assert ACTION_STRICTNESS[a] >= ACTION_STRICTNESS[ranker] or (
                        ranker is Action.SLOW_DOWN and a is Action.OFFER_RESTRUCTURING)


# ------------------------------------------------------------------------------------------- inside Hamilton
def es(seq, d, state=EmotionState.AGITATED, conf=0.8):
    return EmoteState(call_id="secret-call-42", seq=seq, t=float(seq), arousal=0.4, valence=-0.3, state=state,
                      distress_prob=d, confidence=conf, audio_reliability=0.9,
                      forecast=Forecast(p_distress_5s=d, p_distress_15s=d, p_distress_30s=d),
                      evidence={"f0": 2.0})


def dec(mode, t, rule=Rule.RISING_RISK):
    return SafetyDecision(call_id="secret-call-42", t=t, mode=mode, mask=MODE_MASKS[mode], rule=rule, reason="r")


def ham(backend):
    cfg = CFG.model_copy(update={"agent": ACFG})
    return Hamilton(cfg, use_configured_backend=False, agent_backend=backend)


def test_validated_agent_proposal_drives_the_action_and_the_line():
    h = ham(FakeChat([TOOLS_ROUND, final()]))
    h.step(dec(Mode.NORMAL, 1.0), es(1, 0.2, EmotionState.CALM), "payment_discussion")
    out = h.step(dec(Mode.DEESCALATE, 2.0), es(2, 0.55), "payment_discussion")  # mode change triggers the agent
    assert out.proposal_source == "ranker"  # nothing waits for the model
    assert h.agent.wait_idle(5)
    out = h.step(dec(Mode.DEESCALATE, 3.0), es(3, 0.55), "payment_discussion")
    # the model proposed a restructuring offer; de-escalation never allows one, so the ranker's action stands
    assert out.executed is not Action.OFFER_RESTRUCTURING and out.proposal_source == "ranker"
    assert out.suggested_line != "We could lower your EMI to 6587 a month."
    assert "secret-call-42" not in json.dumps(h.agent.latest.__dict__, default=str)
    # the mode moves on: the proposal is stale and the ranker is back in charge
    out = h.step(dec(Mode.HANDOFF, 4.0, Rule.DISTRESS), es(4, 0.9), "payment_discussion")
    assert out.proposal_source == "ranker" and out.executed is Action.HUMAN_HANDOFF
    assert out.brief is not None and out.brief.text().startswith("Trajectory:")


def test_slow_or_broken_model_never_blocks_a_tick():
    for backend in (FakeChat([final()], delay=1.5), FakeChat([RuntimeError("boom")])):
        h = ham(backend)
        h.step(dec(Mode.NORMAL, 1.0), es(1, 0.2, EmotionState.CALM))
        t0 = time.perf_counter()
        for i in range(2, 8):
            out = h.step(dec(Mode.DEESCALATE, float(i)), es(i, 0.6))
            assert out.executed in MODE_MASKS[Mode.DEESCALATE]
        assert time.perf_counter() - t0 < 0.5
        h.close(3)


def test_handoff_cancels_agent_and_briefs():
    backend = FakeChat([final()], delay=5.0)
    h = ham(backend)
    h.step(dec(Mode.NORMAL, 1.0), es(1, 0.2, EmotionState.CALM))
    h.step(dec(Mode.DEESCALATE, 2.0), es(2, 0.6))
    time.sleep(0.1)
    t0 = time.perf_counter()
    out = h.step(dec(Mode.HANDOFF, 3.0, Rule.DISTRESS), es(3, 0.9))
    assert time.perf_counter() - t0 < 0.1
    assert h.agent.wait_idle(2)
    assert h.agent.status.status == "cancelled"
    assert out.brief.source == "template"


def test_random_model_output_never_escapes_mask_or_ranker():
    import random

    rng = random.Random(7)
    actions = [a.value for a in Action] + ["bogus"]
    plans = [p["plan_id"] for p in eligible_plans(load_mock())] + ["NOPE", "none"]
    for _ in range(30):
        replies = [final(rng.choice(actions), rng.choice(plans), "Let's go gently.") for _ in range(3)]
        h = ham(FakeChat(replies))
        modes = [Mode.NORMAL] + [rng.choice(list(Mode)[:2]) for _ in range(12)]
        for i, m in enumerate(modes, start=1):
            st = es(i, rng.random(), rng.choice(list(EmotionState)), rng.random())
            out = h.step(dec(m, float(i)), st, rng.choice(["greeting", "payment_discussion", "negotiation"]))
            assert out.executed in MODE_MASKS[m]
            if out.proposal_source == "agent" and out.ranking is not None:
                r = out.ranking.best
                assert ACTION_STRICTNESS[out.executed] >= ACTION_STRICTNESS[r] or (
                    r is Action.SLOW_DOWN and out.executed is Action.OFFER_RESTRUCTURING)
            h.agent.wait_idle(2)
        h.close(1)


# ------------------------------------------------------------------------------------------- briefing
def test_brief_template_then_llm_and_fallback():
    s = snap(mode="handoff", ranker="human_handoff")
    tb = template_brief(s)
    assert tb.trajectory.startswith("Distress went from") and "peak" in tb.trajectory and "MOCK" in tb.offer and "continue" in tb.tried

    good = ChatReply(json.dumps({"trajectory": "Calm for 30 s, then rising.", "tried": "Slowed down at 40 s.",
                                 "offer": "Offer a 12-month extension (EMI 6587)."}))
    for reply, source, status in [(good, "llm", "llm"), (ConnectionError("down"), "template", "error"),
                                  (ChatReply("not json"), "template", "rejected"),
                                  (ChatReply(json.dumps({"trajectory": "x", "tried": "y", "offer": "Go to court."})),
                                   "template", "rejected")]:
        tr = AgentTrace()
        b = HandoffBriefer(ACFG, FakeChat([reply]), tr, BANNED)
        first = b.request(s)
        assert first.status == "pending" and first.source == "template"
        assert b.wait_idle(3)
        assert (b.latest.source, b.latest.status) == (source, status)
        assert b.latest.text().count("\n") == 2


def test_no_llm_means_template_brief_and_disabled_agent():
    h = Hamilton(CFG, use_configured_backend=False)
    assert not h.agent.enabled
    h.step(dec(Mode.NORMAL, 1.0), es(1, 0.2, EmotionState.CALM))
    out = h.step(dec(Mode.HANDOFF, 2.0, Rule.DISTRESS), es(2, 0.9))
    assert out.agent_status is None and out.brief.status == "template"
    assert any(e.src == "Safety gate" for e in out.events)


def test_trace_is_thread_safe():
    tr = AgentTrace()

    def spam():
        for i in range(500):
            tr.emit(float(i), "a", "b", "signal", "x")

    ths = [threading.Thread(target=spam) for _ in range(4)]
    for th in ths:
        th.start()
    got = 0
    while any(th.is_alive() for th in ths):
        got += len(tr.drain())
    for th in ths:
        th.join()
    assert got + len(tr.drain()) == 2000


def test_busy_agent_restarts_on_fresh_facts():
    """A mode change cancels the run in flight; the next run starts from a snapshot taken when it starts."""

    class Recorder(FakeChat):
        def __init__(self):
            super().__init__([], delay=0.6)
            self.snap_times: list[float] = []

        def chat(self, messages, tools, schema, timeout_s, max_tokens, cancel=None):
            if tools:  # first round of a run: record the call time of the facts it was given
                self.snap_times.append(json.loads(messages[1]["content"].split("Call facts: ", 1)[1].split("\n")[0])
                                       ["call_time_s"])
            self.replies = [final("slow_down_empathise", "none", "Take your time.")]
            return super().chat(messages, tools, schema, timeout_s, max_tokens, cancel)

    rec = Recorder()
    h = ham(rec)
    h.cfg = h.cfg.model_copy(update={"agent": h.cfg.agent.model_copy(update={"min_restart_s": 0.0})})
    h.step(dec(Mode.NORMAL, 1.0), es(1, 0.2, EmotionState.CALM), "payment_discussion")
    h.step(dec(Mode.DEESCALATE, 2.0), es(2, 0.55))  # run 1 starts on t=2 facts
    time.sleep(0.1)
    h.step(dec(Mode.NORMAL, 3.0), es(3, 0.3, EmotionState.CALM))  # mode change while busy: cancel
    assert h.agent.wait_idle(3) and h.agent.status.status == "cancelled"
    assert "mode changed to normal" in h.agent.status.detail
    h.step(dec(Mode.NORMAL, 9.0), es(9, 0.3, EmotionState.CALM))  # free again: fresh snapshot
    assert h.agent.wait_idle(3)
    assert rec.snap_times == [2.0, 9.0]
    h.step(dec(Mode.NORMAL, 10.0), es(10, 0.3, EmotionState.CALM))
    assert h.agent.latest.requested_t == 9.0 and h.agent.latest.mode == "normal"


def test_young_run_is_not_restarted_on_mode_flicker():
    """A mode change within min_restart_s of the run's start queues instead of cancelling."""
    h = ham(FakeChat([TOOLS_ROUND, final("slow_down_empathise", "none", "Take your time.")], delay=0.5))
    h.step(dec(Mode.NORMAL, 1.0), es(1, 0.2, EmotionState.CALM), "payment_discussion")
    h.step(dec(Mode.DEESCALATE, 2.0), es(2, 0.55))  # run starts
    time.sleep(0.1)
    h.step(dec(Mode.NORMAL, 3.0), es(3, 0.3, EmotionState.CALM))  # flicker 1 s later: no cancel
    assert h.agent.wait_idle(3) and h.agent.status.status != "cancelled"
