"""Explanations: template always available, LLM is async, mode-change only, 3 s timeout. No LLM needed."""

import json
import threading
import time

from air.contracts import MODE_MASKS, Action, EmoteState, EmotionState, Forecast, Mode, Rule, SafetyDecision
from air.hamilton import Explainer, Hamilton, build_context, load_config
from air.hamilton.explain import validate_reply

CFG = load_config()
ECFG = CFG.explanation.model_copy(update={"timeout_s": 0.3})


class FakeLLM:
    def __init__(self, reply=None, delay=0.0, error=None):
        self.reply = reply or {"explanation": "Distress is rising. Pitch is well above baseline. Extra.",
                               "suggested_line": "Take your time, we can go slowly."}
        self.delay, self.error = delay, error
        self.calls: list[tuple[str, str]] = []

    def complete(self, system, user, timeout_s):
        self.calls.append((system, user))
        if self.delay:
            time.sleep(self.delay)
        if self.error:
            raise self.error
        return self.reply


def es(d=0.5, t=1.0):
    return EmoteState(call_id="secret-call-42", seq=1, t=t, arousal=0.4, valence=-0.3,
                      state=EmotionState.AGITATED, distress_prob=d, confidence=0.8, audio_reliability=0.9,
                      forecast=Forecast(p_distress_5s=d, p_distress_15s=min(1, d + 0.2), p_distress_30s=min(1, d + 0.3)),
                      evidence={"f0": 2.1, "speech_rate": -1.4, "loudness": 0.3, "hnr": -0.9})


def dec(mode, t=1.0, rule=Rule.RISING_RISK):
    return SafetyDecision(call_id="secret-call-42", t=t, mode=mode, mask=MODE_MASKS[mode], rule=rule, reason="r")


def ctx(mode=Mode.DEESCALATE):
    return build_context(dec(mode), Action.SLOW_DOWN, es(), 3, "reminder")


def test_prompt_json_is_compact_and_has_no_identifiers():
    c = ctx()
    payload = json.loads(c.to_prompt_json())
    assert "secret-call-42" not in c.to_prompt_json()
    assert list(payload["top_deviations_sd"]) == ["pitch", "speech rate", "voice clarity (HNR)"]
    assert payload["action"] == "slow_down_empathise"


def test_request_returns_template_immediately_then_llm():
    llm = FakeLLM(delay=0.05)
    updates = []
    ex = Explainer(ECFG, llm, on_update=updates.append)
    t0 = time.perf_counter()
    first = ex.request(ctx())
    assert time.perf_counter() - t0 < 0.02
    assert first.source == "template" and first.status == "pending" and first.text
    assert ex.wait_idle(2)
    assert ex.latest.source == "llm"
    assert ex.latest.text == "Distress is rising. Pitch is well above baseline."  # trimmed to 2 sentences
    assert updates and updates[-1] == ex.latest
    assert llm.calls[0][1].startswith("/no_think\n")


def test_timeout_keeps_template():
    ex = Explainer(ECFG, FakeLLM(delay=2.0))
    first = ex.request(ctx())
    t0 = time.perf_counter()
    assert ex.wait_idle(2)
    assert time.perf_counter() - t0 < ECFG.timeout_s + 0.3
    assert ex.latest.status == "timeout" and ex.latest.text == first.text and ex.latest.source == "template"


def test_errors_and_bad_replies_keep_template():
    for llm, status in [
        (FakeLLM(error=ConnectionError("no ollama")), "error"),
        (FakeLLM(reply={"explanation": 3}), "rejected"),
        (FakeLLM(reply="not json"), "rejected"),
        (FakeLLM(reply={"explanation": "Fine. Ok.", "suggested_line": "Pay immediately or face legal action."}),
         "rejected"),
    ]:
        ex = Explainer(ECFG, llm)
        ex.request(ctx())
        assert ex.wait_idle(2)
        assert ex.latest.status == status and ex.latest.source == "template"


def test_stale_reply_is_discarded_when_mode_changes_again():
    gate = threading.Event()

    class Slow(FakeLLM):
        def complete(self, system, user, timeout_s):
            if '"mode":"deescalate"' in user:
                gate.wait(1)
                return {"explanation": "OLD. OLD.", "suggested_line": "old"}
            return super().complete(system, user, timeout_s)

    ex = Explainer(ECFG.model_copy(update={"timeout_s": 2.0}), Slow())
    ex.request(ctx(Mode.DEESCALATE))
    ex.request(build_context(dec(Mode.HANDOFF, rule=Rule.DISTRESS), Action.HUMAN_HANDOFF, es(0.8), 3))
    assert ex.wait_idle(2)
    gate.set()
    time.sleep(0.1)
    assert ex.latest.mode is Mode.HANDOFF and "OLD" not in ex.latest.text


def test_no_backend_is_disabled_template():
    ex = Explainer(ECFG, None)
    e = ex.request(ctx())
    assert e.status == "disabled" and e.suggested_line == CFG.explanation.fallback_lines[Action.SLOW_DOWN]


def test_templates_for_every_mode_and_rule():
    from air.hamilton import template_explanation

    for mode in Mode:
        for rule in Rule:
            for state in (es(), None):
                c = build_context(dec(mode, rule=rule), MODE_MASKS[mode].strictest(), state, 3)
                e = template_explanation(c, CFG.explanation)
                assert e.text.strip() and e.suggested_line.strip()


def test_validate_reply_limits():
    assert validate_reply({"explanation": "x" * 700, "suggested_line": "ok"}, ECFG) is None
    assert validate_reply({"explanation": "A. B. C.", "suggested_line": " hi  there "}, ECFG) == ("A. B.", "hi there")


def test_agent_asks_llm_only_on_mode_change():
    llm = FakeLLM()
    h = Hamilton(CFG.model_copy(update={"explanation": ECFG}), backend=llm)
    modes = [Mode.NORMAL] * 5 + [Mode.DEESCALATE] * 5 + [Mode.HANDOFF] * 5
    outs = []
    for i, m in enumerate(modes):
        outs.append(h.step(dec(m, t=float(i)), es(0.3, t=float(i)), "reminder"))
        h.explainer.wait_idle(2)
    assert len(llm.calls) == 3
    assert [o.mode_changed for o in outs].count(True) == 3
    assert outs[-1].explanation is not None
    assert h.explanation.mode is Mode.HANDOFF


def test_agent_step_does_not_wait_for_llm():
    h = Hamilton(CFG.model_copy(update={"explanation": ECFG}), backend=FakeLLM(delay=1.0))
    t0 = time.perf_counter()
    out = h.step(dec(Mode.DEESCALATE), es())
    assert time.perf_counter() - t0 < 0.05
    assert out.explanation.source == "template"
    assert set(out.to_record()) >= {"executed", "proposed", "mode", "explanation"}


def test_explanation_refreshes_when_distress_moves_without_a_mode_change():
    """Live stage bug: a normal-mode call kept "distress is low (0.00)" from EMOTE's pre-estimate placeholder."""
    h = Hamilton(CFG.model_copy(update={"explanation": ECFG}), backend=None)
    placeholder = EmoteState(call_id="c", seq=0, t=0.0, arousal=0.0, valence=0.0, state=EmotionState.UNCERTAIN,
                             distress_prob=0.0, confidence=0.0, audio_reliability=0.9)
    out = h.step(dec(Mode.NORMAL, t=0.0), placeholder, "greeting")
    assert "no reading" in out.explanation.text
    for i in range(1, 12):
        out = h.step(dec(Mode.NORMAL, t=float(i)), es(0.32, t=float(i)), "greeting")
    assert "0.32" in out.explanation.text
    n = h.explainer._gen
    for i in range(12, 20):  # steady distress: no further refreshes
        out = h.step(dec(Mode.NORMAL, t=float(i)), es(0.35, t=float(i)), "greeting")
    assert h.explainer._gen == n
