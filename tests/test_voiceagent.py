"""Collector voice agent: script choices, turn-taking on voice activity, handoff, no restructuring offers."""

import time

import pytest

from air.dashboard import call_view as cv
from air.dashboard.live_proc import pipeline_cmd
from air.safety import SafetyController
from air.voiceagent import TTS, CollectorAgent, NullPlayer, Script, llm_line_ok, load_config
from air.voiceagent.config import TTSConfig


@pytest.fixture()
def cfg():
    return load_config()


def test_script_walks_steps_and_closes(cfg):
    s = Script(cfg.model_copy(update={"close_call": True}))
    steps = []
    while not s.done:
        line = s.next_line("normal", "continue")
        steps.append(line.step)
        assert line.kind == "script" and "{" not in line.text
    assert steps[0] == "greeting" and steps[-1] == "closing"
    assert {"identity_check", "reminder", "payment_discussion", "negotiation"} <= set(steps)


def test_deescalate_uses_gentle_lines(cfg):
    s = Script(cfg)
    line = s.next_line("deescalate", "slow_down_empathise")
    assert line.kind == "gentle" and line.calm and len(line.clips()) == 2
    assert line.clips()[0] in cfg.empathy


def test_offer_never_names_a_plan_or_amount(cfg):
    """MBRR's rule: the collector has no authority to restructure; it only notes the request."""
    s = Script(cfg)
    for _ in range(4):
        s.next_line("normal", "continue")
    texts = [s.next_line("normal", "offer_restructuring", 0.35).text for _ in range(cfg.max_offers)]
    for t in texts:
        assert not any(ch.isdigit() for ch in t)
        assert "colleague" in t.lower()
        for word in ("extend", "waive", "holiday", "reduce"):
            assert word not in t.lower()
    assert s.step == "negotiation"
    # past max_offers it falls back to an empathetic line
    assert s.next_line("normal", "offer_restructuring", 0.35).kind == "gentle"
    assert s.next_line("deescalate", "offer_restructuring").kind == "gentle"  # never an offer while upset


def test_deescalate_never_talks_money_and_resumes_the_script(cfg):
    """MBRR 2026-12-14: while de-escalating, check in only; the script waits and resumes after."""
    s = Script(cfg)
    while s.step != "reminder":
        s.next_line("normal", "continue")
    i = (s.step_i, s.line_i)
    for _ in range(5):
        ln = s.next_line("deescalate", "slow_down_empathise", 0.45)
        assert ln.kind == "gentle"
        low = ln.text.lower()
        assert not any(ch.isdigit() for ch in low)
        for w in ("emi", "pay", "amount", "rupee", "overdue", "pending", "date"):
            assert w not in low, (w, ln.text)
    assert (s.step_i, s.line_i) == i
    assert s.next_line("normal", "continue").text.startswith("Thank you for confirming")


def test_handoff_line_ends_script(cfg):
    s = Script(cfg)
    line = s.next_line("handoff", "human_handoff")
    assert line.kind == "handoff" and "transfer" in line.text.lower() and s.done


def test_llm_line_filter():
    assert llm_line_ok("I can hear this is hard. Let's take it slowly, one step at a time.")
    assert not llm_line_ok("We can extend your loan by 12 months.")
    assert not llm_line_ok("You must pay immediately.")
    assert not llm_line_ok("I can reduce your EMI.")
    assert not llm_line_ok("")


def test_all_clips_have_no_placeholders(cfg):
    clips = Script(cfg).all_clips()
    assert len(clips) > 15 and all("{" not in t for t, _ in clips)


class _Harness:
    """Fake live call: the agent's hooks plus a clock in call seconds."""

    def __init__(self):
        self.t = 0.0
        self.muted = False
        self.rows = []
        self.starts = self.ends = 0

    def start(self):
        self.muted, self.starts = True, self.starts + 1

    def end(self):
        self.muted, self.ends = False, self.ends + 1


def _agent(cfg, **turns):
    tc = cfg.turns.model_copy(update={"first_line_delay_s": 0.0, **turns})
    c = cfg.model_copy(update={"turns": tc})
    tts = TTS(TTSConfig(backend="silent"))
    a = CollectorAgent(c, tts, NullPlayer())
    h = _Harness()
    a.attach(h.start, h.end, lambda: h.t, h.rows.append)
    return a, h


def _tick(t, speech, silence=0.0, mode="normal", executed="continue", distress=0.1):
    return {"kind": "tick", "t": t, "is_speech": speech, "silence_run_s": silence, "mode": mode,
            "executed": executed, "distress_prob": distress, "pred": "calm"}


def _finish(a, h):
    """Let the current (silent) clip finish."""
    a.player._until = 0.0
    a._step(0.0)


def test_turn_taking_on_voice_activity(cfg):
    a, h = _agent(cfg)
    a._observe(_tick(1.0, False))
    a._step(0.0)  # greeting
    assert a.state == "speaking" and h.muted and a.turn == 1
    h.t = 6.0
    _finish(a, h)
    assert a.state == "listening" and not h.muted
    # ticks before listen_since (hold-off) are ignored; then speech, then a pause ends the turn
    a._observe(_tick(6.2, True))
    a._observe(_tick(7.0, True))
    a._observe(_tick(8.0, True))
    assert a.turn == 1
    a._observe(_tick(9.0, False, silence=0.3))
    assert a.turn == 1  # pause too short
    a._observe(_tick(10.0, False, silence=1.2))
    assert a.turn == 2 and a.state == "speaking"
    kinds = [r["kind"] for r in h.rows]
    assert kinds.count("agent_say") == 2 and "agent_turn" in kinds
    assert a.script_step() == "identity_check"  # short demo script: one greeting line


def test_reprompt_when_borrower_silent(cfg):
    a, h = _agent(cfg, reprompt_after_s=5.0)
    a._observe(_tick(1.0, False))
    a._step(0.0)
    h.t = 5.0
    _finish(a, h)
    a._observe(_tick(8.0, False, silence=3.0))
    assert a.turn == 1
    a._observe(_tick(11.0, False, silence=6.0))
    assert a.turn == 2 and a.said[-1]["line_kind"] == "reprompt"


def test_deescalate_tick_picks_gentle_line(cfg):
    a, h = _agent(cfg)
    a._observe(_tick(1.0, False))
    a._step(0.0)
    h.t = 5.0
    _finish(a, h)
    a._observe(_tick(7.0, True, mode="deescalate", executed="slow_down_empathise", distress=0.5))
    a._observe(_tick(8.0, True, mode="deescalate", executed="slow_down_empathise", distress=0.5))
    a._observe(_tick(9.0, False, silence=1.7, mode="deescalate", executed="slow_down_empathise", distress=0.5))
    assert a.said[-1]["line_kind"] == "gentle" and a.said[-1]["mode"] == "deescalate"


def test_handoff_interrupts_and_stops_agent(cfg):
    a, h = _agent(cfg)
    a._observe(_tick(1.0, False))
    a._step(0.0)
    assert a.state == "speaking"
    a.player._until = time.monotonic() + 30  # long line still playing
    a._observe(_tick(3.0, False, mode="handoff", executed="human_handoff", distress=0.8))
    a._step(0.0)
    assert a.said[-1]["line_kind"] == "handoff"
    assert any(r.get("event") == "agent_line_cut" for r in h.rows)
    h.t = 20.0
    _finish(a, h)
    assert a.state == "handed_off" and not h.muted
    n = len(a.said)
    a._observe(_tick(25.0, True, mode="handoff", executed="human_handoff"))
    a._observe(_tick(27.0, False, silence=2.0, mode="handoff", executed="human_handoff"))
    a._step(0.0)
    assert len(a.said) == n  # silent for the rest of the call
    assert cv.voice_status(h.rows) == "handed_off"
    assert "Transferred" in cv.voice_status_html(h.rows)


def test_handoff_waits_for_pause_or_max_wait(cfg):
    a, h = _agent(cfg, handoff_max_wait_s=0.2)
    a._observe(_tick(1.0, False))
    a._step(0.0)
    h.t = 5.0
    _finish(a, h)
    a._observe(_tick(6.0, True, mode="handoff", executed="human_handoff"))
    a._step(0.0)
    assert a.said[-1]["line_kind"] != "handoff"  # borrower still talking
    time.sleep(0.25)
    a._step(0.0)
    assert a.said[-1]["line_kind"] == "handoff"


def test_conversation_html_has_no_borrower_words(cfg):
    a, h = _agent(cfg)
    a._observe(_tick(1.0, False))
    a._step(0.0)
    html = cv.conversation_html(h.rows)
    assert "Agent:" in html and "Asha" in html


def test_operator_handoff_is_logged_as_such():
    c = SafetyController(call_id="x", now=0.0)
    c.request_handoff("operator (manual backup)")
    d = c.tick(1.0)
    assert d.mode.value == "handoff" and "operator" in d.reason


def test_pipeline_cmd_voice_flags():
    cmd = pipeline_cmd(call_id="c", out_dir="runs", mic=True, control_port=7788, voice_agent=True)
    assert "--voice-agent" in cmd and "--mic" in cmd
    assert "--voice-agent" not in pipeline_cmd(call_id="c", out_dir="runs", mic=True)
    cmd = pipeline_cmd(call_id="c", out_dir="runs", mic=False, sim_borrower="x.wav", control_port=1)
    assert "--sim-borrower" in cmd and "--mic" not in cmd and "--speed" not in cmd


def test_silent_tts_timing():
    tts = TTS(TTSConfig(backend="silent"))
    x, sr = tts.render("one two three four five six")
    assert sr == 16_000 and 1.5 < len(x) / sr < 4


def test_agent_talk_time_does_not_count_towards_low_confidence():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from safety_helpers import state

    c = SafetyController(call_id=None, now=0.0)
    # 30 s of low-confidence updates while the agent talks (mic muted): no rule-3 handoff
    for i in range(30):
        c.observe(state(i + 1, confidence=0.2, baseline_ready=True), float(i), agent_speaking=True)
        d = c.tick(float(i))
    assert d.mode.value != "handoff"
    # the same while listening: rule 3 fires after low_confidence_for_s
    rules = []
    for i in range(30, 50):
        c.observe(state(i + 1, confidence=0.2, baseline_ready=True), float(i))
        rules.append(c.tick(float(i)).rule.value)
    assert "3_low_confidence" in rules and rules.index("3_low_confidence") >= 14


def test_uncertainty_slow_down_in_normal_keeps_script_line(cfg):
    """No speech yet: HAMILTON may say slow down from uncertainty alone; a calm caller gets the greeting."""
    s = Script(cfg)
    assert s.next_line("normal", "slow_down_empathise", 0.0).kind == "script"
    assert s.next_line("normal", "slow_down_empathise", 0.45).kind == "gentle"
    assert s.next_line("normal", "offer_restructuring", 0.0).kind == "script"


def test_short_blip_is_not_an_answer(cfg):
    a, h = _agent(cfg)
    a._observe(_tick(1.0, False))
    a._step(0.0)
    h.t = 5.0
    _finish(a, h)
    a._observe(_tick(7.0, True, silence=0.6))   # ~0.4 s of sound at the end of a hop
    a._observe(_tick(8.0, False, silence=1.6))
    assert a.turn == 1 and any(r.get("event") == "ignored_blip" for r in h.rows)
    a._observe(_tick(9.0, True))
    a._observe(_tick(10.0, True))
    a._observe(_tick(11.0, False, silence=1.2))
    assert a.turn == 2


def test_demo_keeps_talking_after_negotiation(cfg):
    """close_call false: after negotiation the agent cycles open follow-ups, never closes."""
    s = Script(cfg.model_copy(update={"close_call": False}))
    kinds_steps = [(ln.kind, ln.step) for ln in (s.next_line("normal", "continue") for _ in range(20))]
    assert not s.done and all(st != "closing" for _, st in kinds_steps)
    assert s.next_line("deescalate", "slow_down_empathise").kind == "gentle"
    assert s.next_line("handoff", "human_handoff").kind == "handoff" and s.done


def test_close_call_true_ends_with_closing(cfg):
    s = Script(cfg.model_copy(update={"close_call": True}))
    steps = []
    while not s.done:
        steps.append(s.next_line("normal", "continue").step)
    assert steps[-1] == "closing"
