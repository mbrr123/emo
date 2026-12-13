"""EMOTE supervisor: checks, validator, bounded actions, LLM isolation and the shared LLM gate."""

from __future__ import annotations

import ast
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from air.audio.baseline import AdaptiveBaseline
from air.audio.config import BaselineConfig
from air.emote import supervisor as sv
from air.emote.supervisor import (
    BaselineInfo,
    EmoteSupervisor,
    Proposal,
    Snapshot,
    SupervisorConfig,
    Tick,
    candidates,
    check_fallback,
    check_low_confidence,
    check_reanchor,
    load_config,
    run_tool,
)
from air.hamilton.llm import Busy, Cancelled, ChatReply, GatedBackend, LLMGate, ToolCall

ALL = ("use_fallback", "reanchor_baseline", "mark_low_confidence")


def tick(t, **kw) -> Tick:
    base = dict(t=float(t), is_speech=True, voiced=0.6, reliability=0.9, snr_db=25.0, baseline_ready=True,
                baseline_frozen=False, freeze_reasons=(), state="calm", distress=0.1, p_state=0.1, confidence=0.7,
                backend="w2v2", heads_distress=0.1, w2v2_distress=0.12, w2v2_arousal=0.1, w2v2_valence=0.2,
                emote_ms=200.0)
    base.update(kw)
    return Tick(**base)


def cfg(*actions, **over) -> SupervisorConfig:
    return SupervisorConfig().with_actions(*(actions or ALL), **over)


# ------------------------------------------------------------------------------------------- checks
def test_fallback_needs_mostly_bad_speech_audio():
    good = tuple(tick(t) for t in range(1, 11))
    assert not check_fallback(good, 10, cfg().use_fallback)[0]
    bad = tuple(tick(t, reliability=0.2, snr_db=2.0) for t in range(1, 11))
    assert check_fallback(bad, 10, cfg().use_fallback)[0]
    silent_bad = tuple(tick(t, reliability=0.0, is_speech=False) for t in range(1, 11))
    assert not check_fallback(silent_bad, 10, cfg().use_fallback)[0]  # a pause is not bad audio


def test_low_confidence_needs_disagreement_and_w2v2():
    agree = tuple(tick(t) for t in range(1, 8))
    assert not check_low_confidence(agree, 7, cfg().mark_low_confidence)[0]
    gap = tuple(tick(t, w2v2_distress=0.8, heads_distress=0.2) for t in range(1, 8))
    assert check_low_confidence(gap, 7, cfg().mark_low_confidence)[0]
    fallback = tuple(tick(t, w2v2_distress=None, backend="egemaps") for t in range(1, 8))
    assert not check_low_confidence(fallback, 7, cfg().mark_low_confidence)[0]


def test_reanchor_needs_suspect_ticks_in_a_ready_baseline_and_keeps_enough():
    ticks = tuple(tick(t, distress=0.5 if 20 <= t <= 25 else 0.1) for t in range(1, 41))
    c = cfg().reanchor_baseline
    many = BaselineInfo(True, 30, 30.0, 10.0, tuple(float(t) for t in range(5, 35)))
    ok, why, iv = check_reanchor(ticks, many, 40, c)
    assert ok and iv == [(17.0, 28.0)], why
    assert not check_reanchor(ticks, BaselineInfo(False, 30, 5.0, 10.0, many.committed_t), 40, c)[0]
    small = BaselineInfo(True, 12, 12.0, 10.0, tuple(float(t) for t in range(17, 29)))
    assert not check_reanchor(ticks, small, 40, c)[0]  # would leave too little
    calm = tuple(tick(t) for t in range(1, 41))
    assert not check_reanchor(calm, many, 40, c)[0]


def test_candidates_respect_enabled_and_active():
    bad = tuple(tick(t, reliability=0.2, w2v2_distress=0.9, heads_distress=0.1) for t in range(1, 11))
    base = BaselineInfo(True, 20, 20.0, 10.0, ())
    assert set(candidates(bad, base, 10, cfg(), {})) == {"use_fallback", "mark_low_confidence"}
    assert set(candidates(bad, base, 10, cfg("mark_low_confidence"), {})) == {"mark_low_confidence"}
    assert candidates(bad, base, 10, cfg(), {"use_fallback": 5, "mark_low_confidence": 3}) == {}


def test_low_confidence_cap_can_never_trigger_the_controllers_handoff_by_itself():
    from air.safety import load_config as load_safety

    assert load_config().mark_low_confidence.cap > load_safety().low_confidence


def test_shipped_config_loads():
    c = load_config()
    assert c.policy in ("llm", "rules", "off")


# ------------------------------------------------------------------------------------------- tools
def test_tools_never_raise_and_report_permissions():
    s = Snapshot(30.0, tuple(tick(t, reliability=0.2) for t in range(1, 31)), BaselineInfo(True, 20, 20.0, 10.0, ()),
                 {}, {"use_fallback": "bad audio"})
    q = run_tool("get_audio_quality", {"seconds": 5}, s)
    assert q["use_fallback_allowed"] is True and q["why"] == "bad audio"
    assert run_tool("get_baseline_status", {}, s)["reanchor_allowed"] is False
    assert "error" in run_tool("nope", {}, s)
    for name in sv.TOOLS:
        json.dumps(run_tool(name, {"seconds": "x"}, s))
        json.dumps(run_tool(name, {"seconds": 1e9}, Snapshot(0.0, (), BaselineInfo(False, 0, 0, 10, ()), {}, {})))


# ------------------------------------------------------------------------------------------- baseline purge
def test_baseline_purge_removes_only_the_stretch_and_recomputes_readiness():
    b = AdaptiveBaseline(BaselineConfig(commit_delay_ticks=0, ready_voiced_s=10.0))
    g = {"f0": 0.0, "loudness": 0.1, "speech_rate": 3.0, "jitter": 0.01, "shimmer": 0.5, "hnr": 10.0}
    for t in range(1, 21):
        b.update(g, {"a__mean": 1.0}, 0.9, 1.0, 0.9, True, t=float(t))
    assert b.ready and b.n_ticks == 20
    assert b.purge(5.0, 9.0) == 5
    assert b.n_ticks == 15 and b.voiced_s == pytest.approx(15.0) and b.ready
    assert all(not 5 <= t <= 9 for t in b.committed_times())
    assert b.purge(5.0, 9.0) == 0
    b.purge(0, 100)
    assert not b.ready and b.n_ticks == 0


# ------------------------------------------------------------------------------------------- supervisor
class FakeTracker:
    primary = object()
    last_backend = "w2v2"

    def __init__(self):
        self.force_fallback_until = None
        self.confidence_cap = None
        self.last_diag = {}
        self.purged = []

    def purge_refs(self, a, b):
        self.purged.append((a, b))
        return 0


def fake_fe(n=30, ready=True, times=()):
    b = SimpleNamespace(ready=ready, n_ticks=n, voiced_s=float(n), cfg=SimpleNamespace(ready_voiced_s=10.0),
                        committed_times=lambda: list(times), purged=[])

    def purge(a, c):
        b.purged.append((a, c))
        return sum(1 for t in times if a <= t <= c)

    b.purge = purge
    return SimpleNamespace(baseline=b, last_freeze_reasons=())


def sup_with(ticks, c=None, fe=None, emit=None):
    s = EmoteSupervisor(c or cfg(policy="rules"), FakeTracker(), fe or fake_fe(), emit=emit)
    s.hist.extend(ticks)
    return s


def test_validator_rules():
    bad = [tick(t, reliability=0.2) for t in range(1, 11)]
    s = sup_with(bad)
    assert s.validate(Proposal("use_fallback", "x", 10, "llm"), 10) == (True, "accepted")
    assert not s.validate(Proposal("use_fallback", "x", 10, "llm"), 50)[0]  # stale
    assert not s.validate(Proposal("rm_rf", "x", 10, "llm"), 10)[0]
    assert not s.validate(Proposal("mark_low_confidence", "x", 10, "llm"), 10)[0]  # no disagreement
    off = sup_with(bad, cfg("mark_low_confidence", policy="rules"))
    assert "switched off" in off.validate(Proposal("use_fallback", "x", 10, "llm"), 10)[1]
    s.tracker.primary = None
    assert not s.validate(Proposal("use_fallback", "x", 10, "llm"), 10)[0]  # already on eGeMAPS


def test_actions_are_bounded_and_explained():
    events = []
    ticks = [tick(t, reliability=0.2, distress=0.5 if 20 <= t <= 25 else 0.1, w2v2_distress=0.9, heads_distress=0.1)
             for t in range(1, 31)]
    fe = fake_fe(30, True, tuple(float(t) for t in range(1, 31)))
    s = sup_with(ticks, fe=fe, emit=lambda *a: events.append(a))
    for a in ALL:
        s._apply(Proposal(a, f"because {a}", 30, "llm", 1200.0), 30)
    tr = s.tracker
    assert tr.force_fallback_until == 30 + s.cfg.use_fallback.hold_s
    assert tr.confidence_cap == (s.cfg.mark_low_confidence.cap, 30 + s.cfg.mark_low_confidence.hold_s)
    assert fe.baseline.purged and tr.purged
    lines = [e for e in events if e[3] == "proposal"]
    assert len(lines) == 3 and all("Why: because" in e[4] for e in lines)
    rec = s.record(31)
    assert rec["sup_fallback"] and rec["sup_low_conf"]
    assert not s.record(60)["sup_fallback"]  # expires


def test_rules_policy_applies_after_the_lag_and_only_if_still_valid():
    c = cfg("use_fallback", policy="rules", rules_lag_s=3.0, interval_s=1.0)
    s = EmoteSupervisor(c, FakeTracker(), fake_fe())
    obs = lambda t, rel: SimpleNamespace(t=float(t), is_speech=True, features={"vad_voiced_ratio": 0.6},  # noqa: E731
                                         quality=SimpleNamespace(voiced_ratio=0.6, snr_db=2.0 if rel < 0.5 else 25.0),
                                         audio_reliability=rel, baseline_ready=True, baseline_frozen=False)
    st = SimpleNamespace(state_probs={}, state=SimpleNamespace(value="calm"), distress_prob=0.1, confidence=0.7)
    for t in range(1, 6):
        s.before_tick(t)
        s.after_tick(obs(t, 0.2), st, 100.0)
    assert s.tracker.force_fallback_until is None or s.tracker.force_fallback_until > 5
    # audio recovers before the queued action lands: the validator rejects it
    s2 = EmoteSupervisor(c.model_copy(update={"rules_lag_s": 6.0}), FakeTracker(), fake_fe())
    for t in range(1, 4):
        s2.after_tick(obs(t, 0.2), st, 100.0)
    for t in range(4, 14):
        s2.before_tick(t)
        s2.after_tick(obs(t, 0.95), st, 100.0)
    assert s2.tracker.force_fallback_until is None and s2.stats.rejected >= 1


def test_supervisor_errors_never_escape():
    s = EmoteSupervisor(cfg(policy="rules"), FakeTracker(), None)  # type: ignore[arg-type]
    s.before_tick(1.0)
    s.after_tick(None, None)  # type: ignore[arg-type]
    s.after_tick(SimpleNamespace(t=1.0), SimpleNamespace())  # malformed: logged, not raised


# ------------------------------------------------------------------------------------------- LLM runner
class FakeChat:
    model = "fake-qwen"

    def __init__(self, replies, delay=0.0):
        self.replies, self.delay, self.calls = list(replies), delay, []

    def chat(self, messages, tools, schema, timeout_s, max_tokens, cancel=None):
        self.calls.append({"tools": tools, "schema": schema})
        end = time.monotonic() + self.delay
        while time.monotonic() < end:
            if cancel is not None and cancel.is_set():
                raise Cancelled
            time.sleep(0.01)
        r = self.replies.pop(0) if self.replies else ChatReply("{}")
        if isinstance(r, Exception):
            raise r
        return r


def llm_sup(replies, delay=0.0):
    events = []
    bad = [tick(t, reliability=0.2, snr_db=2.0) for t in range(1, 11)]
    s = EmoteSupervisor(cfg("use_fallback"), FakeTracker(), fake_fe(), emit=lambda *a: events.append(a),
                        backend=FakeChat(replies, delay))
    s.hist.extend(bad)
    return s, events


TOOLS_ROUND = ChatReply("", (ToolCall("get_audio_quality", {"seconds": 5}), ToolCall("get_baseline_status", {})))


def test_llm_calls_tools_then_action_is_validated_and_applied():
    s, ev = llm_sup([TOOLS_ROUND, ChatReply(json.dumps({"action": "use_fallback", "why": "reliability 0.2"}))])
    s._check(10.0)
    s.llm.wait_idle(3)
    s.before_tick(11.0)
    assert s.tracker.force_fallback_until == pytest.approx(26.0)
    assert any(e[3] == "tool_call" for e in ev) and any("reliability 0.2" in e[4] for e in ev if e[3] == "proposal")
    assert s.llm.backend.calls[1]["schema"]["properties"]["action"]["enum"] == ["use_fallback", "none"]


@pytest.mark.parametrize("reply", [
    ChatReply(json.dumps({"action": "reanchor_baseline", "why": "x"})),  # not a candidate
    ChatReply("not json at all"),
    RuntimeError("ollama down"),
    Busy("busy"),
])
def test_llm_failures_leave_emote_unchanged(reply):
    s, ev = llm_sup([TOOLS_ROUND, reply] if not isinstance(reply, Exception) else [reply])
    s._check(10.0)
    s.llm.wait_idle(3)
    s.before_tick(11.0)
    assert s.tracker.force_fallback_until is None and s.tracker.confidence_cap is None


def test_slow_llm_never_blocks_a_tick():
    s, _ = llm_sup([ChatReply(json.dumps({"action": "use_fallback", "why": "x"}))], delay=2.0)
    t0 = time.monotonic()
    s._check(10.0)
    s.before_tick(11.0)
    assert time.monotonic() - t0 < 0.2
    s.llm.cancel.set()


def test_llm_skipped_while_emote_is_slow():
    s, ev = llm_sup([])
    s.hist.extend(tick(t, reliability=0.2, snr_db=2.0, emote_ms=950.0) for t in range(11, 21))
    s._check(20.0)
    assert s.stats.skipped_slow == 1 and not s.llm.busy


# ------------------------------------------------------------------------------------------- LLM gate
def test_gate_serialises_and_hamilton_preempts_supervisor():
    gate = LLMGate()
    slow = FakeChat([ChatReply("{}")], delay=3.0)
    sup_b = GatedBackend(slow, gate, priority=0, wait=False)
    ham_b = GatedBackend(FakeChat([ChatReply('{"ok": 1}')]), gate, priority=1, wait=True)
    errs = []

    def sup_call():
        try:
            sup_b.chat([], None, None, 10, 10)
        except Exception as exc:  # noqa: BLE001
            errs.append(exc)

    th = threading.Thread(target=sup_call)
    th.start()
    time.sleep(0.2)
    assert gate.busy
    # a second supervisor request does not wait
    with pytest.raises(Busy):
        GatedBackend(FakeChat([]), gate, priority=0, wait=False).chat([], None, None, 10, 10)
    t0 = time.monotonic()
    assert ham_b.chat([], None, None, 10, 10).content == '{"ok": 1}'
    assert time.monotonic() - t0 < 1.5  # did not wait out the supervisor's 3 s
    th.join(2)
    assert errs and isinstance(errs[0], Cancelled) and gate.preemptions == 1 and not gate.busy


# ------------------------------------------------------------------------------------------- isolation
def test_supervisor_cannot_reach_the_safety_controller():
    src = Path(sv.__file__).read_text()
    mods = {n.module for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) and n.module}
    mods |= {a.name for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m.startswith("air.safety") for m in mods)
    assert not any(m.startswith("air.pipeline") for m in mods)


def test_tracker_overrides_cap_confidence_and_skip_encoder():
    from air.contracts import Observation  # noqa: F401 - shape documented in air.contracts
    from air.emote.model import EmoteTracker

    calls = []

    class Enc:
        def __call__(self, audio):
            calls.append(len(audio))
            raise AssertionError("encoder must be skipped while the fallback override is on")

    tr = EmoteTracker.__new__(EmoteTracker)
    tr.primary, tr.encoder = object(), Enc()
    from air.emote.model import TrackerConfig

    tr.cfg = TrackerConfig()
    tr.tick_ms = __import__("collections").deque()
    tr.reset()
    tr.force_fallback_until = 10.0
    assert tr.overrides_active(5.0)["fallback"] and not tr.overrides_active(10.0)["fallback"]
    tr.confidence_cap = (0.45, 8.0)
    assert tr.overrides_active(7.9)["low_confidence"] and not tr.overrides_active(8.0)["low_confidence"]
    tr._ref_t.extend([1.0, 2.0, 3.0])
    tr._adv_ref.extend([np.zeros(3)] * 3)
    tr._emb_ref.extend([np.zeros(4)] * 3)
    assert tr.purge_refs(1.5, 2.5) == 1 and list(tr._ref_t) == [1.0, 3.0]
