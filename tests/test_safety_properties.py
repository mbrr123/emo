"""Property tests: for any EMOTE stream (including garbage and gaps) and any HAMILTON output,
the executed action is inside the controller's mask, and the controller's guarantees hold."""

from __future__ import annotations

import math

from hypothesis import given
from hypothesis import strategies as st
from safety_helpers import CFG

from air.contracts import (
    MODE_MASKS,
    Action,
    EmoteState,
    EmotionState,
    Forecast,
    Mode,
    enforce,
)
from air.safety import SafetyController, validate_state

unit = st.floats(0.0, 1.0)
weird = st.one_of(
    st.just(float("nan")), st.just(float("inf")), st.just(-0.5), st.just(1.5), st.none()
)


@st.composite
def emote_update(draw, seq: int, call_id: str = "c"):
    kind = draw(st.sampled_from(["ok"] * 8 + ["bad_value", "junk", "wrong_call"]))
    if kind == "junk":
        junk = st.one_of(
            st.none(), st.text(max_size=3), st.integers(), st.dictionaries(st.text(max_size=2), unit, max_size=2)
        )
        return draw(junk)
    p15 = draw(st.one_of(st.none(), unit))
    fc = None if p15 is None else Forecast(p_distress_5s=draw(unit), p_distress_15s=p15, p_distress_30s=draw(unit))
    fields = dict(
        call_id="other" if kind == "wrong_call" else call_id,
        seq=seq, t=float(seq),
        arousal=draw(st.floats(-1, 1)), valence=draw(st.floats(-1, 1)),
        state=draw(st.sampled_from(list(EmotionState))),
        distress_prob=draw(unit), confidence=draw(unit), audio_reliability=draw(unit),
        baseline_ready=draw(st.booleans()), forecast=fc,
    )
    if kind == "bad_value":
        k = draw(st.sampled_from(["distress_prob", "confidence", "audio_reliability", "arousal"]))
        fields[k] = draw(weird)
        return EmoteState.model_construct(**fields)
    return EmoteState(**fields)


hamilton_output = st.one_of(
    st.sampled_from(list(Action)), st.none(), st.text(max_size=20),
    st.sampled_from([a.value for a in Action]), st.integers(),
)


@st.composite
def scenario(draw):
    """A call: a list of (gap_s, update_or_SKIP, hamilton_choice) events."""
    n = draw(st.integers(1, 80))
    events = []
    for seq in range(n):
        gap = draw(st.sampled_from([0.25, 0.5, 1.0, 1.0, 1.0, 2.0, 3.0, 6.0]))
        upd = draw(emote_update(seq)) if draw(st.integers(0, 9)) else "SKIP"
        events.append((gap, upd, draw(hamilton_output)))
    return events


def run(events):
    ctl = SafetyController(CFG, call_id="c", now=0.0)
    now = 0.0
    for gap, upd, choice in events:
        now += gap
        if upd != "SKIP":
            ctl.observe(upd, now)
        d = ctl.tick(now)
        yield now, upd, choice, d


@given(scenario())
def test_executed_action_always_in_mask(events):
    for _, _, choice, d in run(events):
        executed = enforce(d.mask, choice)
        assert executed in d.mask
        assert d.mask == MODE_MASKS[d.mode]
        if choice not in d.mask:
            assert executed is d.mask.strictest()
        if executed is Action.CONTINUE:
            assert d.mode is Mode.NORMAL


@given(scenario())
def test_handoff_latches(events):
    seen = False
    for _, _, _, d in run(events):
        if seen:
            assert d.mode is Mode.HANDOFF and d.latched
        seen = seen or d.mode is Mode.HANDOFF


@given(scenario())
def test_normal_only_when_fresh_valid_and_below_deescalate(events):
    last_ok_t = None
    last_ok = None
    for now, upd, _, d in run(events):
        if upd != "SKIP":
            if validate_state(upd) is not None or upd.call_id != "c":
                # Any invalid update makes the call fail-safe for good.
                assert d.mode is Mode.HANDOFF
            elif last_ok is None or upd.seq > last_ok.seq:
                last_ok, last_ok_t = upd, now
        if d.mode is Mode.NORMAL:
            assert last_ok is not None
            assert now - last_ok_t <= CFG.stale_after_s
            # Exception (by design): before the baseline is ready, a reading EMOTE itself is unsure of
            # does not de-escalate. It still counts toward rule 2's handoff (tested separately).
            shaky = (not last_ok.baseline_ready
                     and last_ok.confidence < CFG.deescalate_min_confidence_pre_baseline
                     and last_ok.distress_prob < CFG.distress_handoff)
            de_at = CFG.ready_distress_deescalate if last_ok.baseline_ready else CFG.distress_deescalate
            assert last_ok.distress_prob < de_at or shaky
            assert last_ok.distress_prob < CFG.distress_handoff


@given(scenario())
def test_stale_input_always_hands_off(events):
    last_rx = 0.0
    seen_first = False
    for now, upd, _, d in run(events):
        if upd != "SKIP" and validate_state(upd) is None:
            last_rx, seen_first = now, True
        if seen_first and now - last_rx > CFG.stale_after_s:
            assert d.mode is Mode.HANDOFF
        if not seen_first and now > CFG.startup_grace_s:
            assert d.mode is Mode.HANDOFF


@given(st.lists(unit, min_size=CFG.distress_n, max_size=60))
def test_k_of_n_distress_always_hands_off(ds):
    ctl = SafetyController(CFG, call_id="c", now=0.0)
    hist = []
    for i, x in enumerate(ds):
        ctl.observe(EmoteState(call_id="c", seq=i, t=float(i), arousal=0.0, valence=0.0,
                               state=EmotionState.CALM, distress_prob=x, confidence=0.9,
                               audio_reliability=0.9, baseline_ready=True), float(i + 1))
        d = ctl.tick(float(i + 1))
        hist.append(x >= CFG.distress_handoff)
        if sum(hist[-CFG.distress_n:]) >= CFG.distress_k:
            assert d.mode is Mode.HANDOFF


@given(st.lists(st.tuples(unit, st.one_of(st.none(), unit)), min_size=1, max_size=60))
def test_no_flicker_out_of_deescalate(seq):
    """Once out of NORMAL, NORMAL needs exit_dwell_s of clear ticks before it returns."""
    ctl = SafetyController(CFG, call_id="c", now=0.0)
    clear_run = 0.0
    prev = None
    for i, (dist, p15) in enumerate(seq):
        fc = None if p15 is None else Forecast(p_distress_5s=p15, p_distress_15s=p15, p_distress_30s=p15)
        ctl.observe(EmoteState(call_id="c", seq=i, t=float(i), arousal=0.0, valence=0.0,
                               state=EmotionState.CALM, distress_prob=dist, confidence=0.9,
                               audio_reliability=0.9, baseline_ready=True, forecast=fc), float(i + 1))
        d = ctl.tick(float(i + 1))
        clear = dist < CFG.exit_distress  # advisory policy: the forecast never counts
        clear_run = clear_run + 1.0 if clear else 0.0
        if prev is not None and prev is not Mode.NORMAL and d.mode is Mode.NORMAL:
            assert clear_run - 1.0 >= CFG.exit_dwell_s
        prev = d.mode
        assert not math.isnan(d.t)


@given(scenario())
def test_advisory_decisions_identical_without_forecast(events):
    """Default policy: stripping every forecast changes no decision (the fallback cannot affect protection)."""
    def strip(u):
        return u if u == "SKIP" or not isinstance(u, EmoteState) else u.model_copy(update={"forecast": None})

    with_fc = [(d.mode, d.rule, d.latched) for _, _, _, d in run(events)]
    without = [(d.mode, d.rule, d.latched) for _, _, _, d in run([(e[0], strip(e[1]), *e[2:]) for e in events])]
    assert with_fc == without
