"""Deterministic safety controller.

A small state machine evaluated on a clock, independent of EMOTE's update rate. Each tick it
returns a ``SafetyDecision`` with a mode and the allowed-action mask. HAMILTON may only rank
actions inside that mask, and ``air.contracts.enforce`` turns anything else into the strictest
allowed action.

Rules, in priority order (thresholds in config/safety.yaml):

1. Fail-safe -> HANDOFF: no EMOTE update within ``stale_after_s`` (or no first update within
   ``startup_grace_s``), a reported upstream exception, a malformed / NaN / out-of-range state, a
   call-id mismatch, or audio_reliability < ``low_reliability`` for ``low_reliability_for_s``.
2. Distress -> HANDOFF: distress_prob >= ``distress_handoff`` in ``distress_k`` of the last
   ``distress_n`` EMOTE updates.
3. Uncertainty -> HANDOFF: confidence < ``low_confidence`` for ``low_confidence_for_s`` once the
   personal baseline is ready.
4. Rising risk -> DEESCALATE: distress_prob >= ``distress_deescalate`` (before the baseline is ready, only
   if confidence >= ``deescalate_min_confidence_pre_baseline``), or, only when
   ``forecast_policy`` is ``deescalate_only``, forecast P(distress in 15 s) >= ``forecast_deescalate``.

The Monte Carlo forecast is a fallback, not an input to protection. Under the default
``forecast_policy: advisory`` no rule reads it, so every decision is identical with the forecaster on,
off or broken. A malformed forecast is ignored (never a fail-safe), because the forecast is optional.
5. Otherwise NORMAL.

Hysteresis: a stricter mode is entered on the tick it is triggered. A less strict mode is only
entered after ``exit_dwell_s`` continuously below the lower ``exit_*`` thresholds. HANDOFF latches
for the rest of the call when ``latch_handoff`` is set.

The controller never raises: any internal error becomes a fail-safe HANDOFF.

This module must not import anything from ``air.hamilton`` or any LLM client.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass, field

from air.contracts import (
    MODE_MASKS,
    MODE_STRICTNESS,
    EmoteState,
    Mode,
    Rule,
    SafetyDecision,
)
from air.safety.config import SafetyConfig, load_config


@dataclass
class _Verdict:
    mode: Mode
    rule: Rule
    reason: str
    triggers: dict[str, float] = field(default_factory=dict)
    clear: bool = False  # True when below the lower (exit) thresholds
    # What drove the verdict, for the dashboard's "why": fault | startup | model_distress | low_confidence |
    # forecast | acoustic | operator | none. Display only, never used in a decision.
    cause: str = "none"
    blockers: tuple[str, ...] = ()  # NORMAL verdicts: what keeps it inside the hysteresis band


def _finite_in(x: object, lo: float, hi: float) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and lo <= x <= hi


def validate_state(state: object) -> str | None:
    """Return a reason string if ``state`` is unusable, else None.

    Pydantic already validates ranges on construction, but ``model_construct`` or a buggy
    producer can bypass that, so the controller checks again rather than trusting the type.
    """
    if not isinstance(state, EmoteState):
        return f"EMOTE update is {type(state).__name__}, not EmoteState"
    for name, lo, hi in (
        ("arousal", -1.0, 1.0),
        ("valence", -1.0, 1.0),
        ("distress_prob", 0.0, 1.0),
        ("confidence", 0.0, 1.0),
        ("audio_reliability", 0.0, 1.0),
    ):
        if not _finite_in(getattr(state, name, None), lo, hi):
            return f"{name} invalid ({getattr(state, name, None)!r})"
    if not isinstance(getattr(state, "seq", None), int):
        return "seq missing"
    return None


AGITATION_GAUGES = ("loudness", "speech_rate", "f0")


def agitated_vs_baseline(state: EmoteState, cfg) -> bool:
    """Loudness / speech rate / pitch at least ``agitation_z`` above the caller's own baseline on enough
    gauges. Only once the baseline is ready; missing indicators count as not agitated."""
    ind = getattr(state, "indicators", None)
    if not state.baseline_ready or ind is None:
        return False
    hits = 0
    for g in AGITATION_GAUGES:
        z = getattr(getattr(ind, g, None), "z", None)
        if z is not None and z >= cfg.agitation_z:
            hits += 1
    return hits >= cfg.agitation_min_gauges


def usable_forecast_p15(state: EmoteState) -> float | None:
    """P(distress within 15 s) if the forecast is present and well-formed, else None (ignored)."""
    fc = getattr(state, "forecast", None)
    if fc is None:
        return None
    for name in ("p_distress_5s", "p_distress_15s", "p_distress_30s"):
        if not _finite_in(getattr(fc, name, None), 0.0, 1.0):
            return None
    return float(fc.p_distress_15s)


class SafetyController:
    """Thread-safe. ``observe`` is called by the EMOTE side, ``tick`` by the watchdog loop."""

    def __init__(self, config: SafetyConfig | None = None, call_id: str | None = None, now: float = 0.0):
        self.cfg = config or load_config()
        self._lock = threading.RLock()
        # Per-answer decisions (MBRR 2026-12-15): once a voice agent drives the call, the distress rules
        # (2, 4, 4b) read the average of the caller's per-second readings over each whole answer instead of
        # single ticks. Without an agent (file replay, evaluation) the tick rules apply unchanged.
        self.per_answer = False
        self.reset(call_id, now)

    # ------------------------------------------------------------------ lifecycle

    def reset(self, call_id: str | None, now: float) -> None:
        """Start a new call. Clears the latch and all history."""
        with self._lock:
            self.call_id = call_id
            self._started_at = now
            self._last_state: EmoteState | None = None
            self._last_rx: float | None = None
            self._fault: str | None = None
            self._operator: str | None = None
            self._distress_hist: deque[bool] = deque(maxlen=self.cfg.distress_n)
            self._agit_hist: deque[bool] = deque(maxlen=self.cfg.agitation_n)
            self._inst_hist: deque[bool] = deque(maxlen=self.cfg.ready_instant_n)
            self._seen_instant = False  # any fresh per-second reading yet (EmoteState.distress_instant)
            self._low_rel_since: float | None = None
            self._low_conf_since: float | None = None
            self._mode = Mode.DEESCALATE  # until the first valid update arrives
            self._awaiting_first = True
            self._latched = False
            self._relax_since: float | None = None
            self.cause: tuple[str, str, float] = ("startup", "Awaiting first EMOTE update", now)
            self._last_decision: SafetyDecision | None = None
            self._answer: tuple[Mode, float, int, str] | None = None  # mode, average, readings, reason
            self._ans_agit: list[bool] = []  # per scored second of the current answer: voice well above baseline
            self.answers: list[dict] = []

    @property
    def mode(self) -> Mode:
        return self._mode

    @property
    def latched(self) -> bool:
        return self._latched

    @property
    def last_decision(self) -> SafetyDecision | None:
        return self._last_decision

    # ------------------------------------------------------------------ inputs

    def report_fault(self, reason: str, now: float | None = None) -> None:
        """Upstream (audio, EMOTE, forecaster) hit an exception or critical failure."""
        with self._lock:
            if self._fault is None:
                self._fault = str(reason) or "unspecified fault"

    def request_handoff(self, reason: str = "operator") -> None:
        """A person (the demo operator / a supervisor listening in) asks for a handoff. Like a fault it
        can only make the call stricter; it is logged under rule 1 with its own reason."""
        with self._lock:
            if self._operator is None:
                self._operator = str(reason) or "operator"

    def observe(self, state: object, now: float, agent_speaking: bool = False) -> None:
        """Record one EMOTE update. Never raises; bad input becomes a fault.

        ``agent_speaking``: the borrower's mic was muted for this update because the assistant was
        talking (half-duplex). EMOTE's confidence decays while it hears nothing, so those seconds do not
        count towards rule 3's sustained-low-confidence timer (a long agent line would otherwise hand
        off a calm caller). Every other rule is unchanged."""
        try:
            with self._lock:
                problem = validate_state(state)
                if problem is None and self.call_id is not None and state.call_id != self.call_id:  # type: ignore[union-attr]
                    problem = f"call_id mismatch ({state.call_id!r} != {self.call_id!r})"  # type: ignore[union-attr]
                if problem is not None:
                    self._fault = self._fault or f"invalid EMOTE update: {problem}"
                    return
                assert isinstance(state, EmoteState)
                # A repeated or older seq is not fresh data: do not refresh the watchdog.
                if self._last_state is not None and state.seq <= self._last_state.seq:
                    return
                cfg = self.cfg
                self._last_state = state
                self._last_rx = now
                fresh = state.distress_instant is not None
                self._seen_instant = self._seen_instant or fresh
                # Only fresh readings count towards k-of-n: between answers EMOTE holds its last value, and
                # counting the held value every second handed off a caller who had stopped talking
                # (2026-12-15 08:59 run). Producers without per-second readings count every update.
                if fresh or not self._seen_instant:
                    self._distress_hist.append(state.distress_prob >= cfg.distress_handoff)
                agit = agitated_vs_baseline(state, cfg)
                self._agit_hist.append(agit)
                if not agent_speaking and state.distress_instant is not None:
                    self._ans_agit.append(agit)
                if state.distress_instant is not None:
                    self._inst_hist.append(state.distress_instant >= cfg.ready_instant_threshold)
                if state.audio_reliability < cfg.low_reliability:
                    self._low_rel_since = self._low_rel_since if self._low_rel_since is not None else now
                else:
                    self._low_rel_since = None
                if agent_speaking:
                    self._low_conf_since = None
                elif state.baseline_ready and state.confidence < cfg.low_confidence:
                    self._low_conf_since = self._low_conf_since if self._low_conf_since is not None else now
                else:
                    self._low_conf_since = None
        except Exception as exc:  # pragma: no cover - defensive
            self._fault = self._fault or f"observe() error: {exc!r}"

    def enable_per_answer(self, on: bool = True) -> None:
        """Decide distress per answer (see ``answer_end``) instead of per tick."""
        with self._lock:
            self.per_answer = bool(on)

    def answer_verdict(self, avg: float | None, n: int) -> Mode | None:
        """The mode one answer's average distress maps to, or None if it had too few readings."""
        cfg = self.cfg
        if avg is None or n < cfg.answer_min_readings or not math.isfinite(avg):
            return None
        if avg >= cfg.answer_handoff:
            return Mode.HANDOFF
        if avg >= cfg.answer_deescalate:
            return Mode.DEESCALATE
        return Mode.NORMAL

    def answer_end(self, avg: float | None, n: int, now: float | None = None) -> Mode:
        """The caller finished an answer: ``avg`` of its ``n`` per-second distress readings. Sets the
        distress verdict until the next answer and returns the mode the call is in after it. An answer
        with fewer than ``answer_min_readings`` readings keeps the previous answer's verdict."""
        with self._lock:
            v = self.answer_verdict(avg, n)
            cfg = self.cfg
            agit, self._ans_agit = self._ans_agit, []
            ready = self._last_state is not None and self._last_state.baseline_ready
            if v is not None:
                band = {Mode.HANDOFF: f">= {cfg.answer_handoff}", Mode.DEESCALATE:
                        f"{cfg.answer_deescalate}-{cfg.answer_handoff}", Mode.NORMAL: f"< {cfg.answer_deescalate}"}[v]
                why = f"Last answer averaged distress {avg:.2f} ({band}) over {n} readings"
                if v is Mode.HANDOFF and not ready and cfg.answer_no_handoff_before_baseline:
                    # The caller's own baseline is still being learnt: one answer may slow the agent down,
                    # never end the call (MBRR 2026-12-15 log: handoff on the 2nd answer, baseline not ready).
                    v, why = Mode.DEESCALATE, why + "; baseline not ready yet, so de-escalate only"
                if (v is Mode.NORMAL and len(agit) >= cfg.answer_min_readings
                        and sum(agit) >= cfg.answer_agitated_share * len(agit)):
                    v = Mode.DEESCALATE
                    why = (f"Voice well above the caller's baseline in {sum(agit)} of {len(agit)} seconds of the "
                           f"last answer (distress average {avg:.2f})")
                self._answer = (v, float(avg), int(n), why)
            self.answers.append({"avg": avg, "n": n, "verdict": None if v is None else v.value})
            if now is not None:
                self._last_decision = self.tick(now, answer=True)
            return self._mode

    # ------------------------------------------------------------------ evaluation

    def tick(self, now: float, answer: bool = False) -> SafetyDecision:
        """Evaluate the rules at time ``now``. Never raises. ``answer``: called at the end of an answer, so
        a per-answer verdict takes effect at once (no exit dwell)."""
        with self._lock:
            try:
                decision = self._step(now, answer)
            except Exception as exc:
                self._fault = self._fault or f"controller error: {exc!r}"
                decision = self._commit(
                    now, _Verdict(Mode.HANDOFF, Rule.FAILSAFE, f"Controller error: {exc!r}"), force=True
                )
            self._last_decision = decision
            return decision

    def _rules(self, now: float) -> _Verdict:
        cfg = self.cfg
        s = self._last_state

        # Rule 1: fail-safe (and a person asking for a handoff)
        if self._operator is not None:
            return _Verdict(Mode.HANDOFF, Rule.FAILSAFE, f"Handoff requested by {self._operator}",
                            {"operator": 1.0}, cause="operator")
        if self._fault is not None:
            return _Verdict(Mode.HANDOFF, Rule.FAILSAFE, f"Critical failure: {self._fault}", cause="fault")
        if s is None or self._last_rx is None:
            waited = now - self._started_at
            if waited > cfg.startup_grace_s:
                return _Verdict(
                    Mode.HANDOFF, Rule.FAILSAFE, "No EMOTE update since call start",
                    {"waited_s": waited}, cause="fault",
                )
            return _Verdict(Mode.DEESCALATE, Rule.FAILSAFE, "Awaiting first EMOTE update", {"waited_s": waited},
                            cause="startup")
        stale = now - self._last_rx
        if stale > cfg.stale_after_s:
            return _Verdict(Mode.HANDOFF, Rule.FAILSAFE, f"EMOTE stale for {stale:.1f} s", {"stale_s": stale},
                            cause="fault")
        if self._low_rel_since is not None and now - self._low_rel_since >= cfg.low_reliability_for_s:
            return _Verdict(
                Mode.HANDOFF, Rule.FAILSAFE,
                f"Audio unreliable for {now - self._low_rel_since:.0f} s",
                {"audio_reliability": s.audio_reliability, "low_for_s": now - self._low_rel_since}, cause="fault",
            )

        if self.per_answer:
            return self._answer_rules(now, s)

        # Rule 2: detected distress
        if s.baseline_ready:
            inst = sum(self._inst_hist)
            if s.distress_prob >= cfg.ready_distress_handoff and inst >= cfg.ready_instant_k:
                return _Verdict(
                    Mode.HANDOFF, Rule.DISTRESS,
                    f"Distress {s.distress_prob:.2f} >= {cfg.ready_distress_handoff} and {inst} of last "
                    f"{len(self._inst_hist)} readings >= {cfg.ready_instant_threshold}",
                    {"distress_prob": s.distress_prob, "hits": float(inst)}, cause="model_distress",
                )
        hits = sum(self._distress_hist)
        if hits >= cfg.distress_k and (s.baseline_ready or not cfg.no_distress_handoff_before_baseline):  # also after the baseline is ready: backstop if no per-tick readings arrive
            return _Verdict(
                Mode.HANDOFF, Rule.DISTRESS,
                f"Distress >= {cfg.distress_handoff} in {hits} of last {len(self._distress_hist)} updates",
                {"distress_prob": s.distress_prob, "hits": float(hits)}, cause="model_distress",
            )

        # Rule 3: sustained low confidence
        if self._low_conf_since is not None and now - self._low_conf_since >= cfg.low_confidence_for_s:
            return _Verdict(
                Mode.HANDOFF, Rule.LOW_CONFIDENCE,
                f"Confidence < {cfg.low_confidence} for {now - self._low_conf_since:.0f} s",
                {"confidence": s.confidence, "low_for_s": now - self._low_conf_since}, cause="low_confidence",
            )

        # Rule 4: rising risk
        p15_seen = usable_forecast_p15(s)
        p15 = p15_seen if cfg.forecast_policy == "deescalate_only" else None
        trig = {"distress_prob": s.distress_prob}
        if p15_seen is not None:
            trig["p_distress_15s"] = p15_seen  # logged for the audit trail in every policy
        shaky = (not s.baseline_ready and s.confidence < cfg.deescalate_min_confidence_pre_baseline
                 and s.distress_prob < cfg.distress_handoff)
        de_at = cfg.ready_distress_deescalate if s.baseline_ready else cfg.distress_deescalate
        if s.distress_prob >= de_at and not shaky:
            return _Verdict(Mode.DEESCALATE, Rule.RISING_RISK,
                            f"Distress risk rising: EMOTE distress {s.distress_prob:.2f} >= {de_at}",
                            trig, cause="model_distress")
        if p15 is not None and p15 >= cfg.forecast_deescalate:
            return _Verdict(Mode.DEESCALATE, Rule.RISING_RISK,
                            f"Distress risk rising: forecast P(distress in 15 s) {p15:.2f} >= {cfg.forecast_deescalate}",
                            trig, cause="forecast")

        agit = sum(self._agit_hist)
        if agit >= cfg.agitation_k:
            trig["agitated_updates"] = float(agit)
            return _Verdict(Mode.DEESCALATE, Rule.RISING_RISK,
                            f"Voice well above caller's baseline in {agit} of last {len(self._agit_hist)} updates",
                            trig, cause="acoustic")

        blockers = []
        exit_at = cfg.ready_exit_distress if s.baseline_ready else cfg.exit_distress
        if s.distress_prob >= exit_at:
            blockers.append(f"distress {s.distress_prob:.2f} not below {exit_at}")
        if p15 is not None and p15 >= cfg.exit_forecast:
            blockers.append(f"forecast {p15:.2f} not below {cfg.exit_forecast}")
        if agit:
            blockers.append(f"voice above baseline in {agit} recent updates")
        return _Verdict(Mode.NORMAL, Rule.NORMAL, "No risk indicators", trig, clear=not blockers,
                        blockers=tuple(blockers))

    def _answer_rules(self, now: float, s: EmoteState) -> _Verdict:
        """Rules 2-4 in per-answer mode: the last finished answer's average sets the mode. Rule 3 (sustained
        low confidence) still runs per tick."""
        cfg = self.cfg
        if self._answer is not None and self._answer[0] is Mode.HANDOFF:
            _, avg, n, why = self._answer
            return _Verdict(Mode.HANDOFF, Rule.DISTRESS, why, {"answer_avg": avg, "answer_n": float(n)},
                            cause="model_distress")
        if self._low_conf_since is not None and now - self._low_conf_since >= cfg.low_confidence_for_s:
            return _Verdict(
                Mode.HANDOFF, Rule.LOW_CONFIDENCE,
                f"Confidence < {cfg.low_confidence} for {now - self._low_conf_since:.0f} s",
                {"confidence": s.confidence, "low_for_s": now - self._low_conf_since}, cause="low_confidence",
            )
        if self._answer is None:
            return _Verdict(Mode.NORMAL, Rule.NORMAL, "No answer scored yet", clear=True)
        mode, avg, n, why = self._answer
        trig = {"answer_avg": avg, "answer_n": float(n)}
        if mode is Mode.DEESCALATE:
            return _Verdict(Mode.DEESCALATE, Rule.RISING_RISK, why, trig, cause="model_distress")
        return _Verdict(Mode.NORMAL, Rule.NORMAL, why, trig, clear=True)

    def _step(self, now: float, answer: bool = False) -> SafetyDecision:
        if self._latched:
            return self._commit(now, _Verdict(Mode.HANDOFF, Rule.LATCHED, "Handoff latched for this call"))

        v = self._rules(now)
        if self._awaiting_first and self._last_state is not None:
            # First real data: take the rule result directly, no exit dwell from the startup hold.
            self._awaiting_first = False
            return self._commit(now, v, force=True)
        # Per-answer: the last answer's verdict applies at once in both directions (no exit dwell); it only
        # changes when an answer ends, so it cannot flicker between answers.
        return self._commit(now, v, force=self.per_answer)

    def _commit(self, now: float, v: _Verdict, force: bool = False) -> SafetyDecision:
        cur = self._mode
        if force or MODE_STRICTNESS[v.mode] >= MODE_STRICTNESS[cur]:
            # Stricter (or equal): apply immediately and reset the exit dwell.
            if v.rule is Rule.LATCHED:
                pass  # keep what started the handoff on screen
            elif v.mode is not cur or v.cause != self.cause[0]:
                self.cause = (v.cause, v.reason, now)
            else:
                self.cause = (v.cause, v.reason, self.cause[2])
            self._mode = v.mode
            self._relax_since = None
            rule, reason, trig = v.rule, v.reason, v.triggers
        else:
            # Less strict: only after exit_dwell_s continuously below the exit thresholds.
            if v.clear or v.mode is not Mode.NORMAL:
                # v.mode not NORMAL here means HANDOFF -> DEESCALATE (latch disabled); the
                # DEESCALATE rule itself is the lower bound, so it counts as clear.
                self._relax_since = self._relax_since if self._relax_since is not None else now
            else:
                self._relax_since = None  # inside the hysteresis band
            held = 0.0 if self._relax_since is None else now - self._relax_since
            if self._relax_since is not None and held >= self.cfg.exit_dwell_s:
                self._mode = v.mode
                self._relax_since = None
                self.cause = (v.cause, v.reason, now)
                rule, reason, trig = v.rule, v.reason, v.triggers
            else:
                rule = Rule.HOLD
                why = self.cause[1]
                if self._relax_since is None:
                    wait = "; ".join(v.blockers) or "inside the hysteresis band"
                    reason = f"Holding {cur.value} (started by: {why}). Not relaxing yet: {wait}"
                else:
                    reason = (f"Holding {cur.value} (started by: {why}). Calm for {held:.0f}/"
                              f"{self.cfg.exit_dwell_s:.0f} s before relaxing")
                trig = {**v.triggers, "held_s": held}

        if self._mode is Mode.HANDOFF and self.cfg.latch_handoff:
            self._latched = True

        s = self._last_state
        return SafetyDecision(
            call_id=self.call_id,
            t=now,
            mode=self._mode,
            mask=MODE_MASKS[self._mode],
            rule=rule,
            reason=reason,
            latched=self._latched,
            emote_seq=s.seq if s is not None else None,
            triggers={k: float(x) for k, x in trig.items() if isinstance(x, (int, float)) and math.isfinite(x)},
        )
