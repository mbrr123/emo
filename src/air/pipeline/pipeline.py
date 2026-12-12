"""One call, end to end: audio hop -> FrontEnd -> EMOTE -> forecast (advisory) -> safety -> HAMILTON.

    p = CallPipeline.create("call-1")
    for start, hop in hops:                 # 1 s of 16 kHz mono at sample position ``start``
        rec = p.process_hop(hop, start)     # one flat dict per tick (see ``air.pipeline.records``)

Order inside a tick, and why:

1. Half-duplex gate: samples where the assistant was speaking (plus the hold-off) become comfort noise,
   and any agent turn that ended before this hop is reported with ``FrontEnd.mark_agent_turn_end``.
2. ``FrontEnd.process_hop`` -> Observation.
3. ``EmoteTracker.update(obs, window_audio)`` -> EmoteState, then
   ``FrontEnd.set_distress_feedback(EmoteTracker.baseline_feedback(state))`` so the baseline freezes
   while the caller is distressed (and only once the baseline is ready).
4. ``GuardedForecaster.attach``: only sets ``state.forecast``; never raises; advisory.
5. ``SafetyController.observe`` + ``tick``: the mode and the action mask. Never waits on HAMILTON or
   the LLM. In live mode a ``SafetyLoop`` watchdog also ticks the controller every 0.25 s on its own
   thread, so a stalled pipeline still ends in a fail-safe handoff.
6. ``Hamilton.step``: ranks inside the mask; ``enforce`` produces the executed action.

Any exception in steps 2-3 is reported to the controller as a fault (fail-safe handoff), never raised.

Clock: in fast replay the controller's clock is call time (``obs.t``), so a whole call can be scored
faster than real time with exactly the decisions a real-time run would make if EMOTE kept up. In
real-time replay and live mic the clock is ``time.monotonic()``, so EMOTE latency counts against the
staleness rule as it would on stage.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from air.contracts import EmoteState
from air.pipeline.gate import HalfDuplexGate
from air.pipeline.records import build_record

if TYPE_CHECKING:
    from air.audio import FrontEnd
    from air.audio.config import FrontEndConfig
    from air.emote.model import EmoteTracker
    from air.forecast import GuardedForecaster
    from air.hamilton import Hamilton
    from air.hamilton.config import HamiltonConfig
    from air.hamilton.explain import Explanation
    from air.safety import SafetyController
    from air.safety.config import SafetyConfig

log = logging.getLogger(__name__)

# Script step by call time, used when the assistant does not report its own step. Same schedule as
# air.evaluation.decisions so replays and the decision report agree.
DEFAULT_SCRIPT: tuple[tuple[float, str], ...] = (
    (10.0, "greeting"), (20.0, "identity_check"), (35.0, "reminder"),
    (60.0, "payment_discussion"), (90.0, "negotiation"), (float("inf"), "closing"),
)


def scripted_step(t: float, script: Sequence[tuple[float, str]] = DEFAULT_SCRIPT) -> str:
    """Collection script step at call time ``t`` (stand-in for the real dialogue manager)."""
    return next(s for end, s in script if t < end)


Labels = list[tuple[float, float, str]]


def label_at(labels: Labels | None, t: float) -> str | None:
    """Ground-truth state label covering time ``t``, if labels were supplied."""
    if not labels:
        return None
    for a, b, s in labels:
        if a <= t <= b:
            return s
    return None


class CallPipeline:
    """Per-call state for the whole chain. Not thread-safe: one thread calls ``process_hop``.

    ``gate.agent_start`` / ``gate.agent_end`` may be called from any thread (the assistant's).
    """

    def __init__(
        self,
        call_id: str,
        frontend: FrontEnd,
        tracker: EmoteTracker,
        controller: SafetyController,
        hamilton: Hamilton,
        forecaster: GuardedForecaster | None = None,
        gate: HalfDuplexGate | None = None,
        clock: Callable[[], float] | None = None,
        script_step: Callable[[float], str | None] | None = scripted_step,
        labels: Labels | None = None,
        keep_state_json: bool = True,
    ) -> None:
        self.call_id = call_id
        self.fe = frontend
        self.tracker = tracker
        self.controller = controller
        self.hamilton = hamilton
        self.forecaster = forecaster
        self.gate = gate or HalfDuplexGate(frontend.sr, enabled=False)
        self.clock = clock  # None = call time (fast replay)
        self.script_step = script_step
        self.labels = labels
        self.keep_state_json = keep_state_json
        self.last_state: EmoteState | None = None
        self.last_record: dict | None = None
        self.faults = 0

    # ------------------------------------------------------------------ construction
    @classmethod
    def create(
        cls,
        call_id: str,
        *,
        tracker: EmoteTracker | None = None,
        models_dir: str | Path | None = None,
        use_w2v2: bool = True,
        forecast: bool = True,
        llm: bool = False,
        realtime: bool = False,
        gate: HalfDuplexGate | None = None,
        holdoff_s: float = 0.3,
        labels: Labels | None = None,
        script_step: Callable[[float], str | None] | None = scripted_step,
        audio_cfg: FrontEndConfig | None = None,
        safety_cfg: SafetyConfig | None = None,
        hamilton_cfg: HamiltonConfig | None = None,
        frontend: FrontEnd | None = None,
        on_explanation: Callable[[Explanation], None] | None = None,
    ) -> CallPipeline:
        from air.audio import FrontEnd, load_config
        from air.hamilton import Hamilton
        from air.safety import SafetyController

        fe = frontend or FrontEnd(call_id, audio_cfg or load_config())
        if tracker is None:
            from air.emote.model import MODELS_DIR, EmoteTracker

            tracker = EmoteTracker.load(models_dir or MODELS_DIR, use_w2v2=use_w2v2)
        tracker.reset()
        fc = None
        if forecast:
            try:
                from air.forecast import GuardedForecaster, ParticleForecaster, load_params

                fc = GuardedForecaster(ParticleForecaster(load_params()))
            except Exception as exc:  # noqa: BLE001 - the forecast is optional
                log.warning("forecaster unavailable, running without it: %r", exc)
        clock = time.monotonic if realtime else None
        ctl = SafetyController(safety_cfg, call_id=call_id, now=clock() if clock else 0.0)
        ham = Hamilton(hamilton_cfg, use_configured_backend=llm, on_explanation=on_explanation)
        gate = gate or HalfDuplexGate(fe.sr, holdoff_s=holdoff_s)
        return cls(call_id, fe, tracker, ctl, ham, fc, gate, clock, script_step, labels)

    def now(self, obs_t: float) -> float:
        return obs_t if self.clock is None else self.clock()

    # ------------------------------------------------------------------ per tick
    def process_hop(self, hop: np.ndarray, start: int | None = None) -> dict | None:
        """One hop of samples starting at sample ``start`` (default: right after the previous hop).

        Returns the tick record, or None if the front end failed on this hop (the fault is reported).
        """
        timing: dict[str, float] = {}
        t_all = time.perf_counter()
        start = int(round(self.fe.t * self.fe.sr)) if start is None else int(start)

        # 1. half-duplex
        hop, muted = self.gate.apply(np.asarray(hop, dtype=np.float32).reshape(-1), start)
        for t_end in self.gate.turn_ends_before(start + len(hop)):
            self.fe.mark_agent_turn_end(t_end)

        # 2. front end
        t0 = time.perf_counter()
        try:
            obs = self.fe.process_hop(hop)
        except Exception as exc:  # noqa: BLE001
            self._fault(f"audio front end: {exc!r}")
            return None
        timing["frontend_ms"] = (time.perf_counter() - t0) * 1e3

        # 3. EMOTE + baseline feedback
        t0 = time.perf_counter()
        state: EmoteState | None = None
        try:
            audio = self.fe.window_audio() if getattr(self.tracker, "primary", None) is not None else None
            state = self.tracker.update(obs, audio)
            self.fe.set_distress_feedback(self.tracker.baseline_feedback(state))
        except Exception as exc:  # noqa: BLE001
            self._fault(f"EMOTE: {exc!r}")
        timing["emote_ms"] = (time.perf_counter() - t0) * 1e3

        # 4. forecast (advisory)
        t0 = time.perf_counter()
        if state is not None and self.forecaster is not None:
            state = self.forecaster.attach(state)
        timing["forecast_ms"] = (time.perf_counter() - t0) * 1e3

        # 5. safety
        t0 = time.perf_counter()
        now = self.now(obs.t)
        if state is not None:
            self.controller.observe(state, now)
        decision = self.controller.tick(now)
        timing["safety_ms"] = (time.perf_counter() - t0) * 1e3

        # 6. HAMILTON
        t0 = time.perf_counter()
        step = self.script_step(obs.t) if self.script_step is not None else None
        out = self.hamilton.step(decision, state, step, now=obs.t)
        timing["hamilton_ms"] = (time.perf_counter() - t0) * 1e3
        timing["total_ms"] = (time.perf_counter() - t_all) * 1e3

        self.last_state = state
        rec = build_record(
            obs, state, decision, out,
            muted_fraction=muted,
            script_step=step,
            label=label_at(self.labels, obs.t),
            backend=getattr(self.tracker, "last_backend", None),
            forecaster_active=None if self.forecaster is None else self.forecaster.active,
            timing=timing,
            keep_state_json=self.keep_state_json,
        )
        bu = getattr(self.fe, "last_baseline_update", None)  # contamination audit, as in forecast.collect
        if bu is not None:
            rec["baseline_committed"] = sum(ct is not None for ct in getattr(bu, "committed_t", ()) or ())
        self.last_record = rec
        return rec

    def _fault(self, why: str) -> None:
        self.faults += 1
        log.error("pipeline fault: %s", why)
        self.controller.report_fault(why, self.now(self.fe.t))

    def close(self, llm_grace_s: float = 1.0) -> dict | None:
        """Give in-flight LLM work a moment to land (it is best-effort). Returns a ``trace`` record with
        any agent-trace messages emitted after the last tick, or None."""
        try:
            self.hamilton.close(llm_grace_s)
            events = self.hamilton.trace.drain()
        except Exception:  # noqa: BLE001
            log.debug("hamilton close failed", exc_info=True)
            return None
        if not events:
            return None
        from air.pipeline.records import trace_record

        return trace_record(self.call_id, events, None if self.last_record is None else self.last_record.get("t"))
