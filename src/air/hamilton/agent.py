"""HAMILTON agent: rank inside the controller's mask, enforce, and explain on mode change.

HAMILTON reads the controller's ``SafetyDecision``; it never imports, calls or changes the
controller. The executed action always comes from ``air.contracts.enforce``, so even a bug here
cannot produce an action outside the mask.
"""

from __future__ import annotations

import json
import logging
import math
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from air.contracts import Action, EmoteState, Mode, SafetyDecision, enforce
from air.hamilton.agentic import (
    AgentProposal,
    AgentStatus,
    AgentTrace,
    HamiltonAgent,
    HandoffBrief,
    HandoffBriefer,
    TraceEvent,
    validate_proposal,
)
from air.hamilton.config import HamiltonConfig, load_config
from air.hamilton.explain import FEATURE_LABELS, Explainer, Explanation, build_context
from air.hamilton.llm import ChatBackend, LLMBackend, make_backend
from air.hamilton.ranker import Ranking, extract_features, rank
from air.hamilton.tools import AgentSnapshot, HistoryPoint

# refresh the explanation when distress has moved this much since it was written, at most every N s
EXPLAIN_REFRESH_DISTRESS = 0.15
EXPLAIN_REFRESH_MIN_S = 5.0

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class HamiltonOutput:
    """One HAMILTON tick: the ranker's proposal, the enforced action, scores and the latest explanation."""
    t: float
    mode: Mode
    proposed: Action | None  # ranker's choice (None if the ranker failed)
    executed: Action  # enforce(mask, proposed): the only thing the speaking assistant acts on
    ranking: Ranking | None
    explanation: Explanation | None  # latest available; may be replaced later by the LLM version
    mode_changed: bool
    proposal_source: str = "ranker"  # "agent" when a validated LLM-agent proposal was used this tick
    agent_status: AgentStatus | None = None
    agent_proposal: AgentProposal | None = None
    agent_verdict: str | None = None  # validate_proposal's reason for the latest proposal on this tick
    brief: HandoffBrief | None = None
    events: tuple[TraceEvent, ...] = ()

    @property
    def suggested_line(self) -> str | None:
        """The line the assistant should say: the agent's when its proposal is in use, else the explanation's."""
        if self.proposal_source == "agent" and self.agent_proposal is not None:
            return self.agent_proposal.script_line
        return None if self.explanation is None else self.explanation.suggested_line

    def to_record(self) -> dict[str, object]:
        rec: dict[str, object] = {
            "t": self.t,
            "mode": self.mode.value,
            "proposed": None if self.proposed is None else self.proposed.value,
            "executed": self.executed.value,
            "mode_changed": self.mode_changed,
        }
        if self.ranking is not None:
            rec.update({f"score_{a.value}": s for a, s in self.ranking.scores.items()})
            rec.update({f"feat_{k}": v for k, v in self.ranking.features.as_dict().items()})
        if self.explanation is not None:
            rec.update({"explanation": self.explanation.text, "explanation_source": self.explanation.source})
        rec["proposal_source"] = self.proposal_source
        if self.agent_status is not None:
            rec["agent_status"] = self.agent_status.status
            rec["agent_status_detail"] = self.agent_status.detail
            rec["agent_latency_ms"] = self.agent_status.latency_ms
        p = self.agent_proposal
        if p is not None:
            rec.update({"agent_action": p.action.value, "agent_line": p.script_line, "agent_rationale": p.rationale,
                        "agent_offer_plan": None if p.offer is None else p.offer["plan_id"],
                        "agent_offer": None if p.offer is None else p.offer["description"],
                        "agent_requested_t": p.requested_t, "agent_tools": ",".join(p.tools_used),
                        "agent_verdict": self.agent_verdict})
        if self.brief is not None:
            rec.update({"handoff_brief": self.brief.text(), "brief_source": self.brief.source,
                        "brief_status": self.brief.status})
        if self.events:
            rec["agent_events"] = json.dumps([e.as_dict() for e in self.events])
        return rec


class Hamilton:
    """Deterministic action ranker inside the safety mask, with optional asynchronous LLM agents.

    Without an LLM (the default in tests and fast replays) HAMILTON is the linear ranker plus template
    explanations. With one (``--llm``), a tool-using Qwen3 agent proposes an action, a script line and a
    restructuring offer on mode / state / script-step changes, and a briefing agent writes the handoff
    brief. Nothing waits for the LLM: a proposal is used on a later tick only if ``validate_proposal``
    accepts it, and ``enforce`` still applies the safety mask. When the agent is on, the explainer stays
    on templates so the two do not compete for the one local model.
    """
    def __init__(
        self,
        config: HamiltonConfig | None = None,
        backend: LLMBackend | None = None,
        on_explanation: Callable[[Explanation], None] | None = None,
        use_configured_backend: bool = True,
        agent_backend: ChatBackend | None = None,
    ) -> None:
        self.cfg = config or load_config()
        ecfg, acfg = self.cfg.explanation, self.cfg.agent
        if backend is None and use_configured_backend:
            backend = make_backend(ecfg.backend, ecfg.model, ecfg.base_url, ecfg.max_tokens, ecfg.temperature,
                                   ecfg.num_thread)
        if agent_backend is None and use_configured_backend and acfg.enabled and hasattr(backend, "chat"):
            agent_backend = backend  # type: ignore[assignment]
        self.trace = AgentTrace()
        banned = tuple(ecfg.banned_phrases)
        self.agent = HamiltonAgent(acfg, agent_backend if acfg.enabled else None, self.trace, banned)
        self.briefer = HandoffBriefer(acfg, agent_backend if acfg.enabled else None, self.trace, banned)
        if self.agent.enabled and backend is agent_backend:
            backend = None  # one local model: the agent writes the line, explanations stay on templates
        self.explainer = Explainer(ecfg, backend, on_update=on_explanation)
        self._hist: deque[HistoryPoint] = deque(maxlen=600)
        self._actions: list[tuple[float, str]] = []
        self._last_state_label: str | None = None
        self._state_run = 0
        self._last_trigger_t = -1e9
        self._run_started_t = -1e9
        self._last_step: str | None = None
        self._pending: str | None = None  # trigger waiting for the agent to be free
        self._last_verdict: tuple[int, bool, str] | None = None
        if self.agent.enabled and hasattr(agent_backend, "warm"):
            # load the model now, in the background, so the first trigger does not pay for it
            def _warm() -> None:
                try:
                    agent_backend.warm(*self.agent.prefix())  # type: ignore[union-attr]
                    self.trace.emit(0.0, "Qwen3", "HAMILTON", "llm", f"model {getattr(agent_backend, 'model', '')} loaded")
                except Exception as exc:  # noqa: BLE001
                    self.trace.emit(0.0, "Qwen3", "HAMILTON", "error",
                                    f"model not reachable ({type(exc).__name__}); ranker and templates only")

            threading.Thread(target=_warm, name="hamilton-warm", daemon=True).start()
        self._last_mode: Mode | None = None
        self._explained_d: float | None = None  # distress quoted by the current explanation
        self._explained_t = -math.inf
        self._last_deescalation_t: float | None = None
        self._last_executed: Action | None = None
        self._history: deque[tuple[float, float]] = deque(maxlen=120)  # (EMOTE t, distress_prob)
        self._last_seq: int | None = None

    @property
    def explanation(self) -> Explanation | None:
        return self.explainer.latest

    def step(
        self,
        decision: SafetyDecision,
        state: EmoteState | None,
        script_step: str | None = None,
        now: float | None = None,
    ) -> HamiltonOutput:
        """Never raises. ``now`` defaults to ``decision.t`` (controller clock)."""
        t = decision.t if now is None else now
        ranking: Ranking | None = None
        proposed: Action | None = None
        new_reading = False
        try:
            since = None if self._last_deescalation_t is None else max(0.0, t - self._last_deescalation_t)
            # one history point per EMOTE update; skip the placeholder EMOTE sends before it has heard
            # any speech (confidence 0), which would read as a jump from 0 to the first estimate
            if state is not None and state.seq != self._last_seq and state.confidence > 0:
                self._history.append((float(state.t), float(state.distress_prob)))
                self._hist.append(HistoryPoint(float(state.t), float(state.distress_prob), state.state.value,
                                               float(state.confidence)))
                self._last_seq = state.seq
                new_reading = True
            feats = extract_features(state, since, script_step, self.cfg, self._history)
            ranking = rank(decision.mask, feats, self.cfg)
            proposed = ranking.best
        except Exception:  # enforce() falls back to the strictest allowed action
            log.exception("ranker failed; enforcing strictest allowed action")
            ranking, proposed = None, None

        # LLM agent proposal: used only if the deterministic validator accepts it on this tick
        source, verdict, prop = "ranker", None, None
        if self.agent.enabled:
            try:
                prop = self.agent.latest
                if prop is not None:
                    ok, verdict = validate_proposal(
                        prop, mode=decision.mode.value, allowed=decision.mask.allowed, ranker=proposed,
                        confidence=None if state is None else state.confidence, now=t, cfg=self.cfg.agent)
                    key = (id(prop), ok, verdict)
                    if key != self._last_verdict:
                        self._last_verdict = key
                        self.trace.emit(t, "HAMILTON validator", "HAMILTON", "verdict",
                                        f"agent proposal {prop.action.value}: {verdict}"
                                        + ("" if ok else "; ranker's choice used"))
                    if ok:
                        proposed, source = prop.action, "agent"
            except Exception:  # noqa: BLE001 - agent problems never touch the decision path
                log.exception("agent proposal check failed; ranker stays in charge")
                source = "ranker"
        executed = enforce(decision.mask, proposed)

        mode_changed = decision.mode is not self._last_mode
        # Recency marks the START of a de-escalation (mode entered, or the assistant switching to
        # slowing down). Re-stamping it on every tick HAMILTON keeps choosing SLOW_DOWN made
        # recency stick at 1 and locked the ranker into slowing down for the rest of the call.
        started_slow = executed is Action.SLOW_DOWN and self._last_executed is not Action.SLOW_DOWN
        if decision.mode is Mode.DEESCALATE and mode_changed or started_slow:
            self._last_deescalation_t = t
        explanation = self.explainer.latest
        # Re-explain on a mode change, an action change, or when the numbers the explanation quotes have
        # moved. Mode changes alone left a normal-mode call showing its first tick's text ("distress is
        # low (0.00)", from EMOTE's pre-estimate placeholder) long after distress had risen.
        d_now = None if state is None else state.distress_prob
        moved = (d_now is not None and (self._explained_d is None
                 or abs(d_now - self._explained_d) >= EXPLAIN_REFRESH_DISTRESS)
                 and t - self._explained_t >= EXPLAIN_REFRESH_MIN_S)
        placeholder = state is not None and state.confidence <= 0.0  # EMOTE has no estimate yet
        if mode_changed or executed is not self._last_executed or (moved and not placeholder):
            try:
                ctx = build_context(decision, executed, state, self.cfg.explanation.top_k_features, script_step)
                explanation = self.explainer.request(ctx)
                self._explained_d = None if placeholder else d_now
                self._explained_t = t
            except Exception:  # explanations are best-effort
                log.exception("explanation request failed")
        try:
            self._agent_hooks(decision, state, ranking, executed, script_step, t, mode_changed, new_reading, source)
        except Exception:  # noqa: BLE001 - the trace and the agents are best-effort
            log.exception("agent hooks failed")
        self._last_mode = decision.mode
        self._last_executed = executed
        return HamiltonOutput(
            t=t,
            mode=decision.mode,
            proposed=proposed,
            executed=executed,
            ranking=ranking,
            explanation=explanation,
            mode_changed=mode_changed,
            proposal_source=source,
            agent_status=self.agent.status if self.agent.enabled else None,
            agent_proposal=prop,
            agent_verdict=verdict,
            brief=self.briefer.latest,
            events=tuple(self.trace.drain()),
        )

    # ----------------------------------------------------------------------------- agents and trace
    def _snapshot(self, decision: SafetyDecision, state: EmoteState | None, ranking: Ranking | None,
                  executed: Action, script_step: str | None, t: float, trigger: str) -> AgentSnapshot:
        fc = None if state is None else state.forecast
        top: tuple[tuple[str, float], ...] = ()
        if state is not None:
            items = [(FEATURE_LABELS.get(k, k), float(v)) for k, v in state.evidence.items()
                     if isinstance(v, (int, float))]
            top = tuple(sorted(items, key=lambda kv: -abs(kv[1]))[:3])
        return AgentSnapshot(
            t=t, mode=decision.mode.value, rule=decision.rule.value, reason=decision.reason,
            allowed=tuple(sorted(a.value for a in decision.mask.allowed)),
            ranker_action=None if ranking is None or ranking.best is None else ranking.best.value,
            executed=executed.value, script_step=script_step,
            state=None if state is None else state.state.value,
            distress=None if state is None else round(float(state.distress_prob), 2),
            confidence=None if state is None else round(float(state.confidence), 2),
            arousal=None if state is None else float(state.arousal),
            valence=None if state is None else float(state.valence),
            top_deviations=top,
            forecast=None if fc is None else (fc.p_distress_5s, fc.p_distress_15s, fc.p_distress_30s),
            history=tuple(self._hist), actions_tried=tuple(self._actions), trigger=trigger,
            mock_path=self.cfg.agent.mock_path,
        )

    def _agent_hooks(self, decision: SafetyDecision, state: EmoteState | None, ranking: Ranking | None,
                     executed: Action, script_step: str | None, t: float, mode_changed: bool,
                     new_reading: bool, source: str) -> None:
        tr = self.trace
        if executed is not self._last_executed:
            self._actions.append((t, executed.value))
        # deterministic part of the trace: only when something changes, so the panel stays readable
        if mode_changed:
            tr.emit(t, "Safety gate", "HAMILTON", "gate",
                    f"mode {decision.mode.value} ({decision.rule.value}): allowed "
                    f"{', '.join(sorted(a.value for a in decision.mask.allowed))}")
        if executed is not self._last_executed or mode_changed:
            tr.emit(t, "HAMILTON", "Assistant", "proposal",
                    f"execute {executed.value} (from {source}"
                    + ("" if ranking is None or ranking.best is None else f"; ranker said {ranking.best.value}")
                    + ") after enforce()")

        # stable-state tracking for triggers and the trace (EMOTE flickers between neighbouring states;
        # only a state that holds for state_stable_updates readings is reported)
        acfg = self.cfg.agent
        label = None if state is None else state.state.value
        if new_reading and state is not None:
            if label == self._last_state_label:
                self._state_run += 1
            else:
                self._state_run, self._last_state_label = 1, label
            if self._state_run == acfg.state_stable_updates:
                tr.emit(t, "EMOTE", "HAMILTON", "signal",
                        f"caller {label} for {acfg.state_stable_updates} readings: distress "
                        f"{state.distress_prob:.2f}, confidence {state.confidence:.2f}"
                        + ("" if state.forecast is None else f", forecast 15 s {state.forecast.p_distress_15s:.2f}"))
        trigger = None
        if self._last_mode is None:  # first tick of the call: nothing has happened yet
            pass
        elif mode_changed:
            trigger = "mode_change"
        elif (new_reading and self._state_run == acfg.state_stable_updates
              and t - self._last_trigger_t >= acfg.min_interval_s and len(self._hist) > acfg.state_stable_updates):
            trigger = "state_change"
        elif (script_step != self._last_step and script_step in acfg.trigger_steps
              and t - self._last_trigger_t >= acfg.min_interval_s):
            trigger = "script_step"
        self._last_step = script_step
        if decision.mode is Mode.HANDOFF:
            self._pending = None
            if trigger == "mode_change":
                snap = self._snapshot(decision, state, ranking, executed, script_step, t, trigger)
                self.agent.cancel("call handed off; the briefing agent needs the model", t)
                self.briefer.request(snap, self.agent.latest)
            return  # nothing left to decide: the handoff is the controller's
        if not self.agent.enabled:
            return
        if trigger is not None:
            self._last_trigger_t = t
            if self.agent.busy:
                if trigger == "mode_change" and t - self._run_started_t >= acfg.min_restart_s:
                    # whatever it is working on would be stale on arrival (the validator re-checks the mode
                    # anyway, so a younger run is left to finish and the change is queued instead)
                    self.agent.cancel(f"mode changed to {decision.mode.value}; restarting with fresh facts", t)
                elif self._pending is None:
                    tr.emit(t, "HAMILTON", self.agent.NAME, "signal",
                            f"{trigger} noted; agent busy, will start on fresh facts when it is free")
                self._pending = trigger if self._pending != "mode_change" else self._pending
                return
            self._pending = trigger
        if self._pending is not None and not self.agent.busy:
            snap = self._snapshot(decision, state, ranking, executed, script_step, t, self._pending)
            if self.agent.request(snap):
                self._pending = None
                self._run_started_t = t

    def close(self, timeout: float = 1.0) -> None:
        """Give in-flight LLM work a moment to land (it is best-effort)."""
        self.explainer.wait_idle(timeout)
        self.agent.wait_idle(timeout)
        self.briefer.wait_idle(timeout)
