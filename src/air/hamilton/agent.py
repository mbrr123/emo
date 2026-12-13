"""HAMILTON agent: rank inside the controller's mask, enforce, and explain on mode change.

HAMILTON reads the controller's ``SafetyDecision``; it never imports, calls or changes the
controller. The executed action always comes from ``air.contracts.enforce``, so even a bug here
cannot produce an action outside the mask.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from air.contracts import Action, EmoteState, Mode, SafetyDecision, enforce
from air.hamilton.config import HamiltonConfig, load_config
from air.hamilton.explain import Explainer, Explanation, build_context
from air.hamilton.llm import LLMBackend, make_backend
from air.hamilton.ranker import Ranking, extract_features, rank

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
        return rec


class Hamilton:
    """Deterministic action ranker inside the safety mask, with asynchronous LLM explanations.

    The LLM only describes the chosen action; it never chooses it and is never awaited on the tick.
    """
    def __init__(
        self,
        config: HamiltonConfig | None = None,
        backend: LLMBackend | None = None,
        on_explanation: Callable[[Explanation], None] | None = None,
        use_configured_backend: bool = True,
    ) -> None:
        self.cfg = config or load_config()
        ecfg = self.cfg.explanation
        if backend is None and use_configured_backend:
            backend = make_backend(ecfg.backend, ecfg.model, ecfg.base_url, ecfg.max_tokens, ecfg.temperature)
        self.explainer = Explainer(ecfg, backend, on_update=on_explanation)
        self._last_mode: Mode | None = None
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
        try:
            since = None if self._last_deescalation_t is None else max(0.0, t - self._last_deescalation_t)
            # one history point per EMOTE update; skip the placeholder EMOTE sends before it has heard
            # any speech (confidence 0), which would read as a jump from 0 to the first estimate
            if state is not None and state.seq != self._last_seq and state.confidence > 0:
                self._history.append((float(state.t), float(state.distress_prob)))
                self._last_seq = state.seq
            feats = extract_features(state, since, script_step, self.cfg, self._history)
            ranking = rank(decision.mask, feats, self.cfg)
            proposed = ranking.best
        except Exception:  # enforce() falls back to the strictest allowed action
            log.exception("ranker failed; enforcing strictest allowed action")
            ranking, proposed = None, None
        executed = enforce(decision.mask, proposed)

        mode_changed = decision.mode is not self._last_mode
        # Recency marks the START of a de-escalation (mode entered, or the assistant switching to
        # slowing down). Re-stamping it on every tick HAMILTON keeps choosing SLOW_DOWN made
        # recency stick at 1 and locked the ranker into slowing down for the rest of the call.
        started_slow = executed is Action.SLOW_DOWN and self._last_executed is not Action.SLOW_DOWN
        if decision.mode is Mode.DEESCALATE and mode_changed or started_slow:
            self._last_deescalation_t = t
        explanation = self.explainer.latest
        if mode_changed:
            try:
                ctx = build_context(decision, executed, state, self.cfg.explanation.top_k_features, script_step)
                explanation = self.explainer.request(ctx)
            except Exception:  # explanations are best-effort
                log.exception("explanation request failed")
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
        )
