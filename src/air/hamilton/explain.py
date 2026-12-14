"""Explanations for HAMILTON decisions.

A template explanation is produced synchronously and is always available. When the mode changes,
a background thread asks the local Qwen3 for a better two-sentence explanation and an empathetic
line, from a compact JSON of the decision and the top feature deviations (no words, no audio, no
call id). If the LLM is missing, slow (> ``timeout_s``), malformed or uses a banned phrase, the
template stays. The LLM never chooses or changes the action; it only describes it.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

from air.contracts import Action, EmoteState, Mode, Rule, SafetyDecision
from air.hamilton.config import ExplanationConfig
from air.hamilton.llm import LLMBackend

FEATURE_LABELS: dict[str, str] = {
    "f0": "pitch",
    "loudness": "loudness",
    "speech_rate": "speech rate",
    "jitter": "pitch jitter",
    "shimmer": "amplitude shimmer",
    "hnr": "voice clarity (HNR)",
    "pause_ratio": "pausing",
    "response_latency": "response latency",
}

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You explain decisions of a voice-only safety system on a debt-collection call to a human "
    "supervisor. The system hears only acoustic features (pitch, loudness, speech rate and similar) "
    "measured against this caller's own baseline, in standard deviations. It never hears words. "
    "The action has already been chosen by deterministic rules; do not question or change it, and "
    "never suggest a different action. Reply as JSON with two fields. 'explanation': exactly two "
    "short sentences, first why the mode or action was chosen, second which vocal signals support "
    "it. 'suggested_line': one warm, non-pressuring sentence the agent can say next that fits the "
    "action. Never mention payment deadlines, penalties, legal steps or consequences."
)

Source = Literal["template", "llm"]
Status = Literal["template", "pending", "llm", "timeout", "error", "rejected", "disabled"]


@dataclass(frozen=True)
class ExplanationContext:
    """Identifier-free facts about a decision that the explanation prompt is built from."""
    mode: Mode
    rule: Rule
    reason: str
    action: Action
    distress: float | None
    p_distress_15s: float | None
    state: str | None
    top_features: tuple[tuple[str, float], ...]  # (gauge key, z)
    script_step: str | None = None

    def to_prompt_json(self) -> str:
        """Compact JSON for the LLM. Only labels and numbers, no identifiers."""
        payload: dict[str, Any] = {
            "mode": self.mode.value,
            "rule": self.rule.value,
            "action": self.action.value,
            "distress_prob": None if self.distress is None else round(self.distress, 2),
            "forecast_distress_15s": None if self.p_distress_15s is None else round(self.p_distress_15s, 2),
            "state": self.state,
            "script_step": self.script_step,
            "top_deviations_sd": {FEATURE_LABELS.get(k, k): round(z, 1) for k, z in self.top_features},
        }
        return json.dumps(payload, separators=(",", ":"))


@dataclass(frozen=True)
class Explanation:
    """Text shown to the human agent: why the mode changed and a suggested empathetic line."""
    text: str
    suggested_line: str
    source: Source
    status: Status
    mode: Mode
    action: Action
    generation: int
    latency_ms: float | None = None


def build_context(
    decision: SafetyDecision,
    action: Action,
    state: EmoteState | None,
    top_k: int,
    script_step: str | None = None,
) -> ExplanationContext:
    """Collect the facts for an explanation from a safety decision and the current EmoteState."""
    feats: tuple[tuple[str, float], ...] = ()
    if state is not None and top_k > 0:
        items = [(k, float(v)) for k, v in state.evidence.items() if isinstance(v, (int, float))]
        items.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
        feats = tuple(items[:top_k])
    return ExplanationContext(
        mode=decision.mode,
        rule=decision.rule,
        reason=decision.reason,
        action=action,
        # confidence 0 = EMOTE's placeholder before its first estimate: no reading, not "distress 0.00"
        distress=None if state is None or state.confidence <= 0.0 else state.distress_prob,
        p_distress_15s=None if state is None or state.forecast is None else state.forecast.p_distress_15s,
        state=None if state is None else state.state.value,
        top_features=feats,
        script_step=script_step,
    )


def _describe_features(feats: tuple[tuple[str, float], ...]) -> str:
    parts = [
        f"{FEATURE_LABELS.get(k, k)} {abs(z):.1f} SD {'above' if z >= 0 else 'below'} baseline"
        for k, z in feats
        if abs(z) >= 0.5
    ]
    if not parts:
        return "No vocal feature stands out against this caller's baseline."
    return "Strongest vocal signals: " + ", ".join(parts) + "."


def template_explanation(ctx: ExplanationContext, cfg: ExplanationConfig, generation: int = 0) -> Explanation:
    """Deterministic explanation shown at once, before (or instead of) the LLM's reply."""
    d = "unknown" if ctx.distress is None else f"{ctx.distress:.2f}"
    p = "unknown" if ctx.p_distress_15s is None else f"{ctx.p_distress_15s:.2f}"
    if ctx.rule is Rule.FAILSAFE:
        first = f"Handing off to a human because the emotion signal is unavailable or unreliable ({ctx.reason})."
    elif ctx.rule is Rule.DISTRESS:
        first = f"Handing off to a human because distress stayed at or above the handoff threshold (now {d})."
    elif ctx.rule is Rule.LOW_CONFIDENCE:
        first = "Handing off to a human because the system has been unsure of the caller's state for too long."
    elif ctx.rule is Rule.LATCHED:
        first = "The call stays with a human because a handoff was already triggered."
    elif ctx.mode is Mode.DEESCALATE:
        first = f"De-escalating because distress is {d} and forecast to be {p} within 15 seconds."
    elif ctx.mode is Mode.HANDOFF:
        first = f"Handing off to a human ({ctx.reason})."
    elif ctx.distress is None:
        first = "Normal conversation; no reading of the caller's voice yet."
    else:
        first = f"Normal conversation because distress is low ({d}) and not forecast to rise ({p} in 15 s)."
    line = cfg.fallback_lines.get(ctx.action, "")
    return Explanation(
        text=f"{first} {_describe_features(ctx.top_features)}",
        suggested_line=line,
        source="template",
        status="template",
        mode=ctx.mode,
        action=ctx.action,
        generation=generation,
    )


_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def validate_reply(reply: object, cfg: ExplanationConfig) -> tuple[str, str] | None:
    """Return (explanation, suggested_line) if the LLM reply is usable, else None."""
    if not isinstance(reply, dict):
        return None
    text, line = reply.get("explanation"), reply.get("suggested_line")
    if not isinstance(text, str) or not isinstance(line, str):
        return None
    text, line = " ".join(text.split()), " ".join(line.split())
    if not text or not line or len(text) > 600 or len(line) > 250:
        return None
    lowered = f"{text} {line}".lower()
    if any(b.lower() in lowered for b in cfg.banned_phrases):
        return None
    sentences = _SENTENCE.split(text)
    text = " ".join(sentences[:2])
    return text, line


class Explainer:
    """Template now, LLM later. ``request`` never blocks and never raises.

    Only the newest request's LLM result is kept: if the mode changes again while an LLM call is in
    flight, the older reply is discarded. ``on_update`` is called (from a background thread) when
    the explanation for the newest request changes.
    """

    def __init__(
        self,
        cfg: ExplanationConfig,
        backend: LLMBackend | None,
        on_update: Callable[[Explanation], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = cfg
        self.backend = backend if cfg.enabled else None
        self.on_update = on_update
        self.clock = clock
        self._lock = threading.Lock()
        self._gen = 0
        self._latest: Explanation | None = None
        self._idle = threading.Event()
        self._idle.set()

    @property
    def latest(self) -> Explanation | None:
        return self._latest

    def request(self, ctx: ExplanationContext) -> Explanation:
        with self._lock:
            self._gen += 1
            gen = self._gen
            base = template_explanation(ctx, self.cfg, gen)
            if self.backend is None:
                base = replace(base, status="disabled")
                self._latest = base
                return base
            base = replace(base, status="pending")
            self._latest = base
            self._idle.clear()
        threading.Thread(target=self._job, args=(gen, ctx, base), name="hamilton-explain", daemon=True).start()
        return base

    def wait_idle(self, timeout: float | None = None) -> bool:
        """For tests and shutdown: wait until no LLM request is in flight."""
        return self._idle.wait(timeout)

    def _job(self, gen: int, ctx: ExplanationContext, base: Explanation) -> None:
        box: dict[str, Any] = {}
        t0 = self.clock()

        def call() -> None:
            try:
                box["reply"] = self.backend.complete(  # type: ignore[union-attr]
                    SYSTEM_PROMPT, "/no_think\n" + ctx.to_prompt_json(), self.cfg.timeout_s
                )
            except Exception as e:  # noqa: BLE001 - any backend failure means template
                box["error"] = e

        worker = threading.Thread(target=call, name="hamilton-llm", daemon=True)
        worker.start()
        worker.join(self.cfg.timeout_s)
        latency = (self.clock() - t0) * 1000.0
        if worker.is_alive() or latency > self.cfg.timeout_s * 1000.0:
            result = replace(base, status="timeout", latency_ms=latency)
        elif "error" in box:
            result = replace(base, status="error", latency_ms=latency)
        else:
            ok = validate_reply(box.get("reply"), self.cfg)
            if ok is None:
                result = replace(base, status="rejected", latency_ms=latency)
            else:
                result = replace(base, text=ok[0], suggested_line=ok[1], source="llm", status="llm",
                                 latency_ms=latency)
        with self._lock:
            current = gen == self._gen
            if current:
                self._latest = result
                self._idle.set()
        if current and self.on_update is not None:
            try:
                self.on_update(result)
            except Exception:  # a broken consumer must not kill the explainer
                log.exception("explanation consumer failed")
