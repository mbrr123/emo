"""Shared data contract for every AIR Assistance workstream.

Everything that crosses a module boundary is one of these models:

    audio front end --Observation--> EMOTE --EmoteState--> safety controller --SafetyDecision-->
    HAMILTON (ranks only inside ``SafetyDecision.mask``) --> enforce() --> speaking assistant

Rules for changing this file:
- Add fields with defaults; never rename or remove a field without telling every workstream.
- No transcripts, words or raw audio ever appear in these models. Only acoustic features.
- Times are seconds as floats. ``t`` is seconds since call start; wall-clock/monotonic
  receive times are tracked by the consumer, not stored here.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "0.2.0"  # 0.2: EmoteState.indicators, EmoteState.detail

# The six dashboard gauges. Keys used in ``Observation.gauges`` and ``Observation.gauge_z``.
GAUGES: tuple[str, ...] = ("f0", "loudness", "speech_rate", "jitter", "shimmer", "hnr")


class _Model(BaseModel):
    # Frozen so a state object can be shared between threads without copies.
    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------------------
# Audio front end -> EMOTE
# --------------------------------------------------------------------------------------


class QualityFlags(_Model):
    """Per-tick audio quality measurements. They feed ``audio_reliability``."""

    voiced_ratio: float = Field(ge=0.0, le=1.0, description="Share of the 5 s window VAD marks as speech.")
    clipping_fraction: float = Field(0.0, ge=0.0, le=1.0, description="Share of clipped samples.")
    snr_db: float | None = Field(None, description="Speech vs non-speech energy estimate, dB.")
    f0_confidence: float | None = Field(
        None, ge=0.0, le=1.0, description="Mean pitch-tracker confidence on voiced frames."
    )


class Observation(_Model):
    """One tick (every 1 s) of acoustic features over the trailing 5 s window.

    ``features`` holds the self-aggregated eGeMAPSv02 LLD statistics (for example
    ``"F0semitoneFrom27.5Hz_sma3nz__mean"``) and any extra model inputs. ``gauges`` holds the six
    human-readable values; ``gauge_z`` the same six as z-scores against the caller's own baseline.
    Values are ``None`` when the window had too little voiced speech to estimate them.
    """

    schema_version: str = SCHEMA_VERSION
    call_id: str
    seq: int = Field(ge=0, description="Tick counter within the call, starts at 0.")
    t: float = Field(ge=0.0, description="End of the window, seconds since call start.")
    window_s: float = Field(5.0, gt=0.0)
    hop_s: float = Field(1.0, gt=0.0)

    is_speech: bool = Field(description="VAD says the latest hop contains borrower speech.")
    silence_run_s: float = Field(0.0, ge=0.0, description="Length of the current silence run.")
    response_latency_s: float | None = Field(
        None, ge=0.0, description="Gap between agent turn end and borrower speech onset, if known."
    )

    gauges: dict[str, float | None] = Field(default_factory=dict)
    gauge_z: dict[str, float | None] = Field(default_factory=dict)
    features: dict[str, float] = Field(default_factory=dict)

    quality: QualityFlags
    audio_reliability: float = Field(ge=0.0, le=1.0, description="0 = unusable, 1 = clean.")
    baseline_ready: bool = Field(False, description="Personal baseline has enough voiced seconds.")
    baseline_frozen: bool = Field(False, description="Baseline updates were frozen this tick.")


# --------------------------------------------------------------------------------------
# EMOTE -> controller / HAMILTON / dashboard
# --------------------------------------------------------------------------------------


class EmotionState(str, Enum):
    """Four states the audio can support (evasive / cooperative are deliberately absent)."""

    CALM = "calm"
    AGITATED = "agitated"  # stressed or angry
    SUBDUED_DISTRESS = "subdued_distress"  # quiet distress, resigned
    UNCERTAIN = "uncertain"


class Regime(str, Enum):
    """Coarse direction of the caller's state over recent seconds."""
    STABLE = "stable"
    ESCALATING = "escalating"
    WITHDRAWING = "withdrawing"


class Forecast(_Model):
    """Particle-filter forecast of entering the distress region within each horizon."""

    p_distress_5s: float = Field(ge=0.0, le=1.0)
    p_distress_15s: float = Field(ge=0.0, le=1.0)
    p_distress_30s: float = Field(ge=0.0, le=1.0)
    # Optional 10th-90th percentile band of distress probability per horizon, for the fan chart.
    band_5s: tuple[float, float] | None = None
    band_15s: tuple[float, float] | None = None
    band_30s: tuple[float, float] | None = None
    regime_probs: dict[Regime, float] = Field(default_factory=dict)
    method: str = Field("particle_filter",
                        description="adaptive_pf | hmm_forward | particle_filter | persistence | ewma | logistic")
    # What the adaptive filter has learned about THIS caller (None for methods that do not learn).
    escalation_per_min: float | None = None  # exits from calm per minute (posterior mean)
    escalation_band_per_min: tuple[float, float] | None = None  # 10-90 % posterior
    recovery_per_min: float | None = None  # returns to calm per minute from distress (posterior mean)
    prior_escalation_per_min: float | None = None  # the population prior, for comparison
    prior_recovery_per_min: float | None = None
    s_to_distress_median: float | None = None  # median s to the first distress episode, if calm now
    # Numbers from a second forecaster run alongside (the exact HMM forward filter), for display only.
    cross_check: dict[str, float] = Field(default_factory=dict)


class Indicator(_Model):
    """One of the six primary acoustic indicators, in display units and against the caller's baseline.

    ``value`` is None when the window had too little speech. ``z`` is None until the baseline has
    enough accepted ticks (check ``EmoteState.baseline_ready`` before trusting it).
    """

    value: float | None = None
    z: float | None = None
    unit: str = ""


# Display units of the six indicators (``Observation.gauges`` uses the same units).
INDICATOR_UNITS: dict[str, str] = {
    "f0": "Hz",
    "loudness": "sone",
    "speech_rate": "syl/s",
    "jitter": "ratio",
    "shimmer": "dB",
    "hnr": "dB",
}


class AcousticIndicators(_Model):
    """The six primary acoustic indicators from the original design, carried explicitly on every
    EmoteState (not only as the top-3 ``evidence``), plus the two timing signals tracked separately.
    """

    f0: Indicator = Field(default_factory=lambda: Indicator(unit="Hz"))
    loudness: Indicator = Field(default_factory=lambda: Indicator(unit="sone"))
    speech_rate: Indicator = Field(default_factory=lambda: Indicator(unit="syl/s"))
    jitter: Indicator = Field(default_factory=lambda: Indicator(unit="ratio"))
    shimmer: Indicator = Field(default_factory=lambda: Indicator(unit="dB"))
    hnr: Indicator = Field(default_factory=lambda: Indicator(unit="dB"))
    silence_run_s: float = Field(0.0, ge=0.0)
    response_latency_s: float | None = Field(None, ge=0.0)

    @classmethod
    def from_observation(cls, obs: Observation) -> AcousticIndicators:
        def ind(g: str) -> Indicator:
            v, z = obs.gauges.get(g), obs.gauge_z.get(g)
            ok = lambda x: x if isinstance(x, (int, float)) and math.isfinite(x) else None
            return Indicator(value=ok(v), z=ok(z), unit=INDICATOR_UNITS[g])

        return cls(**{g: ind(g) for g in GAUGES}, silence_run_s=obs.silence_run_s,
                   response_latency_s=obs.response_latency_s)

    def as_dict(self) -> dict[str, float | None]:
        """Flat {name: value, name__z: z, ...} for logs and the dashboard."""
        out: dict[str, float | None] = {}
        for g in GAUGES:
            i: Indicator = getattr(self, g)
            out[g], out[f"{g}__z"] = i.value, i.z
        out["silence_run_s"], out["response_latency_s"] = self.silence_run_s, self.response_latency_s
        return out


class DetailedState(str, Enum):
    """Richer internal estimates behind the four public states.

    Five of the seven project-level states have acoustic proxies in the training corpora. The public
    ``EmotionState`` (what the controller reads) is their aggregate: calm -> calm, stressed and angry
    -> agitated, distressed and resigned -> subdued_distress. ``evasive`` and ``cooperative`` cannot be
    established from the voice alone and are never estimated (see ``UNSUPPORTED_STATES``).
    """

    CALM = "calm"
    STRESSED = "stressed"
    ANGRY = "angry"
    DISTRESSED = "distressed"
    RESIGNED = "resigned"


DETAIL_TO_STATE: dict[DetailedState, EmotionState] = {
    DetailedState.CALM: EmotionState.CALM,
    DetailedState.STRESSED: EmotionState.AGITATED,
    DetailedState.ANGRY: EmotionState.AGITATED,
    DetailedState.DISTRESSED: EmotionState.SUBDUED_DISTRESS,
    DetailedState.RESIGNED: EmotionState.SUBDUED_DISTRESS,
}
UNSUPPORTED_STATES: tuple[str, ...] = ("evasive", "cooperative")


class EmoteDetail(_Model):
    """Internal estimates kept alongside the coarse state. Display and audit only: the safety
    controller reads ``state``, ``distress_prob`` and ``confidence``, never these."""

    dominance: float | None = Field(None, ge=-1.0, le=1.0)
    # P(detailed state), sums to 1 over the five supported states (before abstention).
    probs: dict[DetailedState, float] = Field(default_factory=dict)
    top: DetailedState | None = None
    # Separate scores the coarse state merges: how agitated vs how subdued the distress looks.
    p_agitated: float | None = Field(None, ge=0.0, le=1.0)
    p_subdued: float | None = Field(None, ge=0.0, le=1.0)
    unsupported: tuple[str, ...] = UNSUPPORTED_STATES
    backend: str | None = None


class EmoteState(_Model):
    """EMOTE's output for one tick."""

    schema_version: str = SCHEMA_VERSION
    call_id: str
    seq: int = Field(ge=0)
    t: float = Field(ge=0.0)

    arousal: float = Field(ge=-1.0, le=1.0)
    valence: float = Field(ge=-1.0, le=1.0)
    state: EmotionState
    state_probs: dict[EmotionState, float] = Field(default_factory=dict)
    distress_prob: float = Field(ge=0.0, le=1.0)
    # This tick's own (unsmoothed) distress reading; None when the tick produced no new estimate
    # (silence, agent speaking, too little speech). The safety controller uses it to require more than
    # a one-second blip before a handoff once distress_prob decays slowly.
    distress_instant: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    audio_reliability: float = Field(ge=0.0, le=1.0)
    baseline_ready: bool = False
    forecast: Forecast | None = None

    # Top contributing features vs baseline, e.g. {"f0": 2.1, "speech_rate": -1.4} (in SD).
    # Used by HAMILTON's explanation and the audit log.
    evidence: dict[str, float] = Field(default_factory=dict)
    # All six acoustic indicators (value + baseline z), silence run and response latency.
    indicators: AcousticIndicators | None = None
    # Richer internal estimates behind ``state`` (detailed states, dominance). Not read by safety.
    detail: EmoteDetail | None = None


# --------------------------------------------------------------------------------------
# Controller -> HAMILTON -> executor
# --------------------------------------------------------------------------------------


class Action(str, Enum):
    """What the speaking assistant may do next; HAMILTON proposes one, ``enforce`` decides."""
    CONTINUE = "continue"
    SLOW_DOWN = "slow_down_empathise"
    OFFER_RESTRUCTURING = "offer_restructuring"
    HUMAN_HANDOFF = "human_handoff"


# Higher = puts less pressure on the borrower. strictest() picks the max.
ACTION_STRICTNESS: dict[Action, int] = {
    Action.CONTINUE: 0,
    Action.OFFER_RESTRUCTURING: 1,
    Action.SLOW_DOWN: 2,
    Action.HUMAN_HANDOFF: 3,
}


class Mode(str, Enum):
    """Safety controller mode; each mode has a fixed mask of allowed actions (``MODE_MASKS``)."""
    NORMAL = "normal"
    DEESCALATE = "deescalate"
    HANDOFF = "handoff"


MODE_STRICTNESS: dict[Mode, int] = {Mode.NORMAL: 0, Mode.DEESCALATE: 1, Mode.HANDOFF: 2}


class ActionMask(_Model):
    """The set of actions the safety controller permits this tick. Never empty."""

    allowed: frozenset[Action]

    def model_post_init(self, __context: object) -> None:
        if not self.allowed:
            raise ValueError("ActionMask must allow at least one action")

    def __contains__(self, action: object) -> bool:
        return action in self.allowed

    def strictest(self) -> Action:
        return max(self.allowed, key=ACTION_STRICTNESS.__getitem__)

    @classmethod
    def of(cls, actions: Iterable[Action]) -> ActionMask:
        return cls(allowed=frozenset(actions))


MODE_MASKS: dict[Mode, ActionMask] = {
    Mode.NORMAL: ActionMask.of(Action),
    Mode.DEESCALATE: ActionMask.of(
        # No restructuring offers while the caller is upset (MBRR 2026-12-14: no money talk while
        # de-escalating; the collector has no authority to negotiate).
        [Action.SLOW_DOWN, Action.HUMAN_HANDOFF]
    ),
    Mode.HANDOFF: ActionMask.of([Action.HUMAN_HANDOFF]),
}


class Rule(str, Enum):
    """Which controller rule produced the mode. Numbered as in the plan's priority table."""

    FAILSAFE = "1_failsafe"
    DISTRESS = "2_distress"
    LOW_CONFIDENCE = "3_low_confidence"
    RISING_RISK = "4_rising_risk"
    NORMAL = "5_normal"
    HOLD = "hysteresis_hold"  # stricter mode kept while waiting out the exit dwell
    LATCHED = "handoff_latched"


class SafetyDecision(_Model):
    """One tick of controller output. Also the row written to the audit log."""

    schema_version: str = SCHEMA_VERSION
    call_id: str | None
    t: float = Field(description="Controller clock time of this decision (monotonic seconds).")
    mode: Mode
    mask: ActionMask
    rule: Rule
    reason: str
    latched: bool = False
    emote_seq: int | None = None
    # Values that tripped the rule, e.g. {"distress_prob": 0.82, "stale_s": 3.4}.
    triggers: dict[str, float] = Field(default_factory=dict)

    def to_record(self) -> dict[str, object]:
        """Flat dict for the Parquet audit log."""
        return {
            "schema_version": self.schema_version,
            "call_id": self.call_id,
            "t": self.t,
            "mode": self.mode.value,
            "allowed": ",".join(sorted(a.value for a in self.mask.allowed)),
            "rule": self.rule.value,
            "reason": self.reason,
            "latched": self.latched,
            "emote_seq": self.emote_seq,
            **{f"trigger_{k}": v for k, v in self.triggers.items()},
        }


def enforce(mask: ActionMask, proposed: object) -> Action:
    """The only path from HAMILTON to the speaking assistant.

    Returns ``proposed`` if it is an Action the mask allows, otherwise the strictest allowed
    action. Anything malformed (None, a string, an exception object) also falls back.
    """
    if isinstance(proposed, Action) and proposed in mask:
        return proposed
    return mask.strictest()
