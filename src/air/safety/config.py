"""Safety controller thresholds, loaded from config/safety.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "config" / "safety.yaml"


class SafetyConfig(BaseModel):
    """Safety controller thresholds, validated so that the hysteresis bands are consistent."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    stale_after_s: float = Field(2.5, gt=0)
    startup_grace_s: float = Field(5.0, gt=0)
    low_reliability: float = Field(0.3, ge=0, le=1)
    low_reliability_for_s: float = Field(10.0, ge=0)

    distress_handoff: float = Field(0.7, ge=0, le=1)
    distress_k: int = Field(3, ge=1)
    distress_n: int = Field(5, ge=1)

    low_confidence: float = Field(0.4, ge=0, le=1)
    low_confidence_for_s: float = Field(15.0, ge=0)

    # How the Monte Carlo forecast may influence the mode. "advisory" (default): never; it is shown
    # and logged only, so the controller's decisions are identical with or without a forecaster.
    # "deescalate_only": a high forecast may also enter / hold DEESCALATE (never relax a mode).
    forecast_policy: Literal["advisory", "deescalate_only"] = "advisory"
    forecast_deescalate: float = Field(0.5, ge=0, le=1)
    distress_deescalate: float = Field(0.4, ge=0, le=1)
    # Before the personal baseline is ready, a distress reading EMOTE itself is unsure of (confidence
    # below this) under distress_handoff does not trigger rule 4. Readings at or above distress_handoff
    # always de-escalate, and rule 2 (handoff) never looks at confidence.
    deescalate_min_confidence_pre_baseline: float = Field(0.35, ge=0, le=1)
    # Rule 4b: voice far above the caller's own baseline (agitation the model may score as calm). Once the
    # baseline is ready, an update counts if at least ``agitation_min_gauges`` of loudness, speech rate and
    # pitch are ``agitation_z`` or more above it; ``agitation_k`` of the last ``agitation_n`` -> DEESCALATE.
    # It can only make the mode stricter (never a handoff on its own; set agitation_k > agitation_n to disable).
    agitation_z: float = Field(2.0, gt=0)
    agitation_min_gauges: int = Field(2, ge=1, le=3)
    agitation_k: int = Field(3, ge=1)
    agitation_n: int = Field(5, ge=1)

    exit_distress: float = Field(0.3, ge=0, le=1)

    # Once the caller's baseline is ready (MBRR 2026-12-14): de-escalate from ready_distress_deescalate
    # (0.3), hand off from ready_distress_handoff (0.5) when at least ready_instant_k of the last
    # ready_instant_n per-tick readings (EmoteState.distress_instant) also reach it, so a single blip held
    # up by EMOTE's slow fall cannot hand off; relax de-escalation below ready_exit_distress. Before the
    # baseline is ready the rules above apply unchanged (first readings spike on calm openings).
    ready_distress_deescalate: float = Field(0.4, ge=0, le=1)
    ready_distress_handoff: float = Field(0.5, ge=0, le=1)
    ready_instant_k: int = Field(4, ge=1)
    ready_instant_n: int = Field(5, ge=1)
    # per-tick readings must reach this (0.6, MBRR 2026-12-14): 2-of-3 at 0.5 handed off 2 of 8 calm
    # LibriSpeech calls, 3-of-4 at 0.6 none (1 of 12 acted calls then never handed off)
    ready_instant_threshold: float = Field(0.5, ge=0, le=1)
    ready_exit_distress: float = Field(0.3, ge=0, le=1)
    # 2026-12-15: speech in the first seconds (before the caller's baseline exists) handed off by second 3.
    # Until the baseline is ready, distress can only de-escalate; the fail-safes still hand off.
    no_distress_handoff_before_baseline: bool = True
    # Per-answer decisions (MBRR 2026-12-15, used when a voice agent runs the call): average the caller's
    # per-second distress readings over each answer; >= answer_handoff hands off, >= answer_deescalate
    # de-escalates, below that normal. Answers with fewer readings keep the previous answer's verdict.
    answer_handoff: float = Field(0.5, ge=0, le=1)
    answer_deescalate: float = Field(0.4, ge=0, le=1)
    answer_min_readings: int = Field(4, ge=1)
    answer_no_handoff_before_baseline: bool = True   # before the baseline is ready an answer can only de-escalate
    answer_agitated_share: float = Field(0.5, gt=0, le=1)  # rule 4b per answer: this share of its seconds agitated

    exit_forecast: float = Field(0.35, ge=0, le=1)
    exit_dwell_s: float = Field(10.0, ge=0)
    latch_handoff: bool = True

    watchdog_interval_s: float = Field(0.25, gt=0)

    @model_validator(mode="after")
    def _consistent(self) -> SafetyConfig:
        if self.distress_k > self.distress_n:
            raise ValueError("distress_k must be <= distress_n")
        if self.exit_distress > self.distress_deescalate:
            raise ValueError("exit_distress must be <= distress_deescalate (hysteresis band)")
        if self.exit_forecast > self.forecast_deescalate:
            raise ValueError("exit_forecast must be <= forecast_deescalate (hysteresis band)")
        if self.distress_deescalate > self.distress_handoff:
            raise ValueError("distress_deescalate must be <= distress_handoff")
        if not self.ready_exit_distress <= self.ready_distress_deescalate <= self.ready_distress_handoff:
            raise ValueError("need ready_exit_distress <= ready_distress_deescalate <= ready_distress_handoff")
        if self.answer_deescalate > self.answer_handoff:
            raise ValueError("need answer_deescalate <= answer_handoff")
        if self.ready_instant_k > self.ready_instant_n:
            raise ValueError("ready_instant_k must be <= ready_instant_n")
        return self


def load_config(path: str | Path | None = None) -> SafetyConfig:
    """Load ``config/safety.yaml`` (or ``path``); defaults if the file is absent."""
    p = Path(path) if path is not None else DEFAULT_PATH
    if not p.exists():
        if path is not None:
            raise FileNotFoundError(p)
        return SafetyConfig()
    data = yaml.safe_load(p.read_text()) or {}
    return SafetyConfig(**data)
