"""HAMILTON weights and explanation settings, loaded from config/hamilton.yaml."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from air.contracts import Action

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "config" / "hamilton.yaml"

SCRIPT_STEPS: tuple[str, ...] = (
    "greeting",
    "identity_check",
    "reminder",
    "payment_discussion",
    "negotiation",
    "closing",
)


class _Cfg(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ActionWeights(_Cfg):
    """Linear weights for one action's score."""
    bias: float = 0.0
    distress: float = 0.0
    forecast_rise: float = 0.0
    recency: float = 0.0
    uncertainty: float = 0.0
    trend: float = 0.0
    sustained: float = 0.0
    step: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _finite_and_known(self) -> ActionWeights:
        vals = [self.bias, self.distress, self.forecast_rise, self.recency, self.uncertainty, self.trend,
                self.sustained, *self.step.values()]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("weights must be finite")
        unknown = set(self.step) - set(SCRIPT_STEPS)
        if unknown:
            raise ValueError(f"unknown script steps {sorted(unknown)}; known: {SCRIPT_STEPS}")
        return self


class ExplanationConfig(_Cfg):
    """Local LLM explanation settings (backend, model, timeout)."""
    enabled: bool = True
    backend: Literal["ollama", "llamacpp", "none"] = "ollama"
    model: str = "qwen3:1.7b"
    base_url: str = "http://127.0.0.1:11434"
    timeout_s: float = Field(3.0, gt=0)
    top_k_features: int = Field(3, ge=0, le=10)
    max_tokens: int = Field(160, ge=16)
    temperature: float = Field(0.2, ge=0, le=2)
    num_thread: int | None = Field(None, ge=1)  # Ollama CPU threads; leave cores for EMOTE
    banned_phrases: tuple[str, ...] = ()
    fallback_lines: dict[Action, str] = Field(default_factory=dict)


class AgentConfig(_Cfg):
    """Tool-using HAMILTON agent and handoff briefing agent (``air.hamilton.agentic``).

    They use the same local backend, model and URL as ``explanation``. Both run in background threads
    and are never awaited on the tick; the deterministic validator and the safety mask decide whether
    a proposal is used.
    """
    enabled: bool = True
    briefing: bool = True
    max_rounds: int = Field(1, ge=1, le=6)  # tool-calling rounds before the final answer is forced
    timeout_s: float = Field(60.0, gt=0)  # whole agent run, all rounds
    brief_timeout_s: float = Field(45.0, gt=0)
    max_tokens: int = Field(220, ge=32)
    proposal_ttl_s: float = Field(90.0, gt=0)  # a proposal older than this (call time) falls back to the ranker
    min_interval_s: float = Field(10.0, ge=0)  # between state- or step-triggered runs
    min_restart_s: float = Field(20.0, ge=0)  # a mode change cancels a run only if it has run this long;
    # a younger run finishes and the change is queued (cancel + restart on every flicker kept the CPU busy)
    state_stable_updates: int = Field(3, ge=1)  # EMOTE state must hold this many updates to trigger a run
    offer_min_confidence: float = Field(0.5, ge=0, le=1)  # no restructuring offer on a guess
    trigger_steps: tuple[str, ...] = ("payment_discussion", "negotiation")
    mock_path: str | None = None  # default config/mock_borrower.yaml

    @field_validator("trigger_steps")
    @classmethod
    def _known_steps(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        unknown = set(v) - set(SCRIPT_STEPS)
        if unknown:
            raise ValueError(f"unknown script steps {sorted(unknown)}")
        return v


class HamiltonConfig(_Cfg):
    """HAMILTON ranker configuration loaded from ``config/hamilton.yaml``."""
    recency_tau_s: float = Field(30.0, gt=0)
    missing_state_distress: float = Field(1.0, ge=0, le=1)
    trend_window_s: float = Field(10.0, gt=0)  # temporal context: how far back trend / sustained look
    trend_min_points: int = Field(3, ge=2)
    sustained_at: float = Field(0.5, ge=0, le=1)
    confident_at: float = Field(0.6, gt=0, le=1)  # readings at or above this add no uncertainty
    weights: dict[Action, ActionWeights]
    explanation: ExplanationConfig = ExplanationConfig()
    agent: AgentConfig = AgentConfig()

    @field_validator("weights")
    @classmethod
    def _all_actions(cls, v: dict[Action, ActionWeights]) -> dict[Action, ActionWeights]:
        missing = set(Action) - set(v)
        if missing:
            raise ValueError(f"weights missing for {sorted(a.value for a in missing)}")
        return v


def load_config(path: str | Path | None = None) -> HamiltonConfig:
    """Load and validate ``config/hamilton.yaml`` (or ``path``)."""
    p = Path(path) if path is not None else DEFAULT_PATH
    data = yaml.safe_load(p.read_text()) or {}
    return HamiltonConfig(**data)
