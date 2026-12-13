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
    model: str = "qwen3:4b"
    base_url: str = "http://127.0.0.1:11434"
    timeout_s: float = Field(3.0, gt=0)
    top_k_features: int = Field(3, ge=0, le=10)
    max_tokens: int = Field(160, ge=16)
    temperature: float = Field(0.2, ge=0, le=2)
    banned_phrases: tuple[str, ...] = ()
    fallback_lines: dict[Action, str] = Field(default_factory=dict)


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
