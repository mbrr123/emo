"""Deterministic action ranker. Scores only the actions in the controller's mask.

Pure function of its inputs: no I/O, no clock, no randomness, no LLM. A linear score per action
from four features (current distress, forecast rise, recency of the last de-escalation, script
step) with weights from config/hamilton.yaml. Typical cost is a few microseconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from air.contracts import ACTION_STRICTNESS, Action, ActionMask, EmoteState
from air.hamilton.config import HamiltonConfig


@dataclass(frozen=True)
class Features:
    distress: float  # 0..1
    forecast_rise: float  # P(distress in 15 s) - distress, -1..1
    recency: float  # exp(-seconds since last de-escalation / tau), 0 if never
    script_step: str | None

    def as_dict(self) -> dict[str, float | str | None]:
        return {
            "distress": self.distress,
            "forecast_rise": self.forecast_rise,
            "recency": self.recency,
            "script_step": self.script_step,
        }


@dataclass(frozen=True)
class Ranking:
    """Ranked actions, best first. Only contains actions from the mask."""

    ordered: tuple[Action, ...]
    scores: dict[Action, float]
    contributions: dict[Action, dict[str, float]]
    features: Features

    @property
    def best(self) -> Action:
        return self.ordered[0]


def _unit(x: object, lo: float, hi: float, default: float) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return default
    return max(lo, min(hi, float(x)))


def extract_features(
    state: EmoteState | None,
    seconds_since_deescalation: float | None,
    script_step: str | None,
    cfg: HamiltonConfig,
) -> Features:
    """Turn an EmoteState (possibly missing) into ranker features. Missing data is pessimistic."""
    if state is None:
        distress, rise = cfg.missing_state_distress, 0.0
    else:
        distress = _unit(state.distress_prob, 0.0, 1.0, cfg.missing_state_distress)
        p15 = state.forecast.p_distress_15s if state.forecast is not None else None
        rise = _unit(p15, 0.0, 1.0, distress) - distress
    if seconds_since_deescalation is None:
        recency = 0.0
    else:
        dt = _unit(seconds_since_deescalation, 0.0, math.inf, math.inf)
        recency = math.exp(-dt / cfg.recency_tau_s)
    return Features(distress=distress, forecast_rise=rise, recency=recency, script_step=script_step)


def rank(mask: ActionMask, features: Features, cfg: HamiltonConfig) -> Ranking:
    scores: dict[Action, float] = {}
    contributions: dict[Action, dict[str, float]] = {}
    for action in mask.allowed:
        w = cfg.weights[action]
        parts = {
            "bias": w.bias,
            "distress": w.distress * features.distress,
            "forecast_rise": w.forecast_rise * features.forecast_rise,
            "recency": w.recency * features.recency,
            "step": w.step.get(features.script_step, 0.0) if features.script_step else 0.0,
        }
        contributions[action] = parts
        scores[action] = sum(parts.values())
    # Best score first; ties go to the stricter (less pressure) action, then a fixed order.
    ordered = tuple(
        sorted(mask.allowed, key=lambda a: (-scores[a], -ACTION_STRICTNESS[a], a.value))
    )
    return Ranking(ordered=ordered, scores=scores, contributions=contributions, features=features)
