"""Deterministic action ranker. Scores only the actions in the controller's mask.

Pure function of its inputs: no I/O, no clock, no randomness, no LLM. A linear score per action
with weights from config/hamilton.yaml. Typical cost is a few microseconds. Features:

- current: distress, forecast rise (P(distress in 15 s) - distress), script step;
- temporal context (from the agent's own short history of EmoteStates): ``trend``, the least-squares
  slope of distress over the last ``trend_window_s`` seconds, in distress units per 10 s; and
  ``sustained``, the share of that window with distress at or above ``sustained_at``; plus
  ``recency`` of the last de-escalation;
- confidence: ``uncertainty`` = how far min(EMOTE confidence, audio reliability) is below
  ``confident_at``, scaled to 0..1 (0 for a confident reading, and 0 before the caller's baseline
  is ready, matching the controller's low-confidence rule). An unsure reading pushes
  away from both "continue" and "offer restructuring" (a financial offer on a guess) toward slowing
  down or a human.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from air.contracts import ACTION_STRICTNESS, Action, ActionMask, EmoteState
from air.hamilton.config import HamiltonConfig


@dataclass(frozen=True)
class Features:
    """Inputs to the ranker for one tick, all bounded."""
    distress: float  # 0..1
    forecast_rise: float  # P(distress in 15 s) - distress, -1..1
    recency: float  # exp(-seconds since last de-escalation / tau), 0 if never
    script_step: str | None
    uncertainty: float = 0.0  # shortfall of min(confidence, audio_reliability) below confident_at, 0..1
    trend: float = 0.0  # distress slope per 10 s over the trend window, -1..1
    sustained: float = 0.0  # share of the trend window with distress >= sustained_at, 0..1

    def as_dict(self) -> dict[str, float | str | None]:
        return {
            "distress": self.distress,
            "forecast_rise": self.forecast_rise,
            "recency": self.recency,
            "script_step": self.script_step,
            "uncertainty": self.uncertainty,
            "trend": self.trend,
            "sustained": self.sustained,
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


def temporal_context(history: Sequence[tuple[float, float]], now: float, cfg: HamiltonConfig) -> tuple[float, float]:
    """(trend, sustained) from recent (t, distress) pairs. Needs ``trend_min_points`` in the window."""
    pts = [(t, d) for t, d in history
           if isinstance(t, (int, float)) and isinstance(d, (int, float)) and math.isfinite(t)
           and math.isfinite(d) and now - cfg.trend_window_s <= t <= now]
    if len(pts) < cfg.trend_min_points:
        return 0.0, 0.0
    n = len(pts)
    mt = sum(t for t, _ in pts) / n
    md = sum(d for _, d in pts) / n
    var = sum((t - mt) ** 2 for t, _ in pts)
    slope = 0.0 if var <= 0 else sum((t - mt) * (d - md) for t, d in pts) / var
    sustained = sum(1 for _, d in pts if d >= cfg.sustained_at) / n
    return max(-1.0, min(1.0, slope * 10.0)), sustained


def extract_features(
    state: EmoteState | None,
    seconds_since_deescalation: float | None,
    script_step: str | None,
    cfg: HamiltonConfig,
    history: Sequence[tuple[float, float]] = (),
) -> Features:
    """Turn an EmoteState (possibly missing) and recent (t, distress) history into ranker features.
    Missing data is pessimistic: no state means assumed distress and full uncertainty."""
    if state is None:
        distress, rise, uncertainty = cfg.missing_state_distress, 0.0, 1.0
        trend = sustained = 0.0
    else:
        distress = _unit(state.distress_prob, 0.0, 1.0, cfg.missing_state_distress)
        p15 = state.forecast.p_distress_15s if state.forecast is not None else None
        rise = _unit(p15, 0.0, 1.0, distress) - distress
        conf = min(_unit(state.confidence, 0.0, 1.0, 0.0), _unit(state.audio_reliability, 0.0, 1.0, 0.0))
        # Like the controller's low-confidence rule, only once the caller's baseline is ready: before
        # that EMOTE's confidence is low by construction (x0.85), and counting it pushed calm
        # openings into slowing down or handing off.
        uncertainty = max(0.0, cfg.confident_at - conf) / cfg.confident_at if state.baseline_ready else 0.0
        trend, sustained = temporal_context(history, state.t, cfg)
    if seconds_since_deescalation is None:
        recency = 0.0
    else:
        dt = _unit(seconds_since_deescalation, 0.0, math.inf, math.inf)
        recency = math.exp(-dt / cfg.recency_tau_s)
    return Features(distress=distress, forecast_rise=rise, recency=recency, script_step=script_step,
                    uncertainty=uncertainty, trend=trend, sustained=sustained)


def rank(mask: ActionMask, features: Features, cfg: HamiltonConfig) -> Ranking:
    """Score every action the mask allows; ties go to the stricter action."""
    scores: dict[Action, float] = {}
    contributions: dict[Action, dict[str, float]] = {}
    for action in mask.allowed:
        w = cfg.weights[action]
        parts = {
            "bias": w.bias,
            "distress": w.distress * features.distress,
            "forecast_rise": w.forecast_rise * features.forecast_rise,
            "recency": w.recency * features.recency,
            "uncertainty": w.uncertainty * features.uncertainty,
            "trend": w.trend * features.trend,
            "sustained": w.sustained * features.sustained,
            "step": w.step.get(features.script_step, 0.0) if features.script_step else 0.0,
        }
        contributions[action] = parts
        scores[action] = sum(parts.values())
    # Best score first; ties go to the stricter (less pressure) action, then a fixed order.
    ordered = tuple(
        sorted(mask.allowed, key=lambda a: (-scores[a], -ACTION_STRICTNESS[a], a.value))
    )
    return Ranking(ordered=ordered, scores=scores, contributions=contributions, features=features)
