"""Forecaster parameters, with where each number comes from.

Every parameter carries a ``source``: ``fitted`` (estimated from real labelled EMOTE output, see
``air.forecast.fit``) or ``prior`` (a stated assumption that real data available to us cannot pin
down). The report prints both, so nobody mistakes a prior for a measurement.

What is fitted, from EMOTE's own per-second output on real CREMA-D speech (calibration actors only):
- per-state mean and covariance of the observation y = (logit distress_prob, arousal)
- the between-speaker spread of that mean (a per-call offset the filter learns)
- the tick-to-tick autocorrelation of the observation inside one state (5 s windows overlap by 4 s)

What is a prior, because no reachable corpus records how a borrower's state changes over a call:
- the state transition rates (mean dwell time in each state and where it goes next)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

STATES: tuple[str, ...] = ("calm", "agitated", "subdued_distress")
DISTRESS_STATES = (1, 2)  # indices into STATES
OBS_DIM = 2  # (logit distress_prob, arousal)

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "config" / "forecast.yaml"


class Emission(BaseModel):
    """Gaussian observation model for one latent state (within-speaker covariance)."""
    model_config = ConfigDict(frozen=True, extra="forbid")
    mean: list[float]  # OBS_DIM
    cov: list[list[float]]  # within-speaker, OBS_DIM x OBS_DIM
    n_ticks: int = 0


class ForecastParams(BaseModel):
    """Particle filter parameters; each field records whether it was fitted or is a prior."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    # ---- fitted (defaults are placeholders until `python -m air.forecast.fit` runs)
    emissions: dict[str, Emission] = Field(default_factory=lambda: {
        "calm": Emission(mean=[-2.0, -0.1], cov=[[1.0, 0.0], [0.0, 0.05]]),
        "agitated": Emission(mean=[1.5, 0.4], cov=[[1.5, 0.0], [0.0, 0.08]]),
        "subdued_distress": Emission(mean=[0.5, -0.2], cov=[[1.5, 0.0], [0.0, 0.06]]),
    })
    speaker_cov: list[list[float]] = Field(default_factory=lambda: [[0.3, 0.0], [0.0, 0.02]])
    ar_phi: float = Field(0.7, ge=0.0, lt=1.0)
    source_emissions: str = "prior (not yet fitted)"

    # ---- prior: continuous-time transition rates per second (row = from, col = to; diagonal ignored)
    # Mean dwell = 1 / sum(row). Calm ~60 s, agitated ~25 s, subdued ~40 s.
    rates: list[list[float]] = Field(default_factory=lambda: [
        [0.0, 1 / 120, 1 / 120],
        [1 / 50, 0.0, 1 / 50],
        [1 / 80, 1 / 80, 0.0],
    ])
    # Gamma prior on how much one call's rates differ from the above (shape k: CV = 1/sqrt(k)).
    rate_gamma_shape: float = Field(2.0, gt=0)
    # Adaptive filter: shape of the Gamma prior on EACH off-diagonal rate of one caller (mean = the rate
    # above). 1.0 = exponential prior (CV 100 %), wide enough to cover callers 10x slower or faster.
    rate_prior_shape: float = Field(1.0, gt=0)
    # Adaptive filter and HMM: model the 5 s window overlap as an AR(1) residual (True) or treat ticks
    # as independent given the state with the log-likelihood tempered by ``lik_temper`` (False). The
    # AR(1) form lets a slow ramp in EMOTE's output be explained as residual drift, which makes the
    # filter slow to switch state; tempering is the cheaper fix for over-counting overlapping windows.
    adaptive_use_ar: bool = False  # unused by the Rao-Blackwellised filter (kept for the fixed-rate PF A/B)
    # Adaptive filter: particles over this caller's (escalation, recovery) rate multipliers.
    adaptive_particles: int = Field(200, ge=20)
    adaptive_log_sd: float = Field(1.0, gt=0)  # prior sd of log multiplier: 1.0 -> 68 % within 0.37x-2.7x
    adaptive_shrink: float = Field(0.98, gt=0, lt=1)  # Liu-West shrinkage (0.95-0.99 typical)
    # Where the adaptive filter's forecast takes "distress now" from: "emote" = EMOTE's calibrated
    # distress_prob this tick (the filter then contributes what it learned about how fast THIS caller
    # escalates), or "filter" = the filter's own state posterior.
    adaptive_anchor_now: str = Field("emote", pattern="^(emote|filter)$")
    lik_temper: float = Field(1.0, gt=0, le=1)
    initial: list[float] = Field(default_factory=lambda: [0.8, 0.1, 0.1])
    source_rates: str = "prior (no real per-second call dynamics available)"

    # ---- runtime
    n_particles: int = Field(1000, ge=50)
    min_reliability: float = Field(0.3, ge=0, le=1)  # below this a tick is a predict-only step
    horizons_s: tuple[float, float, float] = (5.0, 15.0, 30.0)

    def mu(self) -> np.ndarray:
        return np.array([self.emissions[s].mean for s in STATES])

    def cov(self) -> np.ndarray:
        return np.array([self.emissions[s].cov for s in STATES])

    def generator(self) -> np.ndarray:
        q = np.array(self.rates, dtype=float)
        np.fill_diagonal(q, 0.0)
        np.fill_diagonal(q, -q.sum(1))
        return q


def load_params(path: str | Path | None = None) -> ForecastParams:
    """Load ``config/forecast.yaml``, or the placeholder defaults if it has not been fitted yet."""
    p = Path(path) if path is not None else DEFAULT_PATH
    if not p.exists():
        if path is not None:
            raise FileNotFoundError(p)
        return ForecastParams()
    return ForecastParams(**(yaml.safe_load(p.read_text()) or {}))


def save_params(params: ForecastParams, path: str | Path = DEFAULT_PATH) -> None:
    """Write fitted parameters to YAML."""
    Path(path).write_text(yaml.safe_dump(params.model_dump(mode="json"), sort_keys=False))
