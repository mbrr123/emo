"""Exact HMM forward filter: the simple, verifiable baseline for the adaptive particle filter.

Same three hidden states and the same fitted observation model as the particle filter, but with the
two things a finite HMM cannot represent folded into the emission: the per-caller offset is
integrated out (emission covariance = within-speaker + between-speaker), and the 5 s window overlap
(AR(1) residual) is ignored. Transition rates are the population prior, the same for every caller.

Everything is closed form: alpha_t = normalise((alpha_{t-1} @ P(dt)) * L(y_t)), with
P(dt) = expm(Q dt) computed exactly by eigendecomposition. No sampling, so the output is
deterministic and can be checked by hand. That is what makes it the cross-check for the particle
filter: on a caller who escalates at the population rate the two should agree; where they differ,
the particle filter has learned something about this caller.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm

from air.contracts import EmoteState, Forecast, Regime
from air.forecast.filter import observation
from air.forecast.params import DISTRESS_STATES, STATES, ForecastParams


class HmmForwardForecaster:
    """Exact forward algorithm over (calm, agitated, subdued_distress) with fixed population rates."""

    method = "hmm_forward"

    def __init__(self, params: ForecastParams):
        self.p = params
        self.Q = params.generator()
        self.mu = params.mu()
        cov = params.cov() + np.array(params.speaker_cov)[None]
        self.inv = np.linalg.inv(cov)
        self.logdet = np.linalg.slogdet(cov)[1]
        self._P: dict[float, np.ndarray] = {}
        self.reset()

    def reset(self) -> None:
        a = np.array(self.p.initial, dtype=float)
        self.alpha = a / a.sum()
        self.last_t: float | None = None
        self.loglik = 0.0

    def _trans(self, dt: float) -> np.ndarray:
        k = round(dt, 3)
        if k not in self._P:
            self._P[k] = expm(self.Q * k)
        return self._P[k]

    def update(self, state: EmoteState | None, t: float) -> Forecast:
        dt = 1.0 if self.last_t is None else max(t - self.last_t, 0.0)
        self.last_t = t
        if dt > 0:
            self.alpha = self.alpha @ self._trans(dt)
        if state is not None and state.audio_reliability >= self.p.min_reliability:
            r = observation(state)[None] - self.mu
            ll = -0.5 * self.p.lik_temper * (np.einsum("ni,nij,nj->n", r, self.inv, r) + self.logdet)
            a = self.alpha * np.exp(ll - ll.max())
            z = a.sum()
            if not math.isfinite(z) or z <= 0:
                raise FloatingPointError("HMM forward step underflowed")
            self.loglik += math.log(z) + ll.max()
            self.alpha = a / z
        return self.forecast()

    def p_within(self, h: float) -> float:
        """P(in a distress state at some time in the next h s): exact for this chain, since calm only exits
        to distress states."""
        p_dist = float(self.alpha[list(DISTRESS_STATES)].sum())
        return min(max(p_dist + float(self.alpha[0]) * (1 - math.exp(self.Q[0, 0] * h)), 0.0), 1.0)

    def forecast(self) -> Forecast:
        h5, h15, h30 = self.p.horizons_s
        rate = -float(self.Q[0, 0])
        return Forecast(
            p_distress_5s=self.p_within(h5), p_distress_15s=self.p_within(h15), p_distress_30s=self.p_within(h30),
            regime_probs={Regime.STABLE: float(self.alpha[0]), Regime.ESCALATING: float(self.alpha[1]),
                          Regime.WITHDRAWING: float(self.alpha[2])},
            escalation_per_min=60.0 * rate, method=self.method,
        )


__all__ = ["HmmForwardForecaster", "STATES"]
