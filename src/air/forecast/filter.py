"""Sequential Monte Carlo (particle filter) over the borrower's hidden acoustic state.

Each particle carries
- ``s``: hidden state (calm, agitated, subdued_distress),
- ``b``: this caller's offset from the population mean of EMOTE's output (between-speaker spread,
  fitted), learned as the call goes on,
- ``e``: last observation residual, because consecutive 5 s windows overlap by 4 s and EMOTE's
  output is strongly autocorrelated within a state (AR(1) coefficient fitted),
- ``m``: a multiplier on the transition rates for this call (Gamma prior), so the forecast band
  shows how much the answer depends on the transition prior.

The observation each second is y = (logit distress_prob, arousal) from EMOTE. Ticks with poor audio
or no EMOTE state are predict-only. The forecast for horizon h is P(the caller is in a distress state
at any time within the next h seconds) = P(distress now) + P(calm now) * P(leave calm within h),
which is exact for the 3-state chain given a particle, so the only Monte Carlo error is the
posterior over (s, b, e, m) itself.
"""

from __future__ import annotations

import math

import numpy as np

from air.contracts import EmoteState, Forecast, Regime
from air.forecast.params import DISTRESS_STATES, OBS_DIM, STATES, ForecastParams

_EPS = 1e-4


def observation(state: EmoteState) -> np.ndarray:
    """What the filter observes from EMOTE: [logit(distress_prob), arousal]."""
    p = min(max(float(state.distress_prob), _EPS), 1 - _EPS)
    return np.array([math.log(p / (1 - p)), float(state.arousal)])


def usable(state: EmoteState | None, min_reliability: float) -> bool:
    """True if this tick is a real EMOTE reading the filters should weigh.

    Before its first estimate (too little speech so far) EMOTE emits a placeholder: distress 0.0,
    state UNCERTAIN, confidence 0. Its logit saturates at log(1e-4), far outside every state's
    emission, and with the AR(1) residual the jump to the first real reading locked the fixed-rate
    filter into one state for the rest of the call (seen live as 100 % "withdrawing" at every horizon).
    Such ticks, and ticks with unreliable audio, are predict-only."""
    return (state is not None and state.audio_reliability >= min_reliability and state.confidence > 0.0)


class ParticleForecaster:
    """Sequential Monte Carlo filter over the caller's latent state; forecasts P(distress) at 5/15/30 s.

    Observation model fitted on real EMOTE output; transition rates are a stated prior.
    """
    method = "particle_filter"

    def __init__(self, params: ForecastParams, seed: int | None = 0):
        self.p = params
        self.rng = np.random.default_rng(seed)
        self.mu = params.mu()
        self.phi = params.ar_phi
        cov = params.cov()
        self.innov_cov = cov * (1 - self.phi**2)
        self.innov_inv = np.linalg.inv(self.innov_cov)
        self.innov_logdet = np.linalg.slogdet(self.innov_cov)[1]
        self.spk_chol = np.linalg.cholesky(np.array(params.speaker_cov) + 1e-9 * np.eye(OBS_DIM))
        self.A = params.generator()
        self.reset()

    # ------------------------------------------------------------------ lifecycle

    def reset(self) -> None:
        n, p = self.p.n_particles, self.p
        self.s = self.rng.choice(len(STATES), size=n, p=np.array(p.initial) / np.sum(p.initial))
        self.b = self.rng.standard_normal((n, OBS_DIM)) @ self.spk_chol.T
        self.e = np.zeros((n, OBS_DIM))
        k = p.rate_gamma_shape
        self.m = self.rng.gamma(k, 1.0 / k, size=n)
        self.logw = np.zeros(n)
        self.last_t: float | None = None

    # ------------------------------------------------------------------ filter

    def _transition(self, dt: float) -> None:
        # Second-order expansion of expm(m * A * dt); rates are <= ~0.1/s so this is accurate to <1e-3.
        a = self.A * dt
        a2 = a @ a
        m = self.m[:, None, None]
        P = np.eye(len(STATES))[None] + m * a[None] + 0.5 * m**2 * a2[None]
        P = np.clip(P, 0, None)
        rows = P[np.arange(len(self.s)), self.s]
        rows /= rows.sum(1, keepdims=True)
        u = self.rng.random(len(self.s))[:, None]
        self.s = (u > np.cumsum(rows, 1)).sum(1).clip(0, len(STATES) - 1)

    def _weigh(self, y: np.ndarray) -> None:
        base = self.mu[self.s] + self.b
        r = y - base - self.phi * self.e
        inv = self.innov_inv[self.s]
        maha = np.einsum("ni,nij,nj->n", r, inv, r)
        self.logw += -0.5 * (maha + self.innov_logdet[self.s])
        self.e = y - base

    def _resample_if_needed(self) -> None:
        w = self.weights()
        ess = 1.0 / np.sum(w**2)
        if ess >= 0.5 * len(w):
            return
        n = len(w)
        pos = (self.rng.random() + np.arange(n)) / n
        idx = np.minimum(np.searchsorted(np.cumsum(w), pos), n - 1)
        self.s, self.b, self.e, self.m = self.s[idx], self.b[idx], self.e[idx], self.m[idx]
        # small jitter on the static per-call parameters so they do not collapse to one value
        self.b = self.b + 0.1 * self.rng.standard_normal(self.b.shape) @ self.spk_chol.T
        self.m = self.m * np.exp(0.05 * self.rng.standard_normal(n))
        self.logw = np.zeros(n)

    def weights(self) -> np.ndarray:
        lw = self.logw - self.logw.max()
        w = np.exp(lw)
        return w / w.sum()

    def update(self, state: EmoteState | None, t: float) -> Forecast:
        dt = 1.0 if self.last_t is None else max(t - self.last_t, 0.0)
        self.last_t = t
        if dt > 0:
            self._transition(dt)
        if usable(state, self.p.min_reliability):
            self._weigh(observation(state))
            if not np.all(np.isfinite(self.logw)):
                raise FloatingPointError("particle weights not finite")
            self._resample_if_needed()
        else:
            self.e = self.phi * self.e
        return self.forecast()

    # ------------------------------------------------------------------ outputs

    def state_posterior(self) -> np.ndarray:
        w = self.weights()
        return np.bincount(self.s, weights=w, minlength=len(STATES))

    def forecast(self) -> Forecast:
        w = self.weights()
        post = self.state_posterior()
        p_dist = float(post[list(DISTRESS_STATES)].sum())
        calm_out = -self.A[0, 0]  # total escape rate from calm (all exits are distress states)
        calm_w = w * (self.s == 0)
        out, bands = {}, {}
        # posterior 10 / 90 % of the per-call rate multiplier among calm particles
        if calm_w.sum() > 0:
            order = np.argsort(self.m)
            cw = np.cumsum(calm_w[order]) / calm_w.sum()
            m_lo = self.m[order][min(np.searchsorted(cw, 0.1), len(cw) - 1)]
            m_hi = self.m[order][min(np.searchsorted(cw, 0.9), len(cw) - 1)]
        else:
            m_lo = m_hi = 1.0
        for h in self.p.horizons_s:
            leave = 1.0 - np.exp(-self.m * calm_out * h)
            p = p_dist + float(np.sum(calm_w * leave))
            lo = p_dist + post[0] * (1 - math.exp(-m_lo * calm_out * h))
            hi = p_dist + post[0] * (1 - math.exp(-m_hi * calm_out * h))
            out[h], bands[h] = min(max(p, 0.0), 1.0), (min(lo, 1.0), min(hi, 1.0))
        h5, h15, h30 = self.p.horizons_s
        return Forecast(
            p_distress_5s=out[h5], p_distress_15s=out[h15], p_distress_30s=out[h30],
            band_5s=bands[h5], band_15s=bands[h15], band_30s=bands[h30],
            regime_probs={Regime.STABLE: float(post[0]), Regime.ESCALATING: float(post[1]),
                          Regime.WITHDRAWING: float(post[2])},
            method=self.method,
        )

    def sample_paths(self, n: int, horizon_s: int) -> np.ndarray:
        """Monte Carlo future state paths (n x horizon_s) from the current posterior, for the fan chart."""
        idx = self.rng.choice(len(self.s), size=n, p=self.weights())
        sim = ParticleForecaster.__new__(ParticleForecaster)
        sim.__dict__.update(self.__dict__)
        sim.s, sim.m = self.s[idx].copy(), self.m[idx].copy()
        paths = np.empty((n, horizon_s), dtype=int)
        for k in range(horizon_s):
            sim._transition(1.0)
            paths[:, k] = sim.s
        return paths


class PersistenceForecaster:
    """Baseline: tomorrow looks like today. P(distress within h) = current distress_prob."""

    method = "persistence"

    def reset(self) -> None:
        pass

    def update(self, state: EmoteState | None, t: float) -> Forecast | None:
        if state is None:
            return None
        p = float(state.distress_prob)
        return Forecast(p_distress_5s=p, p_distress_15s=p, p_distress_30s=p, method=self.method)


class EwmaForecaster:
    """Baseline: exponentially weighted distress_prob plus its recent trend, extrapolated."""

    method = "ewma"

    def __init__(self, alpha: float = 0.3, beta: float = 0.1):
        self.alpha, self.beta = alpha, beta
        self.reset()

    def reset(self) -> None:
        self.level: float | None = None
        self.trend = 0.0

    def update(self, state: EmoteState | None, t: float) -> Forecast | None:
        if state is None:
            return None
        x = float(state.distress_prob)
        if self.level is None:
            self.level = x
        else:
            prev = self.level
            self.level = self.alpha * x + (1 - self.alpha) * (self.level + self.trend)
            self.trend = self.beta * (self.level - prev) + (1 - self.beta) * self.trend
        f = lambda h: min(max(self.level + max(self.trend, 0.0) * h, 0.0), 1.0)
        return Forecast(p_distress_5s=f(5), p_distress_15s=f(15), p_distress_30s=f(30), method=self.method)
