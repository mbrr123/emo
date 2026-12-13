"""Adaptive Sequential Monte Carlo: a particle filter that learns this caller's escalation dynamics.

Why this exists. The fixed-rate filter (``ParticleForecaster``) and the HMM forward filter both give
every caller the same transition rates, so they can only say "callers in general leave calm every
~60 s". Real callers differ: one stays calm for minutes, another flares up every few seconds. A finite
HMM cannot represent "this caller's own rate, unknown, learned during the call" without discretising
it; a particle filter can carry it directly.

What each particle carries
- ``s``: hidden state (calm, agitated, subdued_distress);
- ``b``: this caller's offset from the population mean of EMOTE's output (fitted spread);
- ``e``: the last observation residual (5 s windows overlap by 4 s, AR(1) coefficient fitted);
- ``N``, ``T``: sufficient statistics of the particle's own state path: N[i, j] = number of i -> j
  transitions so far, T[i] = seconds spent in state i.

Per-caller rates, learned online (particle learning / Storvik's filter). Each off-diagonal rate has a
Gamma(a_ij, beta_ij) prior centred on the population prior. Given a particle's path the posterior is
conjugate, Gamma(a_ij + N[i, j], beta_ij + T[i]), so every step each particle draws fresh rates from
its own posterior before propagating. That is the rejuvenation step: the rates never collapse onto a
few values the way static parameters with jitter do, and they move toward this caller's behaviour as
evidence accumulates. Resampling keeps (s, b, e, N, T) together, so the paths that explain the call
best carry their learned rates forward.

Outputs per horizon h: P(in a distress state at any time in the next h s), computed exactly per
particle from its own rates and averaged with the weights; a 10-90 % band from the posterior spread
of this caller's escalation rate; the posterior mean escalation rate (exits from calm per minute) and
recovery rate (returns to calm per minute) with their prior values; and the median time to the first
distress episode if the caller is calm now.

Honesty note. The observation model is fitted on real EMOTE output. The rate prior is a stated
assumption and the adaptation has only been tested on stitched acted calls whose dynamics we chose.
Nothing here is validated on real borrower calls.
"""

from __future__ import annotations

import math

import numpy as np

from air.contracts import EmoteState, Forecast, Regime
from air.forecast.filter import observation
from air.forecast.params import DISTRESS_STATES, OBS_DIM, STATES, ForecastParams

_K = len(STATES)
_OFF = ~np.eye(_K, dtype=bool)


class AdaptiveParticleForecaster:
    """Particle filter whose particles carry their own transition rates (conjugate Gamma, rejuvenated)."""

    method = "adaptive_pf"

    def __init__(self, params: ForecastParams, seed: int | None = 0, n_particles: int | None = None):
        self.p = params
        self.seed = seed
        self.n = n_particles or params.n_particles
        self.mu = params.mu()
        self.phi = params.ar_phi if params.adaptive_use_ar else 0.0
        self.temper = params.lik_temper
        cov = params.cov()
        self.innov_cov = cov * (1 - self.phi**2)
        self.innov_inv = np.linalg.inv(self.innov_cov)
        self.innov_logdet = np.linalg.slogdet(self.innov_cov)[1]
        self.spk_chol = np.linalg.cholesky(np.array(params.speaker_cov) + 1e-9 * np.eye(OBS_DIM))
        prior = np.array(params.rates, dtype=float)
        np.fill_diagonal(prior, 0.0)
        self.prior_rates = prior
        k = params.rate_prior_shape
        # Gamma(shape a, rate beta) with mean = prior rate: a = k, beta = k / prior
        self.a0 = np.where(_OFF, k, 0.0)
        self.b0 = np.where(_OFF, k / np.where(prior > 0, prior, 1.0), 1.0)
        self.reset()

    # ------------------------------------------------------------------ lifecycle

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        n, p = self.n, self.p
        self.s = self.rng.choice(_K, size=n, p=np.array(p.initial) / np.sum(p.initial))
        self.b = self.rng.standard_normal((n, OBS_DIM)) @ self.spk_chol.T
        self.e = np.zeros((n, OBS_DIM))
        self.N = np.zeros((n, _K, _K))
        self.T = np.zeros((n, _K))
        self.R = self._draw_rates()
        self.logw = np.zeros(n)
        self.last_t: float | None = None
        self.last_d: float | None = None  # EMOTE's distress_prob on the last usable tick
        self.n_obs = 0

    # ------------------------------------------------------------------ filter steps

    def _draw_rates(self) -> np.ndarray:
        """One draw of every particle's rates from its conjugate posterior Gamma(a0 + N, b0 + T_i)."""
        shape = self.a0[None] + self.N
        rate = self.b0[None] + self.T[:, :, None]
        R = self.rng.gamma(np.where(_OFF[None], shape, 1.0)) / rate
        return np.where(_OFF[None], R, 0.0)

    def _transition(self, dt: float) -> None:
        self.R = self._draw_rates()  # rejuvenate: fresh rates from each particle's own posterior
        out = self.R.sum(2)  # (n, K) total exit rate per state
        idx = np.arange(self.n)
        lam = out[idx, self.s]
        jump = self.rng.random(self.n) < 1.0 - np.exp(-lam * dt)
        self.T[idx, self.s] += dt
        if jump.any():
            j = np.flatnonzero(jump)
            row = self.R[j, self.s[j]]
            row = row / row.sum(1, keepdims=True)
            new = (self.rng.random(len(j))[:, None] > np.cumsum(row, 1)).sum(1).clip(0, _K - 1)
            self.N[j, self.s[j], new] += 1
            self.s[j] = new

    def _weigh(self, y: np.ndarray) -> None:
        base = self.mu[self.s] + self.b
        r = y - base - self.phi * self.e
        inv = self.innov_inv[self.s]
        maha = np.einsum("ni,nij,nj->n", r, inv, r)
        self.logw += -0.5 * self.temper * (maha + self.innov_logdet[self.s])
        self.e = y - base

    def _resample_if_needed(self) -> None:
        w = self.weights()
        if 1.0 / np.sum(w**2) >= 0.5 * self.n:
            return
        pos = (self.rng.random() + np.arange(self.n)) / self.n
        idx = np.minimum(np.searchsorted(np.cumsum(w), pos), self.n - 1)
        self.s, self.b, self.e = self.s[idx], self.b[idx], self.e[idx]
        self.N, self.T, self.R = self.N[idx], self.T[idx], self.R[idx]
        # small move on the static speaker offset so it does not collapse to a handful of values
        self.b = self.b + 0.1 * self.rng.standard_normal(self.b.shape) @ self.spk_chol.T
        self.logw = np.zeros(self.n)

    def weights(self) -> np.ndarray:
        lw = self.logw - self.logw.max()
        w = np.exp(lw)
        return w / w.sum()

    def update(self, state: EmoteState | None, t: float) -> Forecast:
        dt = 1.0 if self.last_t is None else max(t - self.last_t, 0.0)
        self.last_t = t
        if dt > 0:
            self._transition(dt)
        if state is not None and state.audio_reliability >= self.p.min_reliability:
            self.last_d = float(state.distress_prob)
            self._weigh(observation(state))
            if not np.all(np.isfinite(self.logw)):
                raise FloatingPointError("particle weights not finite")
            self.n_obs += 1
            self._resample_if_needed()
        else:
            self.e = self.phi * self.e
        return self.forecast()

    # ------------------------------------------------------------------ outputs

    def state_posterior(self) -> np.ndarray:
        return np.bincount(self.s, weights=self.weights(), minlength=_K)

    def escalation_rates(self) -> np.ndarray:
        """Each particle's posterior-mean escape rate from calm (per s), given its path statistics."""
        shape = self.a0[0, 1:] + self.N[:, 0, 1:]
        return (shape / (self.b0[0, 1:] + self.T[:, 0:1])).sum(1)

    def recovery_rates(self) -> np.ndarray:
        """Each particle's posterior-mean return rate to calm from its current distress state (per s)."""
        i = np.where(self.s == 0, 1, self.s)  # calm particles: report agitated -> calm
        idx = np.arange(self.n)
        return (self.a0[i, 0] + self.N[idx, i, 0]) / (self.b0[i, 0] + self.T[idx, i])

    def forecast(self) -> Forecast:
        w = self.weights()
        post = np.bincount(self.s, weights=w, minlength=_K)
        p_dist = float(post[list(DISTRESS_STATES)].sum())
        lam = self.escalation_rates()  # (n,) per-caller escalation rate under each particle
        calm = self.s == 0
        cw = w * calm
        if self.p.adaptive_anchor_now == "emote" and self.last_d is not None:
            # "now" from EMOTE; "how fast this caller escalates" from the filter (its calm particles, or
            # all particles if none are calm)
            lw = cw / cw.sum() if cw.sum() > 0 else w
            p_dist = self.last_d
            post = np.array([1 - p_dist, *(post[1:] / max(post[1:].sum(), 1e-12) * p_dist)])
            cw = lw * (1 - p_dist)
        out, bands = {}, {}
        # band: posterior spread of this caller's escalation rate, from the rates each particle drew
        # from its own Gamma posterior this step (not the posterior means, which share one path history)
        lam_draw = self.R[:, 0].sum(1)
        lam_lo, lam_hi = _wquantile(lam_draw, cw if cw.sum() > 0 else w, (0.1, 0.9))
        for h in self.p.horizons_s:
            p = p_dist + float(np.sum(cw * (1.0 - np.exp(-lam * h))))
            lo = p_dist + post[0] * (1 - math.exp(-lam_lo * h))
            hi = p_dist + post[0] * (1 - math.exp(-lam_hi * h))
            out[h], bands[h] = _clip(p), (_clip(lo), _clip(hi))
        esc = float(np.sum(w * lam))
        rec = float(np.sum(w * self.recovery_rates()))
        prior_esc = float(self.prior_rates[0].sum())
        prior_rec = float(np.mean(self.prior_rates[1:, 0]))
        h5, h15, h30 = self.p.horizons_s
        return Forecast(
            p_distress_5s=out[h5], p_distress_15s=out[h15], p_distress_30s=out[h30],
            band_5s=bands[h5], band_15s=bands[h15], band_30s=bands[h30],
            regime_probs={Regime.STABLE: float(post[0]), Regime.ESCALATING: float(post[1]),
                          Regime.WITHDRAWING: float(post[2])},
            escalation_per_min=60.0 * esc, escalation_band_per_min=(60.0 * lam_lo, 60.0 * lam_hi),
            recovery_per_min=60.0 * rec, prior_escalation_per_min=60.0 * prior_esc,
            prior_recovery_per_min=60.0 * prior_rec,
            s_to_distress_median=self._median_time_to_distress(lam, cw) if post[0] > 0.5 else None,
            method=self.method,
        )

    def _median_time_to_distress(self, lam: np.ndarray, cw: np.ndarray) -> float | None:
        """Median of the time to the first distress episode, given the caller is calm now (mixture of
        exponentials over particles), capped at 600 s."""
        if cw.sum() <= 0:
            return None
        cw = cw / cw.sum()
        grid = np.concatenate([np.arange(0, 120, 0.5), np.arange(120, 601, 5.0)])
        surv = np.exp(-np.outer(grid, lam)) @ cw
        k = int(np.searchsorted(-surv, -0.5))
        return float(grid[min(k, len(grid) - 1)])

    def sample_paths(self, n: int, horizon_s: int) -> np.ndarray:
        """Monte Carlo future state paths (n x horizon_s) from the current posterior, for a fan chart."""
        rng = np.random.default_rng(int(self.rng.integers(1 << 31)))
        idx = rng.choice(self.n, size=n, p=self.weights())
        s, R = self.s[idx].copy(), self.R[idx]
        out = R.sum(2)
        paths = np.empty((n, horizon_s), dtype=int)
        for k in range(horizon_s):
            lam = out[np.arange(n), s]
            j = np.flatnonzero(rng.random(n) < 1 - np.exp(-lam))
            if len(j):
                row = R[j, s[j]] / R[j, s[j]].sum(1, keepdims=True)
                s[j] = (rng.random(len(j))[:, None] > np.cumsum(row, 1)).sum(1).clip(0, _K - 1)
            paths[:, k] = s
        return paths


def _clip(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


def _wquantile(x: np.ndarray, w: np.ndarray, qs: tuple[float, ...]) -> tuple[float, ...]:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    c = c / c[-1]
    return tuple(float(x[o][min(int(np.searchsorted(c, q)), len(x) - 1)]) for q in qs)


class DualForecaster:
    """The adaptive particle filter as the headline, the exact HMM forward filter as a cross-check.

    Returns the particle filter's forecast with ``cross_check`` holding the HMM's numbers, so the
    dashboard can show both. If the HMM fails, the particle filter's forecast still goes out; if the
    particle filter fails, the exception propagates to ``GuardedForecaster`` as usual.
    """

    method = "adaptive_pf"

    def __init__(self, params: ForecastParams, seed: int | None = 0):
        from air.forecast.hmm import HmmForwardForecaster

        self.pf = AdaptiveParticleForecaster(params, seed=seed)
        self.hmm = HmmForwardForecaster(params)

    def reset(self) -> None:
        self.pf.reset()
        self.hmm.reset()

    def update(self, state: EmoteState | None, t: float) -> Forecast:
        fc = self.pf.update(state, t)
        try:
            h = self.hmm.update(state, t)
        except Exception:  # noqa: BLE001 - the cross-check is optional
            return fc
        return fc.model_copy(update={"cross_check": {
            "hmm_p_distress_5s": h.p_distress_5s, "hmm_p_distress_15s": h.p_distress_15s,
            "hmm_p_distress_30s": h.p_distress_30s, "hmm_p_distress_now": 1.0 - h.regime_probs[Regime.STABLE]}})
