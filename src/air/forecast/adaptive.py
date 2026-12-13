"""Adaptive Sequential Monte Carlo: a particle filter that learns this caller's escalation dynamics.

Why this exists. The HMM forward filter gives every caller the same transition rates, so it can only
say "callers in general leave calm every ~60 s". Real callers differ: one stays calm for minutes,
another flares up every few seconds. A finite HMM cannot learn "this caller's own rate, unknown,
during the call"; a particle filter over the caller's dynamics can.

Design (a Rao-Blackwellised particle filter, also called a multiple-model or SMC-over-parameters
filter). Each particle is one hypothesis about THIS caller's dynamics: two multipliers on the
population transition rates, one on escalation (calm -> agitated / subdued distress) and one on
recovery (back to calm), drawn from a log-normal prior. Conditional on those rates the hidden state
(calm, agitated, subdued_distress) is tracked EXACTLY by a per-particle HMM forward filter, so there
is no state-path sampling noise. Each particle's weight is multiplied every second by its exact
predictive likelihood of EMOTE's output, p(y_t | y_1:t-1, rates). When the weights degenerate the
particles are resampled and moved with a Liu-West kernel (shrink toward the posterior mean, jitter
with the posterior covariance), so the cloud keeps exploring rates near the ones that fit.

Why not sample state paths and learn rates from each path (particle learning)? We tried it first: on
EMOTE's noisy per-second output the sampled paths switch on noise, every caller "learns" the same
inflated rate, and the learned speed did not track the true speed at all (Spearman rho ~ 0). Integrating
the state out exactly fixes that: the posterior over a caller's rates uses the same likelihood an
offline Baum-Welch fit of that call would, but online.

Outputs per horizon h: P(distress at some time in the next h s). "Now" is EMOTE's calibrated
distress_prob (``adaptive_anchor_now: emote``) or the filter's state posterior (``filter``); the future
part is exact per particle given its escalation rate (calm only exits to distress states), averaged
with the weights. Also: a 10-90 % band from the posterior of this caller's escalation rate, the learned
escalation and recovery rates next to the population prior, and the median time to the next distress
episode if calm now.

Honesty note. The observation model is fitted on real EMOTE output. The population rates are a stated
prior and the adaptation has only been tested on stitched acted calls whose dynamics we chose.
Nothing here is validated on real borrower calls.
"""

from __future__ import annotations

import math

import numpy as np

from air.contracts import EmoteState, Forecast, Regime
from air.forecast.filter import observation
from air.forecast.params import STATES, ForecastParams

_K = len(STATES)


class AdaptiveParticleForecaster:
    """Rao-Blackwellised particle filter over this caller's dynamics (see the module docstring)."""

    method = "adaptive_pf"

    def __init__(self, params: ForecastParams, seed: int | None = 0, n_particles: int | None = None):
        self.p = params
        self.seed = seed
        self.n = n_particles or params.adaptive_particles
        self.mu = params.mu()
        cov = params.cov() + np.array(params.speaker_cov)[None]
        self.inv = np.linalg.inv(cov)
        self.logdet = np.linalg.slogdet(cov)[1]
        self.Q0 = params.generator()
        self.esc_mask = np.zeros((_K, _K), dtype=bool)
        self.esc_mask[0, 1:] = True  # calm -> distress: scaled by the escalation multiplier
        self.rec_mask = np.zeros((_K, _K), dtype=bool)
        self.rec_mask[1:, 0] = True  # distress -> calm: scaled by the recovery multiplier
        self.prior_esc = -float(self.Q0[0, 0])
        self.prior_rec = float(np.mean(self.Q0[1:, 0]))
        self.reset()

    # ------------------------------------------------------------------ lifecycle

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        sd = self.p.adaptive_log_sd
        self.log_m = self.rng.normal(0.0, sd, size=(self.n, 2))  # (log escalation x, log recovery x)
        a = np.array(self.p.initial, dtype=float)
        self.alpha = np.tile(a / a.sum(), (self.n, 1))
        self.logw = np.zeros(self.n)
        self._P: dict[float, np.ndarray] = {}
        self.last_t: float | None = None
        self.last_d: float | None = None  # EMOTE's distress_prob on the last usable tick
        self.n_obs = 0

    # ------------------------------------------------------------------ model pieces

    def generators(self) -> np.ndarray:
        """(n, K, K) generator of each particle: population rates scaled by its two multipliers."""
        m = np.exp(self.log_m)
        Q = np.broadcast_to(self.Q0, (self.n, _K, _K)).copy()
        Q[:, self.esc_mask] *= m[:, :1]
        Q[:, self.rec_mask] *= m[:, 1:]
        idx = np.arange(_K)
        Q[:, idx, idx] = 0.0
        Q[:, idx, idx] = -Q.sum(2)
        return Q

    def _trans(self, dt: float) -> np.ndarray:
        k = round(dt, 3)
        if k not in self._P:
            Q = self.generators() * k
            # exact expm per particle via eigendecomposition (3 x 3, cheap); fall back to scipy if complex
            try:
                w, V = np.linalg.eig(Q)
                P = np.real(V @ (np.exp(w)[..., None] * np.linalg.inv(V)))
            except np.linalg.LinAlgError:
                from scipy.linalg import expm

                P = np.stack([expm(q) for q in Q])
            P = np.clip(P, 0.0, None)
            self._P[k] = P / P.sum(2, keepdims=True)
        return self._P[k]

    # ------------------------------------------------------------------ filter steps

    def _resample_move(self) -> None:
        w = self.weights()
        if 1.0 / np.sum(w**2) >= 0.5 * self.n:
            return
        pos = (self.rng.random() + np.arange(self.n)) / self.n
        idx = np.minimum(np.searchsorted(np.cumsum(w), pos), self.n - 1)
        # Liu-West kernel: shrink toward the weighted mean and jitter, which keeps the posterior's mean
        # and variance while giving resampled duplicates distinct rates (the "move" step)
        a = self.p.adaptive_shrink
        mean = w @ self.log_m
        var = np.cov(self.log_m.T, aweights=w) + 1e-9 * np.eye(2)
        self.log_m = a * self.log_m[idx] + (1 - a) * mean + \
            self.rng.standard_normal((self.n, 2)) @ np.linalg.cholesky((1 - a**2) * var).T
        self.alpha = self.alpha[idx]
        self.logw = np.zeros(self.n)
        self._P = {}

    def weights(self) -> np.ndarray:
        lw = self.logw - self.logw.max()
        w = np.exp(lw)
        return w / w.sum()

    def update(self, state: EmoteState | None, t: float) -> Forecast:
        dt = 1.0 if self.last_t is None else max(t - self.last_t, 0.0)
        self.last_t = t
        if dt > 0:
            self.alpha = np.einsum("ni,nij->nj", self.alpha, self._trans(dt))
        if state is not None and state.audio_reliability >= self.p.min_reliability:
            self.last_d = float(state.distress_prob)
            r = observation(state)[None] - self.mu
            ll = -0.5 * self.p.lik_temper * (np.einsum("ki,kij,kj->k", r, self.inv, r) + self.logdet)
            lik = np.exp(ll - ll.max())
            a = self.alpha * lik[None]
            z = a.sum(1)
            if not np.all(np.isfinite(z)) or np.any(z <= 0):
                raise FloatingPointError("adaptive filter step underflowed")
            self.logw += np.log(z)  # each particle's exact predictive likelihood (Rao-Blackwellised)
            self.alpha = a / z[:, None]
            self.n_obs += 1
            self._resample_move()
        return self.forecast()

    # ------------------------------------------------------------------ outputs

    def state_posterior(self) -> np.ndarray:
        return self.weights() @ self.alpha

    def escalation_rates(self) -> np.ndarray:
        """Each particle's escape rate from calm (per s)."""
        return self.prior_esc * np.exp(self.log_m[:, 0])

    def forecast(self) -> Forecast:
        w = self.weights()
        post = w @ self.alpha
        lam = self.escalation_rates()
        if self.p.adaptive_anchor_now == "emote" and self.last_d is not None:
            # "now" from EMOTE; "how fast this caller escalates" from the filter
            d = self.last_d
            calm_n = np.full(self.n, 1.0 - d)
            dist_split = post[1:] / max(post[1:].sum(), 1e-12)
            post = np.array([1.0 - d, *(dist_split * d)])
        else:
            calm_n = self.alpha[:, 0]
        p_dist = 1.0 - float(post[0])
        lam_lo, lam_hi = _wquantile(lam, w, (0.1, 0.9))
        out, bands = {}, {}
        for h in self.p.horizons_s:
            p = float(np.sum(w * ((1.0 - calm_n) + calm_n * (1.0 - np.exp(-lam * h)))))
            lo = p_dist + post[0] * (1 - math.exp(-lam_lo * h))
            hi = p_dist + post[0] * (1 - math.exp(-lam_hi * h))
            out[h], bands[h] = _clip(p), (_clip(lo), _clip(hi))
        rec = self.prior_rec * float(w @ np.exp(self.log_m[:, 1]))
        h5, h15, h30 = self.p.horizons_s
        return Forecast(
            p_distress_5s=out[h5], p_distress_15s=out[h15], p_distress_30s=out[h30],
            band_5s=bands[h5], band_15s=bands[h15], band_30s=bands[h30],
            regime_probs={Regime.STABLE: float(post[0]), Regime.ESCALATING: float(post[1]),
                          Regime.WITHDRAWING: float(post[2])},
            escalation_per_min=60.0 * float(w @ lam), escalation_band_per_min=(60.0 * lam_lo, 60.0 * lam_hi),
            recovery_per_min=60.0 * rec, prior_escalation_per_min=60.0 * self.prior_esc,
            prior_recovery_per_min=60.0 * self.prior_rec,
            s_to_distress_median=self._median_time_to_distress(lam, w) if post[0] > 0.5 else None,
            method=self.method,
        )

    def _median_time_to_distress(self, lam: np.ndarray, w: np.ndarray) -> float | None:
        """Median of the time to the first distress episode, given the caller is calm now (mixture of
        exponentials over particles), capped at 600 s."""
        grid = np.concatenate([np.arange(0, 120, 0.5), np.arange(120, 601, 5.0)])
        surv = np.exp(-np.outer(grid, lam)) @ w
        k = int(np.searchsorted(-surv, -0.5))
        return float(grid[min(k, len(grid) - 1)])

    def sample_paths(self, n: int, horizon_s: int) -> np.ndarray:
        """Monte Carlo future state paths (n x horizon_s) from the current posterior, for a fan chart."""
        rng = np.random.default_rng(int(self.rng.integers(1 << 31)))
        idx = rng.choice(self.n, size=n, p=self.weights())
        P = self._trans(1.0)[idx]
        a = self.alpha[idx]
        s = (rng.random(n)[:, None] > np.cumsum(a, 1)).sum(1).clip(0, _K - 1)
        paths = np.empty((n, horizon_s), dtype=int)
        for k in range(horizon_s):
            row = P[np.arange(n), s]
            s = (rng.random(n)[:, None] > np.cumsum(row, 1)).sum(1).clip(0, _K - 1)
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
