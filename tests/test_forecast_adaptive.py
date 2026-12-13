"""Adaptive particle filter (per-caller rates) and the exact HMM forward filter."""

import math

import numpy as np
import pytest
from scipy.linalg import expm

from air.contracts import EmoteState, EmotionState, Regime
from air.forecast import (
    AdaptiveParticleForecaster,
    DualForecaster,
    ForecastParams,
    GuardedForecaster,
    HmmForwardForecaster,
)

P = ForecastParams(n_particles=600)


def es(t, y, rel=0.9):
    p = 1 / (1 + math.exp(-y[0]))
    return EmoteState(call_id="c", seq=int(t), t=float(t), arousal=float(np.clip(y[1], -1, 1)), valence=0.0,
                      state=EmotionState.CALM, distress_prob=p, confidence=0.9, audio_reliability=rel,
                      baseline_ready=True)


def synth_call(switch_s: int, n: int, seed: int):
    """AR(1) EMOTE-like output from the fitted model, alternating calm / agitated every switch_s s."""
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(P.cov()[0])
    e = np.zeros(2)
    out = []
    for t in range(n):
        s = (t // switch_s) % 2
        e = P.ar_phi * e + math.sqrt(1 - P.ar_phi**2) * (L @ rng.normal(size=2))
        out.append(es(t, P.mu()[s] + e))
    return out


def test_hmm_matches_hand_computed_forward_step():
    h = HmmForwardForecaster(P)
    y = np.array([0.3, -0.1])
    s = es(0, y)
    fc = h.update(s, 0.0)
    a = np.array(P.initial) / sum(P.initial) @ expm(P.generator() * 1.0)
    cov = P.cov() + np.array(P.speaker_cov)[None]
    obs = np.array([math.log(s.distress_prob / (1 - s.distress_prob)), s.arousal])
    lik = np.array([np.exp(-0.5 * (obs - m) @ np.linalg.inv(c) @ (obs - m)) / math.sqrt(np.linalg.det(c))
                    for m, c in zip(P.mu(), cov, strict=True)])
    post = a * lik / (a * lik).sum()
    assert fc.regime_probs[Regime.STABLE] == pytest.approx(post[0], abs=1e-9)
    p15 = post[1] + post[2] + post[0] * (1 - math.exp(P.generator()[0, 0] * 15))
    assert fc.p_distress_15s == pytest.approx(p15, abs=1e-9)


def test_hmm_is_deterministic_and_monotone_in_horizon():
    a, b = HmmForwardForecaster(P), HmmForwardForecaster(P)
    for s in synth_call(20, 60, 0):
        fa, fb = a.update(s, s.t), b.update(s, s.t)
    assert fa == fb
    assert fa.p_distress_5s <= fa.p_distress_15s <= fa.p_distress_30s


def test_adaptive_tracks_state_and_outputs_valid_forecast():
    f = AdaptiveParticleForecaster(P, seed=1)
    for s in synth_call(1000, 25, 1):  # calm only
        fc = f.update(s, s.t)
    assert fc.regime_probs[Regime.STABLE] > 0.7
    assert fc.p_distress_5s <= fc.p_distress_15s <= fc.p_distress_30s
    for h in ("5s", "15s", "30s"):
        lo, hi = getattr(fc, f"band_{h}")
        assert 0 <= lo <= hi <= 1
    assert fc.s_to_distress_median is not None and fc.s_to_distress_median > 0
    assert fc.escalation_per_min > 0 and fc.prior_escalation_per_min == pytest.approx(60 * sum(P.rates[0]))
    ag = P.mu()[1]
    for t in range(25, 40):
        fc = f.update(es(t, ag), float(t))
    assert 1 - fc.regime_probs[Regime.STABLE] > 0.8


def test_adaptive_learns_fast_callers_escalate_more_than_slow_ones():
    """Averaged over seeds, the learned escalation rate orders callers by their true speed."""
    learned = {}
    for switch in (90, 10):
        vals = []
        for seed in range(3):
            f = AdaptiveParticleForecaster(P, seed=seed)
            for s in synth_call(switch, 200, seed):
                fc = f.update(s, s.t)
            vals.append(fc.escalation_per_min)
        learned[switch] = float(np.mean(vals))
    assert learned[10] > 2 * learned[90]


def test_rates_stay_diverse_after_many_resamples():
    f = AdaptiveParticleForecaster(P, seed=4)
    for s in synth_call(15, 150, 4):
        f.update(s, s.t)
    lam = f.escalation_rates()
    assert np.std(lam) > 0.05 * np.mean(lam)  # rejuvenation keeps a real posterior spread


def test_unreliable_audio_is_predict_only():
    f = AdaptiveParticleForecaster(P, seed=5)
    for s in synth_call(1000, 10, 5):
        f.update(s, s.t)
    n = f.n_obs
    f.update(es(10, np.array([5.0, 0.9]), rel=0.0), 10.0)
    assert f.n_obs == n


def test_dual_carries_hmm_cross_check_and_survives_hmm_failure():
    d = DualForecaster(P)
    s = synth_call(1000, 3, 6)
    fc = d.update(s[0], 0.0)
    assert fc.method == "adaptive_pf"
    assert set(fc.cross_check) >= {"hmm_p_distress_15s", "hmm_p_distress_now"}

    def boom(*a, **k):
        raise RuntimeError("x")

    d.hmm.update = boom
    fc = d.update(s[1], 1.0)
    assert fc.cross_check == {}


def test_guarded_adaptive_is_fast_enough():
    g = GuardedForecaster(DualForecaster(ForecastParams()), budget_ms=50)
    for s in synth_call(20, 60, 7):
        g.attach(s)
    assert g.active and g.last_ms < 50


def test_emote_placeholder_before_first_estimate_is_predict_only():
    """Live stage bug: EMOTE's pre-estimate placeholder (distress 0.0, confidence 0) locked the fixed-rate
    filter into 'withdrawing' at 100 % for the rest of the call."""

    for f in (AdaptiveParticleForecaster(P, seed=0),):  # the shipped forecaster (DualForecaster headline)
        for t in range(60):
            s = EmoteState(call_id="c", seq=t, t=float(t), arousal=-0.5, valence=0.0,
                           state=EmotionState.UNCERTAIN if t < 8 else EmotionState.CALM,
                           distress_prob=0.0 if t < 8 else 0.32, confidence=0.0 if t < 8 else 0.6,
                           audio_reliability=0.8, baseline_ready=t > 20)
            fc = f.update(s, float(t))
        assert fc.p_distress_5s < 0.9, type(f).__name__
