import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from air.contracts import EmoteState, EmotionState, Forecast
from air.forecast import (
    STATES,
    EwmaForecaster,
    ForecastParams,
    GuardedForecaster,
    ParticleForecaster,
    PersistenceForecaster,
)
from air.forecast.fit import fit

P = ForecastParams(n_particles=500)


def es(seq, p=0.1, arousal=-0.1, rel=0.9):
    return EmoteState(call_id="c", seq=seq, t=float(seq), arousal=arousal, valence=0.0,
                      state=EmotionState.CALM, distress_prob=p, confidence=0.9,
                      audio_reliability=rel, baseline_ready=True)


def logistic(x):
    return 1 / (1 + math.exp(-x))


def test_filter_tracks_calm_then_distress():
    f = ParticleForecaster(P, seed=1)
    calm_y = P.emissions["calm"].mean
    ag_y = P.emissions["agitated"].mean
    for i in range(20):
        fc = f.update(es(i, logistic(calm_y[0]), calm_y[1]), float(i))
    assert fc.p_distress_5s < 0.3
    assert fc.p_distress_5s <= fc.p_distress_15s <= fc.p_distress_30s
    lo, hi = fc.band_15s
    assert lo <= hi
    for i in range(20, 30):
        fc = f.update(es(i, logistic(ag_y[0]), ag_y[1]), float(i))
    assert fc.p_distress_5s > 0.8
    assert sum(fc.regime_probs.values()) == pytest.approx(1.0)


def test_bad_audio_is_predict_only_and_risk_drifts_up():
    f = ParticleForecaster(P, seed=2)
    y = P.emissions["calm"].mean
    for i in range(10):
        f.update(es(i, logistic(y[0]), y[1]), float(i))
    before = f.forecast().p_distress_15s
    for i in range(10, 40):
        fc = f.update(es(i, 0.99, 0.9, rel=0.0), float(i))  # ignored: unreliable
    assert fc.p_distress_15s >= before - 0.02
    assert fc.p_distress_15s < 0.9


def test_sample_paths_shape():
    f = ParticleForecaster(P, seed=3)
    paths = f.sample_paths(200, 30)
    assert paths.shape == (200, 30) and paths.min() >= 0 and paths.max() < len(STATES)


@pytest.mark.parametrize("cls", [PersistenceForecaster, EwmaForecaster])
def test_baselines_are_valid_forecasts(cls):
    f = cls()
    for i, p in enumerate([0.1, 0.2, 0.5, 0.9]):
        fc = f.update(es(i, p), float(i))
        assert 0 <= fc.p_distress_5s <= 1


class Boom:
    def __init__(self, fail=True, slow=False, bad=False):
        self.fail, self.slow, self.bad, self.calls = fail, slow, bad, 0

    def reset(self):
        pass

    def update(self, state, t):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        if self.slow:
            import time
            time.sleep(0.02)
        if self.bad:
            return Forecast.model_construct(p_distress_5s=float("nan"), p_distress_15s=0.1, p_distress_30s=0.1)
        return Forecast(p_distress_5s=0.2, p_distress_15s=0.3, p_distress_30s=0.4)


@pytest.mark.parametrize("inner", [Boom(), Boom(fail=False, bad=True)])
def test_guard_never_raises_and_disables_after_failures(inner):
    g = GuardedForecaster(inner, max_failures=3)
    for i in range(10):
        s = es(i)
        assert g.attach(s) == s  # unchanged, no forecast
    assert not g.active and inner.calls == 3


def test_guard_slow_steps_disable():
    g = GuardedForecaster(Boom(fail=False, slow=True), budget_ms=1.0, max_failures=2)
    for i in range(5):
        g.attach(es(i))
    assert not g.active


def test_guard_changes_only_the_forecast_field():
    g = GuardedForecaster(ParticleForecaster(P, seed=0))
    for i in range(15):
        s = es(i, p=0.05 + 0.05 * i)
        out = g.attach(s)
        assert out.forecast is not None
        assert out.model_dump(exclude={"forecast"}) == s.model_dump(exclude={"forecast"})


def test_disabled_guard_is_a_no_op():
    g = GuardedForecaster(ParticleForecaster(P), enabled=False)
    s = es(0)
    assert g.attach(s) is s


def test_fit_recovers_known_observation_model():
    rng = np.random.default_rng(0)
    truth = {"calm": (-2.0, -0.2), "agitated": (1.5, 0.5), "subdued_distress": (0.3, -0.3)}
    sd, phi, rows = (0.8, 0.15), 0.6, []
    for spk in range(30):
        off = rng.normal(0, [0.5, 0.1])
        for c in range(2):
            t = 0.0
            for s in rng.permutation(STATES):
                e = np.zeros(2)
                for _ in range(25):
                    e = phi * e + rng.normal(0, np.array(sd) * math.sqrt(1 - phi**2))
                    y = np.array(truth[s]) + off + e
                    rows.append({"call": f"{spk}-{c}", "speaker": spk, "t": t, "state_window": s,
                                 "distress_prob": logistic(y[0]), "arousal": y[1],
                                 "audio_reliability": 1.0, "baseline_ready": True})
                    t += 1.0
                t += 5.0
    params, info = fit(pd.DataFrame(rows))
    for s, (m0, m1) in truth.items():
        assert params.emissions[s].mean[0] == pytest.approx(m0, abs=0.25)
        assert params.emissions[s].mean[1] == pytest.approx(m1, abs=0.05)
        assert math.sqrt(params.emissions[s].cov[0][0]) == pytest.approx(sd[0], rel=0.2)
    assert params.ar_phi == pytest.approx(phi, abs=0.1)
    assert math.sqrt(params.speaker_cov[0][0]) == pytest.approx(0.5, rel=0.4)
    assert params.source_rates.startswith("prior")


def test_forecast_package_imports_nothing_downstream():
    root = Path(__file__).resolve().parents[1] / "src" / "air" / "forecast"
    for f in root.glob("*.py"):
        if f.name in ("compare.py", "benchmark.py"):  # offline harnesses drive the controller on purpose
            continue
        for node in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for n in names:
                assert not n.startswith(("air.safety", "air.hamilton")), f"{f.name} imports {n}"
