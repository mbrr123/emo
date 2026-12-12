"""EMOTE: label mapping, speaker splits, offline baseline z, and the run-time tracker's behaviour.

These tests need no dataset or model download: the tracker runs on tiny bundles fitted here.
``test_trained_bundles_load`` runs only when ``models/emote`` exists.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from air.contracts import EmoteState, EmotionState, Observation, QualityFlags
from air.emote.features import bz_columns, offline_baseline_z
from air.emote.labels import map_state, speaker_split
from air.emote.model import MODELS_DIR, Bundle, EmoteTracker, TrackerConfig

pytest.importorskip("sklearn")


# ------------------------------------------------------------------ labels
@pytest.mark.parametrize(
    ("emotion", "high", "state"),
    [
        ("anger", False, "agitated"),
        ("anger", True, "agitated"),
        ("fear", True, "agitated"),
        ("fear", False, "subdued_distress"),
        ("disgust", True, "agitated"),
        ("disgust", False, None),
        ("sad", False, "subdued_distress"),
        ("sad", True, "subdued_distress"),
        ("neutral", False, "calm"),
        ("happy", True, "calm"),
        ("calm", False, "calm"),
        ("surprise", True, None),
    ],
)
def test_label_mapping(emotion, high, state):
    assert map_state(emotion, high) == state


@given(st.lists(st.integers(0, 40), min_size=10, max_size=300), st.integers(0, 5))
def test_speaker_split_is_disjoint_and_complete(spk, seed):
    s = pd.Series([f"s{x}" for x in spk])
    sp = speaker_split(s, seed=seed)
    assert ((sp.train.astype(int) + sp.calib.astype(int) + sp.test.astype(int)) == 1).all()
    parts = [set(s[m]) for m in (sp.train, sp.calib, sp.test)]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])


def test_offline_baseline_z_leaves_the_clip_out():
    df = pd.DataFrame({"speaker": ["a"] * 5, "f__mean": [1.0, 2.0, 3.0, 4.0, 100.0],
                       "emotion": ["neutral"] * 4 + ["anger"]})
    z = offline_baseline_z(df, ["f__mean"], reference=df.emotion == "neutral")
    assert list(z.columns) == bz_columns(["f__mean"])
    # clip 0 is compared with clips 1..3 (median 3, MAD 1 * 1.4826)
    assert z.iloc[0, 0] == pytest.approx((1 - 3) / 1.4826)
    # the outlier is far out but clipped like the live baseline
    assert z.iloc[4, 0] == pytest.approx(6.0)


# ------------------------------------------------------------------ tracker on a toy bundle
COLS = ["F0semitoneFrom27.5Hz_sma3nz__mean", "Loudness_sma3__mean"]


def _toy_bundle() -> Bundle:
    from sklearn.impute import SimpleImputer
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LinearRegression as _LinR
    from sklearn.linear_model import LogisticRegression as _LogR
    from sklearn.pipeline import make_pipeline

    # the real heads (LightGBM) take NaN; these toy ones get an imputer so they do too
    LogisticRegression = lambda **kw: make_pipeline(SimpleImputer(keep_empty_features=True), _LogR(**kw))
    LinearRegression = lambda: make_pipeline(SimpleImputer(keep_empty_features=True), _LinR())

    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(0, 3, n)
    X = np.c_[y * 2.0 + rng.normal(0, 0.5, n), y * -1.0 + rng.normal(0, 0.5, n)]
    X = np.c_[X, X]  # raw + bz
    state = LogisticRegression(max_iter=500).fit(X, y)
    dist = LogisticRegression(max_iter=500).fit(X, (y > 0).astype(int))
    raw = dist.predict_proba(X)[:, 1]
    p = state.predict_proba(X)
    return Bundle(
        backend="egemaps", eg_cols=COLS, use_bz=True, state_model=state, state_temperature=1.0,
        distress_model=dist,
        distress_calibrator=IsotonicRegression(out_of_bounds="clip").fit(raw, (y > 0).astype(int)),
        confidence_calibrator=IsotonicRegression(out_of_bounds="clip").fit(p.max(1), (p.argmax(1) == y)),
        av_models=(LinearRegression().fit(X, y / 2.0), LinearRegression().fit(X, -y / 2.0)),
    )


def _obs(seq: int, level: float, voiced: float = 0.8, reliability: float = 0.9, ready: bool = True):
    feats = {}
    if voiced > 0:
        feats = {COLS[0]: level * 2.0, COLS[1]: -level, f"{COLS[0]}__bz": level * 2.0,
                 f"{COLS[1]}__bz": -level, "vad_voiced_ratio": voiced}
    else:
        feats = {"vad_voiced_ratio": 0.0}
    return Observation(call_id="c", seq=seq, t=float(seq + 1), is_speech=voiced > 0,
                       quality=QualityFlags(voiced_ratio=voiced), audio_reliability=reliability,
                       baseline_ready=ready, features=feats,
                       gauge_z={"f0": level, "loudness": -0.2, "hnr": None})


@pytest.fixture(scope="module")
def bundle():
    return _toy_bundle()


def test_tracker_outputs_valid_states(bundle):
    tr = EmoteTracker(None, bundle)
    for i in range(10):
        s = tr.update(_obs(i, level=0.0))
        assert isinstance(s, EmoteState)
        assert sum(s.state_probs.values()) == pytest.approx(1.0)
    assert s.state == EmotionState.CALM
    assert s.distress_prob < 0.3
    for i in range(10, 20):
        s = tr.update(_obs(i, level=2.0))
    assert s.state == EmotionState.SUBDUED_DISTRESS
    assert s.distress_prob > 0.7
    assert next(iter(s.evidence)) == "f0"  # largest |z| first


def test_nothing_heard_yet_is_uncertain(bundle):
    s = EmoteTracker(None, bundle).update(_obs(0, 0.0, voiced=0.0))
    assert s.state == EmotionState.UNCERTAIN
    assert s.confidence == 0.0


def test_silence_holds_estimate_and_decays_confidence(bundle):
    tr = EmoteTracker(None, bundle)
    for i in range(5):
        s = tr.update(_obs(i, level=1.0))
    held = s
    for i in range(5, 15):
        s = tr.update(_obs(i, 0.0, voiced=0.0))
    assert s.distress_prob == held.distress_prob
    assert s.confidence < held.confidence
    assert s.confidence == pytest.approx(held.confidence * 0.97**10)


def test_bad_audio_abstains(bundle):
    tr = EmoteTracker(None, bundle, cfg=TrackerConfig(smooth=1.0))
    s = tr.update(_obs(0, level=0.0, reliability=0.1))
    assert s.state == EmotionState.UNCERTAIN
    assert s.state_probs[EmotionState.UNCERTAIN] > 0.6


def test_unready_baseline_lowers_confidence(bundle):
    a = EmoteTracker(None, bundle).update(_obs(0, 0.0, ready=True))
    b = EmoteTracker(None, bundle).update(_obs(0, 0.0, ready=False))
    assert b.confidence < a.confidence


def test_no_audio_falls_back_to_egemaps(bundle):
    tr = EmoteTracker(bundle, bundle)  # primary set but no encoder -> fallback path
    tr.update(_obs(0, 0.0), audio=None)
    assert tr.last_backend == "egemaps"


@pytest.mark.skipif(not (MODELS_DIR / "emote_egemaps.joblib").exists(), reason="models not trained")
def test_trained_bundles_load():
    tr = EmoteTracker.load(use_w2v2=False)
    s = tr.update(_obs(0, 0.0))
    assert isinstance(s, EmoteState)


def test_baseline_inputs_blank_until_baseline_ready(bundle):
    seen = []

    class Spy:
        def __init__(self, inner):
            self.inner = inner

        def predict_proba(self, X):
            seen.append(X.copy())
            return self.inner.predict_proba(X)

    import copy

    b = copy.copy(bundle)
    b.state_model = Spy(bundle.state_model)
    EmoteTracker(None, b).update(_obs(0, 1.0, ready=False))
    EmoteTracker(None, b).update(_obs(0, 1.0, ready=True))
    unready, ready = seen
    assert np.isnan(unready[0, 2:]).all() and np.isfinite(unready[0, :2]).all()
    assert np.isfinite(ready[0]).all()


def test_state_carries_six_indicators_and_detail(bundle):
    s = EmoteTracker(None, bundle).update(_obs(0, 1.0))
    assert s.indicators is not None and s.indicators.f0.z == 1.0 and s.indicators.hnr.value is None
    assert set(s.indicators.as_dict()) >= {"f0", "loudness", "speech_rate", "jitter", "shimmer", "hnr"}
    assert s.detail is not None and s.detail.unsupported == ("evasive", "cooperative")
    assert s.detail.p_agitated is not None
