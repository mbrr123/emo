"""The locked demo/final-test set is defined and disjoint from everything we fit on."""

import pandas as pd

from air import holdout
from air.emote.labels import speaker_split


def test_holdout_has_speakers_from_each_corpus():
    s = holdout.speakers()
    assert sum(x.startswith("crema_") for x in s) == 8
    assert sum(x.startswith("ravdess_") for x in s) == 6
    assert holdout.config()["meld"]["splits"] == ["dev"]
    assert holdout.config()["librispeech"]["subsets"] == ["test-clean"]


def test_crema_holdout_is_outside_calibration_and_test_split():
    spk = pd.Series([f"crema_{i}" for i in range(1001, 1092)])
    sp = speaker_split(spk, seed=0)
    calib_test = set(spk[sp.calib | sp.test])
    assert not (calib_test & holdout.speakers())


def test_assert_clean_refuses_held_out_speakers():
    import pytest

    with pytest.raises(RuntimeError):
        holdout.assert_clean(["crema_1002", "crema_1001"])
    holdout.assert_clean(["crema_1001"])
