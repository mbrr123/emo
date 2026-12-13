"""Clip tables for each feature set, matching how the shipped EMOTE features were extracted."""
from __future__ import annotations

from pathlib import Path

from air.emote.benchmark import clean, telephone
from air.emote.labels import load_crema, load_meld, load_mosei, load_ravdess, speaker_split

RAW = Path("data/raw")


def table_for(name: str):
    """(table with clip/path/labels, transform) for one feature set."""
    if name == "crema":
        return load_crema(RAW / "crema-d"), None
    if name == "ravdess":
        return load_ravdess(RAW / "ravdess"), None
    if name == "crema_tel":  # phone-band copies of CREMA-D train + calibration actors (as emote_telephone_trainval)
        from air import holdout

        c = load_crema(RAW / "crema-d")
        s = speaker_split(c.speaker, seed=0)
        keep = (s.train | s.calib) & ~c.speaker.isin(holdout.speakers()).to_numpy()
        return c[keep].reset_index(drop=True), telephone
    if name == "mosei":
        return load_mosei(RAW / "mosei"), clean
    if name == "meld_test":
        return load_meld(RAW / "meld", "test"), clean
    raise KeyError(name)
