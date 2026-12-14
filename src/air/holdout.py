"""The locked final-test / demo set (config/demo_holdout.yaml). Anything that fits must drop it."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    import pandas as pd

PATH = Path(__file__).resolve().parents[2] / "config" / "demo_holdout.yaml"


@lru_cache(maxsize=1)
def config() -> dict:
    """The locked final-test configuration (``config/demo_holdout.yaml``)."""
    return yaml.safe_load(PATH.read_text()) or {}


def speakers() -> frozenset[str]:
    """All held-out speaker ids (CREMA-D and RAVDESS)."""
    c = config()
    return frozenset(c.get("crema_d", {}).get("speakers", [])) | frozenset(c.get("ravdess", {}).get("speakers", []))


def is_held_out(speaker: str) -> bool:
    """True if this speaker belongs to the locked final-test set."""
    return speaker in speakers()


def drop(df: pd.DataFrame, column: str = "speaker") -> pd.DataFrame:
    """Rows whose speaker is not held out (works on any DataFrame with a speaker column)."""
    return df[~df[column].isin(speakers())]


def assert_clean(spk: Iterable[str]) -> None:
    """Raise if any held-out speaker is about to be used for fitting or tuning."""
    bad = sorted(set(spk) & speakers())
    if bad:
        raise RuntimeError(f"held-out demo speakers used for fitting: {bad[:5]}")
