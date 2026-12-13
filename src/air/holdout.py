"""The locked final-test / demo set (config/demo_holdout.yaml). Anything that fits must drop it."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

PATH = Path(__file__).resolve().parents[2] / "config" / "demo_holdout.yaml"


@lru_cache(maxsize=1)
def config() -> dict:
    return yaml.safe_load(PATH.read_text()) or {}


def speakers() -> frozenset[str]:
    c = config()
    return frozenset(c.get("crema_d", {}).get("speakers", [])) | frozenset(c.get("ravdess", {}).get("speakers", []))


def is_held_out(speaker: str) -> bool:
    return speaker in speakers()


def drop(df, column: str = "speaker"):
    """Rows whose speaker is not held out (works on any DataFrame with a speaker column)."""
    return df[~df[column].isin(speakers())]


def assert_clean(spk) -> None:
    bad = sorted(set(spk) & speakers())
    if bad:
        raise RuntimeError(f"held-out demo speakers used for fitting: {bad[:5]}")
