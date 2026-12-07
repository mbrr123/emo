"""Shared helpers for the audio front end tests."""

from __future__ import annotations

import numpy as np

from air.audio.config import load_config
from air.audio.frontend import FrontEnd

SR = 16_000


def energy_cfg(**overrides):
    """Energy VAD: deterministic on synthetic vowels (Silero rightly rejects them as non-speech)."""
    vad = {"backend": "energy", **overrides.pop("vad", {})}
    return load_config(vad=vad, **overrides)


def run(x: np.ndarray, fe: FrontEnd | None = None, cfg=None, call_id: str = "test"):
    fe = fe or FrontEnd(call_id, cfg or energy_cfg())
    obs = [fe.process_hop(x[i : i + SR]) for i in range(0, len(x) - SR + 1, SR)]
    return fe, obs
