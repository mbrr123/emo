"""Fake Observation / EmoteState streams so every workstream can build before the real parts exist.

    from air.fakes import fake_emote_stream
    for s in fake_emote_stream("demo", arc="escalation", seconds=90):
        ...
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from typing import Literal

from air.contracts import (
    GAUGES,
    EmoteState,
    EmotionState,
    Forecast,
    Observation,
    QualityFlags,
)

Arc = Literal["calm", "escalation", "quiet_distress"]


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _arc_targets(arc: Arc, frac: float) -> tuple[float, float, float]:
    """(arousal, valence, distress) targets at a fraction of the call."""
    if arc == "calm":
        return 0.0, 0.3, 0.05
    if arc == "escalation":
        ramp = _clip((frac - 0.3) / 0.5, 0.0, 1.0)
        return 0.8 * ramp, 0.2 - 0.9 * ramp, 0.05 + 0.85 * ramp
    ramp = _clip((frac - 0.3) / 0.5, 0.0, 1.0)  # quiet_distress
    return -0.7 * ramp, 0.2 - 0.8 * ramp, 0.05 + 0.8 * ramp


def fake_observation_stream(
    call_id: str, seconds: int = 60, seed: int = 0
) -> Iterator[Observation]:
    """Plausible random Observations for building downstream modules without audio."""
    rng = random.Random(seed)
    silence = 0.0
    for seq in range(seconds):
        speech = rng.random() > 0.2
        silence = 0.0 if speech else silence + 1.0
        z = {g: rng.gauss(0.0, 1.0) for g in GAUGES}
        yield Observation(
            call_id=call_id,
            seq=seq,
            t=float(seq + 1),
            is_speech=speech,
            silence_run_s=silence,
            gauges={g: None for g in GAUGES},
            gauge_z=z,
            quality=QualityFlags(voiced_ratio=0.6 if speech else 0.1, snr_db=20.0),
            audio_reliability=0.9 if speech else 0.5,
            baseline_ready=seq >= 10,
        )


def fake_emote_stream(
    call_id: str, arc: Arc = "calm", seconds: int = 90, seed: int = 0
) -> Iterator[EmoteState]:
    """EmoteStates following a scripted arc (calm, escalating, withdrawing) with noise."""
    rng = random.Random(seed)
    for seq in range(seconds):
        a, v, d = _arc_targets(arc, seq / max(seconds - 1, 1))
        a = _clip(a + rng.gauss(0, 0.08), -1, 1)
        v = _clip(v + rng.gauss(0, 0.08), -1, 1)
        d = _clip(d + rng.gauss(0, 0.05), 0, 1)
        drift = 0.0 if arc == "calm" else 0.02
        if d >= 0.5:
            state = EmotionState.AGITATED if a > 0 else EmotionState.SUBDUED_DISTRESS
        else:
            state = EmotionState.CALM
        yield EmoteState(
            call_id=call_id,
            seq=seq,
            t=float(seq + 1),
            arousal=a,
            valence=v,
            state=state,
            distress_prob=d,
            confidence=_clip(0.8 + rng.gauss(0, 0.05), 0, 1),
            audio_reliability=0.9,
            baseline_ready=seq >= 10,
            forecast=Forecast(
                p_distress_5s=_clip(d + 5 * drift, 0, 1),
                p_distress_15s=_clip(d + 15 * drift, 0, 1),
                p_distress_30s=_clip(d + 30 * drift, 0, 1),
            ),
            evidence={"f0": round(2 * a, 2), "speech_rate": round(math.copysign(abs(a), a), 2)},
        )
