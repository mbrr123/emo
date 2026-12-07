"""Adaptive per-call personal baseline: robust (median / MAD) and frozen when it should not learn.

Each tick's window values go into a rolling memory of *accepted* ticks. A tick is accepted only if
it is mostly speech, the audio is reliable, it does not look like distress (several gauges far
from the current baseline, or EMOTE's last distress probability is high). z-scores are always
computed against the baseline *before* the tick is added, so a tick never normalises itself.

An atypical-speech freeze lasts at most ``max_atypical_ticks`` consecutive ticks. If the shift
persists with good audio and EMOTE is not reporting distress, it is taken as the caller's new
normal (the nervous-at-first-then-settles case from the brief) and the baseline re-anchors.
EMOTE's distress feedback has no such limit.

``baseline_ready`` turns on after ``ready_voiced_s`` seconds of accepted speech. Before that,
z-scores are emitted provisionally once ``provisional_min_ticks`` ticks are accepted, so the
dashboard is not empty, but consumers should check ``baseline_ready``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from air.audio.config import BaselineConfig
from air.contracts import GAUGES


@dataclass
class BaselineUpdate:
    gauge_z: dict[str, float | None]
    feature_z: dict[str, float]
    ready: bool
    frozen: bool
    reasons: list[str] = field(default_factory=list)


class AdaptiveBaseline:
    def __init__(self, cfg: BaselineConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        """New call: forget everything."""
        self._gauges: deque[dict[str, float | None]] = deque(maxlen=self.cfg.max_ticks)
        self._features: deque[dict[str, float]] = deque(maxlen=self.cfg.max_ticks)
        self.voiced_s = 0.0
        self.distress_prob: float | None = None
        self._atypical_run = 0

    @property
    def ready(self) -> bool:
        return self.voiced_s >= self.cfg.ready_voiced_s

    @property
    def n_ticks(self) -> int:
        return len(self._gauges)

    def set_distress_prob(self, p: float | None) -> None:
        """Feedback from EMOTE: freezes the baseline while distress is suspected."""
        self.distress_prob = p

    def _center_scale(self, rows, key: str, floor: float) -> tuple[float, float] | None:
        vals = np.array([r[key] for r in rows if r.get(key) is not None], dtype=float)
        if vals.size < self.cfg.provisional_min_ticks:
            return None
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        return med, max(mad, floor)

    def stats(self) -> dict[str, tuple[float, float]]:
        """Current (center, robust SD) per gauge, in baseline units."""
        out = {}
        for g in GAUGES:
            cs = self._center_scale(self._gauges, g, self.cfg.scale_floor.get(g, 1e-3))
            if cs:
                out[g] = cs
        return out

    def _z(self, x: float | None, cs: tuple[float, float] | None) -> float | None:
        if x is None or cs is None:
            return None
        return float(np.clip((x - cs[0]) / cs[1], -self.cfg.z_clip, self.cfg.z_clip))

    def update(
        self,
        gauges: dict[str, float | None],
        features: dict[str, float],
        voiced_ratio: float,
        speech_s_new: float,
        reliability: float,
        is_speech: bool,
    ) -> BaselineUpdate:
        c = self.cfg
        gauge_z = {
            g: self._z(gauges.get(g), self._center_scale(self._gauges, g, c.scale_floor.get(g, 1e-3)))
            for g in GAUGES
        }
        feature_z: dict[str, float] = {}
        if len(self._features) >= c.provisional_min_ticks:
            keys = [k for k in features if k in self._features[-1]]
            if keys:
                mat = np.array([[r.get(k, np.nan) for k in keys] for r in self._features])
                with np.errstate(all="ignore"):
                    med = np.nanmedian(mat, axis=0)
                    mad = np.nanmedian(np.abs(mat - med), axis=0) * 1.4826
                scale = np.maximum(np.nan_to_num(mad, nan=1.0), c.feature_scale_floor)
                x = np.array([features[k] for k in keys])
                z = np.clip((x - med) / scale, -c.z_clip, c.z_clip)
                feature_z = {k: float(v) for k, v in zip(keys, z) if np.isfinite(v)}

        reasons: list[str] = []
        if not is_speech or voiced_ratio < c.min_voiced_ratio:
            reasons.append("silence")
        if reliability < c.min_reliability:
            reasons.append("bad_audio")
        if self.distress_prob is not None and self.distress_prob >= c.external_distress_prob:
            reasons.append("distress_feedback")
        if self.ready:
            far = sum(1 for z in gauge_z.values() if z is not None and abs(z) >= c.outlier_z)
            if far >= c.outlier_count:
                self._atypical_run += 1
                if self._atypical_run <= c.max_atypical_ticks:
                    reasons.append("atypical_speech")
            else:
                self._atypical_run = 0
        if all(gauges.get(g) is None for g in GAUGES):
            reasons.append("no_gauges")

        frozen = bool(reasons)
        if not frozen:
            self._gauges.append(dict(gauges))
            self._features.append(dict(features))
            self.voiced_s += speech_s_new
        return BaselineUpdate(gauge_z, feature_z, self.ready, frozen, reasons)
