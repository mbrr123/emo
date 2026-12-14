"""Adaptive per-call personal baseline: robust (median / MAD) and frozen when it should not learn.

Each tick's window values go into a rolling memory of *accepted* ticks. A tick is accepted only if
it is mostly speech, the audio is reliable, it does not look like distress (several gauges far
from the current baseline, or EMOTE's last distress probability is high). z-scores are always
computed against the baseline *before* the tick is added, so a tick never normalises itself.

An atypical-speech freeze lasts at most ``max_atypical_ticks`` consecutive ticks. If the shift
persists with good audio and EMOTE is not reporting distress, it is taken as the caller's new
normal (the nervous-at-first-then-settles case from the brief) and the baseline re-anchors.
EMOTE's distress feedback has no such limit.

Contamination guards (added 2026-12 after the "improve the baseline" decision):

- **Delayed commit with rollback.** An accepted tick first waits in a pending queue for
  ``commit_delay_ticks`` ticks. If distress feedback or atypical speech appears while it waits, the
  whole queue is dropped. Windows overlap by 4 s and EMOTE's feedback arrives one tick late, so the
  first seconds of a distress episode used to slip into the baseline before anything flagged them.
- **Release delay.** After EMOTE's distress feedback falls back below the threshold, the baseline
  stays frozen for ``distress_release_ticks`` more ticks (no flicker in and out of learning).
- **Guarded re-anchor.** The atypical-speech re-anchor only happens if EMOTE's feedback stayed below
  ``reanchor_max_distress`` for the whole atypical run, so a long, quiet distress episode that the
  distress head only half-flags cannot become the caller's new normal.

``baseline_ready`` turns on after ``ready_voiced_s`` seconds of accepted speech. Before that,
z-scores are emitted provisionally once ``provisional_min_ticks`` ticks are accepted, so the
dashboard is not empty, but consumers should check ``baseline_ready``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from air.audio.config import BaselineConfig
from air.contracts import GAUGES


@dataclass
class BaselineUpdate:
    """Result of one baseline step: z-scores against the caller's baseline and why it was or was not updated."""
    gauge_z: dict[str, float | None]
    feature_z: dict[str, float]
    ready: bool
    frozen: bool
    reasons: list[str] = field(default_factory=list)
    committed_t: list[float | None] = field(default_factory=list)  # ticks that joined the baseline now
    rolled_back: int = 0  # pending ticks dropped this tick


@dataclass
class _Pending:
    gauges: dict[str, float | None]
    features: dict[str, float]
    speech_s: float
    t: float | None


class AdaptiveBaseline:
    """Per-call rolling median/MAD baseline that freezes during silence, bad audio and distress.

    Accepted ticks wait a few ticks before they are committed, so the start of a distress episode
    cannot slip in before EMOTE's feedback arrives (see the module docstring).
    """
    def __init__(self, cfg: BaselineConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        """New call: forget everything."""
        self._gauges: deque[dict[str, float | None]] = deque(maxlen=self.cfg.max_ticks)
        self._features: deque[dict[str, float]] = deque(maxlen=self.cfg.max_ticks)
        # (call time, speech seconds) of each committed tick, parallel to _gauges / _features; lets a
        # supervisor remove a contaminated stretch after the fact (``purge``)
        self._meta: deque[tuple[float | None, float]] = deque(maxlen=self.cfg.max_ticks)
        self.voiced_s = 0.0
        self.n_purged = 0
        self.distress_prob: float | None = None
        self._atypical_run = 0
        self._atypical_max_distress = 0.0
        self._since_distress = 1 << 30  # ticks since distress feedback was last at/above threshold
        self._pending: deque[_Pending] = deque()
        self.n_rolled_back = 0

    @property
    def ready(self) -> bool:
        return self.voiced_s >= self.cfg.ready_voiced_s

    @property
    def n_ticks(self) -> int:
        return len(self._gauges)

    def committed_times(self) -> list[float | None]:
        """Call times of the ticks currently in the baseline memory, oldest first."""
        return [t for t, _ in self._meta]

    def count_between(self, t0: float, t1: float) -> int:
        """How many ticks in the baseline memory were committed from windows ending in [t0, t1]."""
        return sum(1 for t, _ in self._meta if t is not None and t0 <= t <= t1)

    def purge(self, t0: float, t1: float) -> int:
        """Re-anchor: remove committed ticks whose window ended in [t0, t1] (and drop anything pending).

        For a stretch that was learned as "normal" but in hindsight looked like distress. Readiness is
        recomputed from the speech that remains. Returns how many committed ticks were removed. The
        caller (the EMOTE supervisor's validator) decides whether a purge is allowed.
        """
        keep = [i for i, (t, _) in enumerate(self._meta) if t is None or not t0 <= t <= t1]
        removed = len(self._meta) - len(keep)
        if removed:
            kept = set(keep)
            gone_s = sum(s for i, (_, s) in enumerate(self._meta) if i not in kept)
            self._gauges = deque((self._gauges[i] for i in keep), maxlen=self.cfg.max_ticks)
            self._features = deque((self._features[i] for i in keep), maxlen=self.cfg.max_ticks)
            self._meta = deque((self._meta[i] for i in keep), maxlen=self.cfg.max_ticks)
            self.voiced_s = max(0.0, self.voiced_s - gone_s)
            self.n_purged += removed
        self._pending.clear()
        return removed

    def set_distress_prob(self, p: float | None) -> None:
        """Feedback from EMOTE: freezes the baseline while distress is suspected."""
        self.distress_prob = p

    def _center_scale(self, rows: Iterable[dict], key: str, floor: float) -> tuple[float, float] | None:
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
        t: float | None = None,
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
                feature_z = {k: float(v) for k, v in zip(keys, z, strict=True) if np.isfinite(v)}

        reasons: list[str] = []
        contaminating = False  # reasons that also drop the pending queue
        if not is_speech or voiced_ratio < c.min_voiced_ratio:
            reasons.append("silence")
        if reliability < c.min_reliability:
            reasons.append("bad_audio")
        dp = self.distress_prob
        if dp is not None and dp >= c.external_distress_prob:
            reasons.append("distress_feedback")
            contaminating = True
            self._since_distress = 0
        else:
            self._since_distress += 1
            if self._since_distress <= c.distress_release_ticks:
                reasons.append("distress_release")
        if self.ready:
            far = sum(1 for z in gauge_z.values() if z is not None and abs(z) >= c.outlier_z)
            if far >= c.outlier_count:
                self._atypical_run += 1
                self._atypical_max_distress = max(self._atypical_max_distress, dp or 0.0)
                too_distressed = self._atypical_max_distress >= c.reanchor_max_distress
                if self._atypical_run <= c.max_atypical_ticks or too_distressed:
                    reasons.append("atypical_speech")
                    contaminating = True
            else:
                self._atypical_run = 0
                self._atypical_max_distress = 0.0
        if all(gauges.get(g) is None for g in GAUGES):
            reasons.append("no_gauges")

        frozen = bool(reasons)
        rolled = 0
        if contaminating and self._pending:
            rolled = len(self._pending)
            self._pending.clear()
            self.n_rolled_back += rolled
        if not frozen:
            self._pending.append(_Pending(dict(gauges), dict(features), speech_s_new, t))
        committed: list[float | None] = []
        while len(self._pending) > c.commit_delay_ticks:
            p = self._pending.popleft()
            self._gauges.append(p.gauges)
            self._features.append(p.features)
            self._meta.append((p.t, p.speech_s))
            self.voiced_s += p.speech_s
            committed.append(p.t)
        return BaselineUpdate(gauge_z, feature_z, self.ready, frozen, reasons, committed, rolled)
