from __future__ import annotations

from air.contracts import EmoteState, EmotionState, Forecast
from air.safety import SafetyConfig, SafetyController

CFG = SafetyConfig()


def state(seq: int, distress: float = 0.1, confidence: float = 0.9, reliability: float = 0.9,
          p15: float | None = 0.1, baseline_ready: bool = True, call_id: str = "c") -> EmoteState:
    fc = None if p15 is None else Forecast(p_distress_5s=p15, p_distress_15s=p15, p_distress_30s=p15)
    return EmoteState(call_id=call_id, seq=seq, t=float(seq), arousal=0.0, valence=0.0,
                      state=EmotionState.CALM, distress_prob=distress, confidence=confidence,
                      audio_reliability=reliability, baseline_ready=baseline_ready, forecast=fc)


class Sim:
    """Drives a controller with a fake clock: one EMOTE update and one tick per second."""

    def __init__(self, cfg: SafetyConfig = CFG, call_id: str = "c"):
        self.ctl = SafetyController(cfg, call_id=call_id, now=0.0)
        self.now = 0.0
        self.seq = 0

    def step(self, dt: float = 1.0, **kw):
        self.now += dt
        self.ctl.observe(state(self.seq, **kw), self.now)
        self.seq += 1
        return self.ctl.tick(self.now)

    def idle(self, dt: float):
        self.now += dt
        return self.ctl.tick(self.now)
