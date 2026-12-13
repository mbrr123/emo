"""Smoke-test the configured local LLM: ``python -m air.hamilton``.

Sends one de-escalation explanation request and prints the result, status and latency, so you can
check Ollama / llama.cpp and the 3 s budget on the demo laptop.
"""

from __future__ import annotations

import sys

from air.contracts import MODE_MASKS, Action, EmoteState, EmotionState, Forecast, Mode, Rule, SafetyDecision
from air.hamilton import Hamilton, load_config


def main() -> int:
    """Smoke test: rank one agitated state and ask the configured local LLM for an explanation."""
    cfg = load_config()
    h = Hamilton(cfg)
    state = EmoteState(
        call_id="smoke", seq=0, t=1.0, arousal=0.5, valence=-0.4, state=EmotionState.AGITATED,
        distress_prob=0.45, confidence=0.8, audio_reliability=0.9,
        forecast=Forecast(p_distress_5s=0.5, p_distress_15s=0.62, p_distress_30s=0.7),
        evidence={"f0": 2.1, "loudness": 1.3, "speech_rate": 1.6, "hnr": -0.8},
    )
    decision = SafetyDecision(call_id="smoke", t=1.0, mode=Mode.DEESCALATE, mask=MODE_MASKS[Mode.DEESCALATE],
                              rule=Rule.RISING_RISK, reason="forecast rising")
    out = h.step(decision, state, "payment_discussion")
    print(f"backend={cfg.explanation.backend} model={cfg.explanation.model} executed={out.executed.value}")
    print(f"template: {out.explanation.text}\n          {out.explanation.suggested_line}")
    h.explainer.wait_idle(cfg.explanation.timeout_s + 1)
    e = h.explanation
    print(f"final [{e.status}, {e.latency_ms and round(e.latency_ms)} ms]: {e.text}\n          {e.suggested_line}")
    return 0 if e.status in ("llm", "disabled") and out.executed in (Action.SLOW_DOWN, Action.OFFER_RESTRUCTURING) else 1


if __name__ == "__main__":
    sys.exit(main())
