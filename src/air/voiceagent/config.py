"""Voice agent settings, loaded from config/voice_agent.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from air.hamilton.config import SCRIPT_STEPS

REPO = Path(__file__).resolve().parents[3]
DEFAULT_PATH = REPO / "config" / "voice_agent.yaml"


class _Cfg(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TTSConfig(_Cfg):
    """Local text-to-speech settings."""
    backend: Literal["auto", "piper", "sapi", "pyttsx3", "espeak", "silent"] = "auto"
    voice: str = ""
    rate: int = Field(0, ge=-10, le=10)
    deescalate_rate: int = Field(-2, ge=-10, le=10)
    piper_model: str = "models/piper/en_US-amy-medium.onnx"
    piper_length_scale: float = Field(1.0, gt=0.3, lt=3.0)
    deescalate_length_scale: float = Field(1.15, gt=0.3, lt=3.0)
    cache_dir: str = "runs/tts_cache"
    output_device: int | str | None = None
    volume: float = Field(0.9, gt=0, le=1.0)

    def path(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else REPO / q


class TurnConfig(_Cfg):
    """Turn-taking on voice activity only (no words)."""
    end_silence_s: float = Field(1.0, gt=0, le=5)
    end_silence_deescalate_s: float = Field(1.6, gt=0, le=8)
    min_speech_ticks: int = Field(1, ge=1, le=10)
    min_turn_speech_s: float = Field(0.6, ge=0, le=10)
    holdoff_s: float = Field(0.5, ge=0, le=3)
    first_line_delay_s: float = Field(1.0, ge=0, le=30)
    reprompt_after_s: float = Field(9.0, gt=1, le=120)
    max_reprompts: int = Field(2, ge=0, le=10)
    handoff_pause_s: float = Field(0.3, ge=0, le=5)
    handoff_max_wait_s: float = Field(2.5, ge=0, le=30)
    interrupt_for_handoff: bool = True


class StepLines(_Cfg):
    """Lines for one script step: normal, and gentle (when HAMILTON says slow down & empathise)."""
    normal: list[str] = Field(min_length=1)
    gentle: list[str] = Field(min_length=1)


class VoiceAgentConfig(_Cfg):
    """Everything the collector voice agent reads."""
    agent_name: str = "Asha"
    lender: str = "AIR Finance"
    tts: TTSConfig = TTSConfig()
    turns: TurnConfig = TurnConfig()
    use_llm_lines: bool = True
    llm_line_max_chars: int = Field(240, ge=20, le=1000)
    max_offers: int = Field(2, ge=0, le=5)
    script: dict[str, StepLines]
    close_call: bool = False
    # MBRR 2026-12-15: decide handoff / de-escalate once per answer, on the answer's average distress
    # (thresholds in config/safety.yaml answer_*). false = per-tick rules, as in AIR1Release1.
    decide_per_answer: bool = False
    follow_up: StepLines
    empathy: list[str] = Field(min_length=1)
    offer: list[str] = Field(min_length=1)
    reprompt: list[str] = Field(min_length=1)
    handoff: str

    @model_validator(mode="after")
    def _steps(self) -> VoiceAgentConfig:
        missing = [s for s in SCRIPT_STEPS if s not in self.script]
        unknown = [s for s in self.script if s not in SCRIPT_STEPS]
        if missing or unknown:
            raise ValueError(f"script steps must be exactly {SCRIPT_STEPS}; missing {missing}, unknown {unknown}")
        return self


def load_config(path: str | Path | None = None, **over: Any) -> VoiceAgentConfig:
    """Load and validate ``config/voice_agent.yaml`` (or ``path``)."""
    data = yaml.safe_load(Path(path or DEFAULT_PATH).read_text(encoding="utf-8")) or {}
    data.update(over)
    return VoiceAgentConfig(**data)
