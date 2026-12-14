"""Collector voice agent: speaks the collection script over a live call, voice-activity turn-taking only
(no speech recognition), adapting to the safety mode and HAMILTON's action, and handing off on HANDOFF.

    python -m air.pipeline --mic --voice-agent          # MBRR plays the borrower
    python -m air.voiceagent prerender                  # render every fixed line into the cache
    python -m air.voiceagent fetch                      # download the Piper voice (optional)
"""

from air.voiceagent.agent import CollectorAgent, llm_line_ok
from air.voiceagent.config import VoiceAgentConfig, load_config
from air.voiceagent.script import Line, Script
from air.voiceagent.tts import TTS, NullPlayer, Player

__all__ = ["CollectorAgent", "Line", "NullPlayer", "Player", "Script", "TTS", "VoiceAgentConfig", "llm_line_ok",
           "load_config"]
