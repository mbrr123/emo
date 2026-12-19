from air._internal import _bootstrap  # noqa: F401
"""Audio front end: input ring buffer, Silero VAD, eGeMAPS features, speech rate, quality flags,
personal baseline. Emits ``contracts.Observation`` once per second over a trailing 5 s window.

    from air.audio import FrontEnd, run_file, run_mic
    for obs in run_file("call.wav", call_id="demo", realtime=True): ...

CLI: ``python -m air.audio call.wav --realtime`` or ``python -m air.audio --mic``.
"""

from air.audio.config import FrontEndConfig, load_config
from air.audio.frontend import FrontEnd
from air.audio.runner import run_file, run_mic, stream_observations

__all__ = ["FrontEnd", "FrontEndConfig", "load_config", "run_file", "run_mic", "stream_observations"]
