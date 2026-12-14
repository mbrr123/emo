"""EMOTE loop: front end -> EmoteTracker -> EmoteState, with the distress feedback the baseline needs.

    from air.emote.worker import emote_file
    for obs, state in emote_file("call.wav", call_id="demo"):
        ...

CLI (prints one line per tick and the latency summary):
    python -m air.emote.worker call.wav [--egemaps-only] [--realtime]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from air.contracts import EmoteState, Observation
from air.emote.model import MODELS_DIR, EmoteTracker

if TYPE_CHECKING:
    from air.audio import FrontEnd


def emote_stream(observations: Iterator[Observation], frontend: FrontEnd, tracker: EmoteTracker,
                 need_audio: bool = True) -> Iterator[tuple[Observation, EmoteState]]:
    """Run EMOTE over an Observation stream, feeding distress back to the front end's baseline."""
    for obs in observations:
        audio = frontend.window_audio() if need_audio and tracker.primary is not None else None
        state = tracker.update(obs, audio)
        frontend.set_distress_feedback(tracker.baseline_feedback(state))  # freezes it while distressed
        yield obs, state


def emote_file(audio: str | Path | np.ndarray, call_id: str = "file", realtime: bool = False,
               tracker: EmoteTracker | None = None, models_dir: Path = MODELS_DIR,
               use_w2v2: bool = True) -> Iterator[tuple[Observation, EmoteState]]:
    """Yield (Observation, EmoteState) per second for a recording."""
    from air.audio import FrontEnd, load_config, run_file

    fe = FrontEnd(call_id, load_config())
    tracker = tracker or EmoteTracker.load(models_dir, use_w2v2=use_w2v2)
    yield from emote_stream(run_file(audio, call_id, realtime=realtime, frontend=fe), fe, tracker)


def main(argv: list[str] | None = None) -> None:
    """CLI: print one EmoteState line per second for a recording, then latency."""
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--egemaps-only", action="store_true")
    ap.add_argument("--realtime", action="store_true")
    a = ap.parse_args(argv)
    tracker = EmoteTracker.load(use_w2v2=not a.egemaps_only)
    t0 = time.perf_counter()
    for _obs, s in emote_file(a.audio, realtime=a.realtime, tracker=tracker):
        print(f"t={s.t:5.1f} {s.state.value:16s} A={s.arousal:+.2f} V={s.valence:+.2f} "
              f"distress={s.distress_prob:.2f} conf={s.confidence:.2f} [{tracker.last_backend}]")
    print("emote latency", tracker.latency_summary(), f"wall {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
