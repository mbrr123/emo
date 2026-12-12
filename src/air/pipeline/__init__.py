"""End-to-end runner: audio -> front end -> EMOTE -> forecast (advisory) -> safety -> HAMILTON -> records.

    python -m air.pipeline call.wav                 # one call, as fast as possible -> runs/call.{jsonl,parquet}
    python -m air.pipeline recordings/ --out runs   # every recording in a folder + summary.csv
    python -m air.pipeline call.wav --speed 1       # paced at real time (the demo path)
    python -m air.pipeline --mic --control-port 7788  # live mic; TTS hooks over UDP
"""

from air.pipeline.gate import HalfDuplexGate, load_turns
from air.pipeline.pipeline import CallPipeline, scripted_step
from air.pipeline.records import RECORD_SCHEMA, RecordSink
from air.pipeline.run import LiveCall, load_labels, run_batch, run_file, run_mic

__all__ = [
    "RECORD_SCHEMA",
    "CallPipeline",
    "HalfDuplexGate",
    "LiveCall",
    "RecordSink",
    "load_labels",
    "load_turns",
    "run_batch",
    "run_file",
    "run_mic",
    "scripted_step",
]
