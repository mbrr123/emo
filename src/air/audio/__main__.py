"""python -m air.audio [FILE | --mic] [--realtime] [--jsonl out.jsonl]

Prints one compact line per tick and a per-tick latency summary at the end.
"""

from __future__ import annotations

import argparse
import json
import sys

from air.audio.config import load_config
from air.audio.frontend import FrontEnd
from air.audio.runner import run_file, run_mic


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: stream Observations from a file or the microphone and print or dump them."""
    ap = argparse.ArgumentParser(prog="python -m air.audio")
    ap.add_argument("file", nargs="?", help="audio file (any rate / channels soundfile reads)")
    ap.add_argument("--mic", action="store_true", help="live microphone instead of a file")
    ap.add_argument("--realtime", action="store_true", help="replay the file at real time")
    ap.add_argument("--vad", choices=["silero", "energy"], help="override the VAD backend")
    ap.add_argument("--jsonl", help="write every Observation here as JSON lines")
    ap.add_argument("--call-id", default="cli")
    a = ap.parse_args(argv)
    if not a.file and not a.mic:
        ap.error("give a FILE or --mic")

    cfg = load_config(**({"vad": {"backend": a.vad}} if a.vad else {}))
    fe = FrontEnd(a.call_id, cfg)
    stream = run_mic(a.call_id, cfg, frontend=fe) if a.mic else run_file(
        a.file, a.call_id, realtime=a.realtime, cfg=cfg, frontend=fe
    )
    out = open(a.jsonl, "w") if a.jsonl else None
    try:
        for o in stream:
            g = {k: (None if v is None else round(v, 2)) for k, v in o.gauges.items()}
            z = {k: (None if v is None else round(v, 1)) for k, v in o.gauge_z.items()}
            print(
                f"t={o.t:5.1f} speech={int(o.is_speech)} sil={o.silence_run_s:4.1f} "
                f"rel={o.audio_reliability:.2f} ready={int(o.baseline_ready)} "
                f"frozen={int(o.baseline_frozen)} {fe.last_stage_ms['total']:.0f}ms {g} z={z}"
            )
            if out:
                out.write(o.model_dump_json() + "\n")
    except KeyboardInterrupt:
        pass
    finally:
        if out:
            out.close()
    print(json.dumps({"latency": fe.latency_summary()}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
