"""Live dashboard plumbing: command line, JSONL tailing, mic level report (no audio device needed)."""

import json

import numpy as np

from air.dashboard.live_proc import LiveRun, pipeline_cmd
from air.dashboard.miccheck import level_report, verdict


def test_pipeline_cmd_mic_and_replay():
    mic = pipeline_cmd(call_id="c", out_dir="runs", mic=True, device=3, control_port=7788, python="py")
    assert mic[:4] == ["py", "-m", "air.pipeline", "--mic"]
    assert mic[mic.index("--device") + 1] == "3" and mic[mic.index("--control-port") + 1] == "7788"
    rep = pipeline_cmd(call_id="c", out_dir="runs", mic=False, wav="a.wav", egemaps_only=True, python="py")
    assert "a.wav" in rep and rep[rep.index("--speed") + 1] == "1" and "--egemaps-only" in rep
    assert "--mic" not in rep and "--llm" not in rep
    llm = pipeline_cmd(call_id="c", out_dir="runs", mic=False, wav="a.wav", python="py", llm=True, llm_model="qwen3:1.7b")
    assert "--llm" in llm and llm[llm.index("--llm-model") + 1] == "qwen3:1.7b"


def test_poll_reads_only_complete_lines(tmp_path):
    run = LiveRun("c", tmp_path, ["x"])
    assert run.poll() == []
    with open(run.jsonl, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": "tick", "t": 1.0}) + "\n" + '{"kind": "ti')
    assert [r["t"] for r in run.poll()] == [1.0]
    with open(run.jsonl, "a", encoding="utf-8") as fh:
        fh.write('ck", "t": 2.0}\n' + json.dumps({"kind": "watchdog", "t": None}) + "\n")
    new = run.poll()
    assert [r["kind"] for r in new] == ["tick", "watchdog"]
    assert [r["t"] for r in run.ticks()] == [1.0, 2.0]


def test_level_report_flags_quiet_and_clipping():
    sr = 16_000
    t = np.arange(3 * sr) / sr
    speechy = (0.3 * np.sin(2 * np.pi * 200 * t) * (np.sin(2 * np.pi * 0.7 * t) > 0)).astype(np.float32)
    ok = level_report(speechy)
    assert -12 < ok["peak_dbfs"] < -9 and ok["clipped_pct"] == 0
    assert verdict(ok, 0.6)[0].startswith("OK")
    assert any("QUIET" in m for m in verdict(level_report(speechy * 0.005), 0.6))
    assert any("CLIPPING" in m for m in verdict(level_report(np.clip(speechy * 10, -1, 1)), 0.6))
