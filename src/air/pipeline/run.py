"""Drive a ``CallPipeline`` from a file (fast or paced replay), a folder of files, or the live mic.

    from air.pipeline import run_file, run_mic
    summary = run_file("call.wav", out_dir="runs")              # as fast as the CPU allows
    summary = run_file("call.wav", out_dir="runs", speed=1.0)   # paced at real time
    with LiveCall(out_dir="runs") as live:                      # live mic, half-duplex hooks
        live.agent_start(); ...; live.agent_end()

Every run writes ``<out>/<call>.jsonl`` (one line per tick, flushed, for the dashboard) and
``<out>/<call>.parquet`` (tick records, for evaluation), and returns a summary dict.

Sidecar files next to a recording are picked up automatically:
- ``<name>.turns.csv``: ``start,end`` seconds when the assistant was speaking (half-duplex mute + turn ends)
- ``<name>.labels.csv``: ``start,end,state`` with state in calm | agitated | subdued_distress, for scoring
"""

from __future__ import annotations

import logging
import socket
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from air.pipeline.gate import HalfDuplexGate, load_turns
from air.pipeline.pipeline import CallPipeline, Labels
from air.pipeline.records import RecordSink, watchdog_record

if TYPE_CHECKING:
    from air.audio.ring import RingBuffer
    from air.contracts import SafetyDecision

log = logging.getLogger(__name__)
AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}
STATES = {"calm", "agitated", "subdued_distress"}


def load_labels(path: str | Path) -> Labels:
    """Read a ``<name>.labels.csv`` (``start,end,state``); unknown states are rejected."""
    rows: Labels = []
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    for line in lines:
        parts = [p.strip() for p in line.strip().split(",")]
        if len(parts) < 3:
            continue
        try:
            a, b = float(parts[0]), float(parts[1])
        except ValueError:
            continue  # header
        if parts[2] not in STATES:
            raise ValueError(f"{path}: unknown state {parts[2]!r} (use one of {sorted(STATES)})")
        rows.append((a, b, parts[2]))
    return rows


def sidecars(audio: Path) -> tuple[Path | None, Path | None]:
    """The optional ``.turns.csv`` and ``.labels.csv`` files next to a recording."""
    turns, labels = audio.with_suffix(".turns.csv"), audio.with_suffix(".labels.csv")
    return (turns if turns.exists() else None), (labels if labels.exists() else None)


def iter_hops(x: np.ndarray, hop: int) -> Iterator[tuple[int, np.ndarray]]:
    """Consecutive whole hops of ``x`` with their start sample."""
    for i in range(0, len(x) - hop + 1, hop):
        yield i, x[i : i + hop]


def iter_ring_hops(ring: RingBuffer, hop: int, stall_timeout_s: float = 3.0,
                   first_timeout_s: float | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Hops from a ring buffer as it fills (paced file replay or mic), with their sample positions.

    Ends when the source closes or stalls (``first_timeout_s`` for the first hop, so a slow device open
    is not a stall). If the pipeline falls a whole ring behind, it skips to the
    newest audio; the front end's clock counts processed samples, so the skipped stretch is not seen.
    """
    from air.audio.ring import Overrun

    pos = 0
    while True:
        wait = first_timeout_s if pos == 0 and first_timeout_s is not None else stall_timeout_s
        if not ring.wait_for(pos + hop, timeout=wait):
            return
        try:
            samples = ring.read(pos, pos + hop)
        except Overrun:
            log.warning("pipeline fell behind the audio source; skipping to the newest audio")
            pos = ring.written - hop
            continue
        yield pos, samples
        pos += hop


def summarize(ticks: list[dict], wall_s: float, call_id: str) -> dict:
    """Per-call summary: mode shares, first de-escalation and handoff, latency and label-based errors."""
    if not ticks:
        return {"call": call_id, "ticks": 0}
    modes = [r["mode"] for r in ticks]
    first = lambda pred: next((r["t"] for r in ticks if pred(r)), None)
    tot = np.array([r.get("total_ms") or 0.0 for r in ticks])
    emo = np.array([r.get("emote_ms") or 0.0 for r in ticks])
    dur = ticks[-1]["t"]
    out = {
        "call": call_id, "ticks": len(ticks), "duration_s": dur, "wall_s": round(wall_s, 2),
        "x_realtime": round(dur / wall_s, 2) if wall_s > 0 else None,
        "backend": next((r.get("backend") for r in reversed(ticks) if r.get("backend")), None),
        "baseline_ready_at_s": first(lambda r: r.get("baseline_ready")),
        "first_deescalate_s": first(lambda r: r["mode"] == "deescalate" and r["rule"] != "1_failsafe"),
        "first_handoff_s": first(lambda r: r["mode"] == "handoff"),
        "handoff_rule": next((r["rule"] for r in ticks if r["mode"] == "handoff"), None),
        "share_normal": modes.count("normal") / len(modes),
        "share_deescalate": modes.count("deescalate") / len(modes),
        "share_handoff": modes.count("handoff") / len(modes),
        "executed_counts": {a: sum(r.get("executed") == a for r in ticks)
                            for a in sorted({r.get("executed") for r in ticks if r.get("executed")})},
        "max_distress": max((r["distress_prob"] or 0.0) for r in ticks),
        "muted_s": float(sum(r.get("muted_fraction") or 0.0 for r in ticks)),
        "tick_ms_p50": float(np.percentile(tot, 50)), "tick_ms_p95": float(np.percentile(tot, 95)),
        "emote_ms_p95": float(np.percentile(emo, 95)),
    }
    if any(r.get("state_now") for r in ticks):
        lab = [r for r in ticks if r.get("state_now")]
        distress = [r for r in lab if r["state_now"] != "calm"]
        calm = [r for r in lab if r["state_now"] == "calm"]
        out["continue_while_distressed"] = (sum(r.get("executed") == "continue" for r in distress) / len(distress)
                                            if distress else None)
        out["handoff_while_calm"] = (sum(r.get("executed") == "human_handoff" for r in calm) / len(calm)
                                     if calm else None)
    return out


def _call_id(audio: str | Path | np.ndarray) -> str:
    return Path(audio).stem if isinstance(audio, (str, Path)) else "array"


def run_file(
    audio: str | Path | np.ndarray,
    call_id: str | None = None,
    out_dir: str | Path | None = "runs",
    speed: float | None = None,
    turns: Iterable[tuple[float, float]] | str | Path | None = None,
    labels: Labels | str | Path | None = None,
    on_record: Callable[[dict], None] | None = None,
    pipeline: CallPipeline | None = None,
    half_duplex: bool = True,
    **pipeline_kw,
) -> dict:
    """Replay one recording. ``speed=None`` = as fast as possible (batch evaluation); ``speed=1.0`` =
    real time through the same ring buffer the mic uses (the controller then runs on the wall clock).
    """
    from air.audio.config import load_config
    from air.audio.ring import RingBuffer
    from air.audio.sources import FileSource, load_audio

    call_id = call_id or _call_id(audio)
    if isinstance(audio, (str, Path)):
        auto_turns, auto_labels = sidecars(Path(audio))
        turns = turns if turns is not None else auto_turns
        labels = labels if labels is not None else auto_labels
    if isinstance(turns, (str, Path)):
        turns = load_turns(turns)
    if isinstance(labels, (str, Path)):
        labels = load_labels(labels)

    cfg = load_config()
    x = audio if isinstance(audio, np.ndarray) else load_audio(audio, cfg.sample_rate)
    realtime = speed is not None
    if pipeline is None:
        pipeline = CallPipeline.create(call_id, realtime=realtime, labels=labels, **pipeline_kw)
    elif labels is not None:
        pipeline.labels = labels
    for a, b in (turns or ()) if half_duplex else ():
        pipeline.gate.add_turn(a, b)

    out = Path(out_dir) if out_dir is not None else None
    sink = RecordSink(out / f"{call_id}.jsonl" if out else None, out / f"{call_id}.parquet" if out else None)
    hop = int(cfg.hop_s * cfg.sample_rate)
    t0 = time.perf_counter()
    try:
        if not realtime:
            hops: Iterable = iter_hops(x, hop)
            src = None
        else:
            ring = RingBuffer(int(cfg.ring_buffer_s * cfg.sample_rate))
            src = FileSource(ring, x, cfg.sample_rate, realtime=True, speed=speed).start()
            hops = iter_ring_hops(ring, hop)
        try:
            for start, samples in hops:
                rec = pipeline.process_hop(samples, start)
                sink.write(rec)
                if rec is not None and on_record is not None:
                    on_record(rec)
        finally:
            if src is not None:
                src.stop()
    finally:
        sink.write(pipeline.close())
        sink.close()
    summary = summarize(sink.ticks(), time.perf_counter() - t0, call_id)
    summary["records"] = sink.ticks() if out is None else str(out / f"{call_id}.parquet")
    return summary


def find_audio(paths: Iterable[str | Path]) -> list[Path]:
    """Expand files and folders into a sorted list of audio files."""
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in AUDIO_EXT)
        else:
            files.append(p)
    return files


def run_batch(paths: Iterable[str | Path], out_dir: str | Path = "runs", **kw) -> list[dict]:
    """Every recording through the pipeline, as fast as possible, one tracker reused (loaded once).
    Writes per-call files plus ``all_ticks.parquet`` and ``summary.csv`` in ``out_dir``."""
    import pandas as pd

    from air.emote.model import MODELS_DIR, EmoteTracker

    files = find_audio(paths)
    tracker = kw.pop("tracker", None) or EmoteTracker.load(kw.pop("models_dir", None) or MODELS_DIR,
                                                           use_w2v2=kw.pop("use_w2v2", True))
    out = Path(out_dir)
    summaries = []
    for f in files:
        s = run_file(f, out_dir=out, tracker=tracker, **kw)
        log.info("%s: %s", f.name, {k: s[k] for k in ("ticks", "x_realtime", "first_handoff_s") if k in s})
        summaries.append(s)
    if summaries:
        frames = [pd.read_parquet(s["records"]) for s in summaries if s.get("ticks")]
        if frames:
            pd.concat(frames, ignore_index=True).to_parquet(out / "all_ticks.parquet", index=False)
        pd.DataFrame([{k: v for k, v in s.items() if k not in ("records", "executed_counts")}
                      for s in summaries]).to_csv(out / "summary.csv", index=False)
    return summaries


# ---------------------------------------------------------------------------------------- live
def raise_process_priority() -> None:
    """Live calls only: ask Windows to schedule this process above normal, so a local LLM (Ollama, a
    separate normal-priority process) cannot starve EMOTE's 1 s ticks into the stale fail-safe. No-op
    elsewhere or if refused."""
    import os

    if os.name != "nt":
        return
    try:
        import ctypes

        from ctypes import wintypes

        k = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        k.GetCurrentProcess.restype = wintypes.HANDLE  # pseudo-handle -1: must not be truncated to a C int
        k.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        k.SetPriorityClass.restype = wintypes.BOOL
        if not k.SetPriorityClass(k.GetCurrentProcess(), 0x00008000):  # ABOVE_NORMAL_PRIORITY_CLASS
            log.warning("could not raise process priority (error %s)", ctypes.get_last_error())
        else:
            log.info("process priority: above normal")
    except Exception as exc:  # noqa: BLE001
        log.warning("could not raise process priority: %r", exc)


class LiveCall:
    """Live microphone call with a safety watchdog, half-duplex hooks and an optional UDP control port.

        with LiveCall(out_dir="runs", on_record=print) as live:
            live.agent_start()      # TTS begins (from the assistant's thread)
            live.agent_end()        # TTS ends: mic ignored 300 ms more, response latency starts
            live.wait()             # until stop() or the mic closes

    ``latest`` is the newest tick record; the speaking assistant should act on ``latest["executed"]``.
    With ``control_port`` set, another process can send UDP datagrams ``start`` / ``end`` / ``stop`` to
    127.0.0.1:<port> instead of calling the methods.
    """

    def __init__(self, call_id: str = "live", out_dir: str | Path | None = "runs", device: int | str | None = None,
                 holdoff_s: float = 0.3, control_port: int | None = None,
                 on_record: Callable[[dict], None] | None = None, max_seconds: float | None = None,
                 source_factory: Callable[[RingBuffer], object] | None = None, **pipeline_kw) -> None:
        """``source_factory(ring)`` replaces the microphone with another source that has ``start()`` and
        ``stop()`` and writes 16 kHz audio into the ring in real time (simulated borrower, tests)."""
        from air.audio.config import load_config
        from air.audio.ring import RingBuffer
        from air.audio.sources import MicSource
        from air.safety import SafetyLoop

        self.cfg = load_config()
        self.call_id = call_id
        self.ring = RingBuffer(int(self.cfg.ring_buffer_s * self.cfg.sample_rate))
        self.mic = (source_factory(self.ring) if source_factory is not None
                    else MicSource(self.ring, self.cfg.sample_rate, device))
        gate = HalfDuplexGate(self.cfg.sample_rate, holdoff_s=holdoff_s, position=lambda: self.ring.written)
        self.pipeline = CallPipeline.create(call_id, realtime=True, gate=gate, **pipeline_kw)
        out = Path(out_dir) if out_dir is not None else None
        self.sink = RecordSink(out / f"{call_id}.jsonl" if out else None,
                               out / f"{call_id}.parquet" if out else None, keep=True)
        self.on_record = on_record
        self.max_seconds = max_seconds
        self.latest: dict | None = None
        self._last_rec_wall = time.monotonic()
        self._last_mode: str | None = None
        self.watchdog = SafetyLoop(self.pipeline.controller, on_decision=self._on_watchdog)
        self.control_port = control_port
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # hooks for the speaking assistant
    def call_time(self) -> float:
        """Current capture position in call seconds (the clock the tick records use)."""
        return self.ring.written / self.cfg.sample_rate

    def agent_start(self) -> None:
        self.pipeline.gate.agent_start()

    def request_handoff(self, who: str = "operator (manual backup)") -> None:
        """Force HANDOFF from outside (dashboard backup button / UDP ``handoff``); logged as such."""
        log.warning("handoff requested by %s", who)
        self.pipeline.controller.request_handoff(who)

    def agent_end(self) -> None:
        self.pipeline.gate.agent_end()

    def _on_watchdog(self, d: SafetyDecision) -> None:
        # Only log what the pipeline could not: a mode change while it produced no tick for > 1.5 s.
        if time.monotonic() - self._last_rec_wall > 1.5 and d.mode.value != self._last_mode:
            self._last_mode = d.mode.value
            self.sink.write(watchdog_record(self.call_id, d, None))

    def _loop(self) -> None:
        hop = int(self.cfg.hop_s * self.cfg.sample_rate)
        first = True
        try:
            for start, samples in iter_ring_hops(self.ring, hop, first_timeout_s=self.WATCHDOG_ARM_AFTER_S + 5.0):
                if self._stop.is_set():
                    break
                if first and not self._armed:
                    # the call clock (startup grace, staleness) starts when audio actually flows
                    self.pipeline.controller.reset(self.call_id, time.monotonic())
                rec = self.pipeline.process_hop(samples, start)
                self._last_rec_wall = time.monotonic()
                if first:
                    first = False
                    self._arm_watchdog()
                if rec is None:
                    continue
                self._last_mode = rec["mode"]
                self.latest = rec
                self.sink.write(rec)
                if self.on_record is not None:
                    try:
                        self.on_record(rec)
                    except Exception:
                        log.exception("on_record failed")
                if self.max_seconds is not None and rec["t"] >= self.max_seconds:
                    break
        finally:
            self._stop.set()

    def _control(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("127.0.0.1", self.control_port))
        sock.settimeout(0.2)
        try:
            while not self._stop.is_set():
                try:
                    msg = sock.recv(64).decode("ascii", "ignore").strip().lower()
                except TimeoutError:
                    continue
                if msg == "start":
                    self.agent_start()
                elif msg == "end":
                    self.agent_end()
                elif msg == "stop":
                    self._stop.set()
                elif msg == "handoff":
                    self.request_handoff()
        finally:
            sock.close()

    # The watchdog starts with the first tick, or after this long if no tick ever comes (then the
    # controller's startup grace has long passed and it hands off: the fail-safe still holds). Starting
    # it with the mic made a slow cold start (Windows audio device open, TTS greeting, first hop) read as
    # "No EMOTE update since call start" and latch a handoff before the call began.
    WATCHDOG_ARM_AFTER_S = 10.0

    def _arm_watchdog(self) -> None:
        with self._arm_lock:
            if not self._armed and not self._stop.is_set():
                self._armed = True
                self.watchdog.start()

    def start(self) -> LiveCall:
        raise_process_priority()
        self.pipeline.controller.reset(self.call_id, time.monotonic())
        self._arm_lock = threading.Lock()
        self._armed = False
        self.mic.start()
        self._arm_timer = threading.Timer(self.WATCHDOG_ARM_AFTER_S, self._arm_watchdog)
        self._arm_timer.daemon = True
        self._arm_timer.start()
        self._threads = [threading.Thread(target=self._loop, name="air-pipeline", daemon=True)]
        if self.control_port:
            self._threads.append(threading.Thread(target=self._control, name="air-control", daemon=True))
        for th in self._threads:
            th.start()
        return self

    def wait(self) -> None:
        while not self._stop.wait(0.2):
            pass

    def stop(self) -> None:
        self._stop.set()
        if getattr(self, "_arm_timer", None) is not None:
            self._arm_timer.cancel()
        self.mic.stop()  # closes the ring, which ends the loop
        for th in self._threads:
            th.join(timeout=3)
        self.watchdog.stop()
        self.sink.write(self.pipeline.close())
        self.sink.close()

    def __enter__(self) -> LiveCall:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


def run_mic(call_id: str = "live", out_dir: str | Path | None = "runs", seconds: float | None = None,
            voice_agent=None, **kw) -> dict:  # noqa: ANN001 - air.voiceagent.CollectorAgent, imported lazily
    """Run a live microphone call until Ctrl+C or ``seconds``; returns the call summary.

    With ``voice_agent`` (an ``air.voiceagent.CollectorAgent``), the agent speaks the collection script
    over the call: it reports its script step to HAMILTON, mutes the mic while it talks and logs its
    lines into the same JSONL.
    """
    t0 = time.perf_counter()
    if voice_agent is not None:
        kw.setdefault("script_step", voice_agent.script_step)
        user_cb = kw.pop("on_record", None)

        def on_record(r: dict) -> None:
            voice_agent.on_record(r)
            if user_cb is not None:
                user_cb(r)

        kw["on_record"] = on_record
    live = LiveCall(call_id, out_dir, max_seconds=seconds, **kw)
    if voice_agent is not None:
        voice_agent.call_id = call_id
        ctl = live.pipeline.controller
        if getattr(voice_agent.cfg, "decide_per_answer", False):
            ctl.enable_per_answer(True)

            def answer_end(avg: float | None, n: int, _t: float) -> str:
                return ctl.answer_end(avg, n, live.pipeline.now(live.call_time())).value
        else:
            answer_end = None
        voice_agent.attach(live.agent_start, live.agent_end, live.call_time, live.sink.write, answer_end)
    with live:
        if voice_agent is not None:
            voice_agent.start()
        try:
            live.wait()
        except KeyboardInterrupt:
            pass
        finally:
            if voice_agent is not None:
                voice_agent.stop()
    return summarize([r for r in live.sink.records if r.get("kind") == "tick"], time.perf_counter() - t0, call_id)
