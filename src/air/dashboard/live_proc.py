"""Run the pipeline in a child process and tail its per-tick JSONL. Used by the live dashboard.

The dashboard never captures audio or loads models itself: it starts ``python -m air.pipeline`` (mic or
paced file replay) as a subprocess, reads ``<out>/<call>.jsonl`` as the runner appends to it (one line
per second, flushed), and stops the child with a UDP ``stop`` (mic, clean shutdown that also writes the
Parquet) or by terminating it (replay). Keeping the models in another process means a Streamlit rerun
or a browser refresh never restarts the call.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path


def free_udp_port() -> int:
    """A free localhost UDP port for the half-duplex control channel."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def pipeline_cmd(*, call_id: str, out_dir: str | Path, mic: bool = True, device: int | str | None = None,
                 wav: str | Path | None = None, egemaps_only: bool = False, control_port: int | None = None,
                 python: str | None = None, llm: bool = False, llm_model: str | None = None,
                 voice_agent: bool = False, sim_borrower: str | Path | None = None) -> list[str]:
    """Command line for the ``air.pipeline`` child process the screen starts."""
    cmd = [python or sys.executable, "-m", "air.pipeline"]
    if sim_borrower is not None:  # voice agent rehearsal: a recorded borrower answers instead of the mic
        cmd += ["--voice-agent", "--sim-borrower", str(sim_borrower)]
        if control_port:
            cmd += ["--control-port", str(control_port)]
    elif mic:
        cmd += ["--mic"]
        if device is not None and device != "":
            cmd += ["--device", str(device)]
        if control_port:
            cmd += ["--control-port", str(control_port)]
        if voice_agent:
            cmd += ["--voice-agent"]
    else:
        if wav is None:
            raise ValueError("replay needs a wav")
        cmd += [str(wav), "--speed", "1"]
    cmd += ["--call-id", call_id, "--out", str(out_dir), "--quiet"]
    if egemaps_only:
        cmd += ["--egemaps-only"]
    if llm:
        cmd += ["--llm"]
        if llm_model:
            cmd += ["--llm-model", llm_model]
    return cmd


@dataclass
class LiveRun:
    """A running pipeline child process and the JSONL file it writes."""
    call_id: str
    out_dir: Path
    cmd: list[str]
    control_port: int | None = None
    proc: subprocess.Popen | None = None
    started_wall: float = 0.0
    _offset: int = 0
    _partial: str = ""
    records: list[dict] = field(default_factory=list)

    @property
    def jsonl(self) -> Path:
        return self.out_dir / f"{self.call_id}.jsonl"

    @property
    def log_path(self) -> Path:
        return self.out_dir / f"{self.call_id}.log"

    @classmethod
    def start(cls, call_id: str, out_dir: str | Path, cwd: str | Path | None = None, **kw) -> LiveRun:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        port = free_udp_port() if kw.get("mic", True) or kw.get("sim_borrower") else None
        run = cls(call_id, out, pipeline_cmd(call_id=call_id, out_dir=out, control_port=port, **kw), port)
        if run.jsonl.exists():
            run.jsonl.unlink()
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        log = open(run.log_path, "w", encoding="utf-8")
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
        run.proc = subprocess.Popen(run.cmd, stdout=log, stderr=subprocess.STDOUT, cwd=cwd, env=env,
                                    creationflags=flags)
        log.close()  # the child keeps its own handle
        run.started_wall = time.time()
        return run

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def returncode(self) -> int | None:
        return None if self.proc is None else self.proc.poll()

    def poll(self, keep: int = 1800) -> list[dict]:
        """New complete JSONL lines since the last call (also appended to ``records``)."""
        if not self.jsonl.exists():
            return []
        with open(self.jsonl, "rb") as fh:
            fh.seek(self._offset)
            chunk = fh.read()
        if not chunk:
            return []
        self._offset += len(chunk)
        text = self._partial + chunk.decode("utf-8", "replace")
        lines = text.split("\n")
        self._partial = lines.pop()  # incomplete last line, if any
        new = []
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            try:
                new.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        self.records.extend(new)
        if len(self.records) > keep:
            del self.records[: len(self.records) - keep]
        return new

    def ticks(self) -> list[dict]:
        return [r for r in self.records if r.get("kind") == "tick"]

    def log_tail(self, n: int = 25) -> str:
        try:
            return "\n".join(self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    def send(self, msg: str) -> bool:
        """UDP control message to the running pipeline (start / end / stop / handoff)."""
        if not (self.alive and self.control_port):
            return False
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.sendto(msg.encode("ascii"), ("127.0.0.1", self.control_port))
            return True
        except OSError:
            return False

    def stop(self, timeout: float = 8.0) -> None:
        if not self.alive:
            return
        if self.control_port:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                    s.sendto(b"stop", ("127.0.0.1", self.control_port))
                self.proc.wait(timeout=timeout)
                return
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()


class RecordedRun:
    """A finished run read from its JSONL: same surface as LiveRun, nothing running.

    Lives here, not in live.py, because Streamlit re-executes live.py on every rerun, so a class defined
    there would be a new class each time and ``isinstance`` on the stored object would fail."""

    alive = False
    control_port = None
    returncode = 0

    def __init__(self, path: Path) -> None:
        self.jsonl = path
        self.started_wall = time.time()
        rows = []
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        self.records = rows

    def poll(self) -> list[dict]:
        return []

    def ticks(self) -> list[dict]:
        return [r for r in self.records if r.get("kind") == "tick"]

    def stop(self) -> None:
        pass
