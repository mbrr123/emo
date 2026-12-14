"""Benchmark the whole live demo on the machine it will run on: ``python -m air.dashboard.stagebench``.

Prints the machine (CPU, cores, RAM, NVIDIA GPU, battery) and then times, on this machine:

1. EMOTE alone: the wav2vec2 encoder on 3 s of audio, the per-second cost of a speech tick.
2. HAMILTON's Qwen3 agent (one decision on a canned "rising distress" call) and its handoff brief,
   while EMOTE's encoder keeps running alongside, as it does live. Reports both the LLM time and the
   EMOTE tick cost under that contention.
3. The EMOTE supervisor's Qwen3 check (one review with tools), also alongside EMOTE.

Ends with a verdict per component and writes ``runs/stagebench_<machine>.json``. Steps 2-3 need Ollama
running with the model pulled (``ollama pull qwen3:1.7b``); without it they are skipped, not failed.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
TICK_OVERHEAD_MS = 60.0  # front end + heads + controller beyond the encoder, measured on the i5 laptop
GOOD_TICK_MS, MAX_TICK_MS = 650.0, 850.0


# ------------------------------------------------------------------------------------------- machine
def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def machine() -> dict:
    info: dict = {"host": platform.node(), "os": f"{platform.system()} {platform.release()} ({platform.version()})",
                  "python": sys.version.split()[0], "logical_cores": os.cpu_count()}
    cpu = ""
    if os.name == "nt":
        cpu = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])

        class MEM(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        m = MEM()
        m.dwLength = ctypes.sizeof(MEM)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            info["ram_gb"] = round(m.ullTotalPhys / 2**30, 1)
            info["ram_free_gb"] = round(m.ullAvailPhys / 2**30, 1)

        class PWR(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                        ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]

        p = PWR()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p)):
            info["on_charger"] = {0: False, 1: True}.get(p.ACLineStatus)
            info["battery_saver"] = bool(p.SystemStatusFlag)
    else:
        try:
            cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), "")
            kb = next(int(ln.split()[1]) for ln in open("/proc/meminfo") if ln.startswith("MemTotal"))
            info["ram_gb"] = round(kb / 2**20, 1)
        except (OSError, StopIteration):
            pass
    info["cpu"] = cpu or platform.processor()
    gpu = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]) if shutil.which("nvidia-smi") else ""
    info["nvidia_gpu"] = gpu or None
    return info


# --------------------------------------------------------------------------------------------- EMOTE
class EncoderTimer:
    def __init__(self) -> None:
        from air.emote.encoder import W2v2Encoder

        self.enc = W2v2Encoder()
        rng = np.random.default_rng(0)
        self.x = (0.05 * rng.standard_normal(3 * 16_000)).astype(np.float32)
        self.enc(self.x)  # warm

    def once(self) -> float:
        t0 = time.perf_counter()
        self.enc(self.x)
        return 1000 * (time.perf_counter() - t0)

    def while_running(self, th: threading.Thread) -> list[float]:
        """Time the encoder about once a second (as live ticks do) until ``th`` finishes."""
        out = []
        while th.is_alive():
            t0 = time.perf_counter()
            out.append(self.once())
            time.sleep(max(0.0, 1.0 - (time.perf_counter() - t0)))
        return out


def _stats(ms: list[float]) -> dict:
    if not ms:
        return {}
    return {"n": len(ms), "median_ms": round(statistics.median(ms)), "p95_ms": round(float(np.percentile(ms, 95)))}


# ----------------------------------------------------------------------------------------------- LLM
def ollama_status(base_url: str, model: str) -> tuple[bool, str]:
    import httpx

    try:
        tags = httpx.get(f"{base_url}/api/tags", timeout=5).json()
    except Exception as e:  # noqa: BLE001
        return False, f"Ollama not reachable at {base_url} ({type(e).__name__}). Install it and run 'ollama serve'."
    names = {m.get("name") for m in tags.get("models", [])}
    if model not in names and f"{model}:latest" not in names:
        return False, f"model {model} not pulled (have: {', '.join(sorted(n for n in names if n)) or 'none'}); run 'ollama pull {model}'"
    return True, "ok"


def llm_gpu_share(base_url: str, model: str) -> str:
    """How much of the loaded model Ollama put in GPU memory (from /api/ps)."""
    import httpx

    try:
        ps = httpx.get(f"{base_url}/api/ps", timeout=5).json().get("models", [])
    except Exception as e:  # noqa: BLE001
        return f"unknown ({type(e).__name__})"
    m = next((m for m in ps if m.get("name") in (model, f"{model}:latest")), None)
    if m is None or not m.get("size"):
        return "unknown (model not loaded)"
    share = (m.get("size_vram") or 0) / m["size"]
    return f"{100 * share:.0f}% (as Ollama reports it; the timing is the real test)"


def bench_agent(backend, timer: EncoderTimer) -> dict:
    from air.contracts import MODE_MASKS, Action, Mode
    from air.hamilton.agentbench import scenario
    from air.hamilton.agentic import AgentTrace, HamiltonAgent, HandoffBriefer, validate_proposal
    from air.hamilton.config import load_config

    cfg = load_config()
    acfg, banned = cfg.agent, tuple(cfg.explanation.banned_phrases)
    t0 = time.perf_counter()
    backend.warm(*HamiltonAgent.prefix())
    warm_s = time.perf_counter() - t0
    snap = scenario("rising")
    agent = HamiltonAgent(acfg, backend, AgentTrace(), banned)
    res: dict = {"warm_s": round(warm_s, 1)}

    def job() -> None:
        t = time.perf_counter()
        agent.request(snap)
        agent.wait_idle(acfg.timeout_s + 10)
        res["agent_s"] = round(time.perf_counter() - t, 1)
        res["agent_status"] = agent.status.status
        p = agent.latest
        if p is not None and agent.status.status == "proposed":
            ok, why = validate_proposal(p, mode=snap.mode, allowed=MODE_MASKS[Mode(snap.mode)].allowed,
                                        ranker=Action(snap.ranker_action), confidence=snap.confidence,
                                        now=snap.t + res["agent_s"], cfg=acfg)
            res["agent_validator"] = f"{'ACCEPT' if ok else 'REJECT'} ({why})"
        br = HandoffBriefer(acfg, backend, AgentTrace(), banned)
        t = time.perf_counter()
        br.request(snap)
        br.wait_idle(acfg.brief_timeout_s + 10)
        res["brief_s"] = round(time.perf_counter() - t, 1)
        res["brief_source"] = None if br.latest is None else br.latest.source

    th = threading.Thread(target=job, daemon=True)
    th.start()
    res["emote_alongside"] = _stats(timer.while_running(th))
    th.join()
    res["timeout_s"] = acfg.timeout_s
    return res


def supervisor_snapshot():
    from air.emote.supervisor import BaselineInfo, Snapshot, Tick

    ticks = tuple(Tick(t=float(t), is_speech=True, voiced=0.6, reliability=0.9, snr_db=22.0, baseline_ready=True,
                       baseline_frozen=False, freeze_reasons=(), state="calm", distress=0.35, p_state=0.3,
                       confidence=0.55, backend="w2v2", heads_distress=0.3,
                       w2v2_distress=0.75 if t > 40 else 0.3, w2v2_arousal=0.6 if t > 40 else 0.0,
                       w2v2_valence=-0.5 if t > 40 else 0.1, emote_ms=500.0) for t in range(1, 61))
    base = BaselineInfo(ready=True, n_ticks=40, voiced_s=25.0, ready_voiced_s=10.0,
                        committed_t=tuple(float(t) for t in range(1, 41)))
    return Snapshot(t=60.0, ticks=ticks, baseline=base, active={},
                    candidates={"mark_low_confidence": "wav2vec2 and the heads disagree for 20 s"})


def bench_supervisor(backend, timer: EncoderTimer) -> dict:
    from air.emote.supervisor import _LLMRunner, load_config

    cfg = load_config()
    runner = _LLMRunner(backend, cfg, lambda *a: None)
    res: dict = {"timeout_s": cfg.timeout_s}

    def job() -> None:
        t = time.perf_counter()
        runner.submit(supervisor_snapshot())
        runner.wait_idle(cfg.timeout_s + 10)
        res["check_s"] = round(time.perf_counter() - t, 1)
        p = runner.take()
        res["result"] = "no decision (timeout or error)" if p is None else f"{p.action}: {p.why}"[:160]
        res["failures"] = runner.failures

    th = threading.Thread(target=job, daemon=True)
    th.start()
    res["emote_alongside"] = _stats(timer.while_running(th))
    th.join()
    return res


# ---------------------------------------------------------------------------------------------- main
def verdicts(r: dict) -> list[str]:
    out = []
    alone = r["emote_alone"]["median_ms"] + TICK_OVERHEAD_MS
    out.append(f"EMOTE alone: ~{alone:.0f} ms per 1 s tick -> "
               + ("OK" if alone < GOOD_TICK_MS else "TIGHT, keep other apps closed" if alone < MAX_TICK_MS
                  else "TOO SLOW: tick 'Light model (eGeMAPS only)' in the dashboard"))
    ag = r.get("agent")
    if ag:
        busy = ag["emote_alongside"].get("p95_ms", 0) + TICK_OVERHEAD_MS
        out.append(f"EMOTE while Qwen3 runs: ~{busy:.0f} ms p95 per tick -> "
                   + ("OK" if busy < MAX_TICK_MS else "LAGS while the agents think: lower num_thread in "
                      "config/hamilton.yaml, or demo EMOTE with the Light model"))
        a = ag.get("agent_s")
        out.append(f"HAMILTON agent decision: {a} s ({ag.get('agent_status')}) -> "
                   + ("OK for the demo" if a is not None and a < 30 else "SLOW: the deterministic layer acts "
                      "meanwhile; say so on stage, or try a smaller model"))
        out.append(f"Handoff brief: {ag.get('brief_s')} s (source {ag.get('brief_source')})")
    if r.get("machine", {}).get("nvidia_gpu") and ag and (ag.get("agent_s") or 0) > 12:
        out.append("NVIDIA GPU present but the agent took over 12 s: Qwen3 is probably on the CPU. Update the "
                   "NVIDIA driver and Ollama (RTX 50-series needs recent versions), then re-run")
    sv = r.get("supervisor")
    if sv:
        out.append(f"EMOTE supervisor check: {sv.get('check_s')} s -> {sv.get('result')}")
    if r["machine"].get("on_charger") is False:
        out.append("ON BATTERY: plug the charger in, CPU speed drops on battery")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m air.dashboard.stagebench")
    ap.add_argument("--model", default=None, help="Ollama model (default: config/hamilton.yaml)")
    ap.add_argument("--no-llm", action="store_true", help="EMOTE only")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")

    r: dict = {"machine": machine(), "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    print("MACHINE")
    for k, v in r["machine"].items():
        print(f"  {k}: {v}")

    print("\nEMOTE alone (wav2vec2 on 3 s, 10 runs)...", flush=True)
    timer = EncoderTimer()
    r["emote_alone"] = _stats([timer.once() for _ in range(10)])
    print(f"  {r['emote_alone']}")

    if not a.no_llm:
        from air.hamilton.config import load_config as load_ham
        from air.hamilton.llm import OllamaBackend

        ecfg = load_ham().explanation
        model = a.model or ecfg.model
        r["llm_model"] = model
        ok, msg = ollama_status(ecfg.base_url, model)
        if not ok:
            print(f"\nQwen3 skipped: {msg}")
            r["llm_skipped"] = msg
        else:
            backend = OllamaBackend(model, ecfg.base_url, ecfg.max_tokens, ecfg.temperature, ecfg.num_thread)
            print(f"\nHAMILTON agent + handoff brief on {model} (num_thread={ecfg.num_thread}), EMOTE alongside...",
                  flush=True)
            r["agent"] = bench_agent(backend, timer)
            print(f"  {r['agent']}")
            r["llm_on_gpu"] = llm_gpu_share(ecfg.base_url, model)
            print(f"  model in GPU memory: {r['llm_on_gpu']}")
            print("\nEMOTE supervisor check, EMOTE alongside...", flush=True)
            r["supervisor"] = bench_supervisor(backend, timer)
            print(f"  {r['supervisor']}")

    print("\nVERDICT")
    for v in verdicts(r):
        print("  " + v)
    out = REPO / "runs" / f"stagebench_{r['machine']['host'] or 'machine'}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
