"""Benchmark HAMILTON's Qwen3 agents on this machine: one canned call, real local model, real timings.

    python -m air.hamilton.agentbench                      # model from config/hamilton.yaml
    python -m air.hamilton.agentbench --model qwen3:4b-instruct-2507-q4_K_M --runs 3
    python -m air.hamilton.agentbench --load 4             # with 4 busy threads, as EMOTE would add

For each run it prints the agent's tool calls, its proposal, the validator's verdict on that proposal
and the wall time per LLM round, then the handoff brief. The scenario is canned (rising distress in the
payment discussion, MOCK account); it measures latency and output shape, not decision quality.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import statistics
import time

from air.contracts import MODE_MASKS, Action, Mode
from air.hamilton.agentic import AgentTrace, HamiltonAgent, HandoffBriefer, validate_proposal
from air.hamilton.config import load_config
from air.hamilton.llm import OllamaBackend
from air.hamilton.tools import AgentSnapshot, HistoryPoint


def scenario(kind: str) -> AgentSnapshot:
    """Canned snapshots: 'rising' (de-escalate, slowing down already tried) and 'payment' (calm, normal)."""
    if kind == "payment":
        hist = tuple(HistoryPoint(float(t), 0.15 + 0.03 * ((t * 7) % 5) / 5, "calm", 0.75) for t in range(0, 70))
        return AgentSnapshot(t=70.0, mode="normal", rule="5_normal", reason="no risk indicators",
                             allowed=tuple(sorted(a.value for a in MODE_MASKS[Mode.NORMAL].allowed)),
                             ranker_action="continue", executed="continue", script_step="payment_discussion",
                             state="calm", distress=0.2, confidence=0.75, arousal=0.0, valence=0.1,
                             top_deviations=(("pitch", 0.4),), forecast=(0.2, 0.22, 0.25), history=hist,
                             actions_tried=((1.0, "continue"),), trigger="script_step")
    hist = tuple(HistoryPoint(float(t), min(0.85, 0.1 + 0.011 * t), "calm" if t < 35 else "agitated", 0.75)
                 for t in range(0, 61))
    return AgentSnapshot(t=60.0, mode="deescalate", rule="4_rising_risk", reason="distress forecast rising",
                         allowed=tuple(sorted(a.value for a in MODE_MASKS[Mode.DEESCALATE].allowed)),
                         ranker_action="slow_down_empathise", executed="slow_down_empathise",
                         script_step="payment_discussion", state="agitated", distress=0.6, confidence=0.75,
                         arousal=0.5, valence=-0.4, top_deviations=(("pitch", 2.1), ("loudness", 1.4)),
                         forecast=(0.64, 0.7, 0.72), history=hist,
                         actions_tried=((1.0, "continue"), (45.0, "slow_down_empathise")), trigger="mode_change")


def _burn(stop: mp.Event) -> None:  # type: ignore[valid-type]
    x = 0.0
    while not stop.is_set():  # type: ignore[attr-defined]
        for i in range(100_000):
            x += i * 1e-9


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(prog="python -m air.hamilton.agentbench")
    ap.add_argument("--model", default=None)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--load", type=int, default=0, help="busy CPU processes to run alongside (simulates EMOTE)")
    ap.add_argument("--threads", type=int, default=None, help="Ollama num_thread (default from config)")
    a = ap.parse_args(argv)
    cfg = load_config()
    ecfg, acfg = cfg.explanation, cfg.agent
    model = a.model or ecfg.model
    backend = OllamaBackend(model, ecfg.base_url, ecfg.max_tokens, ecfg.temperature,
                            a.threads if a.threads is not None else ecfg.num_thread)
    stop = mp.Event()
    burners = [mp.Process(target=_burn, args=(stop,), daemon=True) for _ in range(a.load)]
    for p in burners:
        p.start()
    try:
        t0 = time.perf_counter()
        backend.warm(*HamiltonAgent.prefix())
        print(f"model {model} loaded and prompt cache warmed in {time.perf_counter() - t0:.1f} s"
              f" (num_thread={backend.num_thread}, extra load={a.load})")
        agent_s, brief_s, accepted = [], [], 0
        for run in range(a.runs):
            for kind in ("rising", "payment"):
                snap = scenario(kind)
                tr = AgentTrace()
                agent = HamiltonAgent(acfg, backend, tr, tuple(ecfg.banned_phrases))
                t0 = time.perf_counter()
                agent.request(snap)
                agent.wait_idle(acfg.timeout_s + 10)
                dt = time.perf_counter() - t0
                print(f"\n--- run {run + 1} [{kind}] agent: {agent.status.status} in {dt:.1f} s")
                for e in tr.drain():
                    if e.kind in ("llm", "tool_call", "proposal", "error"):
                        print(f"  {e.src} -> {e.dst}: {e.text[:260]}")
                p = agent.latest
                if p is not None and agent.status.status == "proposed":
                    agent_s.append(dt)
                    ok, why = validate_proposal(p, mode=snap.mode, allowed=MODE_MASKS[Mode(snap.mode)].allowed,
                                                ranker=Action(snap.ranker_action), confidence=snap.confidence,
                                                now=snap.t + dt, cfg=acfg)
                    accepted += ok
                    print(f"  validator: {'ACCEPT' if ok else 'REJECT'} ({why})")
            br = HandoffBriefer(acfg, backend, AgentTrace(), tuple(ecfg.banned_phrases))
            t0 = time.perf_counter()
            br.request(scenario("rising"))
            br.wait_idle(acfg.brief_timeout_s + 10)
            dt = time.perf_counter() - t0
            if br.latest is not None and br.latest.source == "llm":
                brief_s.append(dt)
            print(f"\n--- run {run + 1} handoff brief: {br.latest.status if br.latest else '?'} in {dt:.1f} s")
            print("  " + (br.latest.text().replace("\n", "\n  ") if br.latest else ""))
        print("\nSUMMARY")
        print(f"  agent decisions: {len(agent_s)}/{2 * a.runs} finished, {accepted} accepted by the validator, "
              f"median {statistics.median(agent_s):.1f} s"
              if agent_s else "  agent decisions: none succeeded")
        print(f"  briefs: {len(brief_s)}/{a.runs} ok, median {statistics.median(brief_s):.1f} s"
              if brief_s else "  briefs: none written by the LLM")
    finally:
        stop.set()
        for p in burners:
            p.join(timeout=2)


if __name__ == "__main__":
    main()
