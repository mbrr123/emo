"""HAMILTON with the Qwen3 agent vs ranker-only, on identical EMOTE output.

Replays EMOTE's recorded ticks (``air.forecast.collect``) through the safety controller and HAMILTON
twice: once ranker-only, once with the tool-using LLM agent on (real local model via Ollama). The agent
works on the wall clock, so the LLM replay is paced: one call second every ``--tick-s`` wall seconds.
``--tick-s 1`` is real time on this machine; a smaller value makes the LLM look slower in call seconds
(e.g. 0.6 makes a 14 s cloud reply cost ~23 call seconds, as on the demo laptop). ``--load N`` adds N busy
processes to stand in for EMOTE's CPU use, since EMOTE itself is not re-run here.

Both rows use the same EmoteStates, so any difference in decision quality is the agent's.

    python -m air.evaluation.agents_eval --ticks data/interim/forecast/test.parquet --tick-s 0.6 --load 2
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from air.contracts import EmoteState
from air.evaluation.decisions import DISTRESS, metrics, script_step
from air.hamilton import Hamilton
from air.hamilton import load_config as load_hamilton
from air.safety import SafetyController
from air.safety import load_config as load_safety

CARE = {"continue": 0, "offer_restructuring": 1, "slow_down_empathise": 2, "human_handoff": 3}


def _burn(stop) -> None:  # noqa: ANN001
    x = 0.0
    while not stop.is_set():
        for i in range(100_000):
            x += i * 1e-9


def replay_call(g: pd.DataFrame, llm: bool, tick_s: float, model: str | None,
                threads: int | None = None) -> list[dict]:
    """One call through controller + HAMILTON. With ``llm`` the loop is paced on the wall clock."""
    hcfg, scfg = load_hamilton(), load_safety()
    upd = {k: v for k, v in (("model", model), ("num_thread", threads)) if v is not None}
    if upd:
        hcfg = hcfg.model_copy(update={"explanation": hcfg.explanation.model_copy(update=upd)})
    call = str(g.call.iloc[0])
    ctl = SafetyController(scfg, call_id=call, now=0.0)
    ham = Hamilton(hcfg, use_configured_backend=llm)
    rows: list[dict] = []
    t0 = time.monotonic()
    first_t = float(g.t.iloc[0])
    try:
        for seq, r in enumerate(g.itertuples()):
            t = float(r.t)
            if llm:  # wait until this call second is due on the paced wall clock
                due = t0 + (t - first_t) * tick_s
                time.sleep(max(0.0, due - time.monotonic()))
            s = EmoteState.model_validate_json(r.emote_state).model_copy(update={"call_id": call})
            ctl.observe(s, t)
            d = ctl.tick(t)
            out = ham.step(d, s, script_step(t))
            p = out.agent_proposal
            rows.append({
                "call": call, "speaker": getattr(r, "speaker", call), "t": t, "true": r.state_now,
                "mode": d.mode.value, "proposed": None if out.proposed is None else out.proposed.value,
                "executed": out.executed.value, "distress_prob": s.distress_prob, "confidence": s.confidence,
                "source": out.proposal_source,
                "agent_status": None if out.agent_status is None else out.agent_status.status,
                "agent_latency_ms": None if out.agent_status is None else out.agent_status.latency_ms,
                "agent_action": None if p is None else p.action.value,
                "agent_req_t": None if p is None else p.requested_t,
                "agent_verdict": out.agent_verdict,
                "brief": out.brief is not None,
            })
    finally:
        ham.close(1.0)
    return rows


def agent_stats(r: pd.DataFrame, ranker: pd.DataFrame) -> dict:
    """Agreement with the ranker, validator verdicts per proposal, and agent latency."""
    m = r.merge(ranker[["call", "t", "executed"]], on=["call", "t"], suffixes=("", "_ranker"))
    agree = float((m.executed == m.executed_ranker).mean())
    diff = m[m.executed != m.executed_ranker]
    more = int(sum(CARE[a] > CARE[b] for a, b in zip(diff.executed, diff.executed_ranker, strict=True)))
    # one verdict per proposal: the first one it got
    props = r.dropna(subset=["agent_req_t"]).drop_duplicates(["call", "agent_req_t"])
    verdicts = Counter(str(v).split(" (")[0].split(":")[0] for v in props.agent_verdict)
    # proposals that were ever accepted on some tick
    ever_ok = r[r.source == "agent"].drop_duplicates(["call", "agent_req_t"])
    lat = r.dropna(subset=["agent_latency_ms"]).drop_duplicates(["call", "agent_req_t", "agent_latency_ms"])
    lat_ok = lat[lat.agent_status.isin(["proposed", "rejected"])].agent_latency_ms / 1000.0
    status = Counter(r.drop_duplicates(["call", "agent_status", "agent_latency_ms"]).agent_status.dropna())
    dist = r.true.isin(DISTRESS)
    return {
        "ticks": len(r), "agree_with_ranker": agree,
        "ticks_agent_in_control": float((r.source == "agent").mean()),
        "ticks_differ": len(diff), "ticks_differ_more_careful": more, "ticks_differ_less_careful": len(diff) - more,
        "proposals": len(props), "proposals_ever_accepted": len(ever_ok),
        "first_verdicts": dict(verdicts), "status_counts": dict(status),
        "agent_latency_s_median": float(lat_ok.median()) if len(lat_ok) else None,
        "agent_latency_s_p90": float(lat_ok.quantile(0.9)) if len(lat_ok) else None,
        "agent_latency_n": int(len(lat_ok)),
        "offer_while_distressed_ticks": int(((r.executed == "offer_restructuring") & dist).sum()),
        "calls_with_brief": int(r.groupby("call").brief.any().sum()),
    }


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=Path, default=Path("data/interim/forecast/test.parquet"))
    ap.add_argument("--calls", type=int, default=None, help="first N calls only")
    ap.add_argument("--tick-s", type=float, default=1.0, help="wall seconds per call second in the LLM replay")
    ap.add_argument("--load", type=int, default=0, help="busy processes alongside (stand-in for EMOTE)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--threads", type=int, default=None, help="Ollama num_thread (default from config)")
    ap.add_argument("--out", type=Path, default=Path("eval/agents_eval.json"))
    a = ap.parse_args(argv)
    ticks = pd.read_parquet(a.ticks)
    calls = list(dict.fromkeys(ticks.call))[: a.calls]
    ticks = ticks[ticks.call.isin(calls)]
    groups = [g.sort_values("t") for _, g in ticks.groupby("call", sort=False)]

    a.out.parent.mkdir(parents=True, exist_ok=True)
    ranker = pd.DataFrame([row for g in groups for row in replay_call(g, False, a.tick_s, a.model)])
    stop = mp.Event()
    burners = [mp.Process(target=_burn, args=(stop,), daemon=True) for _ in range(a.load)]
    for p in burners:
        p.start()
    rows: list[dict] = []
    t0 = time.monotonic()
    try:
        for i, g in enumerate(groups):
            rows += replay_call(g, True, a.tick_s, a.model, a.threads)
            print(f"[{i + 1}/{len(groups)}] {g.call.iloc[0]} done, {time.monotonic() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_parquet(a.out.with_suffix(".llm.parquet"))
    finally:
        stop.set()
    llm = pd.DataFrame(rows)
    ranker.to_parquet(a.out.with_suffix(".ranker.parquet"))
    rep = {"calls": len(groups), "tick_s": a.tick_s, "load": a.load, "threads": a.threads,
           "ranker_only": metrics(ranker), "llm_agent": metrics(llm), "agent": agent_stats(llm, ranker)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
