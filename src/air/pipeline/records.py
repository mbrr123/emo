"""Per-tick records: one flat dict per second of call, for the dashboard, the audit log and evaluation.

Column names follow ``air.forecast.collect`` (``call``, ``t``, ``state_now``, ``pred``,
``distress_prob``, ``emote_state`` ...) so ``python -m air.evaluation.decisions --ticks run.parquet``
scores a runner output directly when the call has labels.

Groups of columns:

- identity: ``kind`` ("tick", or "watchdog" for a live-mode decision made while the pipeline stalled),
  ``schema``, ``call``, ``seq``, ``t``, ``wall_time``
- audio: ``is_speech``, ``muted_fraction`` (half-duplex), ``voiced_ratio``, ``audio_reliability``,
  ``snr_db``, ``silence_run_s``, ``response_latency_s``, ``awaiting_response_s``, ``baseline_ready``,
  ``baseline_frozen``
- the six indicators: ``f0``, ``loudness``, ``speech_rate``, ``jitter``, ``shimmer``, ``hnr`` and each
  ``<name>__z`` (None when the window had < 15 % speech; z only meaningful once ``baseline_ready``)
- EMOTE: ``pred`` (public state), ``p_<state>``, ``arousal``, ``valence``, ``distress_prob``,
  ``confidence``, ``backend``, ``detail_top``, ``detail_<state>``, ``dominance``, ``evidence`` (JSON)
- forecast (advisory): ``p_distress_5s/15s/30s``, ``hmm_p_distress_15s`` (cross-check), ``escalation_per_min``
  (what the adaptive filter learned about this caller), ``forecaster_active``
- safety: ``mode``, ``rule``, ``reason``, ``latched``, ``allowed``, ``triggers`` (JSON)
- HAMILTON: ``script_step``, ``proposed``, ``executed``, ``score_<action>``, ``feat_<name>``,
  ``explanation``, ``suggested_line``, ``explanation_source``, ``mode_changed``, ``proposal_source``
  (ranker | agent)
- LLM agents (only with ``--llm``; see ``air.hamilton.agentic``): ``agent_status``, ``agent_status_detail``,
  ``agent_latency_ms``, ``agent_action``, ``agent_line``, ``agent_rationale``, ``agent_offer_plan``,
  ``agent_offer``, ``agent_requested_t``, ``agent_tools``, ``agent_verdict``; ``handoff_brief``,
  ``brief_source``, ``brief_status`` (the deterministic brief appears without the LLM too);
  ``agent_events`` (JSON list of trace messages emitted since the previous tick)
- label (optional, from a labels file): ``state_now``
- timing: ``frontend_ms``, ``emote_ms``, ``forecast_ms``, ``safety_ms``, ``hamilton_ms``, ``total_ms``
- ``emote_state``: the full EmoteState as JSON, for exact replays
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from air.contracts import GAUGES, EmoteState, EmotionState, Observation, SafetyDecision

if TYPE_CHECKING:
    from air.hamilton.agent import HamiltonOutput

RECORD_SCHEMA = "air.pipeline/1"


def _num(x: object) -> object:
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, (int, float)):
        return float(x) if math.isfinite(x) else None
    return x


def decision_fields(d: SafetyDecision) -> dict:
    """Flat columns for a SafetyDecision."""
    return {
        "mode": d.mode.value,
        "rule": d.rule.value,
        "reason": d.reason,
        "latched": d.latched,
        "allowed": ",".join(sorted(a.value for a in d.mask.allowed)),
        "triggers": json.dumps(d.triggers, sort_keys=True),
    }


def build_record(obs: Observation, state: EmoteState | None, decision: SafetyDecision, ham_out: HamiltonOutput, *, muted_fraction: float,
                 script_step: str | None, label: str | None, backend: str | None,
                 forecaster_active: bool | None, timing: dict[str, float], keep_state_json: bool = True) -> dict:
    """One flat, JSON-serialisable row for a tick (see the module docstring for the columns)."""
    rec: dict = {
        "kind": "tick", "schema": RECORD_SCHEMA, "call": obs.call_id, "seq": obs.seq, "t": obs.t,
        "wall_time": time.time(),
        "is_speech": obs.is_speech, "muted_fraction": muted_fraction,
        "voiced_ratio": obs.quality.voiced_ratio, "audio_reliability": obs.audio_reliability,
        "snr_db": obs.quality.snr_db, "silence_run_s": obs.silence_run_s,
        "response_latency_s": obs.response_latency_s,
        "awaiting_response_s": obs.features.get("awaiting_response_s"),
        "baseline_ready": obs.baseline_ready, "baseline_frozen": obs.baseline_frozen,
    }
    for g in GAUGES:
        rec[g] = obs.gauges.get(g)
        rec[f"{g}__z"] = obs.gauge_z.get(g)

    if state is not None:
        rec.update({
            "pred": state.state.value, "arousal": state.arousal, "valence": state.valence,
            "distress_prob": state.distress_prob, "confidence": state.confidence, "backend": backend,
            "evidence": json.dumps(state.evidence, sort_keys=True),
        })
        for s in EmotionState:
            rec[f"p_{s.value}"] = state.state_probs.get(s, 0.0)
        det = state.detail
        rec["detail_top"] = None if det is None or det.top is None else det.top.value
        rec["dominance"] = None if det is None else det.dominance
        if det is not None:
            for k, v in det.probs.items():
                rec[f"detail_{k.value}"] = v
        fc = state.forecast
        rec["p_distress_5s"] = None if fc is None else fc.p_distress_5s
        rec["p_distress_15s"] = None if fc is None else fc.p_distress_15s
        rec["p_distress_30s"] = None if fc is None else fc.p_distress_30s
        rec["hmm_p_distress_15s"] = None if fc is None else fc.cross_check.get("hmm_p_distress_15s")
        rec["escalation_per_min"] = None if fc is None else fc.escalation_per_min
        if keep_state_json:
            rec["emote_state"] = state.model_dump_json()
    else:
        rec.update({"pred": None, "distress_prob": None, "confidence": None, "backend": None})
    rec["forecaster_active"] = forecaster_active

    rec.update(decision_fields(decision))

    rec["script_step"] = script_step
    rec.update({k: v for k, v in ham_out.to_record().items() if k not in ("t", "mode")})
    line = ham_out.suggested_line
    if line is not None:
        rec["suggested_line"] = line
    rec["state_now"] = label
    rec.update(timing)
    return {k: _num(v) for k, v in rec.items()}


def trace_record(call_id: str, events: list, t: float | None) -> dict:
    """Row for agent-trace messages that landed after the last tick (end of a run)."""
    return {"kind": "trace", "schema": RECORD_SCHEMA, "call": call_id, "t": t, "wall_time": time.time(),
            "agent_events": json.dumps([e.as_dict() for e in events])}


def watchdog_record(call_id: str, decision: SafetyDecision, t: float | None) -> dict:
    """Row written when the watchdog changes the mode while the pipeline produced no tick."""
    return {"kind": "watchdog", "schema": RECORD_SCHEMA, "call": call_id, "t": t, "wall_time": time.time(),
            **decision_fields(decision)}


class RecordSink:
    """Writes records as JSONL (flushed every line, so the dashboard can tail it live) and, on close,
    the tick records as Parquet. Thread-safe: the live watchdog writes from its own thread."""

    def __init__(self, jsonl: str | Path | None = None, parquet: str | Path | None = None,
                 keep: bool = True) -> None:
        self.jsonl_path = Path(jsonl) if jsonl else None
        self.parquet_path = Path(parquet) if parquet else None
        self.keep = keep or self.parquet_path is not None
        self.records: list[dict] = []
        self._lock = threading.Lock()
        self._fh = None
        if self.jsonl_path:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.jsonl_path, "w", encoding="utf-8")

    def write(self, rec: dict | None) -> None:
        if rec is None:
            return
        with self._lock:
            if self.keep:
                self.records.append(rec)
            if self._fh is not None:
                self._fh.write(json.dumps(rec, default=str) + "\n")
                self._fh.flush()

    def ticks(self) -> list[dict]:
        return [r for r in self.records if r.get("kind") == "tick"]

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None
        if self.parquet_path is not None and self.ticks():
            import pandas as pd

            self.parquet_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(self.ticks()).to_parquet(self.parquet_path, index=False)

    def __enter__(self) -> RecordSink:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
