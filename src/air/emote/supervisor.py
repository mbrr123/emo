"""EMOTE supervisor: a background agent that checks whether EMOTE's reading is trustworthy and can take
three bounded, pre-tested actions on EMOTE. It never touches the safety controller.

Where it sits:

    hop -> FrontEnd -> EmoteTracker (1 s ticks, unchanged) -> safety controller -> HAMILTON
                 ^            ^   |
                 |  bounded   |   | per-tick history (copied on the tick thread)
                 |  actions   |   v
                 +--- EmoteSupervisor --(every interval_s, only if a check fires)--> Qwen3 + tools

Every ``interval_s`` of call time the tick thread runs the deterministic checks (``candidates``). Only if
one of them fires (something is worth reviewing) is the LLM asked, in a background thread, with a frozen
snapshot. The model calls tools (confidence, audio quality, baseline readiness, wav2vec2-vs-heads
disagreement), then picks ONE of the candidate actions or ``none`` and writes one line saying why.

The actions, each bounded and validated again in code on the tick where it would be applied:

- ``use_fallback``: EMOTE skips the wav2vec2 encoder and uses its eGeMAPS bundle (the fallback it already
  uses when the encoder is missing) for ``hold_s``. Allowed only while the audio is measurably bad.
- ``reanchor_baseline``: remove from the caller's baseline the ticks learned during a recent stretch
  that, in hindsight, looked like distress (EMOTE's own distress or state head above ``suspect_at``).
  Allowed only if such ticks are in the baseline and enough clean baseline remains to stay ready.
- ``mark_low_confidence``: cap EMOTE's reported confidence at ``cap`` for ``hold_s`` when wav2vec2's own
  reading and the LightGBM heads disagree. The cap sits above the controller's low-confidence handoff
  line, so the mark can make HAMILTON more careful but can never by itself hand the call off; it never
  changes the distress probability.

What it can't do: change distress probabilities, thresholds or the safety controller (this module does
not import ``air.safety``), or block a tick. If Qwen3 is slow, busy with HAMILTON (see
``air.hamilton.llm.LLMGate``) or fails, nothing happens and EMOTE carries on exactly as without it. Each
action can be switched off in ``config/emote_supervisor.yaml``; the ones that hurt accuracy in
``air.evaluation.supervisor_eval`` ship switched off.

``policy: rules`` applies every candidate action without the LLM (deterministic; used to measure the
largest effect an LLM could have, since the LLM can only choose among the candidates).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from air.audio import FrontEnd
    from air.contracts import EmoteState, Observation
    from air.emote.model import EmoteTracker

log = logging.getLogger(__name__)

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "config" / "emote_supervisor.yaml"
NAME = "EMOTE supervisor"
ACTIONS = ("use_fallback", "reanchor_baseline", "mark_low_confidence")


# ------------------------------------------------------------------------------------------- config
class _Cfg(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FallbackCfg(_Cfg):
    """Switch EMOTE to the eGeMAPS bundle while the audio is bad."""
    enabled: bool = False
    reliability_below: float = Field(0.45, ge=0, le=1)  # a tick with speech counts as bad below this ...
    snr_below_db: float = 8.0  # ... or with SNR below this
    lookback_s: float = Field(5.0, gt=0)
    min_bad_share: float = Field(0.6, gt=0, le=1)  # of the speech ticks in the lookback
    hold_s: float = Field(15.0, gt=0, le=60)


class ReanchorCfg(_Cfg):
    """Remove a suspected-distress stretch from the caller's baseline."""
    enabled: bool = False
    lookback_s: float = Field(30.0, gt=0, le=120)
    suspect_at: float = Field(0.35, ge=0, le=1)  # distress or state-head distress share at/above this
    min_suspect_ticks: int = Field(3, ge=1)
    pad_s: float = Field(3.0, ge=0, le=10)  # also remove commits this close to a suspect tick
    min_remove: int = Field(2, ge=1)  # don't bother for fewer committed ticks than this
    min_keep_ticks: int = Field(8, ge=1)  # never leave fewer baseline ticks than this
    max_remove_share: float = Field(0.5, gt=0, le=1)


class LowConfidenceCfg(_Cfg):
    """Cap reported confidence when wav2vec2's own reading and the trained heads disagree."""
    enabled: bool = False
    disagree_above: float = Field(0.35, gt=0, le=1)  # mean |w2v2 distress - heads distress|
    lookback_s: float = Field(5.0, gt=0)
    min_ticks: int = Field(3, ge=1)
    cap: float = Field(0.45, ge=0, le=1)
    hold_s: float = Field(10.0, gt=0, le=60)


class SupervisorConfig(_Cfg):
    """``config/emote_supervisor.yaml``."""
    enabled: bool = True
    policy: str = Field("llm", pattern="^(llm|rules|off)$")  # rules = apply every candidate, no LLM
    interval_s: float = Field(5.0, gt=0)  # call seconds between checks
    min_llm_interval_s: float = Field(10.0, ge=0)  # call seconds between LLM runs
    timeout_s: float = Field(30.0, gt=0)
    max_rounds: int = Field(1, ge=0, le=3)
    max_tokens: int = Field(120, ge=32)
    proposal_ttl_s: float = Field(30.0, gt=0)  # call seconds a proposal stays applicable
    max_emote_ms: float = Field(700.0, gt=0)  # skip LLM runs while EMOTE's median tick is slower than this
    rules_lag_s: float = Field(0.0, ge=0)  # policy=rules: call seconds between check and action (simulated LLM delay)
    history_s: float = Field(60.0, gt=0)
    use_fallback: FallbackCfg = FallbackCfg()
    reanchor_baseline: ReanchorCfg = ReanchorCfg()
    mark_low_confidence: LowConfidenceCfg = LowConfidenceCfg()

    def with_actions(self, *names: str, **over: Any) -> SupervisorConfig:
        """Copy with exactly ``names`` enabled (for ablations), plus top-level overrides."""
        upd: dict[str, Any] = dict(over)
        for a in ACTIONS:
            upd[a] = getattr(self, a).model_copy(update={"enabled": a in names})
        return self.model_copy(update=upd)


def load_config(path: str | Path | None = None, **over: Any) -> SupervisorConfig:
    """Load and validate ``config/emote_supervisor.yaml`` (or ``path``); missing file = defaults."""
    p = Path(path) if path is not None else DEFAULT_PATH
    data = (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}
    data.update(over)
    return SupervisorConfig(**data)


# ------------------------------------------------------------------------------------------- history
@dataclass(frozen=True)
class Tick:
    """What the supervisor keeps from one EMOTE tick (numbers and labels only)."""
    t: float
    is_speech: bool
    voiced: float
    reliability: float
    snr_db: float | None
    baseline_ready: bool
    baseline_frozen: bool
    freeze_reasons: tuple[str, ...]
    state: str
    distress: float
    p_state: float  # state head: agitated + subdued share of the known states
    confidence: float
    backend: str
    heads_distress: float | None
    w2v2_distress: float | None
    w2v2_arousal: float | None
    w2v2_valence: float | None
    emote_ms: float | None


@dataclass(frozen=True)
class BaselineInfo:
    ready: bool
    n_ticks: int
    voiced_s: float
    ready_voiced_s: float
    committed_t: tuple[float | None, ...]


@dataclass(frozen=True)
class Snapshot:
    """Frozen at check time on the tick thread; all the tools read."""
    t: float
    ticks: tuple[Tick, ...]
    baseline: BaselineInfo
    active: dict[str, float]  # override -> seconds left
    candidates: dict[str, str]  # action -> deterministic reason it is allowed now


def _speech(ticks: list[Tick] | tuple[Tick, ...]) -> list[Tick]:
    return [k for k in ticks if k.is_speech and k.voiced >= 0.15]


def _recent(ticks: tuple[Tick, ...] | list[Tick], t: float, s: float) -> list[Tick]:
    return [k for k in ticks if t - s < k.t <= t]


# ------------------------------------------------------------------------------------------- checks
def check_fallback(ticks: tuple[Tick, ...], t: float, c: FallbackCfg) -> tuple[bool, str]:
    sp = _speech(_recent(ticks, t, c.lookback_s))
    if len(sp) < 2:
        return False, "too little speech to judge the audio"
    bad = [k for k in sp if k.reliability < c.reliability_below or (k.snr_db is not None and k.snr_db < c.snr_below_db)]
    share = len(bad) / len(sp)
    rel = float(np.median([k.reliability for k in sp]))
    snrs = [k.snr_db for k in sp if k.snr_db is not None]
    snr_txt = f", SNR {np.median(snrs):.0f} dB" if snrs else ""
    if share < c.min_bad_share:
        return False, f"audio ok ({share:.0%} of speech ticks bad, reliability {rel:.2f}{snr_txt})"
    return True, f"{share:.0%} of speech ticks in the last {c.lookback_s:.0f} s are bad audio (reliability {rel:.2f}{snr_txt})"


def suspect_intervals(ticks: tuple[Tick, ...], t: float, c: ReanchorCfg) -> list[tuple[float, float]]:
    """Merged [t0, t1] call-time intervals around ticks that looked like distress in the lookback."""
    sus = [k.t for k in _recent(ticks, t, c.lookback_s)
           if k.state != "uncertain" and max(k.distress, k.p_state) >= c.suspect_at]
    if len(sus) < c.min_suspect_ticks:
        return []
    out: list[list[float]] = []
    for s in sorted(sus):
        a, b = s - c.pad_s, s + c.pad_s
        if out and a <= out[-1][1]:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def check_reanchor(ticks: tuple[Tick, ...], base: BaselineInfo, t: float, c: ReanchorCfg) -> tuple[bool, str, list[tuple[float, float]]]:
    if not base.ready:
        return False, "baseline not ready yet", []
    iv = suspect_intervals(ticks, t, c)
    if not iv:
        return False, "no suspected-distress stretch in the lookback", []
    n = sum(1 for ct in base.committed_t if ct is not None and any(a <= ct <= b for a, b in iv))
    if n < c.min_remove:
        return False, f"only {n} suspect tick(s) in the baseline", iv
    if base.n_ticks - n < c.min_keep_ticks or n > c.max_remove_share * base.n_ticks:
        return False, f"removing {n} of {base.n_ticks} baseline ticks would leave too little", iv
    span = ", ".join(f"{max(0.0, a):.0f}-{b:.0f} s" for a, b in iv)
    return True, f"{n} of {base.n_ticks} baseline ticks were learned at {span}, when EMOTE suspected distress", iv


def check_low_confidence(ticks: tuple[Tick, ...], t: float, c: LowConfidenceCfg) -> tuple[bool, str]:
    pairs = [(k.w2v2_distress, k.heads_distress) for k in _speech(_recent(ticks, t, c.lookback_s))
             if k.w2v2_distress is not None and k.heads_distress is not None]
    if len(pairs) < c.min_ticks:
        return False, "no wav2vec2-vs-heads comparison (fallback or too little speech)"
    gap = float(np.mean([abs(a - b) for a, b in pairs]))
    w, h = float(np.mean([a for a, _ in pairs])), float(np.mean([b for _, b in pairs]))
    if gap < c.disagree_above:
        return False, f"wav2vec2 and heads agree (gap {gap:.2f})"
    return True, f"wav2vec2 alone says distress {w:.2f}, the heads say {h:.2f} (gap {gap:.2f} over {len(pairs)} ticks)"


def candidates(ticks: tuple[Tick, ...], base: BaselineInfo, t: float, cfg: SupervisorConfig,
               active: dict[str, float]) -> dict[str, str]:
    """Enabled actions whose preconditions hold now and that are not already in force."""
    out: dict[str, str] = {}
    if cfg.use_fallback.enabled and "use_fallback" not in active:
        ok, why = check_fallback(ticks, t, cfg.use_fallback)
        if ok:
            out["use_fallback"] = why
    if cfg.reanchor_baseline.enabled:
        ok, why, _ = check_reanchor(ticks, base, t, cfg.reanchor_baseline)
        if ok:
            out["reanchor_baseline"] = why
    if cfg.mark_low_confidence.enabled and "mark_low_confidence" not in active:
        ok, why = check_low_confidence(ticks, t, cfg.mark_low_confidence)
        if ok:
            out["mark_low_confidence"] = why
    return out


# ------------------------------------------------------------------------------------------- tools
def _num(x: float | None, nd: int = 2) -> float | None:
    return None if x is None else round(float(x), nd)


def tool_get_confidence(s: Snapshot, seconds: float = 15) -> dict[str, Any]:
    pts = _recent(s.ticks, s.t, float(seconds))
    return {"seconds": seconds, "points_oldest_first": [
        {"t": round(k.t), "state": k.state, "distress": _num(k.distress), "confidence": _num(k.confidence),
         "backend": k.backend} for k in pts[-15:]],
        "mean_confidence": _num(np.mean([k.confidence for k in pts])) if pts else None,
        "low_confidence_mark_active_s": _num(s.active.get("mark_low_confidence"), 0)}


def tool_get_audio_quality(s: Snapshot, seconds: float = 10) -> dict[str, Any]:
    sp = _speech(_recent(s.ticks, s.t, float(seconds)))
    snrs = [k.snr_db for k in sp if k.snr_db is not None]
    return {"seconds": seconds, "speech_ticks": len(sp),
            "median_reliability": _num(np.median([k.reliability for k in sp])) if sp else None,
            "min_reliability": _num(min(k.reliability for k in sp)) if sp else None,
            "median_snr_db": _num(np.median(snrs), 1) if snrs else None,
            "backend_now": s.ticks[-1].backend if s.ticks else None,
            "fallback_active_s": _num(s.active.get("use_fallback"), 0),
            "use_fallback_allowed": "use_fallback" in s.candidates,
            "why": s.candidates.get("use_fallback")}


def tool_get_baseline_status(s: Snapshot) -> dict[str, Any]:
    b = s.baseline
    last = s.ticks[-1] if s.ticks else None
    return {"ready": b.ready, "ticks_in_baseline": b.n_ticks, "speech_s_learned": _num(b.voiced_s, 1),
            "ready_at_speech_s": b.ready_voiced_s, "frozen_now": None if last is None else last.baseline_frozen,
            "freeze_reasons_now": [] if last is None else list(last.freeze_reasons),
            "reanchor_allowed": "reanchor_baseline" in s.candidates, "why": s.candidates.get("reanchor_baseline")}


def tool_get_model_disagreement(s: Snapshot, seconds: float = 10) -> dict[str, Any]:
    sp = [k for k in _speech(_recent(s.ticks, s.t, float(seconds))) if k.w2v2_distress is not None]
    return {"seconds": seconds, "ticks": len(sp), "points_oldest_first": [
        {"t": round(k.t), "w2v2_distress": _num(k.w2v2_distress), "heads_distress": _num(k.heads_distress),
         "w2v2_arousal": _num(k.w2v2_arousal), "w2v2_valence": _num(k.w2v2_valence)} for k in sp[-10:]],
        "mean_gap": _num(np.mean([abs(k.w2v2_distress - k.heads_distress) for k in sp if k.heads_distress is not None]))
        if sp else None,
        "mark_low_confidence_allowed": "mark_low_confidence" in s.candidates,
        "why": s.candidates.get("mark_low_confidence")}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    params: dict[str, Any]
    fn: Callable[..., dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": {"type": "object", "properties": self.params,
                                                                "required": []}}}


_SECONDS = {"seconds": {"type": "number", "description": "how many recent seconds to look at (5-30)"}}
TOOLS: dict[str, Tool] = {t.name: t for t in (
    Tool("get_confidence", "EMOTE's recent states, distress and confidence per second.", _SECONDS, tool_get_confidence),
    Tool("get_audio_quality", "Audio reliability and SNR of recent speech; whether use_fallback is allowed.",
         _SECONDS, tool_get_audio_quality),
    Tool("get_baseline_status", "The caller's personal baseline: ready, size, frozen; whether reanchor_baseline is allowed.",
         {}, tool_get_baseline_status),
    Tool("get_model_disagreement", "wav2vec2's own distress / arousal / valence vs the trained LightGBM heads; "
         "whether mark_low_confidence is allowed.", _SECONDS, tool_get_model_disagreement),
)}


def run_tool(name: str, args: dict[str, Any], snap: Snapshot) -> dict[str, Any]:
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"unknown tool {name}"}
    kw = {}
    if "seconds" in tool.params and isinstance(args.get("seconds"), (int, float)):
        kw["seconds"] = float(min(max(args["seconds"], 1), 60))
    try:
        return tool.fn(snap, **kw)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}"}


# ------------------------------------------------------------------------------------------- proposals
SYSTEM = (
    "You supervise EMOTE, which estimates a caller's emotional state from the voice only, once a second. "
    "You do not decide anything about the call. You only judge whether EMOTE's current reading is "
    "trustworthy and may take ONE of the candidate actions listed in the facts, or none. Actions: "
    "use_fallback (audio is bad: use the simpler eGeMAPS model for 15 s), reanchor_baseline (remove a "
    "stretch that looked like distress from the caller's personal baseline), mark_low_confidence "
    "(wav2vec2 and the trained heads disagree: flag the reading as low confidence for 10 s). Call the "
    "tools you need first (several at once). Choose an action only if the tool results support it; "
    "otherwise none. Reply ONLY with JSON: {\"action\": one candidate or \"none\", \"why\": one short "
    "sentence citing the numbers}."
)


def proposal_schema(cands: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": {"action": {"type": "string", "enum": [*cands, "none"]},
                                             "why": {"type": "string"}},
            "required": ["action", "why"], "additionalProperties": False}


@dataclass(frozen=True)
class Proposal:
    action: str  # one of ACTIONS or "none"
    why: str
    requested_t: float
    source: str  # llm | rules
    latency_ms: float | None = None
    tools: tuple[str, ...] = ()


def _parse(text: str) -> dict[str, Any] | None:
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        v = json.loads(text[a : b + 1])
    except json.JSONDecodeError:
        return None
    return v if isinstance(v, dict) else None


class _LLMRunner:
    """One background run at a time; never blocks the tick thread."""

    def __init__(self, backend: Any, cfg: SupervisorConfig, emit: Callable[[float, str, str, str, str], None],
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.backend, self.cfg, self.emit, self.clock = backend, cfg, emit, clock
        self._lock = threading.Lock()
        self._busy = False
        self._done: Proposal | None = None
        self.cancel = threading.Event()
        self.runs = self.busy_skips = self.failures = 0
        self.latencies: list[float] = []

    @property
    def busy(self) -> bool:
        return self._busy

    def submit(self, snap: Snapshot) -> bool:
        with self._lock:
            if self._busy:
                return False
            self._busy = True
        self.cancel.clear()
        threading.Thread(target=self._run, args=(snap,), name="emote-supervisor", daemon=True).start()
        return True

    def take(self) -> Proposal | None:
        with self._lock:
            p, self._done = self._done, None
        return p

    def wait_idle(self, timeout: float) -> None:
        end = time.monotonic() + timeout
        while self._busy and time.monotonic() < end:
            time.sleep(0.05)

    def _run(self, snap: Snapshot) -> None:
        from air.hamilton.llm import Busy, Cancelled

        t, tr = snap.t, self.emit
        self.runs += 1
        t0 = self.clock()
        cands = list(snap.candidates)
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "/no_think\nFacts: " + json.dumps(
                {"call_time_s": round(t), "candidate_actions": cands,
                 "active_overrides_s_left": {k: round(v) for k, v in snap.active.items()}}, separators=(",", ":"))
             + "\nCheck with tools, then decide."}]
        tools = [x.schema() for x in TOOLS.values()]
        used: list[str] = []
        reply: dict[str, Any] | None = None
        try:
            for rnd in range(self.cfg.max_rounds + 1):
                left = self.cfg.timeout_s - (self.clock() - t0)
                if left <= 0.5:
                    raise TimeoutError
                final = rnd == self.cfg.max_rounds
                rep = self.backend.chat(msgs, None if final else tools, proposal_schema(cands) if final else None,
                                        left, self.cfg.max_tokens, cancel=self.cancel)
                msgs.append(rep.as_message())
                if rep.tool_calls and not final:
                    for call in rep.tool_calls[:4]:
                        res = run_tool(call.name, call.arguments, snap)
                        used.append(call.name)
                        body = json.dumps(res, separators=(",", ":"), default=str)
                        tr(t, NAME, f"tool:{call.name}", "tool_call",
                           f"{call.name}({', '.join(f'{k}={v}' for k, v in call.arguments.items())})")
                        tr(t, f"tool:{call.name}", NAME, "tool_result", body)
                        msgs.append({"role": "tool", "content": body, "tool_name": call.name})
                    continue
                reply = _parse(rep.content)
                if reply is not None or final:
                    break
                msgs.append({"role": "user", "content": "Reply now with the JSON only."})
        except Busy:
            self.busy_skips += 1
            tr(t, NAME, "Qwen3", "signal", "skipped: the model is busy with HAMILTON; EMOTE unchanged")
            return self._end(None)
        except Cancelled:
            tr(t, NAME, "Qwen3", "signal", "stopped: HAMILTON needs the model; EMOTE unchanged")
            return self._end(None)
        except TimeoutError:
            self.failures += 1
            tr(t, NAME, "EMOTE", "error", f"timeout after {self.cfg.timeout_s:.0f} s; EMOTE unchanged")
            return self._end(None)
        except Exception as exc:  # noqa: BLE001 - any failure leaves EMOTE as it is
            self.failures += 1
            tr(t, NAME, "EMOTE", "error", f"{type(exc).__name__}: {exc}"[:160] + "; EMOTE unchanged")
            return self._end(None)
        ms = (self.clock() - t0) * 1000
        self.latencies.append(ms)
        act = str((reply or {}).get("action", "none")).strip()
        why = " ".join(str((reply or {}).get("why") or "").split())[:200]
        if act not in (*cands, "none"):
            tr(t, NAME, "EMOTE", "error", f"rejected reply: action {act!r} was not a candidate; EMOTE unchanged")
            return self._end(None)
        return self._end(Proposal(act, why or snap.candidates.get(act, "no reason given"), t, "llm", ms,
                                  tuple(dict.fromkeys(used))))

    def _end(self, p: Proposal | None) -> None:
        with self._lock:
            self._done = p
            self._busy = False


# ------------------------------------------------------------------------------------------- supervisor
@dataclass
class SupervisorStats:
    checks: int = 0
    llm_runs: int = 0
    applied: dict[str, int] = field(default_factory=dict)
    rejected: int = 0
    declined: int = 0
    skipped_slow: int = 0
    purged_ticks: int = 0


class EmoteSupervisor:
    """Tick-thread side. Call ``before_tick(t)`` before ``EmoteTracker.update`` and ``after_tick(obs, state)``
    after it. Neither blocks or raises."""

    def __init__(self, cfg: SupervisorConfig, tracker: EmoteTracker, frontend: FrontEnd,
                 emit: Callable[[float, str, str, str, str], None] | None = None, backend: Any = None) -> None:
        self.cfg, self.tracker, self.fe = cfg, tracker, frontend
        self.emit = emit or (lambda *a: None)
        self.hist: deque[Tick] = deque(maxlen=int(cfg.history_s) + 5)
        self.stats = SupervisorStats()
        self._next_check = cfg.interval_s
        self._last_llm_t = -1e9
        self._rules_q: deque[tuple[float, Proposal]] = deque()
        self.llm = _LLMRunner(backend, cfg, self.emit) if backend is not None and cfg.policy == "llm" else None
        self.status = "off" if not self.active else ("watching" if cfg.policy == "rules" or self.llm else "no model")
        self.last_line: str | None = None

    @property
    def active(self) -> bool:
        return self.cfg.enabled and self.cfg.policy != "off" and any(getattr(self.cfg, a).enabled for a in ACTIONS)

    def reset(self) -> None:
        self.hist.clear()
        self._next_check = self.cfg.interval_s
        self._last_llm_t = -1e9
        self._rules_q.clear()
        self.stats = SupervisorStats()
        if self.llm is not None:
            self.llm.cancel.set()
            self.llm.take()

    # -- live views
    def _base(self) -> BaselineInfo:
        b = self.fe.baseline
        return BaselineInfo(b.ready, b.n_ticks, float(b.voiced_s), float(b.cfg.ready_voiced_s),
                            tuple(b.committed_times()))

    def _active(self, t: float) -> dict[str, float]:
        out = {}
        if self.tracker.force_fallback_until is not None and t < self.tracker.force_fallback_until:
            out["use_fallback"] = self.tracker.force_fallback_until - t
        cap = self.tracker.confidence_cap
        if cap is not None and t < cap[1]:
            out["mark_low_confidence"] = cap[1] - t
        return out

    # -- tick hooks
    def before_tick(self, t: float) -> None:
        """Apply a landed proposal if it still validates on this tick."""
        if not self.active:
            return
        try:
            props: list[Proposal] = []
            while self._rules_q and self._rules_q[0][0] <= t:
                props.append(self._rules_q.popleft()[1])
            if self.llm is not None:
                p = self.llm.take()
                if p is not None:
                    props.append(p)
            for p in props:
                self._apply(p, t)
        except Exception:  # noqa: BLE001
            log.exception("supervisor before_tick failed; EMOTE unchanged")

    def after_tick(self, obs: Observation, state: EmoteState | None, emote_ms: float | None = None) -> None:
        if not self.active or state is None:
            return
        try:
            self.hist.append(self._tick(obs, state, emote_ms))
            if obs.t + 1e-6 < self._next_check:
                return
            self._next_check = obs.t + self.cfg.interval_s
            self._check(obs.t)
        except Exception:  # noqa: BLE001
            log.exception("supervisor after_tick failed; EMOTE unchanged")

    def _tick(self, obs: Observation, st: EmoteState, emote_ms: float | None) -> Tick:
        from air.contracts import EmotionState

        p = st.state_probs
        known = sum(v for k, v in p.items() if k != EmotionState.UNCERTAIN)
        p_state = ((p.get(EmotionState.AGITATED, 0.0) + p.get(EmotionState.SUBDUED_DISTRESS, 0.0)) / known
                   if known > 0 else 0.0)
        d = self.tracker.last_diag or {}
        return Tick(obs.t, obs.is_speech, float(obs.features.get("vad_voiced_ratio", obs.quality.voiced_ratio)),
                    float(obs.audio_reliability), obs.quality.snr_db, obs.baseline_ready, obs.baseline_frozen,
                    tuple(getattr(self.fe, "last_freeze_reasons", ()) or ()), st.state.value, float(st.distress_prob),
                    float(p_state), float(st.confidence), str(self.tracker.last_backend),
                    d.get("heads_distress"), d.get("w2v2_distress"), d.get("w2v2_arousal"), d.get("w2v2_valence"),
                    emote_ms)  # type: ignore[arg-type]

    def _check(self, t: float) -> None:
        self.stats.checks += 1
        ticks = tuple(self.hist)
        active = self._active(t)
        cands = candidates(ticks, self._base(), t, self.cfg, active)
        if not cands:
            return
        if self.cfg.policy == "rules":
            for a, why in cands.items():
                self._rules_q.append((t + self.cfg.rules_lag_s, Proposal(a, why, t, "rules")))
            return
        if self.llm is None or self.llm.busy or t - self._last_llm_t < self.cfg.min_llm_interval_s:
            return
        ms = [k.emote_ms for k in ticks[-10:] if k.emote_ms is not None]
        if ms and float(np.median(ms)) > self.cfg.max_emote_ms:
            self.stats.skipped_slow += 1
            self.emit(t, NAME, "Qwen3", "signal",
                      f"skipped: EMOTE ticks take {np.median(ms):.0f} ms; not adding LLM load")
            return
        snap = Snapshot(t, ticks, self._base(), active, cands)
        self.emit(t, "EMOTE", NAME, "signal", "check fired: " + "; ".join(f"{a} ({w})" for a, w in cands.items()))
        if self.llm.submit(snap):
            self._last_llm_t = t
            self.stats.llm_runs += 1
            self.status = "thinking"

    # -- actions
    def _apply(self, p: Proposal, t: float) -> None:
        tr = self.emit
        self.status = "watching"
        if p.action == "none":
            self.stats.declined += 1
            self.last_line = f"no action: {p.why}"
            tr(t, NAME, "EMOTE", "verdict", f"no action. Why: {p.why}")
            return
        ok, reason = self.validate(p, t)
        if not ok:
            self.stats.rejected += 1
            tr(t, f"{NAME} validator", NAME, "verdict", f"{p.action} rejected: {reason}; EMOTE unchanged")
            return
        c = self.cfg
        if p.action == "use_fallback":
            self.tracker.force_fallback_until = t + c.use_fallback.hold_s
            done = f"switched EMOTE to the eGeMAPS fallback for {c.use_fallback.hold_s:.0f} s"
        elif p.action == "mark_low_confidence":
            self.tracker.confidence_cap = (c.mark_low_confidence.cap, t + c.mark_low_confidence.hold_s)
            done = f"marked readings low-confidence (cap {c.mark_low_confidence.cap:.2f}) for {c.mark_low_confidence.hold_s:.0f} s"
        else:
            _, _, iv = check_reanchor(tuple(self.hist), self._base(), t, c.reanchor_baseline)
            n = sum(self.fe.baseline.purge(a, b) for a, b in iv)
            for a, b in iv:
                self.tracker.purge_refs(a, b)
            self.stats.purged_ticks += n
            done = f"re-anchored the baseline: removed {n} ticks"
        self.stats.applied[p.action] = self.stats.applied.get(p.action, 0) + 1
        lag = f", {p.latency_ms / 1000:.1f} s" if p.latency_ms else ""
        self.last_line = f"{done}. Why: {p.why}"
        tr(t, NAME, "EMOTE", "proposal", f"{done}. Why: {p.why} [{p.source}{lag}]")

    def validate(self, p: Proposal, t: float) -> tuple[bool, str]:
        """Deterministic gate on the tick where the action would apply. Never raises."""
        try:
            if p.action not in ACTIONS:
                return False, "unknown action"
            c = getattr(self.cfg, p.action)
            if not c.enabled:
                return False, "action switched off in config"
            if t - p.requested_t > self.cfg.proposal_ttl_s:
                return False, f"stale (asked at {p.requested_t:.0f} s)"
            ticks, active = tuple(self.hist), self._active(t)
            if p.action in active:
                return False, "already in force"
            if p.action == "use_fallback":
                if self.tracker.primary is None:
                    return False, "EMOTE is already on the eGeMAPS model"
                ok, why = check_fallback(ticks, t, c)
            elif p.action == "mark_low_confidence":
                ok, why = check_low_confidence(ticks, t, c)
            else:
                ok, why, _ = check_reanchor(ticks, self._base(), t, c)
            return (True, "accepted") if ok else (False, f"no longer holds: {why}")
        except Exception as exc:  # noqa: BLE001
            return False, f"validator error {type(exc).__name__}"

    def record(self, t: float) -> dict[str, Any]:
        """Flat columns for the tick record."""
        act = self._active(t) if self.active else {}
        return {"sup_status": self.status, "sup_fallback": "use_fallback" in act,
                "sup_low_conf": "mark_low_confidence" in act, "sup_purged": self.stats.purged_ticks,
                "sup_line": self.last_line}

    def close(self, grace_s: float = 1.0) -> None:
        if self.llm is not None:
            self.llm.wait_idle(grace_s)
