"""Tools the HAMILTON agents can call, and the frozen snapshot they read.

The snapshot is copied on the tick thread when an agent run is triggered, so the background agent never
touches live pipeline state. Every tool is a pure function of the snapshot and the mock account file.

Two of the tools read ``config/mock_borrower.yaml``: an invented account and an invented hardship
policy. Their results always carry ``"mock": true`` and the mock label. A deployment would replace
those two tools with the lender's systems; the other tools read the call's own EMOTE, forecast and
HAMILTON history.

No tool returns words, audio or the call id: only labels and numbers about the caller's voice, and the
mock account.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from air.contracts import Action

MOCK_PATH = Path(__file__).resolve().parents[3] / "config" / "mock_borrower.yaml"


@lru_cache(maxsize=4)
def load_mock(path: str | None = None) -> dict[str, Any]:
    """The mock account and policy (cached). Raises if the file is missing or malformed."""
    data = yaml.safe_load(Path(path or MOCK_PATH).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "account" not in data or "policy" not in data:
        raise ValueError("mock borrower file needs 'account' and 'policy'")
    return data


@dataclass(frozen=True)
class HistoryPoint:
    """One EMOTE update as HAMILTON saw it."""
    t: float
    distress: float
    state: str
    confidence: float


@dataclass(frozen=True)
class AgentSnapshot:
    """Everything an agent run may read, frozen at trigger time (no identifiers)."""
    t: float
    mode: str
    rule: str
    reason: str
    allowed: tuple[str, ...]
    ranker_action: str | None
    executed: str
    script_step: str | None
    state: str | None
    distress: float | None
    confidence: float | None
    arousal: float | None
    valence: float | None
    top_deviations: tuple[tuple[str, float], ...]
    forecast: tuple[float, float, float] | None  # P(distress) in 5 / 15 / 30 s
    history: tuple[HistoryPoint, ...] = ()
    actions_tried: tuple[tuple[float, str], ...] = ()  # (t, executed action) at each change
    trigger: str = "mode_change"
    mock_path: str | None = None

    def facts(self) -> dict[str, Any]:
        """Compact facts for the first agent message (the rest comes from tools)."""
        return {
            "call_time_s": round(self.t, 1),
            "trigger": self.trigger,
            "safety_mode": self.mode,
            "safety_rule": self.rule,
            "allowed_actions": list(self.allowed),
            "ranker_choice": self.ranker_action,
            "script_step": self.script_step,
            "caller_state_now": self.state,
            "distress_now": _r(self.distress),
            "confidence": _r(self.confidence),
        }


def _r(x: float | None, nd: int = 2) -> float | None:
    return None if x is None or not math.isfinite(x) else round(float(x), nd)


# ---------------------------------------------------------------------------------------------- tools
def get_emote_history(snap: AgentSnapshot, seconds: float = 60) -> dict[str, Any]:
    """Caller's voice-only emotional trajectory over the last ``seconds``."""
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        seconds = 60.0
    seconds = min(max(seconds, 5.0), 300.0)
    pts = [p for p in snap.history if p.t >= snap.t - seconds]
    if not pts:
        return {"window_s": seconds, "points": [], "note": "no EMOTE readings yet in this window"}
    # one point per ~10 s so the prompt stays short (prompt evaluation dominates CPU latency). Times are
    # call seconds, oldest first, and start / now / peak are spelled out: small models misread relative times.
    sampled, last_t = [], -1e9
    for p in pts:
        if p.t - last_t >= 10.0 or p is pts[-1]:
            sampled.append({"call_time_s": round(p.t), "distress": _r(p.distress), "state": p.state})
            last_t = p.t
    ds = [p.distress for p in pts]
    slope = 0.0
    if len(pts) >= 3 and pts[-1].t > pts[0].t:
        ts = [p.t for p in pts]
        mt, md = sum(ts) / len(ts), sum(ds) / len(ds)
        den = sum((t - mt) ** 2 for t in ts)
        slope = 0.0 if den == 0 else sum((t - mt) * (d - md) for t, d in zip(ts, ds, strict=True)) / den * 10.0
    peak = max(pts, key=lambda p: p.distress)
    direction = "rising" if slope > 0.03 else "falling" if slope < -0.03 else "steady"
    return {
        "from_call_time_s": round(pts[0].t),
        "start": {"call_time_s": round(pts[0].t), "distress": _r(pts[0].distress), "state": pts[0].state},
        "now": {"call_time_s": round(pts[-1].t), "distress": _r(pts[-1].distress), "state": pts[-1].state},
        "peak": {"call_time_s": round(peak.t), "distress": _r(peak.distress)},
        "direction": direction,
        "distress_trend_per_10s": _r(slope),
        "share_of_time_distressed": _r(sum(d >= 0.5 for d in ds) / len(ds)),
        "points_oldest_first": sampled,
    }


def get_forecast(snap: AgentSnapshot) -> dict[str, Any]:
    """The advisory distress forecast."""
    if snap.forecast is None:
        return {"available": False, "note": "forecaster inactive; rely on the history"}
    p5, p15, p30 = snap.forecast
    return {"available": True, "p_distress_5s": _r(p5), "p_distress_15s": _r(p15), "p_distress_30s": _r(p30)}


def get_actions_tried(snap: AgentSnapshot) -> dict[str, Any]:
    """What the assistant has done so far on this call (HAMILTON's executed action at each change)."""
    return {"actions": [{"t": round(t, 0), "action": a} for t, a in snap.actions_tried[-8:]],
            "current_action": snap.executed}


def get_borrower_account(snap: AgentSnapshot) -> dict[str, Any]:
    """MOCK borrower account."""
    m = load_mock(snap.mock_path)
    keep = ("currency", "principal_outstanding", "monthly_emi", "remaining_tenure_months", "days_past_due",
            "missed_emis", "arrears_amount", "broken_promises_to_pay")
    return {"mock": True, **{k: m["account"][k] for k in keep if k in m["account"]}}


def _emi(principal: float, annual_rate_pct: float, months: int) -> float:
    r = annual_rate_pct / 100.0 / 12.0
    if months <= 0:
        return principal
    if r == 0:
        return principal / months
    f = (1 + r) ** months
    return principal * r * f / (f - 1)


def eligible_plans(mock: dict[str, Any]) -> list[dict[str, Any]]:
    """Restructuring plans this MOCK policy allows on the call, computed deterministically."""
    acc, pol = mock["account"], mock["policy"]
    dpd = int(acc["days_past_due"])
    if dpd > int(pol["requires_supervisor_above_dpd"]):
        return []
    emi, n = float(acc["monthly_emi"]), int(acc["remaining_tenure_months"])
    p, rate = float(acc["principal_outstanding"]), float(acc["interest_rate_pct"])
    plans: list[dict[str, Any]] = []
    for ext in (6, 12):
        if ext > int(pol["max_tenure_extension_months"]):
            continue
        new = round(_emi(p, rate, n + ext))
        if new >= float(pol["min_emi_fraction"]) * emi and new < emi:
            plans.append({"plan_id": f"TENURE_EXT_{ext}M", "kind": "tenure_extension",
                          "description": f"extend the loan by {ext} months; EMI falls from {round(emi)} to {new}",
                          "new_monthly_emi": new, "extra_months": ext})
    if int(pol["emi_holiday_max_months"]) >= 1 and dpd <= int(pol["emi_holiday_max_dpd"]):
        plans.append({"plan_id": "EMI_HOLIDAY_1M", "kind": "emi_holiday",
                      "description": "skip next month's EMI; it moves to the end of the loan",
                      "new_monthly_emi": 0, "extra_months": 1})
    arrears = float(acc["arrears_amount"])
    for k in (3, 6):
        if arrears > 0 and k <= int(pol["arrears_split_max_months"]):
            add = round(arrears / k)
            plans.append({"plan_id": f"ARREARS_SPLIT_{k}M", "kind": "arrears_split",
                          "description": f"spread the {round(arrears)} overdue over {k} months: {add} extra per month",
                          "extra_per_month": add, "months": k})
    fees = float(pol.get("late_fees_accrued", 0))
    if 0 < fees <= float(pol["waive_late_fees_max"]):
        plans.append({"plan_id": "LATE_FEE_WAIVER", "kind": "fee_waiver",
                      "description": f"waive the {round(fees)} late fees if a plan is agreed today",
                      "waived": round(fees)})
    return plans


def get_restructuring_options(snap: AgentSnapshot) -> dict[str, Any]:
    """MOCK hardship policy: the plans the collector may offer on this call."""
    m = load_mock(snap.mock_path)
    plans = eligible_plans(m)
    out: dict[str, Any] = {"mock": True, "plans": [{"plan_id": p["plan_id"], "description": p["description"]}
                                                   for p in plans]}
    if not plans:
        out["note"] = "no plan may be offered on the call; refer to a supervisor"
    return out


@dataclass(frozen=True)
class Tool:
    """A callable tool with its JSON schema for the model."""
    name: str
    description: str
    fn: Callable[..., dict[str, Any]]
    params: dict[str, Any] = field(default_factory=dict)

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": self.params, "required": []}}}


TOOLS: dict[str, Tool] = {t.name: t for t in (
    Tool("get_emote_history", "Caller's voice-only emotional trajectory (distress 0-1, state) over the last N seconds.",
         get_emote_history, {"seconds": {"type": "integer", "description": "look-back window, 5-300 s"}}),
    Tool("get_forecast", "Advisory forecast of the caller's distress probability in 5, 15 and 30 seconds.", get_forecast),
    Tool("get_actions_tried", "What the assistant has already done on this call.", get_actions_tried),
    Tool("get_borrower_account", "MOCK borrower account: outstanding, EMI, days past due, arrears.",
         get_borrower_account),
    Tool("get_restructuring_options", "MOCK hardship policy: the restructuring plans that may be offered now.",
         get_restructuring_options),
)}


def run_tool(name: str, args: dict[str, Any], snap: AgentSnapshot) -> dict[str, Any]:
    """Execute a tool. Unknown tools and bad arguments return an error result; never raises."""
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"unknown tool {name!r}; available: {sorted(TOOLS)}"}
    kwargs = {k: v for k, v in (args or {}).items() if k in tool.params}
    try:
        return tool.fn(snap, **kwargs)
    except Exception as exc:  # noqa: BLE001 - a broken tool is reported to the model, not raised
        return {"error": f"{type(exc).__name__}: {exc}"}


def tool_json(result: dict[str, Any]) -> str:
    """Compact JSON for a tool result message."""
    return json.dumps(result, separators=(",", ":"), default=str)


ACTION_VALUES: tuple[str, ...] = tuple(a.value for a in Action)
