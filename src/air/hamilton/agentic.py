"""HAMILTON's LLM agents: a tool-using decision agent and a handoff briefing agent, plus the trace.

Where they sit:

    EMOTE -> safety controller (mode + mask) -> HAMILTON ranker -> enforce() -> speaking assistant
                                                    |      ^
                         on mode / state / step change     | proposal, used only if validate_proposal()
                                                    v      | accepts it on the current tick
                                     HamiltonAgent (Qwen3, background thread, tool calls)

- ``HamiltonAgent``: on a trigger, Qwen3 calls tools (EMOTE history, forecast, actions tried, MOCK
  account, MOCK restructuring policy) and returns an action, a script line and, for a restructuring
  offer, a plan id from the policy. It runs in a background thread with a time budget; nothing waits
  for it.
- ``validate_proposal``: deterministic, run on every tick against the current decision. A proposal is
  used only if the safety mode has not changed since it was requested, it is not older than
  ``proposal_ttl_s``, the action is in the controller's mask, it is never less careful than the
  ranker's own choice (the one exception: a validated restructuring offer may replace "slow down"),
  and an offer names an eligible plan with EMOTE confidence above ``offer_min_confidence``. Then
  ``enforce(mask, action)`` still has the last word.
- ``HandoffBriefer``: when the call hands off, writes three lines for the human agent (emotional
  trajectory, what was tried, what to offer). A deterministic brief is shown at once and stays if the
  LLM fails.
- ``AgentTrace``: every message between EMOTE, HAMILTON, the safety gate, the agents and their tools,
  drained into the per-tick record so the dashboard can show the conversation live.

Any LLM failure (not running, timeout, malformed JSON, unknown tool, banned phrase) leaves the ranker
and the templates in charge, and is visible in the trace.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from air.contracts import ACTION_STRICTNESS, Action
from air.hamilton.config import AgentConfig
from air.hamilton.llm import Cancelled, ChatBackend
from air.hamilton.tools import TOOLS, AgentSnapshot, eligible_plans, load_mock, run_tool, tool_json

log = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------- trace
@dataclass(frozen=True)
class TraceEvent:
    """One message in the agent trace. ``src``/``dst`` are component names shown on the dashboard."""
    t: float  # call time the event belongs to
    src: str
    dst: str
    kind: str  # signal | proposal | gate | tool_call | tool_result | llm | verdict | brief | error
    text: str
    wall: float = field(default_factory=time.time)

    def as_dict(self) -> dict[str, Any]:
        return {"t": round(self.t, 1), "src": self.src, "dst": self.dst, "kind": self.kind, "text": self.text,
                "wall": round(self.wall, 3)}


class AgentTrace:
    """Thread-safe event list. The tick thread drains new events into each record."""

    def __init__(self, keep: int = 500) -> None:
        self._lock = threading.Lock()
        self._new: list[TraceEvent] = []
        self.recent: deque[TraceEvent] = deque(maxlen=keep)

    def emit(self, t: float, src: str, dst: str, kind: str, text: str) -> None:
        ev = TraceEvent(t, src, dst, kind, text[:600])
        with self._lock:
            self._new.append(ev)
            self.recent.append(ev)

    def drain(self) -> list[TraceEvent]:
        with self._lock:
            out, self._new = self._new, []
        return out


# ------------------------------------------------------------------------------------------- proposal
PROPOSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": [a.value for a in Action]},
        "script_line": {"type": "string", "description": "one or two short warm sentences (max 40 words)"},
        "offer_plan_id": {"type": "string", "description": "plan_id from get_restructuring_options, or 'none'"},
        "rationale": {"type": "string", "description": "one short sentence: why, citing the tool results"},
    },
    "required": ["action", "script_line", "offer_plan_id", "rationale"],
    "additionalProperties": False,
}

AGENT_SYSTEM = (
    "You are HAMILTON, the decision agent for an AI voice assistant on a debt-collection call. EMOTE "
    "estimates the caller's emotional state from the voice only (no words are heard). A deterministic "
    "safety controller sets allowed_actions; pick exactly one of them. Actions: continue (carry on with "
    "the script), slow_down_empathise (pause the agenda, acknowledge feelings), offer_restructuring "
    "(offer ONE concrete plan from get_restructuring_options), human_handoff (bring in a human). First "
    "call the tools you need, several at once: get_emote_history, get_forecast, get_actions_tried, "
    "get_borrower_account, get_restructuring_options (account and policy are MOCK demo data). Decide: "
    "distress >= 0.7 or rising fast with slowing down already tried -> human_handoff if allowed; "
    "distress rising or 0.45-0.7 -> slow_down_empathise, or offer_restructuring if slowing down was "
    "already tried and a plan clearly eases the problem; in payment_discussion or negotiation with "
    "missed EMIs and a calm or mildly stressed caller -> offer_restructuring with the plan that best "
    "fits the account; otherwise continue. Never be less careful than ranker_choice, except replacing "
    "slow_down_empathise with a concrete offer. The script line (max 30 words) and the rationale must fit the chosen "
    "action; the line must be warm, specific (amounts from "
    "the plan when offering) and pressure-free; never mention deadlines, penalties, legal steps, credit "
    "scores or consequences. When done, reply ONLY with JSON: {\"action\", \"script_line\", "
    "\"offer_plan_id\" (a plan_id or \"none\"), \"rationale\" (one short sentence)}."
)

BRIEF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "trajectory": {"type": "string", "description": "one sentence: how the caller's state evolved"},
        "tried": {"type": "string", "description": "one sentence: what the assistant already tried"},
        "offer": {"type": "string", "description": "one sentence: what the human agent should offer or do first"},
    },
    "required": ["trajectory", "tried", "offer"],
    "additionalProperties": False,
}

BRIEF_SYSTEM = (
    "You brief a human collections agent who is taking over a call from an AI assistant because the "
    "caller became distressed. You get voice-only facts (no words were heard), what the assistant tried "
    "and the MOCK account and eligible plans. Reply ONLY with JSON of three one-sentence fields: "
    "'trajectory' (how the caller's emotional state evolved, with times), 'tried' (what the assistant "
    "already did), 'offer' (the single most suitable eligible plan or first step for the human agent, "
    "empathetic, no pressure). Never mention penalties, legal steps or consequences."
)


@dataclass(frozen=True)
class AgentProposal:
    """What the LLM agent proposed for a snapshot, after reply checks (not yet validated against a tick)."""
    action: Action
    script_line: str
    offer: dict[str, Any] | None  # the eligible plan, if the action is a restructuring offer
    rationale: str
    requested_t: float
    mode: str
    tools_used: tuple[str, ...]
    latency_ms: float
    model: str = ""


@dataclass(frozen=True)
class AgentStatus:
    """Latest state of the agent, for records and the dashboard."""
    status: str  # idle | thinking | proposed | timeout | error | rejected | cancelled | disabled
    detail: str = ""
    latency_ms: float | None = None


def _parse_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[4:] if text.lower().startswith("json") else text
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        val = json.loads(text[a : b + 1])
    except json.JSONDecodeError:
        return None
    return val if isinstance(val, dict) else None


def check_reply(reply: dict[str, Any] | None, snap: AgentSnapshot, banned: tuple[str, ...]) -> tuple[
        Action, str, dict[str, Any] | None, str] | str:
    """Shape and content checks on the model's JSON. Returns the parsed fields, or a rejection reason."""
    if not isinstance(reply, dict):
        return "reply is not a JSON object"
    try:
        action = Action(str(reply.get("action", "")).strip())
    except ValueError:
        return f"unknown action {reply.get('action')!r}"
    line = " ".join(str(reply.get("script_line") or "").split())
    why = " ".join(str(reply.get("rationale") or "").split())
    if not line or len(line) > 450:
        return "script line missing or too long"
    low = f"{line} {why}".lower()
    hit = next((b for b in banned if b.lower() in low), None)
    if hit:
        return f"banned phrase {hit!r}"
    offer = None
    pid = str(reply.get("offer_plan_id") or "none").strip()
    plans = {p["plan_id"]: p for p in eligible_plans(load_mock(snap.mock_path))}
    if action is not Action.OFFER_RESTRUCTURING:
        # a line that quotes a plan's amounts is an offer in disguise: the assistant would make it without
        # the offer checks (confidence, eligibility) having run
        amounts = {str(p[k]) for p in plans.values() for k in ("new_monthly_emi", "extra_per_month", "waived")
                   if p.get(k)}
        if any(a in line.replace(",", "") for a in amounts):
            return f"script line describes a plan but the action is {action.value}"
    if action is Action.OFFER_RESTRUCTURING:
        if pid not in plans:
            return f"offer_restructuring needs an eligible plan_id, got {pid!r}"
        offer = plans[pid]
    return action, line, offer, why[:400]


def validate_proposal(p: AgentProposal | None, *, mode: str, allowed: frozenset[Action], ranker: Action | None,
                      confidence: float | None, now: float, cfg: AgentConfig) -> tuple[bool, str]:
    """Deterministic gate for an agent proposal on the current tick. Never raises."""
    if p is None:
        return False, "no proposal"
    if p.mode != mode:
        return False, f"stale: mode changed {p.mode} -> {mode}"
    if now - p.requested_t > cfg.proposal_ttl_s:
        return False, f"stale: older than {cfg.proposal_ttl_s:.0f} s"
    if p.action not in allowed:
        return False, f"blocked by safety mask ({p.action.value} not allowed in {mode})"
    if ranker is not None and ACTION_STRICTNESS[p.action] < ACTION_STRICTNESS[ranker]:
        swap = ranker is Action.SLOW_DOWN and p.action is Action.OFFER_RESTRUCTURING
        if not swap:
            return False, f"less careful than ranker ({p.action.value} < {ranker.value})"
    if p.action is Action.OFFER_RESTRUCTURING:
        if p.offer is None:
            return False, "offer without an eligible plan"
        if confidence is None or confidence < cfg.offer_min_confidence:
            return False, "EMOTE confidence too low for a financial offer"
    return True, "accepted"


# ------------------------------------------------------------------------------------------- runner
class _Worker:
    """One background job at a time; a request while busy replaces any queued one (newest wins)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._lock = threading.Lock()
        self._busy = False
        self._queued: Any = None
        self._idle = threading.Event()
        self._idle.set()

    def submit(self, job: Callable[[Any], None], arg: Any) -> bool:
        """Start ``job(arg)`` now, or queue it. Returns True if it started now."""
        with self._lock:
            if self._busy:
                self._queued = arg
                return False
            self._busy = True
            self._idle.clear()
        threading.Thread(target=self._loop, args=(job, arg), name=self.name, daemon=True).start()
        return True

    def _loop(self, job: Callable[[Any], None], arg: Any) -> None:
        while True:
            try:
                job(arg)
            except Exception:  # a broken job must not wedge the worker
                log.exception("%s job failed", self.name)
            with self._lock:
                arg, self._queued = self._queued, None
                if arg is None:
                    self._busy = False
                    self._idle.set()
                    return

    def wait_idle(self, timeout: float | None = None) -> bool:
        return self._idle.wait(timeout)

    def drop_queued(self) -> None:
        with self._lock:
            self._queued = None

    @property
    def busy(self) -> bool:
        return self._busy


class HamiltonAgent:
    """Tool-using Qwen3 agent. ``request`` never blocks and never raises; read ``latest``."""

    NAME = "HAMILTON agent"

    def __init__(self, cfg: AgentConfig, backend: ChatBackend | None, trace: AgentTrace,
                 banned: tuple[str, ...] = (), clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg, self.backend, self.trace, self.banned, self.clock = cfg, backend, trace, banned, clock
        self.latest: AgentProposal | None = None
        self.status = AgentStatus("idle" if backend is not None else "disabled")
        self._worker = _Worker("hamilton-agent")
        self._cancel = threading.Event()
        self._cancel_reason = "cancelled"
        self.runs = 0

    def cancel(self, why: str, t: float) -> None:
        """Stop the run in flight (its connection is dropped, which frees the model) and drop any queued
        trigger. Used on handoff (nothing left to decide) and on a mode change (the run's proposal would be
        stale on arrival)."""
        self._worker.drop_queued()
        if self._worker.busy:
            self._cancel_reason = why
            self._cancel.set()
            self.trace.emit(t, "HAMILTON", self.NAME, "signal", f"cancel: {why}")

    @property
    def enabled(self) -> bool:
        return self.backend is not None and self.cfg.enabled

    @property
    def busy(self) -> bool:
        return self._worker.busy

    def request(self, snap: AgentSnapshot) -> bool:
        """Start a run on ``snap`` if the agent is idle. Returns False (and does nothing) if it is busy:
        HAMILTON then keeps the trigger and starts a run with a fresh snapshot once the agent is free,
        so the agent never reasons about facts that were already old when it started."""
        if not self.enabled or self._worker.busy:
            return False
        return self._worker.submit(self._run, snap)

    def wait_idle(self, timeout: float | None = None) -> bool:
        return self._worker.wait_idle(timeout)

    @staticmethod
    def prefix() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """System message and tool schemas shared by every run (for warming the prompt cache)."""
        return [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": "/no_think\nready?"}], \
            [tool.schema() for tool in TOOLS.values()]

    def _run(self, snap: AgentSnapshot) -> None:
        self.runs += 1
        self._cancel.clear()
        tr, t = self.trace, snap.t
        self.status = AgentStatus("thinking", snap.trigger)
        tr.emit(t, "HAMILTON", self.NAME, "signal",
                f"{snap.trigger}: mode {snap.mode}, caller {snap.state} (distress {snap.distress}), "
                f"ranker suggests {snap.ranker_action}; allowed {', '.join(snap.allowed)}")
        t0 = self.clock()
        deadline = t0 + self.cfg.timeout_s
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM},
            {"role": "user", "content": "/no_think\nCall facts: " + json.dumps(snap.facts(), separators=(",", ":"))
             + "\nGather what you need with tools, then decide."},
        ]
        tools = [tool.schema() for tool in TOOLS.values()]
        used: list[str] = []
        reply_json: dict[str, Any] | None = None
        try:
            for rnd in range(self.cfg.max_rounds + 1):
                remaining = deadline - self.clock()
                if remaining <= 0.5:
                    raise TimeoutError
                final = rnd == self.cfg.max_rounds
                t_r = self.clock()
                rep = self.backend.chat(messages, None if final else tools,  # type: ignore[union-attr]
                                        PROPOSAL_SCHEMA if final else None, remaining, self.cfg.max_tokens,
                                        cancel=self._cancel)
                tr.emit(t, "Qwen3", self.NAME, "llm",
                        f"round {rnd + 1}: {len(rep.tool_calls)} tool call(s), {rep.prompt_tokens} prompt / "
                        f"{rep.output_tokens} output tokens, {self.clock() - t_r:.1f} s")
                messages.append(rep.as_message())
                if rep.tool_calls and not final:
                    for call in rep.tool_calls[:6]:
                        args = ", ".join(f"{k}={v}" for k, v in call.arguments.items())
                        tr.emit(t, self.NAME, f"tool:{call.name}", "tool_call", f"{call.name}({args})")
                        res = run_tool(call.name, call.arguments, snap)
                        used.append(call.name)
                        body = tool_json(res)
                        tr.emit(t, f"tool:{call.name}", self.NAME, "tool_result", body)
                        messages.append({"role": "tool", "content": body, "tool_name": call.name})
                    continue
                reply_json = _parse_json(rep.content)
                if reply_json is not None or final:
                    break
                # plain text without tool calls: force the structured answer next round
                messages.append({"role": "user", "content": "Reply now with the JSON only."})
        except Cancelled:
            self._finish(snap, "cancelled", self._cancel_reason, t0)
            return
        except TimeoutError:
            self._finish(snap, "timeout", f"no answer within {self.cfg.timeout_s:.0f} s", t0)
            return
        except Exception as exc:  # noqa: BLE001 - any backend failure means the ranker stays in charge
            self._finish(snap, "error", f"{type(exc).__name__}: {exc}"[:200], t0)
            return
        latency = (self.clock() - t0) * 1000.0
        checked = check_reply(reply_json, snap, self.banned)
        if isinstance(checked, str):
            self._finish(snap, "rejected", checked, t0)
            return
        action, line, offer, why = checked
        prop = AgentProposal(action, line, offer, why, snap.t, snap.mode, tuple(dict.fromkeys(used)), latency,
                             getattr(self.backend, "model", ""))
        self.latest = prop
        self.status = AgentStatus("proposed", action.value, latency)
        offer_txt = f" + plan {offer['plan_id']} ({offer['description']})" if offer else ""
        tr.emit(t, self.NAME, "HAMILTON", "proposal",
                f"propose {action.value}{offer_txt}. Says: “{line}” Why: {why} "
                f"[{latency / 1000:.1f} s, tools: {', '.join(prop.tools_used) or 'none'}]")

    def _finish(self, snap: AgentSnapshot, status: str, detail: str, t0: float) -> None:
        latency = (self.clock() - t0) * 1000.0
        self.status = AgentStatus(status, detail, latency)
        self.trace.emit(snap.t, self.NAME, "HAMILTON", "error",
                        f"{status}: {detail}. Ranker and template stay in charge.")


# ------------------------------------------------------------------------------------------- briefing
@dataclass(frozen=True)
class HandoffBrief:
    """Three lines for the human agent taking over."""
    trajectory: str
    tried: str
    offer: str
    source: str  # template | llm
    status: str  # template | pending | llm | timeout | error | rejected
    t: float
    latency_ms: float | None = None

    def text(self) -> str:
        return f"Trajectory: {self.trajectory}\nTried: {self.tried}\nOffer: {self.offer}"


def template_brief(snap: AgentSnapshot, proposal: AgentProposal | None = None) -> HandoffBrief:
    """Deterministic brief from the snapshot, shown at once and kept if the LLM fails."""
    from air.hamilton.tools import get_emote_history

    h = get_emote_history(snap, 120)
    if h.get("points_oldest_first"):
        s0, pk = h["start"], h["peak"]
        trajectory = (f"distress went from {s0['distress']:.2f} ({s0['state']}) at {s0['call_time_s']} s to "
                      f"{snap.distress if snap.distress is not None else 'unknown'} ({snap.state}) at {snap.t:.0f} s, "
                      f"peak {pk['distress']} at {pk['call_time_s']} s, {h['direction']}.")
    else:
        trajectory = f"no reliable voice reading; handoff rule {snap.rule} ({snap.reason})."
    acts = [a for _, a in snap.actions_tried]
    tried = ("the assistant used " + ", then ".join(dict.fromkeys(acts)) + "."
             if acts else "nothing beyond the opening script.")
    if proposal is not None and proposal.offer is not None:
        offer = f"{proposal.offer['description']} (plan {proposal.offer['plan_id']}, MOCK policy)."
    else:
        plans = eligible_plans(load_mock(snap.mock_path))
        pick = next((p for p in plans if p["kind"] == "emi_holiday"), plans[0] if plans else None)
        offer = (f"acknowledge the stress first, then offer: {pick['description']} (plan {pick['plan_id']}, "
                 "MOCK policy)." if pick else "acknowledge the stress; no plan is eligible, refer to a supervisor.")
    return HandoffBrief(trajectory[0].upper() + trajectory[1:], tried[0].upper() + tried[1:], offer[0].upper()
                        + offer[1:], "template", "template", snap.t)


class HandoffBriefer:
    """Writes the handoff brief: template at once, Qwen3 version in the background."""

    NAME = "Briefing agent"

    def __init__(self, cfg: AgentConfig, backend: ChatBackend | None, trace: AgentTrace,
                 banned: tuple[str, ...] = (), clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg, self.backend, self.trace, self.banned, self.clock = cfg, backend, trace, banned, clock
        self.latest: HandoffBrief | None = None
        self._worker = _Worker("hamilton-brief")

    def request(self, snap: AgentSnapshot, proposal: AgentProposal | None = None) -> HandoffBrief:
        brief = template_brief(snap, proposal)
        use_llm = self.backend is not None and self.cfg.enabled and self.cfg.briefing
        first = replace(brief, status="pending") if use_llm else brief
        self.latest = first
        self.trace.emit(snap.t, "Safety gate", self.NAME, "signal",
                        f"handoff ({snap.rule}); template brief ready" + ("; asking Qwen3" if use_llm else ""))
        if use_llm:
            self._worker.submit(self._run, (snap, proposal, brief))
        return first

    def wait_idle(self, timeout: float | None = None) -> bool:
        return self._worker.wait_idle(timeout)

    def _run(self, arg: tuple[AgentSnapshot, AgentProposal | None, HandoffBrief]) -> None:
        from air.hamilton.tools import get_actions_tried, get_borrower_account, get_emote_history

        snap, proposal, base = arg
        facts = {
            "handoff_rule": snap.rule, "reason": snap.reason, "call_time_s": round(snap.t),
            "emote_history": get_emote_history(snap, 120),
            "actions_tried": get_actions_tried(snap),
            "last_agent_proposal": None if proposal is None else {
                "action": proposal.action.value, "plan": None if proposal.offer is None else proposal.offer["plan_id"]},
            "account": get_borrower_account(snap),
            "eligible_plans": [{k: p[k] for k in ("plan_id", "description")}
                               for p in eligible_plans(load_mock(snap.mock_path))],
        }
        for name in ("get_emote_history", "get_actions_tried", "get_borrower_account", "get_restructuring_options"):
            self.trace.emit(snap.t, self.NAME, f"tool:{name}", "tool_call", f"{name}() [gathered for the brief]")
        t0 = self.clock()
        msgs = [{"role": "system", "content": BRIEF_SYSTEM},
                {"role": "user", "content": "/no_think\n" + json.dumps(facts, separators=(",", ":"), default=str)}]
        try:
            rep = self.backend.chat(msgs, None, BRIEF_SCHEMA, self.cfg.brief_timeout_s,  # type: ignore[union-attr]
                                    self.cfg.max_tokens)
            data = _parse_json(rep.content)
        except Exception as exc:  # noqa: BLE001
            status = "timeout" if "timeout" in type(exc).__name__.lower() else "error"
            log.warning("handoff brief LLM failed: %r", exc)
            self.latest = replace(base, status=status, latency_ms=(self.clock() - t0) * 1000)
            self.trace.emit(snap.t, self.NAME, "Human agent", "error", f"{status}: {exc!r}"[:200]
                            + ". Template brief stays.")
            return
        latency = (self.clock() - t0) * 1000
        lines = None if data is None else [" ".join(str(data.get(k) or "").split()) for k in ("trajectory", "tried", "offer")]
        bad = (lines is None or not all(lines) or any(len(x) > 300 for x in lines)
               or any(b.lower() in " ".join(lines).lower() for b in self.banned))
        if bad:
            self.latest = replace(base, status="rejected", latency_ms=latency)
            self.trace.emit(snap.t, self.NAME, "Human agent", "error", "reply rejected; template brief stays")
            return
        self.latest = HandoffBrief(lines[0], lines[1], lines[2], "llm", "llm", snap.t, latency)  # type: ignore[index]
        self.trace.emit(snap.t, self.NAME, "Human agent", "brief",
                        f"{self.latest.text()} [{latency / 1000:.1f} s]")


def ping(base_url: str = "http://127.0.0.1:11434", model: str | None = None, timeout_s: float = 1.5) -> tuple[bool, str]:
    """Is the local Ollama up, and does it have ``model``? For the dashboard's status line."""
    try:
        import httpx

        r = httpx.get(base_url.rstrip("/") + "/api/tags", timeout=timeout_s)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
    except Exception as exc:  # noqa: BLE001
        return False, f"Ollama not reachable at {base_url} ({type(exc).__name__})"
    if model and not any(n == model or n.split(":")[0] == model or n == f"{model}:latest" for n in names):
        return False, f"Ollama is up but {model} is not pulled (have: {', '.join(names) or 'none'})"
    return True, f"Ollama up, {model or 'model'} ready"
