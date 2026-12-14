"""The collector's script: which line to say next, by HAMILTON step, safety mode and action.

No words from the borrower are used anywhere (there is no speech recognition). The script moves one
line per borrower turn; the safety controller's mode and HAMILTON's executed action pick the variant:

- ``continue`` in NORMAL: the step's normal line
- ``slow_down_empathise`` (or any DEESCALATE tick): an empathy opener + the step's gentle line
- ``offer_restructuring``: the collector has no authority to restructure (MBRR's rule), so it never
  names a plan or an amount: it says it will note the request for a colleague who can review the
  options, then the script moves on to negotiation (a promise-to-pay date)
- ``human_handoff`` / HANDOFF: the transfer line, after which the agent says nothing more
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from air.hamilton.config import SCRIPT_STEPS
from air.voiceagent.config import VoiceAgentConfig

# How the rule-based voices (SAPI, espeak) should say a few written forms. Piper reads them correctly as
# written, so it gets the text unchanged.
SAY_AS = {r"\bEMIs\b": "E M Is", r"\bEMI\b": "E M I", r"\bSMS\b": "S M S"}


def spoken(text: str, backend: str = "sapi") -> str:
    """Text as the TTS backend should read it."""
    if backend == "piper":
        return text
    for pat, rep in SAY_AS.items():
        text = re.sub(pat, rep, text)
    return text


def money(x: float) -> str:
    """Rupee amount with thousands separators (19600 -> 19,600), which every TTS backend reads correctly."""
    return f"{int(round(x)):,}"


@dataclass
class Line:
    """One thing the agent will say."""
    text: str                # as displayed (and logged)
    kind: str                # script | gentle | offer | handoff | reprompt | llm
    step: str
    calm: bool = False       # render slower / calmer
    parts: tuple[str, ...] = ()  # clips that make it up (each pre-rendered); default: (text,)

    def clips(self) -> tuple[str, ...]:
        return self.parts or (self.text,)


class Script:
    """Position in the collection script plus the lines for every situation."""

    GENTLE_IN_NORMAL_AT = 0.3

    # steps whose lines are about money: never spoken (gentle or not) while de-escalating
    MONEY_STEPS = ("reminder", "payment_discussion", "negotiation", "closing")

    def __init__(self, cfg: VoiceAgentConfig, mock: dict[str, Any] | None = None) -> None:
        if mock is None:
            from air.hamilton.tools import load_mock

            mock = load_mock()
        self.cfg = cfg
        acc, pol = mock["account"], mock["policy"]
        self.fields = {
            "name": cfg.agent_name, "lender": cfg.lender, "arrears": money(acc["arrears_amount"]),
            "emi": money(acc["monthly_emi"]), "dpd": int(acc["days_past_due"]), "missed": int(acc["missed_emis"]),
            "fees": money(pol.get("late_fees_accrued", 0)),
        }
        self.step_i = 0
        self.line_i = 0
        self.offers_made = 0
        self.empathy_i = 0
        self.reprompt_i = 0
        self.done = False
        self.follow_i = 0
        self.in_follow_up = False

    # ------------------------------------------------------------------ state
    @property
    def step(self) -> str:
        return SCRIPT_STEPS[min(self.step_i, len(SCRIPT_STEPS) - 1)]

    def fmt(self, s: str, **extra: Any) -> str:
        return s.format(**self.fields, **extra)

    def _advance(self) -> None:
        lines = self.cfg.script[self.step].normal
        self.line_i += 1
        if self.line_i >= len(lines):
            if self.step == "closing":
                self.done = True
                return
            if self.step == "negotiation" and not self.cfg.close_call:
                # demo: keep the conversation going (open follow-ups) until a handoff or the operator stops
                self.in_follow_up = True
                self.line_i = 0
                return
            self.step_i += 1
            self.line_i = 0

    def _jump(self, step: str) -> None:
        i = SCRIPT_STEPS.index(step)
        if i > self.step_i:
            self.step_i, self.line_i = i, 0

    # ------------------------------------------------------------------ lines
    def next_line(self, mode: str, action: str | None, distress: float | None = None) -> Line:
        """The next line for this borrower turn, and advance the script.

        In NORMAL mode HAMILTON can pick slow down & empathise purely from uncertainty (no speech heard
        yet, baseline still learning). Empathy lines to a calm caller sound wrong, so in NORMAL they are
        used only when distress is actually raised (>= ``GENTLE_IN_NORMAL_AT``)."""
        if mode == "handoff" or action == "human_handoff":
            return self.handoff_line()
        step = self.step
        raised = distress is not None and distress >= self.GENTLE_IN_NORMAL_AT
        if (action == "offer_restructuring" and self.offers_made < self.cfg.max_offers
                and mode == "normal" and raised):
            text = self.fmt(self.cfg.offer[min(self.offers_made, len(self.cfg.offer) - 1)])
            self.offers_made += 1
            self._jump("negotiation")
            return Line(text, "offer", step, calm=True)
        if mode == "deescalate" or (action in ("slow_down_empathise", "offer_restructuring") and raised):
            opener = self.cfg.empathy[self.empathy_i % len(self.cfg.empathy)]
            if self.in_follow_up or step in self.MONEY_STEPS:
                # No money talk while the caller is upset: check in, and do not move the script on. It
                # resumes at the same line once the controller is back to normal.
                gl = self.cfg.follow_up.gentle
                gentle = self.fmt(gl[self.follow_i % len(gl)])
                self.follow_i += 1
                self.empathy_i += 1
                return Line(f"{opener} {gentle}", "gentle", step, calm=True, parts=(opener, gentle))
            gl = self.cfg.script[step].gentle
            gentle = self.fmt(gl[min(self.line_i, len(gl) - 1)])
            self.empathy_i += 1
            self._advance()
            return Line(f"{opener} {gentle}", "gentle", step, calm=True, parts=(opener, gentle))
        if self.in_follow_up:
            nl = self.cfg.follow_up.normal
            text = self.fmt(nl[self.follow_i % len(nl)])
            self.follow_i += 1
            return Line(text, "script", step)
        nl = self.cfg.script[step].normal
        text = self.fmt(nl[min(self.line_i, len(nl) - 1)])
        self._advance()
        return Line(text, "script", step)

    def handoff_line(self) -> Line:
        self.done = True
        return Line(self.fmt(self.cfg.handoff), "handoff", self.step, calm=True)

    def reprompt_line(self) -> Line:
        text = self.cfg.reprompt[self.reprompt_i % len(self.cfg.reprompt)]
        self.reprompt_i += 1
        return Line(text, "reprompt", self.step)

    def llm_line(self, text: str) -> Line:
        """A validated Qwen line, spoken instead of the gentle template; the script advances the same."""
        step = self.step
        self.empathy_i += 1
        self._advance()
        return Line(text, "llm", step, calm=True)

    # ------------------------------------------------------------------ for pre-rendering
    def all_clips(self) -> list[tuple[str, bool]]:
        """Every fixed clip the agent can say, with its calm flag (for pre-rendering at start-up)."""
        out: list[tuple[str, bool]] = []
        for st in SCRIPT_STEPS:
            out += [(self.fmt(s), False) for s in self.cfg.script[st].normal]
            out += [(self.fmt(s), True) for s in self.cfg.script[st].gentle]
        out += [(self.fmt(s), False) for s in self.cfg.follow_up.normal]
        out += [(self.fmt(s), True) for s in self.cfg.follow_up.gentle]
        out += [(s, True) for s in self.cfg.empathy]
        out += [(s, False) for s in self.cfg.reprompt]
        out.append((self.fmt(self.cfg.handoff), True))
        out += [(self.fmt(s), True) for s in self.cfg.offer]
        seen: set[tuple[str, bool]] = set()
        return [x for x in out if not (x in seen or seen.add(x))]
