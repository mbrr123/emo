"""The collector voice agent: speaks the script, takes turns on voice activity, hands off on HANDOFF.

It runs on its own thread next to a ``LiveCall``. The pipeline thread hands it every tick record
(``on_record``, never blocks); the agent decides when to talk and what to say:

    LISTENING --borrower spoke, then paused >= end_silence_s (longer in DEESCALATE)--> pick a line --> SPEAKING
    SPEAKING  --clip finished--> LISTENING (mic unmuted after the hold-off)
    any state --tick mode == handoff--> transfer line at the next pause (or after handoff_max_wait_s,
                cutting its own line short if needed) --> HANDED_OFF (silent for the rest of the call)

It never hears words. A turn is "the borrower's voice was active, then stopped". What it says next
comes from the script step plus the latest tick's safety mode and HAMILTON's executed action, which the
safety controller has already gated. The LLM is never waited on: a Qwen line is used only if it is
already rendered when the borrower's turn ends.

While the agent talks, the mic is muted through the pipeline's half-duplex gate (``agent_start`` /
``agent_end``), so its own voice never reaches EMOTE or the baseline. The agent reports its current
script step to the pipeline (``script_step``), so HAMILTON ranks with the real step, not a clock.

Everything it says is logged into the call's JSONL as ``kind: "agent_say"`` rows (and ``agent_turn``
rows for borrower turns: timing and distress only, no content), which the dashboard shows.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from air.voiceagent.config import VoiceAgentConfig, load_config
from air.voiceagent.script import Line, Script
from air.voiceagent.tts import TTS, NullPlayer, Player, join_clips

log = logging.getLogger(__name__)

# A Qwen line is spoken only if it is a plain empathetic sentence: no numbers, no plan or money talk
# (the collector has no authority to restructure), none of HAMILTON's banned phrases.
_LLM_BLOCK = re.compile(
    r"\d|emi|instal|plan|extend|extension|waive|reduc|lower|discount|offer|settle|fee|rupee|interest|"
    r"legal|court|police|must pay|immediately|final notice|consequence|"
    r"option|solution|pay|amount|burden|loan|debt|due|account|money", re.I)


def llm_line_ok(text: str | None, max_chars: int = 240) -> bool:
    """True if a Qwen line may be spoken as-is."""
    if not text:
        return False
    t = text.strip()
    return 15 <= len(t) <= max_chars and not _LLM_BLOCK.search(t)


@dataclass
class _Hooks:
    agent_start: Callable[[], None]
    agent_end: Callable[[], None]
    call_time: Callable[[], float]          # current capture position in call seconds
    write: Callable[[dict], None]           # append a record to the call's JSONL
    # Per-answer decisions: (average distress, readings, call time) -> the call's mode after this answer
    # (SafetyController.answer_end). None: act on the latest tick's mode, as before.
    answer_end: Callable[[float | None, int, float], str] | None = None


class CollectorAgent:
    """Speaks the collection script over the live call. See the module docstring."""

    LISTENING, SPEAKING, HANDED_OFF, ENDED = "listening", "speaking", "handed_off", "ended"

    def __init__(self, cfg: VoiceAgentConfig | None = None, tts: TTS | None = None, player: Player | None = None,
                 script: Script | None = None, call_id: str = "live") -> None:
        self.cfg = cfg or load_config()
        self.tts = tts or TTS(self.cfg.tts)
        if player is None:
            player = NullPlayer() if self.tts.backend == "silent" else Player(self.cfg.tts.output_device,
                                                                             self.cfg.tts.volume)
        self.player = player
        self.script = script or Script(self.cfg)
        self.call_id = call_id
        self.state = self.LISTENING
        self.hooks: _Hooks | None = None
        self._q: queue.Queue[dict] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        # turn tracking (call seconds)
        self.listen_since = 0.0
        self.speech_ticks = 0
        self.speech_started: float | None = None
        self.readings: list[tuple[float, str | None]] = []  # (distress_raw, state_raw) heard in this answer
        self.last_rec: dict | None = None
        self.reprompts = 0
        self.turn = 0
        self.line: Line | None = None
        self.line_started = 0.0
        self.handoff_seen_wall: float | None = None
        self.started_wall = 0.0
        self._llm_lines: dict[str, bool] = {}   # text -> rendered
        self.said: list[dict] = []
        self.clip16: np.ndarray | None = None
        self.cur_step = "greeting"

    # ------------------------------------------------------------------ wiring
    @property
    def step(self) -> str:
        return self.cur_step

    def script_step(self, _t: float | None = None) -> str:
        """For ``CallPipeline(script_step=...)``: the step of the line the borrower is answering."""
        return self.cur_step

    def prerender(self) -> float:
        """Render every fixed clip into the cache. Returns the seconds it took."""
        t0 = time.perf_counter()
        self.tts.render_many(self.script.all_clips())
        return time.perf_counter() - t0

    def attach(self, agent_start: Callable[[], None], agent_end: Callable[[], None], call_time: Callable[[], float],
               write: Callable[[dict], None],
               answer_end: Callable[[float | None, int, float], str] | None = None) -> None:
        self.hooks = _Hooks(agent_start, agent_end, call_time, write, answer_end)

    def on_record(self, rec: dict) -> None:
        """Called on the pipeline thread for each tick; never blocks."""
        if rec.get("kind", "tick") == "tick":
            self._q.put(rec)

    def start(self) -> CollectorAgent:
        if self.hooks is None:
            raise RuntimeError("attach() the live call first")
        self.started_wall = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="air-voice-agent", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self.player.stop()
        if self._thread is not None:
            self._thread.join(timeout=3)
        if self.state == self.SPEAKING and self.hooks is not None:
            self.hooks.agent_end()

    # ------------------------------------------------------------------ loop
    def _run(self) -> None:
        try:
            first_due = self.started_wall + self.cfg.turns.first_line_delay_s
            while not self._stop.is_set():
                try:
                    rec = self._q.get(timeout=0.05)
                except queue.Empty:
                    rec = None
                if rec is not None:
                    self._observe(rec)
                self._step(first_due)
        except Exception:  # noqa: BLE001 - the agent must never take the call down
            log.exception("voice agent stopped on an error")
            self._emit_status("error")

    def _step(self, first_due: float) -> None:
        now = time.monotonic()
        if self.state == self.SPEAKING and not self.player.busy:
            self._finish_line()
        if self.state in (self.HANDED_OFF, self.ENDED):
            return
        # HANDOFF: transfer line at the next pause (or after the max wait), cutting our own line if needed
        if self.handoff_seen_wall is not None:
            if self.state == self.SPEAKING:
                if self.line is not None and self.line.kind == "handoff":
                    return
                if not self.cfg.turns.interrupt_for_handoff:
                    return
                self.player.stop()
                self._finish_line(cut=True)
            r = self.last_rec or {}
            paused = not r.get("is_speech") or (r.get("silence_run_s") or 0) >= self.cfg.turns.handoff_pause_s
            if paused or now - self.handoff_seen_wall >= self.cfg.turns.handoff_max_wait_s:
                self._say(self.script.handoff_line(), r)
            return
        if self.state != self.LISTENING:
            return
        if self.turn == 0:
            if now >= first_due and self.last_rec is not None:
                self._say(self.script.next_line(self.last_rec.get("mode", "normal"),
                                                self.last_rec.get("executed"), self.last_rec.get("distress_prob")),
                          self.last_rec)
            return

    def _observe(self, rec: dict) -> None:
        self.last_rec = rec
        self._prepare_llm_line(rec)
        if rec.get("mode") == "handoff" and self.handoff_seen_wall is None:
            self.handoff_seen_wall = time.monotonic()
            log.info("HANDOFF at t=%.1f (%s): transfer line next", rec.get("t") or 0, rec.get("rule"))
        if self.state != self.LISTENING or self.turn == 0 or self.handoff_seen_wall is not None:
            return
        t = float(rec.get("t") or 0.0)
        if t <= self.listen_since:
            return  # tick still covers our own line or the hold-off
        if rec.get("distress_raw") is not None:
            self.readings.append((float(rec["distress_raw"]), rec.get("state_raw")))
        if rec.get("is_speech"):
            self.speech_ticks += 1
            if self.speech_started is None:
                # speech began somewhere in this 1 s hop; assume its end minus the speech heard so far
                self.speech_started = t - min(1.0, max(0.1, 1.0 - (rec.get("silence_run_s") or 0.0)))
            return
        silence = rec.get("silence_run_s") or 0.0
        tc = self.cfg.turns
        relaxed = rec.get("mode", "normal") == "normal" and rec.get("baseline_ready", True)
        need = tc.end_silence_s if relaxed else tc.end_silence_deescalate_s
        if self.speech_ticks >= tc.min_speech_ticks and silence >= need:
            spoke = t - silence - (self.speech_started or t)
            if spoke < tc.min_turn_speech_s:  # a cough, a click, room noise: keep listening
                self._write({"kind": "agent_turn", "t": t, "event": "ignored_blip", "speech_s": round(spoke, 2)})
                self.speech_ticks, self.speech_started = 0, None
                self.readings = []
                return
            self._borrower_turn_end(rec)
        elif self.speech_ticks == 0 and t - self.listen_since >= self.cfg.turns.reprompt_after_s:
            if self.reprompts < self.cfg.turns.max_reprompts:
                self.reprompts += 1
                self._say(self.script.reprompt_line(), rec)
            else:
                self.reprompts = 0
                self._say(self.script.next_line(rec.get("mode", "normal"), rec.get("executed"),
                                                rec.get("distress_prob")), rec)

    def answer_summary(self) -> tuple[float | None, int, str | None]:
        """Average distress, number of readings and most common per-second state of the current answer."""
        if not self.readings:
            return None, 0, None
        avg = sum(d for d, _ in self.readings) / len(self.readings)
        counts: dict[str, int] = {}
        for _, st in self.readings:
            if st:
                counts[st] = counts.get(st, 0) + 1
        # most common; ties go to the state heard last
        label = max(reversed([st for _, st in self.readings if st]), key=lambda k: counts[k], default=None)
        return avg, len(self.readings), label

    def _borrower_turn_end(self, rec: dict) -> None:
        t = float(rec.get("t") or 0.0)
        spoke = max(0.0, t - (rec.get("silence_run_s") or 0.0) - (self.speech_started or t))
        avg, n, label = self.answer_summary()
        self.readings = []
        decided = None
        if self.hooks is not None and self.hooks.answer_end is not None:
            try:
                decided = self.hooks.answer_end(avg, n, t)
            except Exception:  # noqa: BLE001 - fall back to the tick's mode
                log.exception("answer_end failed")
        self._write({"kind": "agent_turn", "t": t, "event": "borrower_turn_end", "turn": self.turn,
                     "speech_s": round(spoke, 2), "speech_ticks": self.speech_ticks,
                     "answer_avg": None if avg is None else round(avg, 3), "answer_n": n, "answer_state": label,
                     "answer_mode": decided,
                     "distress_prob": rec.get("distress_prob"), "pred": rec.get("pred"), "mode": rec.get("mode"),
                     "executed": rec.get("executed")})
        self.reprompts = 0
        if decided is not None:
            action = {"handoff": "human_handoff", "deescalate": "slow_down_empathise"}.get(decided)
            rec = {**rec, "mode": decided, "executed": action, "distress_prob": avg}
            if decided == "handoff" and self.handoff_seen_wall is None:
                self.handoff_seen_wall = time.monotonic()
        self._say(self._choose(rec), rec)

    def _choose(self, rec: dict) -> Line:
        mode, action = rec.get("mode", "normal"), rec.get("executed")
        if (self.cfg.use_llm_lines and mode == "deescalate" and action == "slow_down_empathise"
                and rec.get("proposal_source") == "agent"):
            text = (rec.get("suggested_line") or "").strip()
            if llm_line_ok(text, self.cfg.llm_line_max_chars) and self._llm_lines.get(text):
                return self.script.llm_line(text)
        return self.script.next_line(mode, action, rec.get("distress_prob"))

    def _prepare_llm_line(self, rec: dict) -> None:
        """Render a new Qwen line in the background so it is ready by the end of the borrower's turn."""
        if not self.cfg.use_llm_lines or rec.get("proposal_source") != "agent":
            return
        text = (rec.get("suggested_line") or "").strip()
        if text in self._llm_lines or not llm_line_ok(text, self.cfg.llm_line_max_chars):
            return
        self._llm_lines[text] = False

        def work() -> None:
            try:
                self.tts.render(text, calm=True)
                self._llm_lines[text] = True
            except Exception:  # noqa: BLE001
                log.debug("LLM line render failed", exc_info=True)

        threading.Thread(target=work, name="air-tts-llm", daemon=True).start()

    # ------------------------------------------------------------------ speaking
    def _say(self, line: Line, rec: dict | None) -> None:
        assert self.hooks is not None
        clip = join_clips(self.tts.render_many([(c, line.calm) for c in line.clips()]))
        self.hooks.agent_start()  # mute the mic first, then play
        t = self.hooks.call_time()
        dur = self.player.play(clip)
        x, sr = clip
        self.clip16 = (x if sr == 16_000 or not len(x) else
                       np.interp(np.linspace(0, len(x) - 1, int(len(x) * 16_000 / sr)), np.arange(len(x)), x)
                       .astype(np.float32))  # for the simulated borrower's echo
        self.state = self.SPEAKING
        self.line, self.line_started = line, t
        if line.kind != "reprompt":
            self.cur_step = line.step
        self.turn += 1
        row = {"kind": "agent_say", "t": round(t, 2), "turn": self.turn, "step": line.step, "line_kind": line.kind,
               "line": line.text, "dur_s": round(dur, 2), "mode": (rec or {}).get("mode"),
               "executed": (rec or {}).get("executed"), "rule": (rec or {}).get("rule"),
               "distress_prob": (rec or {}).get("distress_prob"), "tts": self.tts.backend}
        self.said.append(row)
        self._write(row)
        log.info("AGENT [%s/%s] %s", line.step, line.kind, line.text)

    def _finish_line(self, cut: bool = False) -> None:
        assert self.hooks is not None
        self.hooks.agent_end()
        self.listen_since = self.hooks.call_time() + self.cfg.turns.holdoff_s
        self.speech_ticks, self.speech_started = 0, None
        line = self.line
        if cut:
            self._write({"kind": "agent_turn", "t": round(self.hooks.call_time(), 2), "event": "agent_line_cut",
                         "turn": self.turn})
        if line is not None and line.kind == "handoff":
            self.state = self.HANDED_OFF
            self._emit_status("handed_off")
        elif self.script.done and not cut:
            self.state = self.ENDED
            self._emit_status("ended")
        else:
            self.state = self.LISTENING

    def _emit_status(self, status: str) -> None:
        t = self.hooks.call_time() if self.hooks else None
        self._write({"kind": "agent_turn", "t": None if t is None else round(t, 2), "event": status,
                     "turn": self.turn})

    def _write(self, row: dict) -> None:
        row = {"call": self.call_id, "wall_time": time.time(), **row}
        if self.hooks is not None:
            try:
                self.hooks.write(row)
            except Exception:  # noqa: BLE001
                log.debug("record write failed", exc_info=True)
