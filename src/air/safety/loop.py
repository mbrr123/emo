"""Watchdog loop: runs the controller on its own clock so a dead EMOTE still produces a handoff."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from air.contracts import SafetyDecision
from air.safety.controller import SafetyController

Clock = Callable[[], float]


class SafetyLoop:
    """Ticks ``controller`` every ``watchdog_interval_s`` in a daemon thread.

    The EMOTE worker calls ``submit`` (or ``report_fault``); the loop never waits on it, on the
    forecaster or on HAMILTON. ``on_decision`` is called after every tick; if it raises, the
    error is swallowed so a broken consumer cannot stop the watchdog.
    """

    def __init__(
        self,
        controller: SafetyController,
        on_decision: Callable[[SafetyDecision], None] | None = None,
        clock: Clock = time.monotonic,
        interval_s: float | None = None,
    ) -> None:
        self.controller = controller
        self.on_decision = on_decision
        self.clock = clock
        self.interval_s = interval_s or controller.cfg.watchdog_interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.consumer_errors = 0

    def submit(self, state: object) -> None:
        self.controller.observe(state, self.clock())

    def report_fault(self, reason: str) -> None:
        self.controller.report_fault(reason, self.clock())

    @property
    def latest(self) -> SafetyDecision | None:
        return self.controller.last_decision

    def start(self) -> SafetyLoop:
        if self._thread is not None:
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="safety-watchdog", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def __enter__(self) -> SafetyLoop:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def _run(self) -> None:
        next_t = self.clock()
        while not self._stop.is_set():
            decision = self.controller.tick(self.clock())
            if self.on_decision is not None:
                try:
                    self.on_decision(decision)
                except Exception:
                    self.consumer_errors += 1
            next_t += self.interval_s
            self._stop.wait(max(0.0, next_t - self.clock()))
