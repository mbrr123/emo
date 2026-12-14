"""Isolation wrapper: the forecaster is a fallback and must never hurt the live path.

``GuardedForecaster.attach(state)`` returns ``state`` with a forecast attached, or ``state``
unchanged. It never raises, never blocks longer than one forecaster step, and never touches any field
of ``EmoteState`` other than ``forecast``. EMOTE's detection (distress_prob, state, confidence) is
therefore bit-identical with the forecaster on, off or failing, and under the safety controller's
default ``forecast_policy: advisory`` so is every safety decision.

A step slower than ``budget_ms`` still returns its result, but after ``max_failures`` consecutive
failures or slow steps the forecaster disables itself for the rest of the call. It does not report
faults to the safety controller: a broken fallback is not a reason to hand off.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Protocol

from air.contracts import EmoteState, Forecast

log = logging.getLogger(__name__)


class Forecaster(Protocol):
    """Anything with a per-call ``reset`` and a per-tick ``update`` returning a Forecast or None."""

    def reset(self) -> None: ...

    def update(self, state: EmoteState | None, t: float) -> Forecast | None: ...


class GuardedForecaster:
    """Wraps any forecaster so that it can only attach a forecast, never raise or alter detection."""
    def __init__(self, inner: Forecaster, budget_ms: float = 50.0, max_failures: int = 3, enabled: bool = True):
        self.inner = inner
        self.budget_ms = budget_ms
        self.max_failures = max_failures
        self.enabled = enabled
        self.reset()

    def reset(self) -> None:
        self.failures = 0
        self.disabled_reason: str | None = None
        self.last_ms: float | None = None
        try:
            self.inner.reset()
        except Exception as exc:  # noqa: BLE001
            self.disabled_reason = f"reset failed: {exc!r}"

    @property
    def active(self) -> bool:
        return self.enabled and self.disabled_reason is None

    def step(self, state: EmoteState | None, t: float) -> Forecast | None:
        if not self.active:
            return None
        t0 = time.perf_counter()
        try:
            fc = self.inner.update(state, t)
            if fc is not None:
                vals = (fc.p_distress_5s, fc.p_distress_15s, fc.p_distress_30s)
                if not all(isinstance(v, float) and math.isfinite(v) and 0 <= v <= 1 for v in vals):
                    raise ValueError(f"forecast out of range: {vals}")
        except Exception as exc:  # noqa: BLE001
            fc = None
            self._fail(f"{type(exc).__name__}: {exc}")
        else:
            self.last_ms = (time.perf_counter() - t0) * 1e3
            if self.last_ms > self.budget_ms:
                self._fail(f"slow step {self.last_ms:.0f} ms")
            else:
                self.failures = 0
        return fc

    def attach(self, state: EmoteState) -> EmoteState:
        fc = self.step(state, state.t)
        return state if fc is None else state.model_copy(update={"forecast": fc})

    def _fail(self, why: str) -> None:
        self.failures += 1
        log.warning("forecaster failure %d/%d: %s", self.failures, self.max_failures, why)
        if self.failures >= self.max_failures:
            self.disabled_reason = why
            log.warning("forecaster disabled for this call: %s", why)
