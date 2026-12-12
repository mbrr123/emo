"""Forecaster: a fallback, advisory particle filter over EMOTE's output, plus simple baselines.

Fills ``contracts.Forecast``. Always run it through ``GuardedForecaster`` so it can never raise,
stall or change anything but ``EmoteState.forecast``. The safety controller ignores the forecast
under its default ``forecast_policy: advisory``.
"""

from air.forecast.filter import EwmaForecaster, ParticleForecaster, PersistenceForecaster
from air.forecast.guard import GuardedForecaster
from air.forecast.params import STATES, ForecastParams, load_params, save_params

__all__ = [
    "EwmaForecaster", "ForecastParams", "GuardedForecaster", "ParticleForecaster",
    "PersistenceForecaster", "STATES", "load_params", "save_params",
]
