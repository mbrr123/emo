"""Forecaster: an advisory adaptive particle filter over EMOTE's output, an exact HMM cross-check, baselines.

Fills ``contracts.Forecast``. Always run it through ``GuardedForecaster`` so it can never raise,
stall or change anything but ``EmoteState.forecast``. The safety controller ignores the forecast
under its default ``forecast_policy: advisory``.
"""

from air.forecast.adaptive import AdaptiveParticleForecaster, DualForecaster
from air.forecast.filter import EwmaForecaster, ParticleForecaster, PersistenceForecaster
from air.forecast.guard import GuardedForecaster
from air.forecast.hmm import HmmForwardForecaster
from air.forecast.params import STATES, ForecastParams, load_params, save_params

__all__ = [
    "AdaptiveParticleForecaster", "DualForecaster", "EwmaForecaster", "HmmForwardForecaster", "ForecastParams", "GuardedForecaster", "ParticleForecaster",
    "PersistenceForecaster", "STATES", "load_params", "save_params",
]
