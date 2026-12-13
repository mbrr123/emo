"""Front end configuration. Defaults mirror config/audio.yaml; the YAML overrides them."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "config" / "audio.yaml"


@dataclass
class VadConfig:
    """Voice activity detection: backend, hysteresis thresholds, minimum speech and hangover."""
    backend: str = "silero"
    threshold_on: float = 0.5
    threshold_off: float = 0.35
    min_speech_s: float = 0.10
    hangover_s: float = 0.30
    energy_margin_db: float = 12.0


@dataclass
class SpeechRateConfig:
    """Syllable-nucleus detection thresholds for the transcript-free speech rate."""
    min_dip_db: float = 2.0
    peak_above_median_db: float = 0.0
    min_peak_gap_s: float = 0.10


@dataclass
class QualityConfig:
    """Audio quality gates (SNR, clipping, dropout) that feed ``audio_reliability``."""
    clip_level: float = 0.99
    digital_silence_rms: float = 1e-5
    snr_good_db: float = 20.0
    snr_bad_db: float = 3.0
    clip_bad_fraction: float = 0.02
    noise_floor_good_db: float = -45.0
    noise_floor_bad_db: float = -25.0
    min_voiced_ratio: float = 0.15


@dataclass
class BaselineConfig:
    """Adaptive per-call baseline: readiness, window size, freeze rules and contamination guards."""
    ready_voiced_s: float = 10.0
    provisional_min_ticks: int = 3
    max_ticks: int = 60
    min_voiced_ratio: float = 0.30
    min_reliability: float = 0.6
    outlier_z: float = 2.5
    outlier_count: int = 2
    max_atypical_ticks: int = 20
    external_distress_prob: float = 0.5
    # Contamination guards (see air.audio.baseline):
    commit_delay_ticks: int = 3  # an accepted tick waits this many ticks before it joins the baseline
    distress_release_ticks: int = 3  # stay frozen this many ticks after distress feedback drops
    reanchor_max_distress: float = 0.3  # re-anchor only if EMOTE stayed below this the whole time
    z_clip: float = 6.0
    scale_floor: dict[str, float] = field(
        default_factory=lambda: {
            "f0": 0.5, "loudness": 0.03, "speech_rate": 0.25,
            "jitter": 0.002, "shimmer": 0.15, "hnr": 0.5,
        }
    )
    feature_scale_floor: float = 1e-3


@dataclass
class FrontEndConfig:
    """Top-level front end settings (sample rate, 5 s window, 1 s hop) plus the nested sections."""
    sample_rate: int = 16_000
    window_s: float = 5.0
    hop_s: float = 1.0
    lld_context_s: float = 0.5
    ring_buffer_s: float = 30.0
    vad: VadConfig = field(default_factory=VadConfig)
    speech_rate: SpeechRateConfig = field(default_factory=SpeechRateConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)


def _merge(obj: Any, data: dict[str, Any]) -> Any:
    known = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in known:
            raise KeyError(f"unknown audio config key: {key}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        elif isinstance(current, dict) and isinstance(value, dict):
            current.update(value)
        else:
            setattr(obj, key, type(current)(value) if current is not None else value)
    return obj


def load_config(path: str | Path | None = DEFAULT_PATH, **overrides: Any) -> FrontEndConfig:
    """Defaults, then the YAML file (if it exists), then keyword overrides (nested dicts allowed)."""
    cfg = FrontEndConfig()
    if path is not None and Path(path).exists():
        _merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    return _merge(cfg, overrides)
