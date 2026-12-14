"""The audio front end: one hop of 16 kHz samples in, one ``Observation`` out.

    fe = FrontEnd("call-42")
    obs = fe.process_hop(samples_1s)         # every second
    fe.mark_agent_turn_end()                 # when the assistant stops talking
    fe.set_distress_feedback(emote.distress_prob)

``air.audio.runner`` connects it to the ring buffer and the file / mic sources.
"""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from air.audio.baseline import AdaptiveBaseline
from air.audio.config import FrontEndConfig, load_config
from air.audio.features import (
    F0_COL,
    LLD_HOP_S,
    LOUD_COL,
    LldExtractor,
    aggregate,
    frame_intensity_db,
    semitone_to_hz,
)
from air.audio.quality import assess
from air.audio.speech_rate import speech_rate
from air.audio.vad import SpeechSegmenter, _ChunkedVad, make_vad
from air.contracts import GAUGES, Observation

JITTER_COL = "jitterLocal_sma3nz"
SHIMMER_COL = "shimmerLocaldB_sma3nz"
HNR_COL = "HNRdBACF_sma3nz"


def _pauses(speech: np.ndarray, frame_s: float, min_pause_s: float = 0.2) -> tuple[int, float]:
    """Number and mean length of internal pauses (non-speech runs between speech) in the window."""
    if not speech.any():
        return 0, 0.0
    idx = np.flatnonzero(speech)
    inner = ~speech[idx[0] : idx[-1] + 1]
    runs, cur = [], 0
    for q in inner:
        if q:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    runs = [r * frame_s for r in runs if r * frame_s >= min_pause_s]
    return len(runs), float(np.mean(runs)) if runs else 0.0


class FrontEnd:
    """Turns 1 s audio hops into ``Observation`` objects over a rolling 5 s window.

    Per hop: VAD, incremental eGeMAPS LLDs, speech rate, quality flags and the adaptive baseline.
    EMOTE feeds its distress estimate back through ``set_distress_feedback`` so the baseline freezes
    while the caller is distressed.
    """
    def __init__(
        self,
        call_id: str,
        cfg: FrontEndConfig | None = None,
        vad: _ChunkedVad | None = None,
    ):
        self.cfg = cfg or load_config()
        self.call_id = call_id
        c = self.cfg
        self.sr = c.sample_rate
        self.vad = vad or make_vad(c.vad, self.sr)
        self.segmenter = SpeechSegmenter(c.vad, self.vad.chunk_s, keep_s=c.window_s + 1)
        self.lld = LldExtractor(self.sr, c.lld_context_s, keep_s=c.window_s)
        self.baseline = AdaptiveBaseline(c.baseline)
        self._win: deque[np.ndarray] = deque()  # raw hops making up the window
        self._win_len = 0
        self._pos = 0  # absolute samples processed
        self.seq = 0
        self.tick_ms: deque[float] = deque(maxlen=3600)
        self.last_stage_ms: dict[str, float] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ control
    @property
    def t(self) -> float:
        return self._pos / self.sr

    def reset(self, call_id: str) -> None:
        """Start a new call: the baseline and every buffer are cleared."""
        with self._lock:
            self.call_id = call_id
            self.vad.reset()
            self.segmenter.reset()
            self.lld.reset()
            self.baseline.reset()
            self._win.clear()
            self._win_len = 0
            self._pos = 0
            self.seq = 0
            self.tick_ms.clear()

    def mark_agent_turn_end(self, t: float | None = None) -> None:
        """The assistant just finished speaking (``t`` in call seconds, default now)."""
        self.segmenter.mark_agent_turn_end(self.t if t is None else t)

    def set_distress_feedback(self, distress_prob: float | None) -> None:
        self.baseline.set_distress_prob(distress_prob)

    def window_audio(self) -> np.ndarray:
        """Copy of the trailing window's samples (what the last Observation was computed on).

        EMOTE's wav2vec2 encoder needs the waveform, which the Observation deliberately omits.
        """
        with self._lock:
            if not self._win:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(self._win)[-int(self.cfg.window_s * self.sr):].copy()

    # ------------------------------------------------------------------ per tick
    def process_hop(self, hop: np.ndarray) -> Observation:
        with self._lock:
            return self._process(np.asarray(hop, dtype=np.float32).reshape(-1))

    def _process(self, hop: np.ndarray) -> Observation:
        c = self.cfg
        stage: dict[str, float] = {}
        t_start = time.perf_counter()
        hop_start_s = self.t

        # raw window
        self._win.append(hop)
        self._win_len += len(hop)
        max_len = int(c.window_s * self.sr)
        while self._win_len - len(self._win[0]) >= max_len:
            self._win_len -= len(self._win.popleft())
        window = np.concatenate(self._win)[-max_len:]
        self._pos += len(hop)
        now = self.t
        win_start = now - len(window) / self.sr

        # VAD
        t0 = time.perf_counter()
        self.segmenter.push(self.vad.process(hop))
        stage["vad"] = (time.perf_counter() - t0) * 1e3

        # LLDs
        t0 = time.perf_counter()
        self.lld.push(hop)
        times, frames = self.lld.window(win_start)
        stage["opensmile"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        cols = self.lld.columns
        centers = times + LLD_HOP_S / 2
        speech = self.segmenter.speech_mask(centers)
        f0_st = frames[:, cols.index(F0_COL)] if len(frames) else np.zeros(0)
        voiced = f0_st > 0

        hop_frames = times >= hop_start_s - 1e-9
        is_speech = bool(speech[hop_frames].any())
        speech_s_hop = float(speech[hop_frames].sum()) * LLD_HOP_S
        voiced_ratio = float(speech.mean()) if len(speech) else 0.0
        silence_run = self.segmenter.silence_run_s(now)

        # intensity on the LLD grid, aligned to the frame times
        inten_all = frame_intensity_db(window, self.sr)
        offs = np.round((times - win_start) / LLD_HOP_S).astype(int)
        ok = (offs >= 0) & (offs < len(inten_all))
        inten = np.full(len(times), -120.0)
        inten[ok] = inten_all[offs[ok]]

        features = aggregate(cols, frames, speech)
        rate = speech_rate(inten, speech, voiced, c.speech_rate, LLD_HOP_S)

        q = assess(window, hop, inten, speech, f0_st, voiced_ratio, c.quality)

        enough = voiced_ratio >= c.quality.min_voiced_ratio
        raw = {  # baseline units (F0 in semitones)
            "f0": features.get(f"{F0_COL}__mean"),
            "loudness": features.get(f"{LOUD_COL}__mean"),
            "speech_rate": rate,
            "jitter": features.get(f"{JITTER_COL}__mean"),
            "shimmer": features.get(f"{SHIMMER_COL}__mean"),
            "hnr": features.get(f"{HNR_COL}__mean"),
        }
        if not enough:
            raw = {g: None for g in GAUGES}

        n_pause, mean_pause = _pauses(speech, LLD_HOP_S)
        extra = {
            "speech_rate": rate,
            "vad_voiced_ratio": voiced_ratio,
            "voicing_fraction": float(voiced[speech].mean()) if speech.any() else None,
            "pause_count": float(n_pause),
            "pause_mean_s": mean_pause,
            "silence_run_s": silence_run,
            "awaiting_response_s": self.segmenter.awaiting_response_s(now),
            "snr_db": q.flags.snr_db,
            "noise_floor_db": q.noise_floor_db,
            "dropout": float(q.dropout),
        }
        features.update({k: float(v) for k, v in extra.items() if v is not None})
        stage["features"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        base_feats = {k: v for k, v in features.items() if "__" in k or k == "speech_rate"}
        bu = self.baseline.update(
            raw, base_feats if enough else {}, voiced_ratio, speech_s_hop, q.reliability, is_speech, t=now
        )
        for k, z in bu.feature_z.items():
            features[f"{k}__bz"] = z
        stage["baseline"] = (time.perf_counter() - t0) * 1e3

        gauges = dict(raw)
        if gauges["f0"] is not None:
            gauges["f0"] = semitone_to_hz(gauges["f0"])

        obs = Observation(
            call_id=self.call_id,
            seq=self.seq,
            t=now,
            window_s=c.window_s,
            hop_s=c.hop_s,
            is_speech=is_speech,
            silence_run_s=silence_run,
            response_latency_s=self.segmenter.last_response_latency,
            gauges=gauges,
            gauge_z=bu.gauge_z,
            features=features,
            quality=q.flags,
            audio_reliability=q.reliability,
            baseline_ready=bu.ready,
            baseline_frozen=bu.frozen,
        )
        self.seq += 1
        total = (time.perf_counter() - t_start) * 1e3
        stage["total"] = total
        self.tick_ms.append(total)
        self.last_stage_ms = stage
        self.last_freeze_reasons = bu.reasons
        self.last_baseline_update = bu  # committed_t / rolled_back, for contamination checks
        return obs

    def latency_summary(self) -> dict[str, float]:
        if not self.tick_ms:
            return {}
        a = np.array(self.tick_ms)
        return {
            "n": float(a.size),
            "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)),
            "max_ms": float(a.max()),
        }
