"""EMOTE at run time: Observation (+ the 5 s audio window) in, ``EmoteState`` out, once a second.

Two trained bundles sit behind one interface (``EmoteTracker``):

- ``w2v2``: audEERING wav2vec2 arousal / dominance / valence and a PCA of its pooled embedding,
  plus eGeMAPS window statistics and their baseline z-scores, into LightGBM heads.
- ``egemaps``: the same heads on eGeMAPS + baseline z only. Used when the encoder is missing, too
  slow, or a tick arrives without audio. Arousal / valence then come from LightGBM regressors.

Each bundle has:
- a 3-class state head (calm / agitated / subdued_distress), temperature-calibrated on held-out
  speakers;
- a binary distress head, isotonic-calibrated on held-out speakers;
- a confidence map: isotonic P(state is right | top probability), fitted on held-out speakers.

``uncertain`` is the abstention: chosen when confidence (model confidence times audio reliability
and the amount of speech) is below ``abstain_below``. During silence the last estimate is held and
its confidence decays, so a pause is not mistaken for a change of state.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from air.contracts import AcousticIndicators, DetailedState, EmoteDetail, EmoteState, EmotionState, Observation
from air.emote.encoder import REPO, EncoderOutput, W2v2Encoder
from air.emote.features import bz_columns, observation_vector

MODELS_DIR = REPO / "models" / "emote"
STATE_ORDER = (EmotionState.CALM, EmotionState.AGITATED, EmotionState.SUBDUED_DISTRESS)
DETAIL_ORDER = (DetailedState.CALM, DetailedState.STRESSED, DetailedState.ANGRY,
                DetailedState.DISTRESSED, DetailedState.RESIGNED)  # = labels.DETAIL_STATES


@dataclass
class Bundle:
    """Everything one backend needs. Saved with joblib by ``air.emote.train``."""

    backend: str  # "w2v2" | "egemaps"
    eg_cols: list[str]
    use_bz: bool
    state_model: object
    state_temperature: float
    distress_model: object
    distress_calibrator: object  # IsotonicRegression on the raw distress score
    confidence_calibrator: object  # IsotonicRegression: top prob -> P(correct)
    pca: object | None = None  # embedding PCA (w2v2 only)
    av_linear: tuple[tuple[float, float], tuple[float, float]] | None = None  # w2v2: (slope, icpt) A, V
    av_models: tuple[object, object] | None = None  # egemaps: regressors for A, V
    use_delta: bool = False  # w2v2 A/D/V and embedding minus the caller's own running median
    pca_delta: object | None = None  # PCA of the embedding delta
    meta: dict = field(default_factory=dict)
    # Richer internal head over DETAIL_STATES (calm, stressed, angry, distressed, resigned).
    detail_model: object | None = None
    detail_temperature: float = 1.0
    # Optional blend of the heads' distress with a pretrained-only (A/D/V logistic) score, see
    # air.emote.train.fit_blend. Keys: w, coef, z_mu, z_sd, l_sd, platt=(slope, intercept).
    blend: dict | None = None

    # ------------------------------------------------------------------ inputs
    @property
    def columns(self) -> list[str]:
        cols = list(self.eg_cols) + (bz_columns(self.eg_cols) if self.use_bz else [])
        if self.backend == "w2v2":
            cols += ["w2v2_arousal", "w2v2_dominance", "w2v2_valence"]
            if self.use_delta:
                cols += ["w2v2_arousal__delta", "w2v2_dominance__delta", "w2v2_valence__delta"]
            cols += [f"emb_pc{i}" for i in range(self.pca.n_components_)]
            if self.use_delta:
                cols += [f"emb_pc{i}__delta" for i in range(self.pca_delta.n_components_)]
        return cols

    def matrix(self, eg: np.ndarray, bz: np.ndarray | None, adv: np.ndarray | None,
               emb: np.ndarray | None, adv_delta: np.ndarray | None = None,
               emb_delta: np.ndarray | None = None) -> np.ndarray:
        parts = [eg]
        if self.use_bz:
            parts.append(bz)
        if self.backend == "w2v2":
            parts.append(adv)
            if self.use_delta:
                parts.append(adv_delta if adv_delta is not None else np.full_like(adv, np.nan))
            parts.append(self.pca.transform(emb))
            if self.use_delta:
                k = self.pca_delta.n_components_
                if emb_delta is None:
                    parts.append(np.full((len(adv), k), np.nan))
                else:
                    missing = ~np.isfinite(emb_delta).all(axis=1)
                    z = self.pca_delta.transform(np.nan_to_num(emb_delta))
                    z[missing] = np.nan  # baseline not formed yet
                    parts.append(z)
        return np.hstack(parts).astype(np.float32)

    # ------------------------------------------------------------------ heads
    def predict(self, X: np.ndarray, adv: np.ndarray | None = None) -> dict[str, np.ndarray]:
        logp = np.log(np.clip(self.state_model.predict_proba(X), 1e-6, 1.0)) / self.state_temperature
        p = np.exp(logp - logp.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        raw = self.distress_model.predict_proba(X)[:, 1]
        distress = np.clip(self.distress_calibrator.predict(raw), 0.0, 1.0)
        bl = getattr(self, "blend", None)
        if bl and adv is not None:
            pc = np.clip(distress, 1e-4, 1 - 1e-4)
            sc = (1 - bl["w"]) * np.log(pc / (1 - pc)) / bl["l_sd"] + bl["w"] * (adv @ np.asarray(bl["coef"]) - bl["z_mu"]) / bl["z_sd"]
            blended = 1.0 / (1.0 + np.exp(-(bl["platt"][0] * sc + bl["platt"][1])))
            distress = np.where(np.isfinite(blended), blended, distress)
        p_correct = np.clip(self.confidence_calibrator.predict(p.max(axis=1)), 0.0, 1.0)
        if self.backend == "w2v2":
            (sa, ia), (sv, iv) = self.av_linear
            arousal, valence = sa * adv[:, 0] + ia, sv * adv[:, 2] + iv
        else:
            arousal, valence = self.av_models[0].predict(X), self.av_models[1].predict(X)
        out = {"state_probs": p, "distress": distress, "p_correct": p_correct,
               "arousal": np.clip(arousal, -1, 1), "valence": np.clip(valence, -1, 1)}
        if self.backend == "w2v2" and adv is not None:
            out["dominance"] = np.clip(adv[:, 1], -1, 1)
        detail = getattr(self, "detail_model", None)  # bundles saved before 0.2 have none
        if detail is not None:
            lq = np.log(np.clip(detail.predict_proba(X), 1e-6, 1.0)) / getattr(self, "detail_temperature", 1.0)
            q = np.exp(lq - lq.max(axis=1, keepdims=True))
            out["detail_probs"] = q / q.sum(axis=1, keepdims=True)
        return out


def load_bundle(backend: str, models_dir: str | Path = MODELS_DIR) -> Bundle:
    """Load a trained head bundle (``emote_w2v2`` or ``emote_egemaps``) from ``models_dir``."""
    import joblib

    return joblib.load(Path(models_dir) / f"emote_{backend}.joblib")


@dataclass
class TrackerConfig:
    """EMOTE serving thresholds: abstention, minimum speech, confidence factors and silence decay."""
    abstain_below: float = 0.4  # confidence under this -> state "uncertain"
    min_voiced_ratio: float = 0.15  # less speech than this in the window = no new estimate
    speech_full_at: float = 0.4  # voiced ratio at which the speech factor reaches 1
    reliability_full_at: float = 0.6
    unready_baseline_factor: float = 0.85
    fallback_factor: float = 0.9  # egemaps backend is a little less trusted
    # EMA weight of the newest tick (5 s windows overlap by 4 s). 0.35 (was 0.5): per-second AUROC on the
    # 40 stitched calls 0.859 -> 0.876, calm intro in normal mode 35% -> 52%, protection unchanged.
    smooth: float = 0.35
    silence_decay_per_s: float = 0.97
    # Rise fast, fall slowly (MBRR 2026-12-14: anger builds in a second, calming down takes time).
    # Once the caller's baseline is ready, a tick whose distress is above the running value is blended
    # with weight smooth_rise, one below it with smooth_fall (0.08: from 0.8 it halves in ~8 s and is
    # below 0.3 after ~12 s of calm speech). State probs and arousal/valence use the same weight, so
    # the state label decays with the distress. Before the baseline is ready the symmetric ``smooth``
    # applies, as in AIR1Release1. None disables (symmetric always).
    smooth_rise: float | None = 0.6
    smooth_fall: float | None = 0.08
    # The dashboard's "right now" number: rises instantly, falls with this weight (halves in ~2 s).
    instant_fall: float = 0.3
    evidence_top_k: int = 3
    adv_ref_ticks: int = 60  # memory of the caller's own w2v2 A/D/V (accepted baseline ticks only)
    adv_ref_min: int = 3
    # wav2vec2 sees only the trailing seconds: the training clips are ~3 s long, and cost grows with
    # length (~0.25 s for 3 s vs ~0.42 s for 5 s on a 4-core CPU).
    encoder_window_s: float = 3.0
    # Baseline-relative inputs (eGeMAPS __bz and wav2vec2 deltas) only once baseline_ready. Before
    # that the front end's provisional z-scores come from 3+ overlapping windows of the same few
    # seconds, so their spread is tiny and the z-scores hit the clip; training never saw such values
    # (its early-call rows have these inputs blank), and they pushed calm openings toward distress.
    baseline_inputs_when_ready_only: bool = True
    # The distress calibrator is fitted on acted corpora where ~65% of clips are distress, so its
    # output carries that base rate: ambiguous neutral speech came out at 0.55-0.8. The tracker
    # shifts the log-odds from the training base rate to this prior (Bayes prior correction; 0.5 =
    # "no prior either way"). 0.25 was chosen on half of 24 LibriSpeech neutral calls
    # (eval/calm_calls_report.md: handed-off calls 33% -> 0-17%) and checked on 40 stitched acted
    # calls (eval/decision_report.md: false handoff before distress 20% -> 0%, continue-while-
    # distressed still 0%). A monotonic shift, so AUROC is unchanged. None disables the shift.
    distress_prior: float | None = 0.25
    # Minimum speech in the window (seconds) before the first estimate of a call. A window with a
    # fraction of a second of speech after silence gave distress 1.0 on the first tick.
    first_estimate_min_speech_s: float = 1.5  # 1.5 until 2026-12-14: first-second readings set the call's mood
    # New estimates only on ticks whose latest hop is caller speech (VAD). Trailing windows right after an
    # utterance (mostly silence, or the agent's muted voice as comfort noise) scored 0.6-0.8 distress in
    # MBRR's 2026-12-14 tests while the speech itself read calm; those ticks now hold the last value.
    score_speech_hops_only: bool = True  # user 2026-12-15 09:01: readings climbed as soon as they stopped talking
    # ... and only windows at least 35% filled with speech. The first 1-2 s of each answer (window mostly
    # silence before it) scored 0.7-0.9 distress in MBRR's 2026-12-15 runs (mean 0.74 at voiced < 0.35 vs
    # 0.23 at >= 0.35) and, with rise-fast/fall-slow, set the score for the next 10-15 s.
    # 0.35 kept acted-call sensitivity (6/12 never handed off, as before; 0.5 gave 10/12) and calm calls 0/8.
    min_voiced_ratio_score: float = 0.35
    # Stutter guard (user 2026-12-15 10:25): stuttering reads as much slower speech than the caller's own
    # baseline (speech_rate z -3 to -6) with shaky voice and no extra loudness, and EMOTE scored it 0.8-1.0
    # subdued distress, which handed off at 10:18. Once the baseline is ready, a window whose speech rate z
    # is at or below stutter_rate_z while loudness z is at most stutter_max_loud_z gets no new estimate
    # (the last value holds). None disables.
    stutter_rate_z: float | None = -2.0
    stutter_max_loud_z: float = 1.0
    # Baseline freeze signal = max(distress_prob, state head's agitated + subdued share).
    feedback_uses_state_head: bool = True


class EmoteTracker:
    """Per-call EMOTE. Not thread-safe; one per worker."""

    def __init__(self, primary: Bundle | None, fallback: Bundle, encoder: W2v2Encoder | None = None,
                 cfg: TrackerConfig | None = None):
        self.primary, self.fallback, self.encoder = primary, fallback, encoder
        self.cfg = cfg or TrackerConfig()
        self.tick_ms: deque[float] = deque(maxlen=3600)
        self.reset()

    @classmethod
    def load(cls, models_dir: str | Path = MODELS_DIR, use_w2v2: bool = True,
             cfg: TrackerConfig | None = None) -> EmoteTracker:
        """Picks the w2v2 backend if its bundle and the ONNX encoder are present, else eGeMAPS."""
        from air.emote import encoder as enc

        fallback = load_bundle("egemaps", models_dir)
        primary, encoder = None, None
        if use_w2v2 and enc.available() and (Path(models_dir) / "emote_w2v2.joblib").exists():
            primary, encoder = load_bundle("w2v2", models_dir), enc.W2v2Encoder()
        return cls(primary, fallback, encoder, cfg)

    def reset(self) -> None:
        self._probs: np.ndarray | None = None
        self._av: np.ndarray | None = None
        self._distress: float | None = None
        self._now: float | None = None  # display-only "right now" value (instant rise, quick fall)
        self._detail: np.ndarray | None = None
        self._dominance: float | None = None
        self._conf = 0.0
        self._last_t: float | None = None
        self._adv_ref: deque[np.ndarray] = deque(maxlen=self.cfg.adv_ref_ticks)
        self._emb_ref: deque[np.ndarray] = deque(maxlen=self.cfg.adv_ref_ticks)
        self._ref_t: deque[float] = deque(maxlen=self.cfg.adv_ref_ticks)
        self.last_backend = "none"
        # Bounded overrides set by the EMOTE supervisor (air.emote.supervisor), call-time expiries.
        # They only ever: skip the wav2vec2 encoder (the eGeMAPS fallback EMOTE already uses when the
        # encoder is missing), or cap the reported confidence. None = off.
        self.force_fallback_until: float | None = None
        self.confidence_cap: tuple[float, float] | None = None  # (cap, until)
        self.last_diag: dict[str, float | str | None] = {}
        # this tick's unsmoothed estimate (before the EMA), for the live "right now" readout; {} on no estimate
        self.last_raw: dict[str, float | str] = {}

    def overrides_active(self, t: float) -> dict[str, bool]:
        """Which supervisor overrides apply at call time ``t``."""
        return {"fallback": self.force_fallback_until is not None and t < self.force_fallback_until,
                "low_confidence": self.confidence_cap is not None and t < self.confidence_cap[1]}

    def purge_refs(self, t0: float, t1: float) -> int:
        """Drop the caller's own wav2vec2 reference ticks from [t0, t1] (supervisor re-anchor)."""
        keep = [i for i, t in enumerate(self._ref_t) if not t0 <= t <= t1]
        removed = len(self._ref_t) - len(keep)
        if removed:
            n = self.cfg.adv_ref_ticks
            self._adv_ref = deque((self._adv_ref[i] for i in keep), maxlen=n)
            self._emb_ref = deque((self._emb_ref[i] for i in keep), maxlen=n)
            self._ref_t = deque((self._ref_t[i] for i in keep), maxlen=n)
        return removed

    # ------------------------------------------------------------------
    def update(self, obs: Observation, audio: np.ndarray | None = None) -> EmoteState:
        t0 = time.perf_counter()
        c = self.cfg
        voiced = obs.features.get("vad_voiced_ratio", obs.quality.voiced_ratio)
        enough = voiced >= c.min_voiced_ratio and any("__" in k for k in obs.features)
        if c.score_speech_hops_only and not obs.is_speech:
            enough = False
        if voiced < c.min_voiced_ratio_score:
            enough = False
        if self._probs is None and voiced * obs.window_s < c.first_estimate_min_speech_s:
            enough = False
        self.stutter_skipped = False
        if c.stutter_rate_z is not None and obs.baseline_ready and enough:
            rz, lz = obs.gauge_z.get("speech_rate"), obs.gauge_z.get("loudness")
            if (isinstance(rz, (int, float)) and rz <= c.stutter_rate_z
                    and not (isinstance(lz, (int, float)) and lz > c.stutter_max_loud_z)):
                enough, self.stutter_skipped = False, True
        dt = 1.0 if self._last_t is None else max(0.0, obs.t - self._last_t)
        self._last_t = obs.t

        ov = self.overrides_active(obs.t)
        if enough:
            out, backend = self._infer(obs, None if ov["fallback"] else audio)
            probs = out["state_probs"][0]
            av = np.array([out["arousal"][0], out["valence"][0]])
            d = self._prior_shift(float(out["distress"][0]), backend)
            if self._probs is None:
                a = 1.0
            elif obs.baseline_ready and c.smooth_rise is not None and c.smooth_fall is not None:
                a = c.smooth_rise if d >= (self._distress or 0.0) else c.smooth_fall
            else:
                a = c.smooth
            self._now = d if self._now is None or d >= self._now else c.instant_fall * d + (1 - c.instant_fall) * self._now
            self._probs = probs if self._probs is None else a * probs + (1 - a) * self._probs
            self._av = av if self._av is None else a * av + (1 - a) * self._av
            top_raw = STATE_ORDER[int(np.argmax(probs))]
            self.last_raw = {"distress_raw": d, "distress_now": float(self._now), "state_raw": top_raw.value,
                             "p_agitated_raw": float(probs[1]), "p_subdued_raw": float(probs[2])}
            self._distress = d if self._distress is None else a * d + (1 - a) * self._distress
            if "detail_probs" in out:
                q = out["detail_probs"][0]
                self._detail = q if self._detail is None else a * q + (1 - a) * self._detail
            if "dominance" in out:
                dm = float(out["dominance"][0])
                self._dominance = dm if self._dominance is None else a * dm + (1 - a) * self._dominance
            conf = float(out["p_correct"][0])
            conf *= min(1.0, voiced / c.speech_full_at)
            conf *= min(1.0, obs.audio_reliability / c.reliability_full_at)
            conf *= 1.0 if obs.baseline_ready else c.unready_baseline_factor
            conf *= 1.0 if backend == "w2v2" else c.fallback_factor
            self._conf = conf if self._conf == 0.0 else a * conf + (1 - a) * self._conf
            self.last_backend = backend
        else:
            self._conf *= c.silence_decay_per_s ** dt
            self.last_diag = {}
            self.last_raw = {}

        # supervisor's low-confidence mark: caps what is reported, never the internal estimate, so the
        # reading recovers at once when the mark expires
        conf_out = self._conf
        if ov["low_confidence"]:
            conf_out = min(conf_out, self.confidence_cap[0])  # type: ignore[index]

        if self._probs is None:  # nothing heard yet this call
            state_probs = {EmotionState.UNCERTAIN: 1.0}
            arousal = valence = 0.0
            distress, state = 0.0, EmotionState.UNCERTAIN
        else:
            conf = conf_out
            state_probs = {s: float(p) * conf for s, p in zip(STATE_ORDER, self._probs, strict=True)}
            state_probs[EmotionState.UNCERTAIN] = 1.0 - conf
            top = STATE_ORDER[int(np.argmax(self._probs))]
            state = top if conf >= c.abstain_below else EmotionState.UNCERTAIN
            arousal, valence = (float(x) for x in self._av)
            distress = float(self._distress)

        ev = {k: float(v) for k, v in obs.gauge_z.items() if v is not None and math.isfinite(v)}
        ev = dict(sorted(ev.items(), key=lambda kv: -abs(kv[1]))[: c.evidence_top_k])
        self.tick_ms.append((time.perf_counter() - t0) * 1e3)
        return EmoteState(
            call_id=obs.call_id, seq=obs.seq, t=obs.t,
            arousal=float(np.clip(arousal, -1, 1)), valence=float(np.clip(valence, -1, 1)),
            state=state, state_probs=state_probs,
            distress_prob=float(np.clip(distress, 0, 1)),
            distress_instant=(float(np.clip(self.last_raw["distress_raw"], 0, 1)) if enough and self.last_raw else None),
            confidence=float(np.clip(conf_out, 0, 1)),
            audio_reliability=obs.audio_reliability, baseline_ready=obs.baseline_ready,
            evidence=ev,
            indicators=AcousticIndicators.from_observation(obs),
            detail=self._detail_state(),
        )

    def _detail_state(self) -> EmoteDetail | None:
        if self._probs is None:
            return None
        probs, top = {}, None
        if self._detail is not None:
            probs = {s: float(p) for s, p in zip(DETAIL_ORDER, self._detail, strict=True)}
            top = DETAIL_ORDER[int(np.argmax(self._detail))]
        dom = None if self._dominance is None else float(np.clip(self._dominance, -1, 1))
        return EmoteDetail(dominance=dom, probs=probs, top=top,
                           p_agitated=float(np.clip(self._probs[1], 0, 1)),
                           p_subdued=float(np.clip(self._probs[2], 0, 1)),
                           backend=self.last_backend)

    def _prior_shift(self, p: float, backend: str) -> float:
        target = self.cfg.distress_prior
        b = self.primary if backend == "w2v2" else self.fallback
        rate = (getattr(b, "meta", None) or {}).get("distress_rate_calib")
        if target is None or rate is None or not 0.0 < rate < 1.0:
            return p
        p = min(max(p, 1e-4), 1 - 1e-4)
        z = math.log(p / (1 - p)) - math.log(rate / (1 - rate)) + math.log(target / (1 - target))
        return 1.0 / (1.0 + math.exp(-z))

    def baseline_feedback(self, state: EmoteState) -> float | None:
        """What to pass to ``FrontEnd.set_distress_feedback`` after this tick.

        Nothing until the caller's baseline is ready: an early false alarm would otherwise freeze the
        baseline before it forms, and a baseline that never forms keeps the alarm going (seen with the
        eGeMAPS fallback on stitched calls). Abstentions are not fed back either.
        """
        if not state.baseline_ready or state.state == EmotionState.UNCERTAIN:
            return None
        # Freeze on suspicion from either head: the calibrated distress probability, or the state
        # head's share for agitated + subdued distress. After the prior shift the distress head alone
        # sat below the 0.5 freeze line on much acted distress, and that audio went into the baseline.
        if not self.cfg.feedback_uses_state_head:
            return state.distress_prob
        p = state.state_probs
        known = sum(v for k, v in p.items() if k != EmotionState.UNCERTAIN)
        p_state = (p.get(EmotionState.AGITATED, 0.0) + p.get(EmotionState.SUBDUED_DISTRESS, 0.0)) / known if known > 0 else 0.0
        return max(state.distress_prob, float(p_state))

    def _infer(self, obs: Observation, audio: np.ndarray | None) -> tuple[dict, str]:
        enc_out: EncoderOutput | None = None
        if self.primary is not None and self.encoder is not None and audio is not None:
            enc_out = self.encoder(audio[-int(self.cfg.encoder_window_s * 16_000):])
        b = self.primary if enc_out is not None else self.fallback
        eg = observation_vector(obs.features, b.eg_cols)[None]
        bz = observation_vector(obs.features, bz_columns(b.eg_cols))[None] if b.use_bz else None
        early = self.cfg.baseline_inputs_when_ready_only and not obs.baseline_ready
        if bz is not None and early:
            bz = np.full_like(bz, np.nan)
        adv = emb = delta = emb_delta = None
        if enc_out is not None:
            adv = np.array([[enc_out.arousal, enc_out.dominance, enc_out.valence]])
            emb = enc_out.embedding[None]
            if len(self._adv_ref) >= self.cfg.adv_ref_min and not early:
                delta = adv - np.median(np.stack(self._adv_ref), axis=0)
                emb_delta = emb - np.median(np.stack(self._emb_ref), axis=0)
            # same acceptance rule as the front end's baseline; added after use, never self-normalised
            if obs.is_speech and not obs.baseline_frozen:
                self._adv_ref.append(adv[0])
                self._emb_ref.append(emb[0])
                self._ref_t.append(obs.t)
        X = b.matrix(eg, bz, adv, emb, delta, emb_delta)
        out = b.predict(X, adv)
        self.last_diag = self._diagnostics(b, X, adv, out)
        return out, b.backend

    def _diagnostics(self, b: Bundle, X: np.ndarray, adv: np.ndarray | None, out: dict) -> dict:
        """Cheap per-tick reliability signals for the supervisor (no extra model passes on the encoder).

        ``heads_distress``: the LightGBM distress head alone (calibrated, before the pretrained blend).
        ``w2v2_distress``: wav2vec2's own arousal / dominance / valence through the bundle's pretrained-
        only logistic (the blend's other half). Both get the same prior shift as the reported value, so
        their gap is comparable. ``w2v2_arousal`` / ``w2v2_valence``: wav2vec2's raw dimensions.
        """
        d: dict[str, float | str | None] = {"backend": b.backend, "heads_distress": None, "w2v2_distress": None,
                                            "w2v2_arousal": None, "w2v2_valence": None}
        try:
            raw = b.distress_model.predict_proba(X)[:, 1]
            heads = float(np.clip(b.distress_calibrator.predict(raw), 0.0, 1.0)[0])
            d["heads_distress"] = self._prior_shift(heads, b.backend)
            bl = getattr(b, "blend", None)
            if adv is not None:
                d["w2v2_arousal"], d["w2v2_valence"] = float(adv[0, 0]), float(adv[0, 2])
                if bl:
                    z = float((adv @ np.asarray(bl["coef"]) - bl["z_mu"])[0] / bl["z_sd"])
                    pre = 1.0 / (1.0 + math.exp(-(bl["platt"][0] * z + bl["platt"][1])))
                    d["w2v2_distress"] = self._prior_shift(pre, b.backend)
        except Exception:  # noqa: BLE001 - diagnostics must never break a tick
            pass
        return d

    def latency_summary(self) -> dict[str, float]:
        if not self.tick_ms:
            return {}
        a = np.array(self.tick_ms)
        return {"n": float(a.size), "p50_ms": float(np.percentile(a, 50)),
                "p95_ms": float(np.percentile(a, 95)), "max_ms": float(a.max())}
