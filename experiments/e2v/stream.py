"""Live-path check for the experimental bundles: stitched calls, LibriSpeech neutral calls, tick latency.

ExpTracker = EmoteTracker with an ExpBundle as primary (wav2vec2 and/or emotion2vec+), the shipped
eGeMAPS bundle as fallback, and an encoder window that can reach past the 5 s front-end window.

    python experiments/e2v/stream.py stitched --bundle 'w2v2+e2v[base]' --window 3 --out ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_exp  # noqa: E402,F401  (ExpBundle class for unpickling)

from air.emote.features import bz_columns, observation_vector  # noqa: E402
from air.emote.model import EmoteTracker, TrackerConfig, load_bundle  # noqa: E402

SHIPPED_MODELS = Path("models/emote")


class ExpTracker(EmoteTracker):
    def __init__(self, bundle, fallback, cfg, w2v2=None, e2v=None):
        self.w2v2_enc, self.e2v_enc = w2v2, e2v
        super().__init__(bundle, fallback, w2v2 or e2v, cfg)
        self.enc_ms: deque = deque(maxlen=3600)

    def reset(self) -> None:
        super().reset()
        n = self.cfg.adv_ref_ticks
        self._e_ref: deque = deque(maxlen=n)
        self._s_ref: deque = deque(maxlen=n)

    def _infer(self, obs, audio):
        b, s = self.primary, self.primary.spec
        seg = None if audio is None else audio[-int(self.cfg.encoder_window_s * 16_000):]
        t0 = time.perf_counter()
        w = self.w2v2_enc(seg) if (s.w2v2 and seg is not None) else None
        e = self.e2v_enc(seg) if (s.e2v and seg is not None) else None
        self.enc_ms.append((time.perf_counter() - t0) * 1e3)
        if (s.w2v2 and w is None) or (s.e2v and e is None):
            fb = self.fallback
            eg = observation_vector(obs.features, fb.eg_cols)[None]
            bz = observation_vector(obs.features, bz_columns(fb.eg_cols))[None]
            if self.cfg.baseline_inputs_when_ready_only and not obs.baseline_ready:
                bz = np.full_like(bz, np.nan)
            out = fb.predict(fb.matrix(eg, bz, None, None))
            self.last_diag = {}
            return out, "egemaps"
        eg = observation_vector(obs.features, b.eg_cols)[None]
        bz = observation_vector(obs.features, bz_columns(b.eg_cols))[None]
        early = self.cfg.baseline_inputs_when_ready_only and not obs.baseline_ready
        if early:
            bz = np.full_like(bz, np.nan)
        kw = {}
        ready = not early and len(self._ref_t) >= self.cfg.adv_ref_min
        med = lambda q: np.median(np.stack(q), axis=0)
        if w is not None:
            adv = np.array([[w.arousal, w.dominance, w.valence]])
            kw |= {"adv": adv, "w_emb": w.embedding[None]}
            if ready:
                kw |= {"adv_d": adv - med(self._adv_ref), "w_emb_d": w.embedding[None] - med(self._emb_ref)}
        if e is not None:
            emb, sc = e[0][None], np.log(np.clip(e[1].astype(float), 1e-4, 1))[None]
            kw |= {"e_emb": emb, "e_sc": sc}
            if ready:
                kw |= {"e_emb_d": emb - med(self._e_ref), "e_sc_d": sc - med(self._s_ref)}
        if obs.is_speech and not obs.baseline_frozen:
            self._ref_t.append(obs.t)
            if w is not None:
                self._adv_ref.append(kw["adv"][0])
                self._emb_ref.append(w.embedding)
            if e is not None:
                self._e_ref.append(kw["e_emb"][0])
                self._s_ref.append(kw["e_sc"][0])
        X = b.matrix(eg, bz, **kw)
        out = b.predict(X)
        self.last_diag = {}
        return out, "w2v2"  # "w2v2" = primary backend (prior shift reads primary.meta)


def make_tracker(bundle_name: str | None, window: float, models=Path("models/exp_e2v"), prior: float = 0.25):
    import joblib

    from air.emote.encoder import W2v2Encoder

    cfg = TrackerConfig(encoder_window_s=window, distress_prior=prior)
    if bundle_name is None:  # shipped tracker (bundles from models/emote, a copy of the shipped ones)
        return EmoteTracker.load(SHIPPED_MODELS, cfg=cfg)
    b = joblib.load(models / f"{bundle_name}.joblib")
    fb = load_bundle("egemaps", SHIPPED_MODELS)
    w = W2v2Encoder(threads=4) if b.spec.w2v2 else None
    e = None
    if b.spec.e2v:
        from encoders import E2vEncoder

        e = E2vEncoder(b.spec.e2v)
    return ExpTracker(b, fb, cfg, w, e)


# ---------------------------------------------------------------------------- stitched calls
def stitched(tracker, speakers, n_calls=40, n_blocks=8, seed=8, window=3.0):
    """Same 40 calls as `air.forecast.collect --split test` (seed 7 + 1), with an audio buffer as long
    as the encoder window."""
    from air.audio import FrontEnd, load_config
    from air.emote.eval_stream import label_at, stitch
    from air.emote.labels import load_crema
    from air.forecast.collect import state_at

    df = load_crema(Path("data/raw/crema-d"))
    df = df[df.speaker.isin(speakers)].copy()
    eg = pd.read_parquet("data/interim/emote/crema_egemaps.parquet")
    speech = set(eg["clip"][eg.filter(like="__mean").notna().any(axis=1)])
    df["has_speech"] = df["clip"].isin(speech)
    rng = np.random.default_rng(seed)
    cfg = load_config()
    fe = FrontEnd("x", cfg)
    hop = int(cfg.hop_s * cfg.sample_rate)
    nbuf = int(max(window, cfg.window_s) * cfg.sample_rate)
    rows = []
    for c in range(n_calls):
        spk = rng.choice(sorted(df.speaker.unique()))
        d = df[df.speaker == spk]
        rs = lambda: int(rng.integers(1 << 31))
        neu = d[(d.emotion == "neutral") & d.has_speech].sample(4, random_state=rs())
        blocks, used = [neu], set(neu.index)
        for _ in range(n_blocks):
            state = rng.choice(["calm", "agitated", "subdued_distress"])
            pool = d[(d.state == state) & d.has_speech & ~d.index.isin(used)]
            if len(pool) < 3:
                continue
            bl = pool.sample(3, random_state=rs())
            used |= set(bl.index)
            blocks.append(bl)
        x, spans = stitch(blocks, rng)
        call = f"{spk}-{c}"
        fe.reset(call)
        tracker.reset()
        buf = np.zeros(0, np.float32)
        for j in range(0, len(x) - hop + 1, hop):
            h = x[j: j + hop]
            buf = np.concatenate([buf, h])[-nbuf:]
            obs = fe.process_hop(h)
            st = tracker.update(obs, buf)
            fe.set_distress_feedback(tracker.baseline_feedback(st))
            ws, _ = label_at(spans, obs.t - obs.window_s, obs.t)
            ws8, _ = label_at(spans, obs.t - window, obs.t)
            rows.append({"call": call, "speaker": spk, "t": obs.t, "state_now": state_at(spans, obs.t),
                         "state_window": ws, "state_encwin": ws8, "distress_prob": st.distress_prob,
                         "arousal": st.arousal, "valence": st.valence, "confidence": st.confidence,
                         "audio_reliability": st.audio_reliability, "baseline_ready": st.baseline_ready,
                         "pred": st.state.value, "emote_state": st.model_dump_json()})
        print("call", c, flush=True)
    return pd.DataFrame(rows)


def stitched_metrics(t: pd.DataFrame) -> dict:
    from sklearn.metrics import roc_auc_score

    from air.evaluation.decisions import run as decisions_run

    DIST = {"agitated", "subdued_distress"}
    out = {}
    pure = t[t.state_window.notna()]
    out["auroc_pure_windows"] = float(roc_auc_score(pure.state_window.isin(DIST), pure.distress_prob))
    pr = pure[pure.baseline_ready]
    out["auroc_pure_baseline_ready"] = float(roc_auc_score(pr.state_window.isin(DIST), pr.distress_prob))
    a = t[t.state_now.notna()]
    out["auroc_all_ticks"] = float(roc_auc_score(a.state_now.isin(DIST), a.distress_prob))
    peak = t.groupby("call").distress_prob.max()
    out["calls_peak_ge_0.7"] = float((peak >= 0.7).mean())
    try:
        rep = decisions_run(t, ci=False)
        out["decisions_emote_v2"] = rep.get("results", rep).get("emote/ranker_v2", rep)
    except Exception as e:  # noqa: BLE001
        out["decisions_error"] = repr(e)
    return out


def calm(tracker, n=40, seconds=90.0):
    """LibriSpeech dev-clean neutral calls (same 40 as air.evaluation.calm_calls), prior 0.25."""
    from air.audio import FrontEnd, load_config
    from air.evaluation.calm_calls import build_call, run_call, speaker_files, summary

    rng = np.random.default_rng(0)
    spk = speaker_files(Path("data/raw/librispeech/LibriSpeech/dev-clean"))
    names = sorted(spk)[:n]
    rng.permutation(len(names))
    fe = FrontEnd("x", load_config())
    rows = []
    for nm in names:
        x = build_call(spk[nm], seconds, rng)
        rows += run_call(x, f"ls_{nm}", tracker, fe, 0.25)
    return summary(pd.DataFrame(rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["stitched", "calm"])
    ap.add_argument("--bundle", default=None, help="models/exp_e2v/<name>.joblib; omit = shipped")
    ap.add_argument("--window", type=float, default=3.0)
    ap.add_argument("--smooth", type=float, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tr = make_tracker(a.bundle, a.window)
    if a.smooth is not None:
        tr.cfg.smooth = a.smooth
    t0 = time.time()
    if a.what == "stitched":
        speakers = json.loads(Path("eval/emote_report.json").read_text())["split"]["test_speaker_ids"]
        ticks = stitched(tr, speakers, window=a.window)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        ticks.to_parquet(a.out.with_suffix(".parquet"))
        res = stitched_metrics(ticks)
    else:
        res = calm(tr)
    res["tick_latency"] = tr.latency_summary()
    em = np.array(getattr(tr, "enc_ms", []) or [np.nan])
    res["encoder_ms_p50_p95"] = [float(np.nanpercentile(em, 50)), float(np.nanpercentile(em, 95))]
    res["wall_s"] = time.time() - t0
    res["bundle"], res["window"] = a.bundle or "shipped", a.window
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, default=float))


if __name__ == "__main__":
    main()
