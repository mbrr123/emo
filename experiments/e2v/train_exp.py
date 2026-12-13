"""Accuracy experiment: emotion2vec+ alongside / instead of wav2vec2 in EMOTE's LightGBM heads.

Same data assembly, splits, holdout rules, heads, calibration and blend formula as
``air.emote.train`` (shipped: CREMA-D + phone-band copies + CMU-MOSEI). Writes bundles to
``models/exp_e2v/`` (never models/emote) and a JSON report to ``experiments/e2v/results/``.

    python experiments/e2v/train_exp.py --sizes base large
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import air.emote.train as T
from air.emote.features import bz_columns, reference_delta
from air.emote.labels import TRAINED_STATES, sample_weight

if __name__ == "__main__":  # run as the importable module so pickled bundles load elsewhere
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import train_exp

    train_exp.main()
    sys.exit()

E2V_DIR = Path("data/interim/exp_e2v")
SET_OF = {("emote", "crema"): "crema", ("emote", "ravdess"): "ravdess", ("emote_telephone_trainval", "crema"): "crema_tel",
          ("emote_mosei", "mosei"): "mosei", ("emote_clean", "meld"): "meld_test"}
SIZES: list[str] = []

_orig_load, _orig_bz = T.load_corpus, T.add_bz


def load_corpus(data: Path, name: str) -> pd.DataFrame:
    df = _orig_load(data, name)
    s = SET_OF[(Path(data).name, name)]
    for size in SIZES:
        z = np.load(E2V_DIR / size / f"{s}.npz", allow_pickle=True)
        order = pd.Series(np.arange(len(z["clip"])), index=z["clip"])
        idx = order.reindex(df["clip"]).to_numpy()
        assert not np.isnan(idx.astype(float)).any(), f"e2v {size}/{s} missing clips"
        idx = idx.astype(int)
        df.attrs[f"e2v_{size}_emb"] = z["emb"][idx]
        sc = z["scores"][idx].astype(float)
        df.attrs[f"e2v_{size}_sc"] = np.log(np.clip(sc, 1e-4, 1))  # log-probabilities
    return df


def add_bz(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = _orig_bz(df, cols)
    ref = (df["emotion"] == "neutral").to_numpy()
    spk = df.speaker.to_numpy()
    for k in [k for k in df.attrs if k.startswith("e2v_") and not k.endswith("_delta")]:
        out.attrs[k + "_delta"] = reference_delta(df.attrs[k], spk, ref)
    return out


T.load_corpus, T.add_bz = load_corpus, add_bz


# ---------------------------------------------------------------------------- feature spec
@dataclass
class Spec:
    w2v2: bool = True  # A/D/V + embedding PCA
    e2v: str | None = None  # "base" | "large"
    delta: bool = True  # caller-relative deltas for whichever encoders are on
    blend_src: str = "adv"  # pretrained-only score for the blend: adv | e2v | both | none
    blend_w: float = 0.25


@dataclass
class ExpBundle:
    spec: Spec
    eg_cols: list[str]
    pcas: dict = field(default_factory=dict)
    columns: list[str] = field(default_factory=list)
    blend_idx: list[int] = field(default_factory=list)
    state_model: object = None
    state_temperature: float = 1.0
    distress_model: object = None
    distress_calibrator: object = None
    confidence_calibrator: object = None
    blend: dict | None = None
    meta: dict = field(default_factory=dict)

    # -- inputs from raw arrays (offline and live use the same function)
    def matrix(self, eg, bz, adv=None, adv_d=None, w_emb=None, w_emb_d=None, e_emb=None, e_sc=None,
               e_emb_d=None, e_sc_d=None) -> np.ndarray:
        n = len(eg)
        parts = [eg, bz]
        s = self.spec

        def pc(key, x):
            if x is None:
                return np.full((n, self.pcas[key].n_components_), np.nan)
            miss = ~np.isfinite(x).all(axis=1)
            z = self.pcas[key].transform(np.nan_to_num(x))
            z[miss] = np.nan
            return z

        if s.w2v2:
            parts.append(adv)
            if s.delta:
                parts.append(adv_d if adv_d is not None else np.full((n, 3), np.nan))
            parts.append(pc("w", w_emb))
            if s.delta:
                parts.append(pc("wd", w_emb_d))
        if s.e2v:
            parts += [pc("e", e_emb), e_sc]
            if s.delta:
                parts.append(e_sc_d if e_sc_d is not None else np.full((n, 9), np.nan))
                parts.append(pc("ed", e_emb_d))
        return np.hstack(parts).astype(np.float32)

    def X_of(self, df: pd.DataFrame) -> np.ndarray:
        s, a = self.spec, df.attrs
        k = f"e2v_{s.e2v}"
        return self.matrix(df[self.eg_cols].to_numpy(float), df[bz_columns(self.eg_cols)].to_numpy(float),
                           df[list(T.ADV)].to_numpy(float), df[list(T.ADV_DELTA)].to_numpy(float),
                           a["emb"], a["emb_delta"],
                           a.get(f"{k}_emb"), a.get(f"{k}_sc"), a.get(f"{k}_emb_delta"), a.get(f"{k}_sc_delta"))

    def pretrained_score(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.blend_idx].astype(float) @ np.asarray(self.blend["coef"])

    def predict(self, X: np.ndarray, adv=None) -> dict:
        logp = np.log(np.clip(self.state_model.predict_proba(X), 1e-6, 1.0)) / self.state_temperature
        p = np.exp(logp - logp.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        distress = np.clip(self.distress_calibrator.predict(self.distress_model.predict_proba(X)[:, 1]), 0, 1)
        bl = self.blend
        if bl:
            pc = np.clip(distress, 1e-4, 1 - 1e-4)
            sc = (1 - bl["w"]) * np.log(pc / (1 - pc)) / bl["l_sd"] + bl["w"] * (self.pretrained_score(X) - bl["z_mu"]) / bl["z_sd"]
            b = 1.0 / (1.0 + np.exp(-(bl["platt"][0] * sc + bl["platt"][1])))
            distress = np.where(np.isfinite(b), b, distress)
        conf = np.clip(self.confidence_calibrator.predict(p.max(axis=1)), 0, 1)
        if self.spec.w2v2:
            ia = self.columns.index("w2v2_arousal")
            ar, va = X[:, ia], X[:, ia + 2]
        else:
            ar = va = np.zeros(len(X))
        return {"state_probs": p, "distress": distress, "p_correct": conf,
                "arousal": np.clip(ar, -1, 1), "valence": np.clip(va, -1, 1)}


def fit(spec: Spec, eg_cols: list[str], tr: pd.DataFrame, cal: pd.DataFrame) -> ExpBundle:
    from sklearn.decomposition import PCA
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    b = ExpBundle(spec, eg_cols)
    A = tr.attrs
    fin = lambda x: x[np.isfinite(x).all(axis=1)]
    if spec.w2v2:
        b.pcas["w"] = PCA(T.N_PCA, random_state=T.SEED).fit(A["emb"])
        if spec.delta:
            b.pcas["wd"] = PCA(T.N_PCA, random_state=T.SEED).fit(fin(A["emb_delta"]))
    if spec.e2v:
        k = f"e2v_{spec.e2v}"
        b.pcas["e"] = PCA(T.N_PCA, random_state=T.SEED).fit(A[f"{k}_emb"])
        if spec.delta:
            b.pcas["ed"] = PCA(T.N_PCA, random_state=T.SEED).fit(fin(A[f"{k}_emb_delta"]))
    cols = list(eg_cols) + bz_columns(eg_cols)
    if spec.w2v2:
        cols += list(T.ADV) + (list(T.ADV_DELTA) if spec.delta else []) + [f"w_pc{i}" for i in range(T.N_PCA)]
        cols += [f"wd_pc{i}" for i in range(T.N_PCA)] if spec.delta else []
    if spec.e2v:
        cols += [f"e_pc{i}" for i in range(T.N_PCA)] + [f"e_sc{i}" for i in range(9)]
        cols += ([f"e_sc{i}__delta" for i in range(9)] + [f"ed_pc{i}" for i in range(T.N_PCA)]) if spec.delta else []
    b.columns = cols
    src = {"adv": list(T.ADV), "e2v": [f"e_sc{i}" for i in range(9)], "none": []}
    src["both"] = src["adv"] + src["e2v"]
    b.blend_idx = [cols.index(c) for c in src[spec.blend_src]]

    lab_tr = (tr.state.notna() & tr.has_speech).to_numpy()
    lab_cal = (cal.state.notna() & cal.has_speech).to_numpy()
    Xtr, Xcal = b.X_of(tr), b.X_of(cal)
    assert Xtr.shape[1] == len(cols)
    base_cols = [i for i, c in enumerate(cols) if c.endswith(("__bz", "__delta")) or c.startswith(("wd_", "ed_"))]
    blank = np.random.default_rng(T.SEED).random(len(Xtr)) < T.EARLY_CALL_FRACTION
    Xtr[np.ix_(blank, base_cols)] = np.nan
    ytr = tr.state[lab_tr].map({s: i for i, s in enumerate(TRAINED_STATES)}).to_numpy()
    ycal = cal.state[lab_cal].map({s: i for i, s in enumerate(TRAINED_STATES)}).to_numpy()
    w = sample_weight(tr[lab_tr])
    b.state_model = T._lgbm_clf(class_weight="balanced").fit(Xtr[lab_tr], ytr, sample_weight=w)
    b.state_temperature = T._temperature(b.state_model.predict_proba(Xcal[lab_cal]), ycal)
    b.distress_model = T._lgbm_clf().fit(Xtr[lab_tr], tr.distress[lab_tr].to_numpy(), sample_weight=w)
    raw_cal = b.distress_model.predict_proba(Xcal[lab_cal])[:, 1]
    b.distress_calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
        raw_cal, cal.distress[lab_cal].to_numpy())
    if b.blend_idx and spec.blend_w > 0:
        Ztr = Xtr[lab_tr][:, b.blend_idx].astype(float)
        ok = np.isfinite(Ztr).all(axis=1)
        lr = LogisticRegression(max_iter=1000).fit(Ztr[ok], tr.distress[lab_tr].to_numpy()[ok])
        b.blend = {"coef": lr.coef_[0].tolist()}
        refit_blend(b, cal, Xcal, lab_cal, spec.blend_w)
    logp = np.log(np.clip(b.state_model.predict_proba(Xcal[lab_cal]), 1e-6, 1)) / b.state_temperature
    p = np.exp(logp - logp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    b.confidence_calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
        p.max(1), (p.argmax(1) == ycal).astype(float))
    b.meta = {"distress_rate_calib": float(cal.distress[lab_cal].mean()), "spec": spec.__dict__,
              "n_train": int(lab_tr.sum())}
    return b


def refit_blend(b: ExpBundle, cal, Xcal, lab_cal, w: float) -> None:
    from sklearn.linear_model import LogisticRegression

    Z = Xcal[lab_cal][:, b.blend_idx].astype(float)
    good = np.isfinite(Z).all(axis=1)
    p = np.clip(b.distress_calibrator.predict(b.distress_model.predict_proba(Xcal[lab_cal])[:, 1]), 1e-4, 1 - 1e-4)
    lg = np.log(p / (1 - p))[good]
    z = Z[good] @ np.asarray(b.blend["coef"])
    b.blend.update({"w": float(w), "z_mu": float(z.mean()), "z_sd": float(z.std()), "l_sd": float(lg.std())})
    sc = (1 - w) * lg / b.blend["l_sd"] + w * (z - b.blend["z_mu"]) / b.blend["z_sd"]
    pl = LogisticRegression().fit(sc[:, None], cal.distress[lab_cal].to_numpy()[good])
    b.blend["platt"] = (float(pl.coef_[0, 0]), float(pl.intercept_[0]))


# ---------------------------------------------------------------------------- data (as air.emote.train.main)
def assemble():
    from air import holdout

    data = Path("data/interim/emote")
    crema, rav = T.load_corpus(data, "crema"), T.load_corpus(data, "ravdess")
    eg_cols = [c for c in T.egemaps_columns(list(crema.columns)) if c in rav.columns]
    crema, rav = T.add_bz(crema, eg_cols), T.add_bz(rav, eg_cols)
    crema, rav = T.mark_speech(crema, eg_cols), T.mark_speech(rav, eg_cols)
    split = T.speaker_split(crema.speaker, seed=T.SEED)
    split = type(split)(train=split.train & ~crema.speaker.isin(holdout.speakers()).to_numpy(),
                        calib=split.calib, test=split.test)
    rav = T.subset(rav, (~rav.speaker.isin(holdout.speakers())).to_numpy())
    tr, cal, te = T.subset(crema, split.train), T.subset(crema, split.calib), T.subset(crema, split.test)
    aug = T.mark_speech(T.add_bz(T.load_corpus(Path("data/interim/emote_telephone_trainval"), "crema"), eg_cols), eg_cols)
    aug["clip"] = aug["clip"] + "__tel"
    tr = T.concat(tr, T.subset(aug, aug.speaker.isin(set(tr.speaker)).to_numpy()))
    cal = T.concat(cal, T.subset(aug, aug.speaker.isin(set(cal.speaker)).to_numpy()))
    motr, mocal, mote = T.load_mosei_split(Path("data/interim/emote_mosei"), eg_cols)
    tr, cal = T.concat(tr, motr), T.concat(cal, mocal)
    holdout.assert_clean(tr.speaker.unique())
    holdout.assert_clean(cal.speaker.unique())
    mt = T.mark_speech(T.add_bz(T.load_corpus(Path("data/interim/emote_clean"), "meld"), eg_cols), eg_cols)
    tests = {"crema_test": te, "ravdess": rav, "meld_test": mt,
             "meld_test_noncast": T.subset(mt, (~mt.speaker.isin(T.MELD_CAST)).to_numpy()), "mosei_test": mote}
    return eg_cols, tr, cal, tests


VARIANTS = {
    "egemaps_fallback": lambda s: Spec(w2v2=False, e2v=None, delta=False, blend_src="none", blend_w=0),
    "shipped_repro": lambda s: Spec(w2v2=True, e2v=None, blend_src="adv"),
    "w2v2+e2v": lambda s: Spec(w2v2=True, e2v=s, blend_src="adv"),
    "w2v2+e2v_blendboth": lambda s: Spec(w2v2=True, e2v=s, blend_src="both"),
    "e2v_only": lambda s: Spec(w2v2=False, e2v=s, blend_src="e2v"),
    "e2v_only_noblend": lambda s: Spec(w2v2=False, e2v=s, blend_src="none", blend_w=0),
}
METRICS = ("distress_auroc", "quiet_distress_auroc", "agitated_auroc", "distress_false_alarm@0.5",
           "distress_recall@0.5", "distress_ece", "state_macro_f1", "distress_auroc_ci95")


def main() -> None:
    import joblib

    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["base"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--blend-sweep", default="0,0.25,0.4,0.55")
    ap.add_argument("--models", type=Path, default=Path("models/exp_e2v"))
    ap.add_argument("--out", type=Path, default=Path("experiments/e2v/results/clip_report.json"))
    a = ap.parse_args()
    SIZES[:] = a.sizes
    t0 = time.time()
    eg_cols, tr, cal, tests = assemble()
    print("data", len(tr), len(cal), {k: len(v) for k, v in tests.items()}, f"{time.time() - t0:.0f}s", flush=True)
    rep = json.loads(a.out.read_text()) if a.out.exists() else {}
    a.models.mkdir(parents=True, exist_ok=True)
    lab_cal = (cal.state.notna() & cal.has_speech).to_numpy()
    for v in a.variants:
        for size in (a.sizes if v not in ("shipped_repro", "egemaps_fallback") else [None]):
            name = v if size is None else f"{v}[{size}]"
            spec = VARIANTS[v](size)
            t1 = time.time()
            b = fit(spec, eg_cols, tr, cal)
            res = {}
            for k, d in tests.items():
                r = T.evaluate(b, d, b.X_of(d))
                res[k] = {m: r[m] for m in METRICS if m in r} | {"n": r["n_clips"]}
            if b.blend and a.blend_sweep:
                Xcal, w0 = b.X_of(cal), b.blend["w"]
                sweep = {}
                for w in (float(x) for x in a.blend_sweep.split(",")):
                    refit_blend(b, cal, Xcal, lab_cal, w)
                    sweep[w] = {k: T.evaluate(b, d, b.X_of(d))["distress_auroc"] for k, d in tests.items()}
                refit_blend(b, cal, Xcal, lab_cal, w0)
                res["blend_sweep"] = sweep
            rep[name] = res
            joblib.dump(b, a.models / f"{name}.joblib", compress=3)
            print(name, f"{time.time() - t1:.0f}s", {k: round(r["distress_auroc"], 3) for k, r in res.items() if k != "blend_sweep"},
                  flush=True)
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(rep, indent=2, default=float))


