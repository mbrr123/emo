"""Train and evaluate EMOTE's heads. Speaker-independent throughout.

    python -m air.emote.train --data data/interim/emote --models models/emote --report eval

CREMA-D actors are split into train (65 %), calibration (15 %) and test (20 %); no actor appears in
two parts. RAVDESS is never trained on: it is the cross-corpus test. Outputs:

- ``models/emote/emote_w2v2.joblib`` and ``emote_egemaps.joblib`` (bundles for ``EmoteTracker``)
- ``eval/emote_report.json`` and ``eval/emote_report.md``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from air.emote.features import bz_columns, egemaps_columns, offline_baseline_z, reference_delta
from air.emote.labels import DETAIL_PARENT, DETAIL_STATES, TRAINED_STATES, map_detail, sample_weight, speaker_split
from air.emote.model import Bundle

SEED = 0
N_PCA = 64
ADV = ("w2v2_arousal", "w2v2_dominance", "w2v2_valence")
ADV_DELTA = tuple(f"{c}__delta" for c in ADV)
EARLY_CALL_FRACTION = 0.15  # training rows with baseline features blanked, as before baseline_ready


# ---------------------------------------------------------------------------- data
def load_corpus(data: Path, name: str) -> pd.DataFrame:
    """Join labels, eGeMAPS rows and wav2vec2 arrays for one corpus."""
    lab = pd.read_csv(data / f"{name}_labels.csv")
    eg = pd.read_parquet(data / f"{name}_egemaps.parquet")
    # the front end's own __bz (from a 3 s clip, so mostly empty) is replaced by add_bz below
    eg = eg.drop(columns=[c for c in eg.columns if c.endswith("__bz")])
    w = np.load(data / f"{name}_w2v2.npz", allow_pickle=True)
    df = lab.merge(eg, on="clip", how="left")
    order = pd.Series(np.arange(len(w["clip"])), index=w["clip"])
    idx = order.reindex(df["clip"]).to_numpy()
    df[["w2v2_arousal", "w2v2_dominance", "w2v2_valence"]] = w["adv"][idx]
    df.attrs["emb"] = w["emb"][idx]
    df["corpus"] = name
    if "detail" not in df.columns:  # label tables written before the detail head existed
        df["detail"] = [map_detail(e, bool(h)) for e, h in zip(df.emotion, df.high, strict=True)]
    return df


def mark_speech(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Clips where the front end's VAD found speech. The rest give EMOTE nothing to work with live."""
    df["has_speech"] = df[cols].notna().any(axis=1)
    return df


def add_bz(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Offline baseline z-scores from each actor's neutral clips, with the live formula."""
    ref = df["emotion"] == "neutral"
    bz = offline_baseline_z(df, cols, reference=ref)
    spk, refm = df.speaker.to_numpy(), ref.to_numpy()
    delta = pd.DataFrame(reference_delta(df[list(ADV)].to_numpy(float), spk, refm),
                         index=df.index, columns=list(ADV_DELTA))
    out = pd.concat([df, bz, delta], axis=1)
    assert out.columns.is_unique
    out.attrs = {**df.attrs, "emb_delta": reference_delta(df.attrs["emb"], spk, refm)}
    return out


def subset(df: pd.DataFrame, mask) -> pd.DataFrame:
    mask = np.asarray(mask)
    d = df[mask].copy()
    d.attrs = {k: v[mask] for k, v in df.attrs.items()}
    return d


def concat(*dfs: pd.DataFrame) -> pd.DataFrame:
    """Row-concatenate frames, keeping the per-row embedding arrays in attrs aligned."""
    keys = dfs[0].attrs.keys()
    parts = []
    for d in dfs:
        d = d.copy()
        d.attrs = {}
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    out.attrs = {k: np.concatenate([d.attrs[k] for d in dfs]) for k in keys}
    return out


MELD_CAST = {f"meld_{n}" for n in ("Rachel", "Ross", "Chandler", "Monica", "Joey", "Phoebe")}


def load_meld_train(path: Path, eg_cols: list[str], calib_frac: float = 0.15):
    """MELD train features, split by dialogue into train / calibration rows (speakers overlap: the
    main cast is in every dialogue)."""
    m = mark_speech(add_bz(load_corpus(path, "meld"), eg_cols), eg_cols)
    assert not m["clip"].str.contains("meld_dev").any(), "MELD dev is the locked split"
    dia = m["sentence"].astype(str)
    rng = np.random.default_rng(SEED)
    uniq = np.array(sorted(dia.unique()))
    cal_dia = set(rng.choice(uniq, int(round(calib_frac * len(uniq))), replace=False))
    is_cal = dia.isin(cal_dia).to_numpy()
    return subset(m, ~is_cal), subset(m, is_cal)


def load_mosei_split(path: Path, eg_cols: list[str], calib_frac: float = 0.15):
    """CMU-MOSEI features split by video (one speaker each): train / calibration / development test."""
    from air.emote.labels import mosei_test_video

    m = mark_speech(add_bz(load_corpus(path, "mosei"), eg_cols), eg_cols)
    vid = m.speaker.str[len("mosei_"):]
    is_test = vid.map(mosei_test_video).to_numpy(bool)
    rng = np.random.default_rng(SEED)
    pool = np.array(sorted(set(vid[~is_test])))
    cal_v = set(rng.choice(pool, int(round(calib_frac * len(pool))), replace=False))
    is_cal = vid.isin(cal_v).to_numpy() & ~is_test
    return subset(m, ~is_test & ~is_cal), subset(m, is_cal), subset(m, is_test)


# ---------------------------------------------------------------------------- metrics
def ccc(y: np.ndarray, p: np.ndarray) -> float:
    """Lin's concordance correlation coefficient."""
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    vy, vp = y.var(), p.var()
    cov = ((y - y.mean()) * (p - p.mean())).mean()
    return float(2 * cov / (vy + vp + (y.mean() - p.mean()) ** 2))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-width bins."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def speaker_bootstrap_auc(y, p, speakers, n: int = 1000, seed: int = SEED) -> tuple[float, float]:
    """95% AUROC interval from resampling whole speakers."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    uniq = np.unique(speakers)
    by = {s: np.flatnonzero(speakers == s) for s in uniq}
    vals = []
    for _ in range(n):
        ix = np.concatenate([by[s] for s in rng.choice(uniq, len(uniq))])
        if len(np.unique(y[ix])) == 2:
            vals.append(roc_auc_score(y[ix], p[ix]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate(bundle: Bundle, df: pd.DataFrame, X: np.ndarray) -> dict:
    """Clip-level metrics for one bundle on one corpus."""
    from sklearn.metrics import balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score, roc_auc_score

    res: dict = {"n_clips_total": len(df)}
    # VAD misses: clips the front end hears as silence. Reported per state, then left out below.
    for s in TRAINED_STATES:
        res[f"vad_miss_rate_{s}"] = float(1 - df.has_speech[df.state == s].mean())
    keep = df.has_speech.to_numpy()
    df, X = df[keep], X[keep]
    adv = df[["w2v2_arousal", "w2v2_dominance", "w2v2_valence"]].to_numpy()
    out = bundle.predict(X, adv)
    res.update({"n_clips": len(df), "n_speakers": int(df.speaker.nunique())})
    res["ccc_arousal"] = ccc(df.arousal_target.to_numpy(), out["arousal"])
    res["ccc_valence"] = ccc(df.valence_target.to_numpy(), out["valence"])

    lab = df.state.notna().to_numpy()
    y_state = df.state[lab].map({s: i for i, s in enumerate(TRAINED_STATES)}).to_numpy()
    pred = out["state_probs"][lab].argmax(1)
    res["state_macro_f1"] = float(f1_score(y_state, pred, average="macro"))
    res["state_balanced_acc"] = float(balanced_accuracy_score(y_state, pred))
    res["state_confusion"] = confusion_matrix(y_state, pred, labels=[0, 1, 2]).tolist()

    if "detail_probs" in out:
        dl = df.detail.notna().to_numpy() & lab
        y_det = df.detail[dl].map({s: i for i, s in enumerate(DETAIL_STATES)}).to_numpy()
        q = out["detail_probs"][dl]
        pd_ = q.argmax(1)
        res["detail_macro_f1"] = float(f1_score(y_det, pd_, average="macro"))
        res["detail_balanced_acc"] = float(balanced_accuracy_score(y_det, pd_))
        res["detail_recall"] = {s: float((pd_[y_det == i] == i).mean()) if (y_det == i).any() else None
                                for i, s in enumerate(DETAIL_STATES)}
        res["detail_confusion"] = confusion_matrix(y_det, pd_, labels=list(range(len(DETAIL_STATES)))).tolist()
        # does the detailed top state sit inside the coarse top state? (heads are trained separately)
        parent = np.array([TRAINED_STATES.index(DETAIL_PARENT[DETAIL_STATES[i]]) for i in q.argmax(1)])
        res["detail_nests_in_state"] = float((parent == out["state_probs"][dl].argmax(1)).mean())

    y = df.distress[lab].to_numpy()
    p = out["distress"][lab]
    spk = df.speaker[lab].to_numpy()
    res["distress_auroc"] = float(roc_auc_score(y, p))
    res["distress_auroc_ci95"] = speaker_bootstrap_auc(y, p, spk)
    res["distress_brier"] = float(brier_score_loss(y, p))
    res["distress_ece"] = ece(y, p)
    st = df.state[lab].to_numpy()
    for thr in (0.5, 0.7):
        res[f"distress_recall@{thr}"] = float((p[y == 1] >= thr).mean())
        res[f"distress_false_alarm@{thr}"] = float((p[y == 0] >= thr).mean())
        res[f"quiet_distress_recall@{thr}"] = float((p[st == "subdued_distress"] >= thr).mean())
        # end to end: a quiet-distress clip the VAD missed counts as not detected
        res[f"quiet_distress_recall_e2e@{thr}"] = res[f"quiet_distress_recall@{thr}"] * (
            1 - res["vad_miss_rate_subdued_distress"])
        res[f"agitated_recall@{thr}"] = float((p[st == "agitated"] >= thr).mean())
    qm = st != "agitated"  # quiet distress vs calm only
    res["quiet_distress_auroc"] = float(roc_auc_score((st[qm] == "subdued_distress").astype(int), p[qm]))
    res["quiet_distress_auroc_ci95"] = speaker_bootstrap_auc(
        (st[qm] == "subdued_distress").astype(int), p[qm], spk[qm])
    am = st != "subdued_distress"
    res["agitated_auroc"] = float(roc_auc_score((st[am] == "agitated").astype(int), p[am]))

    # selective prediction: accuracy among clips EMOTE does not abstain on (confidence >= 0.4)
    conf = out["p_correct"][lab]
    keep = conf >= 0.4
    res["coverage@conf0.4"] = float(keep.mean())
    res["state_acc_all"] = float((pred == y_state).mean())
    res["state_acc@conf0.4"] = float((pred[keep] == y_state[keep]).mean()) if keep.any() else None
    res["confidence_ece"] = ece((pred == y_state).astype(float), conf)
    return res


# ---------------------------------------------------------------------------- fitting
# LightGBM capacity. "strong" (fewer leaves, bigger leaves, more L2, fewer columns per tree) trades a
# little in-corpus fit for less memorisation of corpus-specific cues.
REG = {
    "base": dict(n_estimators=500, num_leaves=15, min_child_samples=20, colsample_bytree=0.4, reg_lambda=1.0),
    "strong": dict(n_estimators=400, num_leaves=7, min_child_samples=60, colsample_bytree=0.3, reg_lambda=5.0),
}
REG_LEVEL = "base"
BALANCE = False
BLEND_CORPORA: tuple[str, ...] | None = None  # rows the pretrained A/D/V direction is fitted on


def _lgbm_clf(**kw):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(learning_rate=0.03, subsample=0.8, subsample_freq=1, random_state=SEED,
                          verbose=-1, **REG[REG_LEVEL], **kw)


def _lgbm_reg():
    from lightgbm import LGBMRegressor

    return LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.4, random_state=SEED,
                         verbose=-1)


def corpus_weight(df: pd.DataFrame) -> np.ndarray:
    """Give every corpus (CREMA-D, MELD; augmented copies count with their source) the same total
    weight, so the larger one does not set the decision boundary alone."""
    c = df["corpus"].to_numpy()
    names, counts = np.unique(c, return_counts=True)
    per = {n: len(c) / (len(names) * k) for n, k in zip(names, counts, strict=True)}
    return np.array([per[x] for x in c])


def _temperature(p: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    logp = np.log(np.clip(p, 1e-6, 1))

    def nll(t):
        z = logp / t
        z = z - z.max(1, keepdims=True)
        return -(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean()

    return float(minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded").x)


def fit_bundle(backend: str, use_bz: bool, eg_cols: list[str], tr: pd.DataFrame,
               cal: pd.DataFrame, use_eg: bool = True, use_delta: bool = False) -> tuple[Bundle, callable]:
    """Fit LightGBM heads on the train split and calibrate on the calibration split."""
    from sklearn.decomposition import PCA
    from sklearn.isotonic import IsotonicRegression

    pca = pca_delta = None
    if backend == "w2v2":
        pca = PCA(N_PCA, random_state=SEED).fit(tr.attrs["emb"])
    if backend == "w2v2" and use_delta:
        ed = tr.attrs["emb_delta"]
        pca_delta = PCA(N_PCA, random_state=SEED).fit(ed[np.isfinite(ed).all(axis=1)])
    cols = eg_cols if use_eg else []
    shell = Bundle(backend=backend, eg_cols=cols, use_bz=use_bz and use_eg, state_model=None,
                   state_temperature=1.0, distress_model=None, distress_calibrator=None,
                   confidence_calibrator=None, pca=pca, use_delta=use_delta,
                   pca_delta=pca_delta)

    def X_of(df: pd.DataFrame) -> np.ndarray:
        eg = df[cols].to_numpy(float) if cols else np.zeros((len(df), 0))
        bz = df[bz_columns(cols)].to_numpy(float) if shell.use_bz else None
        adv = df[list(ADV)].to_numpy(float)
        return shell.matrix(eg, bz, adv, df.attrs["emb"], df[list(ADV_DELTA)].to_numpy(float),
                            df.attrs["emb_delta"])

    lab_tr = (tr.state.notna() & tr.has_speech).to_numpy()
    lab_cal = (cal.state.notna() & cal.has_speech).to_numpy()
    Xtr, Xcal = X_of(tr), X_of(cal)
    # Early in a call the baseline is not ready and these features are missing: teach the heads that.
    base_cols = [i for i, c in enumerate(shell.columns) if c.endswith(("__bz", "__delta"))]
    if base_cols:
        blank = np.random.default_rng(SEED).random(len(Xtr)) < EARLY_CALL_FRACTION
        Xtr[np.ix_(blank, base_cols)] = np.nan
    ytr = tr.state[lab_tr].map({s: i for i, s in enumerate(TRAINED_STATES)}).to_numpy()
    ycal = cal.state[lab_cal].map({s: i for i, s in enumerate(TRAINED_STATES)}).to_numpy()
    w = sample_weight(tr[lab_tr]) * (corpus_weight(tr[lab_tr]) if BALANCE else 1.0)

    state = _lgbm_clf(class_weight="balanced").fit(Xtr[lab_tr], ytr, sample_weight=w)
    shell.state_model = state
    shell.state_temperature = _temperature(state.predict_proba(Xcal[lab_cal]), ycal)

    # richer internal head: same rows, five detailed labels (always nested in the coarse state)
    dtr = tr.detail[lab_tr].map({s: i for i, s in enumerate(DETAIL_STATES)}).to_numpy()
    dcal = cal.detail[lab_cal].map({s: i for i, s in enumerate(DETAIL_STATES)}).to_numpy()
    det = _lgbm_clf(class_weight="balanced").fit(Xtr[lab_tr], dtr, sample_weight=w)
    shell.detail_model = det
    shell.detail_temperature = _temperature(det.predict_proba(Xcal[lab_cal]), dcal)

    dist = _lgbm_clf().fit(Xtr[lab_tr], tr.distress[lab_tr].to_numpy(), sample_weight=w)
    shell.distress_model = dist
    shell.distress_calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
        dist.predict_proba(Xcal[lab_cal])[:, 1], cal.distress[lab_cal].to_numpy())

    if backend == "w2v2" and PRETRAINED_BLEND > 0:
        shell.blend = fit_blend(shell, tr, cal, Xcal, lab_cal, PRETRAINED_BLEND)

    if backend == "w2v2":
        # Arousal / valence are the pretrained model's own (MSP-Podcast, natural speech) outputs.
        # A rescale onto the acted circumplex targets is fitted for the report only: it raised CCC on
        # CREMA-D but lowered cross-corpus arousal CCC on RAVDESS, so it is not shipped.
        fits = []
        for col, tgt in (("w2v2_arousal", "arousal_target"), ("w2v2_valence", "valence_target")):
            ok = tr[[col, tgt]].notna().all(axis=1)  # MELD: clips the encoder rejected / unlabelled
            x_, y_ = tr.loc[ok, col].to_numpy(float), tr.loc[ok, tgt].to_numpy(float)
            s, _ = np.polyfit(x_, y_, 1)
            sd_ratio = y_.std() / x_.std()  # CCC rewards matching spread
            s = float(np.sign(s) * sd_ratio)
            fits.append((s, float(y_.mean() - s * x_.mean())))
        shell.meta_av_rescale = (fits[0], fits[1])
        shell.av_linear = ((1.0, 0.0), (1.0, 0.0))
    else:
        sp = tr.has_speech.to_numpy() & np.isfinite(tr.arousal_target.to_numpy(float)) \
            & np.isfinite(tr.valence_target.to_numpy(float))  # MOSEI "ambiguous" clips have no target
        shell.av_models = (_lgbm_reg().fit(Xtr[sp], tr.arousal_target.to_numpy()[sp]),
                           _lgbm_reg().fit(Xtr[sp], tr.valence_target.to_numpy()[sp]))

    # confidence: P(top state is right | calibrated top probability), on calibration speakers
    logp = np.log(np.clip(state.predict_proba(Xcal[lab_cal]), 1e-6, 1)) / shell.state_temperature
    p = np.exp(logp - logp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    shell.confidence_calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
        p.max(1), (p.argmax(1) == ycal).astype(float))
    shell.meta = {"n_train": int(lab_tr.sum()), "n_calib": int(lab_cal.sum()),
                  "train_speakers": sorted(tr.speaker.unique().tolist()),
                  "calib_speakers": sorted(cal.speaker.unique().tolist()),
                  "temperature": shell.state_temperature, "use_egemaps": use_eg,
                  # base rate the distress calibrator absorbed; EmoteTracker removes it (prior shift)
                  "distress_rate_calib": float(cal.distress[lab_cal].mean()),
                  "av_rescale_not_shipped": getattr(shell, "meta_av_rescale", None)}
    return shell, X_of


def pretrained_zero_shot(tr: pd.DataFrame, tests: dict[str, pd.DataFrame]) -> dict:
    """How far the pretrained model gets on its own, before any of our heads.

    ``-valence`` and ``arousal`` are the network's raw outputs used directly as a distress score (no
    fitting at all). ``adv_logistic`` is a 3-weight logistic regression on [arousal, dominance,
    valence] fitted on CREMA-D train: the smallest possible adaptation. Compare with the heads in
    ``variants`` to see what the domain-specific training adds. All of it is on acted speech.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    ok = tr[list(ADV)].notna().all(axis=1) & tr.state.notna()
    lr = LogisticRegression().fit(tr.loc[ok, list(ADV)].to_numpy(float), tr.distress[ok].to_numpy())
    out: dict = {"adv_logistic_coef": lr.coef_[0].tolist()}
    for name, d in tests.items():
        m = d[list(ADV)].notna().all(axis=1) & d.state.notna()
        y = d.distress[m].to_numpy()
        st = d.state[m].to_numpy()
        adv = d.loc[m, list(ADV)].to_numpy(float)
        scores = {"neg_valence": -adv[:, 2], "arousal": adv[:, 0], "adv_logistic": lr.predict_proba(adv)[:, 1]}
        r = {}
        for k, sc in scores.items():
            qm = st != "agitated"
            r[k] = {"distress_auroc": float(roc_auc_score(y, sc)),
                    "quiet_distress_auroc": float(roc_auc_score((st[qm] == "subdued_distress").astype(int), sc[qm]))}
        out[name] = r
    return out


# Weight of the pretrained-only score in the shipped distress probability. Our heads reach 0.93 AUROC
# on CREMA-D but generalise worse than the pretrained network alone (RAVDESS 0.68 vs 0.78, MELD real
# dialogue 0.63 vs 0.67). 0.25 was chosen on RAVDESS + MELD-test (development data, not the locked
# set): it gives up ~0.03 on CREMA-D and gains ~0.06 on RAVDESS and ~0.03 on MELD.
PRETRAINED_BLEND = 0.25


def fit_blend(shell: Bundle, tr: pd.DataFrame, cal: pd.DataFrame, Xcal: np.ndarray, lab_cal: np.ndarray,
              w: float) -> dict:
    """Blend (in standardised log-odds) the heads' calibrated distress with a 3-weight logistic on the
    pretrained arousal / dominance / valence, then Platt-calibrate the blend on calibration speakers."""
    from sklearn.linear_model import LogisticRegression

    ok = tr[list(ADV)].notna().all(axis=1) & tr.state.notna() & tr.has_speech
    if BLEND_CORPORA:
        ok &= tr.corpus.isin(BLEND_CORPORA)
    lr = LogisticRegression().fit(tr.loc[ok, list(ADV)].to_numpy(float), tr.distress[ok].to_numpy())
    adv = cal[list(ADV)].to_numpy(float)[lab_cal]
    good = np.isfinite(adv).all(axis=1)
    p = np.clip(shell.distress_calibrator.predict(shell.distress_model.predict_proba(Xcal[lab_cal])[:, 1]), 1e-4, 1 - 1e-4)
    lg = np.log(p / (1 - p))[good]
    z = adv[good] @ lr.coef_[0]
    blend = {"w": float(w), "coef": lr.coef_[0].tolist(), "z_mu": float(z.mean()), "z_sd": float(z.std()),
             "l_sd": float(lg.std())}
    sc = (1 - w) * lg / blend["l_sd"] + w * (z - blend["z_mu"]) / blend["z_sd"]
    platt = LogisticRegression().fit(sc[:, None], cal.distress[lab_cal].to_numpy()[good])
    blend["platt"] = (float(platt.coef_[0, 0]), float(platt.intercept_[0]))
    return blend


def raw_w2v2_ccc(df: pd.DataFrame, rescale=None) -> dict:
    """CCC of the pretrained model's own arousal/valence against the circumplex targets."""
    (sa, ia), (sv, iv) = rescale or ((1.0, 0.0), (1.0, 0.0))
    a = np.clip(sa * df.w2v2_arousal.to_numpy() + ia, -1, 1)
    v = np.clip(sv * df.w2v2_valence.to_numpy() + iv, -1, 1)
    return {"ccc_arousal": ccc(df.arousal_target.to_numpy(), a),
            "ccc_valence": ccc(df.valence_target.to_numpy(), v)}


VARIANTS = {
    # name: (backend, use_bz, use_egemaps, use_w2v2_delta)
    "egemaps": ("egemaps", False, True, False),
    "egemaps+bz": ("egemaps", True, True, False),
    "w2v2": ("w2v2", False, False, False),
    "w2v2+egemaps+bz": ("w2v2", True, True, False),
    "w2v2+egemaps+bz+w2v2delta": ("w2v2", True, True, True),
}
SHIPPED = {"w2v2": "w2v2+egemaps+bz+w2v2delta", "egemaps": "egemaps+bz"}


def main(argv: list[str] | None = None) -> None:
    """CLI: train both bundles, evaluate and write ``eval/emote_report.json``."""
    import joblib

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/interim/emote"))
    ap.add_argument("--models", type=Path, default=Path("models/emote"))
    ap.add_argument("--report", type=Path, default=Path("eval"))
    ap.add_argument("--augment", type=Path, default=None,
                    help="dir with phone-band copies of the CREMA-D train/calib actors (air.emote.benchmark.telephone); "
                         "added to training and calibration rows")
    ap.add_argument("--meld", type=Path, default=None,
                    help="dir with MELD *train* features (meld_*): natural dialogue added to training; 15%% of its "
                         "dialogues go to calibration")
    ap.add_argument("--mosei", type=Path, default=None,
                    help="dir with CMU-MOSEI features (mosei_*): videos split into train / calibration / test")
    ap.add_argument("--mosei-test-only", action="store_true", help="report MOSEI test without training on MOSEI")
    ap.add_argument("--extra-aug", type=Path, default=None,
                    help="dir with randomly augmented copies (air.emote.augment): training rows only")
    ap.add_argument("--meld-test", type=Path, default=Path("data/interim/emote_clean"),
                    help="dir with MELD test features, reported as development data (not locked)")
    ap.add_argument("--reg", choices=sorted(REG), default="base")
    ap.add_argument("--blend", type=float, default=None, help="pretrained blend weight (default PRETRAINED_BLEND)")
    ap.add_argument("--balance", action="store_true", help="equal total weight per corpus")
    ap.add_argument("--only-shipped", action="store_true", help="fit only the shipped variants")
    ap.add_argument("--blend-sweep", type=str, default="0.25,0.4,0.55,0.7",
                    help="also report the shipped w2v2 bundle at these blend weights (heads unchanged)")
    ap.add_argument("--blend-fit-on", default=None,
                    help="comma list of corpora the pretrained A/D/V direction is fitted on (default: all training rows)")
    ap.add_argument("--variant", action="append", default=None, help="fit only these variants (repeatable)")
    a = ap.parse_args(argv)
    global REG_LEVEL, PRETRAINED_BLEND, BALANCE, BLEND_CORPORA
    REG_LEVEL = a.reg
    BLEND_CORPORA = tuple(a.blend_fit_on.split(",")) if a.blend_fit_on else None
    BALANCE = a.balance
    if a.blend is not None:
        PRETRAINED_BLEND = a.blend

    crema, rav = load_corpus(a.data, "crema"), load_corpus(a.data, "ravdess")
    eg_cols = [c for c in egemaps_columns(list(crema.columns)) if c in rav.columns]
    crema, rav = add_bz(crema, eg_cols), add_bz(rav, eg_cols)
    crema, rav = mark_speech(crema, eg_cols), mark_speech(rav, eg_cols)
    split = speaker_split(crema.speaker, seed=SEED)
    # Locked demo/final-test actors (config/demo_holdout.yaml) leave the training pool. The split is
    # drawn first so the calibration and test actors stay exactly as before.
    from air import holdout

    split = type(split)(train=split.train & ~crema.speaker.isin(holdout.speakers()).to_numpy(),
                        calib=split.calib, test=split.test)
    rav = subset(rav, (~rav.speaker.isin(holdout.speakers())).to_numpy())

    tr, cal, te = subset(crema, split.train), subset(crema, split.calib), subset(crema, split.test)
    if a.augment is not None:
        aug = mark_speech(add_bz(load_corpus(a.augment, "crema"), eg_cols), eg_cols)
        aug["clip"] = aug["clip"] + "__tel"
        tr = concat(tr, subset(aug, aug.speaker.isin(set(tr.speaker)).to_numpy()))
        cal = concat(cal, subset(aug, aug.speaker.isin(set(cal.speaker)).to_numpy()))
    if a.meld is not None:
        mtr, mcal = load_meld_train(a.meld, eg_cols)
        tr, cal = concat(tr, mtr), concat(cal, mcal)
    mosei_test = None
    if a.mosei is not None:
        motr, mocal, mosei_test = load_mosei_split(a.mosei, eg_cols)
        if not a.mosei_test_only:
            tr, cal = concat(tr, motr), concat(cal, mocal)
    if a.extra_aug is not None:
        train_ids = set(tr["clip"])
        for name in ("crema", "meld"):
            if not (a.extra_aug / f"{name}_labels.csv").exists():
                continue
            x = mark_speech(add_bz(load_corpus(a.extra_aug, name), eg_cols), eg_cols)
            x = subset(x, x["clip"].isin(train_ids).to_numpy())  # never a calibration or test clip
            x["clip"] = x["clip"] + "__aug"
            tr = concat(tr, x)
    holdout.assert_clean(tr.speaker.unique())
    holdout.assert_clean(cal.speaker.unique())
    assert not set(tr.speaker[tr.corpus == "crema"]) & set(te.speaker), "CREMA-D test actor in training"
    tests = {"crema_test": te, "ravdess": rav}
    if a.meld_test is not None and (a.meld_test / "meld_labels.csv").exists():
        mt = mark_speech(add_bz(load_corpus(a.meld_test, "meld"), eg_cols), eg_cols)
        tests["meld_test"] = mt
        tests["meld_test_noncast"] = subset(mt, (~mt.speaker.isin(MELD_CAST)).to_numpy())
    if mosei_test is not None:
        tests["mosei_test"] = mosei_test
    report: dict = {
        "augmentation": None if a.augment is None else f"phone-band copies from {a.augment} added to train and calibration",
        "extra_augmentation": None if a.extra_aug is None else f"random-chain copies from {a.extra_aug} (training only)",
        "meld_train": None if a.meld is None else str(a.meld),
        "mosei_train": None if (a.mosei is None or a.mosei_test_only) else str(a.mosei),
        "regularisation": a.reg, "pretrained_blend": PRETRAINED_BLEND, "corpus_balance": a.balance,
        "blend_fit_on": BLEND_CORPORA,
        "n_train_rows": int(len(tr)), "n_calib_rows": int(len(cal)),
        "split": {"train_speakers": int(tr.speaker.nunique()), "calib_speakers": int(cal.speaker.nunique()),
                  "test_speakers": int(te.speaker.nunique()), "test_speaker_ids": sorted(te.speaker.unique())},
        "n_egemaps_features": len(eg_cols),
        "pretrained_w2v2_raw": {"crema_test": raw_w2v2_ccc(te), "ravdess": raw_w2v2_ccc(rav)},
        "pretrained_zero_shot": pretrained_zero_shot(tr, tests),
        "provenance": "acted corpora (CREMA-D, RAVDESS): test evidence only, not real-world validation",
        "variants": {},
    }
    a.models.mkdir(parents=True, exist_ok=True)
    for name, (backend, use_bz, use_eg, use_delta) in VARIANTS.items():
        if a.only_shipped and name not in SHIPPED.values():
            continue
        if a.variant and name not in a.variant:
            continue
        bundle, X_of = fit_bundle(backend, use_bz, eg_cols, tr, cal, use_eg, use_delta)
        report["variants"][name] = {k: evaluate(bundle, d, X_of(d)) for k, d in tests.items()}
        if backend == "w2v2" and name == SHIPPED["w2v2"] and a.blend_sweep:
            lab_cal = (cal.state.notna() & cal.has_speech).to_numpy()
            Xcal, chosen = X_of(cal), bundle.blend
            sweep = {}
            try:
                for w in (float(x) for x in a.blend_sweep.split(",")):
                    bundle.blend = fit_blend(bundle, tr, cal, Xcal, lab_cal, w)
                    sweep[w] = {k: {m: evaluate(bundle, d, X_of(d))[m] for m in ("distress_auroc", "quiet_distress_auroc")}
                                for k, d in tests.items()}
                    print("blend", w, {k: round(v["distress_auroc"], 3) for k, v in sweep[w].items()}, flush=True)
            except Exception as e:  # a report without the sweep beats no report
                import traceback
                traceback.print_exc()
                sweep["error"] = repr(e)
            report["blend_sweep"] = sweep
            bundle.blend = chosen
        if name == SHIPPED["w2v2"]:
            resc = bundle.meta["av_rescale_not_shipped"]
            report["w2v2_rescaled_to_proxy_not_shipped"] = {
                "fit": resc, "crema_test": raw_w2v2_ccc(te, resc), "ravdess": raw_w2v2_ccc(rav, resc)}
        for ship, vname in SHIPPED.items():
            if vname == name:
                bundle.meta["variant"] = name
                joblib.dump(bundle, a.models / f"emote_{ship}.joblib", compress=3)
        print(name, json.dumps({k: {m: round(v, 3) for m, v in r.items() if isinstance(v, float)}
                                for k, r in report["variants"][name].items()}), flush=True)
    a.report.mkdir(parents=True, exist_ok=True)
    (a.report / "emote_report.json").write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
