"""Score the frozen release (AIR1Release1) on the locked holdout, against the judges' success metrics.

Everything here is evaluation only: nothing is fitted on the locked set (``config/demo_holdout.yaml``),
no threshold or prior is chosen on it, and the shipped bundles in ``models/emote`` are loaded as-is.
The one thing that is fitted is the text-only baseline for the content-invariance test, and it is
fitted on CREMA-D *training* actors' labels and transcripts only (no audio).

    python -m air.evaluation.judging extract      # holdout features, clean + telephone (~40 min, 4 cores)
    python -m air.evaluation.judging score        # metrics -> eval/judging/results.json
    python -m air.evaluation.judging calls        # full live stack on LibriSpeech test-clean + 5 demo calls
    python -m air.evaluation.judging render       # eval/RESULTS.md

Sets (``extract``):

- ``crema_locked``: the 8 CREMA-D actors reserved on 2026-12-12 (never trained, tuned or calibrated on).
- ``crema_unseen18``: the 18 CREMA-D test actors. Never trained on, but used on 2026-12-12 to tune the
  decision thresholds, so they are *not* clean for headline numbers. Used only to give the fairness
  breakdown more speakers (reported separately, and labelled).
- ``ravdess_locked``: RAVDESS actors 19-24.
- ``meld_locked``: the MELD dev split (TV dialogue; utterance-level holdout, the main cast also appears
  in training).

Labels on acted corpora are proxies: the state is the acted emotion mapped by ``air.emote.labels``, and
the arousal / valence targets are circumplex coordinates of that emotion, not rated dimensions.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from air import holdout
from air.emote.labels import DETAIL_STATES, TRAINED_STATES, load_crema, load_meld, load_ravdess

OUT = Path("eval/judging")
DATA = Path("data/interim/judging")
SEED = 0
FARS = (0.05, 0.10, 0.20)

# The 12 CREMA-D sentences (CREMA-D README). Used only by the text-only baseline.
CREMA_SENTENCES = {
    "IEO": "It's eleven o'clock",
    "TIE": "That is exactly what happened",
    "IOM": "I'm on my way to the meeting",
    "IWW": "I wonder what this is about",
    "TAI": "The airplane is almost full",
    "MTI": "Maybe tomorrow it will be cold",
    "IWL": "I would like a new alarm clock",
    "ITH": "I think I have a doctor's appointment",
    "DFA": "Don't forget a jacket",
    "ITS": "I think I've seen this before",
    "TSI": "The surface is slick",
    "WSI": "We'll stop in a couple of minutes",
}


# ---------------------------------------------------------------------------- extraction
def holdout_tables(crema_root: Path, ravdess_root: Path, meld_root: Path,
                   corpora=("crema", "ravdess", "meld")) -> dict[str, pd.DataFrame]:
    """Clip tables for every holdout set (paths included)."""
    rep = json.loads(Path("eval/emote_report.json").read_text())
    unseen18 = set(rep["split"]["test_speaker_ids"])
    locked = set(holdout.config()["crema_d"]["speakers"])
    assert not (unseen18 & locked)
    tabs = {}
    if "crema" in corpora:
        c = load_crema(crema_root)
        c = c[c.speaker.isin(locked | unseen18)].copy()
        c["subset"] = np.where(c.speaker.isin(locked), "locked", "unseen18")
        tabs["crema"] = c
    if "ravdess" in corpora:
        r = load_ravdess(ravdess_root)
        tabs["ravdess"] = r[r.speaker.isin(holdout.config()["ravdess"]["speakers"])].copy()
    if "meld" in corpora:
        tabs["meld"] = load_meld(meld_root, split="dev")
    return tabs


def cmd_extract(a) -> None:
    from air.emote.benchmark import CHANNELS, extract

    tabs = holdout_tables(a.crema, a.ravdess, a.meld, a.corpora)
    for ch in a.channels:
        sel = {k: v for k, v in tabs.items() if k in a.corpora}
        for name, t in sel.items():
            print(f"[{ch}] {name}: {len(t)} clips, {t.speaker.nunique()} speakers", flush=True)
            extract({name: t}, DATA / ch, CHANNELS[ch])


# ---------------------------------------------------------------------------- metrics
def ccc(y: np.ndarray, p: np.ndarray) -> float:
    from air.emote.train import ccc as _ccc

    return _ccc(y, p)


def uar(y: np.ndarray, pred: np.ndarray, k: int) -> float:
    """Unweighted average recall over the classes present in ``y``."""
    rec = [(pred[y == i] == i).mean() for i in range(k) if (y == i).any()]
    return float(np.mean(rec))


def recall_at_far(y: np.ndarray, p: np.ndarray, far: float) -> tuple[float, float]:
    """Recall (TPR) at false-alarm rate ``far``, read off the ROC curve with linear interpolation
    between operating points (ties are broken at random, so a score with no information gives recall
    = far). Also returns the score threshold nearest that point."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thr = roc_curve(y, p)
    rec = float(np.interp(far, fpr, tpr))
    i = int(np.searchsorted(fpr, far, side="right") - 1)
    return rec, float(thr[max(i, 0)])


def speaker_boot(fn, df: pd.DataFrame, n: int = 1000, seed: int = SEED) -> tuple[float, float]:
    """95% interval of ``fn(df_resampled)`` from resampling whole speakers."""
    rng = np.random.default_rng(seed)
    spk = df.speaker.to_numpy()
    uniq = np.unique(spk)
    by = {s: np.flatnonzero(spk == s) for s in uniq}
    vals = []
    for _ in range(n):
        ix = np.concatenate([by[s] for s in rng.choice(uniq, len(uniq))])
        try:
            v = fn(df.iloc[ix])
        except ValueError:
            continue
        if v is not None and np.isfinite(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def prior_shift(p: np.ndarray, rate: float | None, target: float | None = 0.25) -> np.ndarray:
    """The tracker's Bayes prior correction (``EmoteTracker._prior_shift``), vectorised."""
    if target is None or rate is None or not 0 < rate < 1:
        return p
    p = np.clip(p, 1e-4, 1 - 1e-4)
    z = np.log(p / (1 - p)) - math.log(rate / (1 - rate)) + math.log(target / (1 - target))
    return 1 / (1 + np.exp(-z))


# ---------------------------------------------------------------------------- predictions
def predict_corpus(data: Path, name: str, models: Path) -> pd.DataFrame:
    """One row per clip: labels plus both shipped bundles' outputs and simple baselines."""
    import joblib

    from air.emote.features import bz_columns
    from air.emote.train import ADV, ADV_DELTA, add_bz, load_corpus, mark_speech

    df = load_corpus(data, name)
    lab = pd.read_csv(data / f"{name}_labels.csv")
    if "subset" in lab:
        df["subset"] = df["clip"].map(lab.set_index("clip").subset)
    out = None
    for ship in ("w2v2", "egemaps"):
        b = joblib.load(models / f"emote_{ship}.joblib")
        cols = b.eg_cols
        d = mark_speech(add_bz(df, cols), cols)
        eg = d[cols].to_numpy(float)
        bz = d[bz_columns(cols)].to_numpy(float) if b.use_bz else None
        X = b.matrix(eg, bz, d[list(ADV)].to_numpy(float), d.attrs["emb"],
                     d[list(ADV_DELTA)].to_numpy(float), d.attrs["emb_delta"])
        adv = d[list(ADV)].to_numpy(float)
        ok = np.isfinite(adv).all(axis=1) if ship == "w2v2" else np.ones(len(d), bool)
        pr = b.predict(np.where(ok[:, None], X, 0), np.nan_to_num(adv))
        if out is None:
            keep = ["clip", "speaker", "sentence", "emotion", "high", "state", "detail", "distress",
                    "quiet_distress", "arousal_target", "valence_target", "has_speech"]
            out = d[[c for c in keep + ["subset"] if c in d]].copy().reset_index(drop=True)
            # simple no-training baselines from the speaker's own neutral clips (median / MAD, unclipped):
            # signed loudness z (arousal proxy) and the summed |z| of loudness and pitch (any departure
            # from the caller's calm voice = distress)
            ref = (d["emotion"] == "neutral").to_numpy()
            zs = {}
            for col, key in (("Loudness_sma3__mean", "loud"), ("F0semitoneFrom27.5Hz_sma3nz__mean", "f0")):
                x = d[col].to_numpy(float) if col in d else np.full(len(d), np.nan)
                z = np.full(len(d), np.nan)
                for spk in np.unique(d.speaker):
                    m = (d.speaker == spk).to_numpy()
                    r = x[m & ref]
                    r = r[np.isfinite(r)]
                    if len(r) >= 3:
                        med = np.median(r)
                        mad = max(np.median(np.abs(r - med)) * 1.4826, 1e-3)
                        z[m] = (x[m] - med) / mad
                zs[key] = z
            out["base_loudness_z"] = zs["loud"]
            out["base_deviation"] = np.abs(zs["loud"]) + np.abs(np.nan_to_num(zs["f0"]))
        rate = (b.meta or {}).get("distress_rate_calib")
        out[f"{ship}_distress_raw"] = np.where(ok, pr["distress"], np.nan)
        out[f"{ship}_distress"] = np.where(ok, prior_shift(pr["distress"], rate), np.nan)
        out[f"{ship}_arousal"] = np.where(ok, pr["arousal"], np.nan)
        out[f"{ship}_valence"] = np.where(ok, pr["valence"], np.nan)
        out[f"{ship}_state"] = np.where(ok, pr["state_probs"].argmax(1), -1)
        if "detail_probs" in pr:
            out[f"{ship}_detail"] = np.where(ok, pr["detail_probs"].argmax(1), -1)
        if ship == "w2v2":
            out["pre_arousal"], out["pre_valence"] = adv[:, 0], adv[:, 2]  # raw pretrained, -1..1
    out["corpus"] = name
    out.attrs = {}
    return out


# ---------------------------------------------------------------------------- scoring
def score_block(df: pd.DataFrame, ship: str = "w2v2") -> dict:
    """All clip-level metrics for one set of clips (speech-detected clips only)."""
    from sklearn.metrics import roc_auc_score

    r: dict = {"n_clips_total": int(len(df))}
    lab_all = df.state.notna()
    r["vad_miss_rate"] = float(1 - df.has_speech[lab_all].mean())
    d = df[df.has_speech & df[f"{ship}_distress"].notna()]
    r["n_clips"], r["n_speakers"] = int(len(d)), int(d.speaker.nunique())

    # CCC (proxy targets)
    for dim in ("arousal", "valence"):
        m = d[f"{dim}_target"].notna()
        r[f"ccc_{dim}"] = ccc(d[f"{dim}_target"][m].to_numpy(), d[f"{ship}_{dim}"][m].to_numpy())
        r[f"ccc_{dim}_ci95"] = speaker_boot(
            lambda g, dim=dim: ccc(g[f"{dim}_target"].to_numpy(float), g[f"{ship}_{dim}"].to_numpy(float)), d[m])
    # UAR, 3 coarse states and 5 detailed states
    s = d[d.state.notna()]
    ys = s.state.map({k: i for i, k in enumerate(TRAINED_STATES)}).to_numpy()
    r["uar_3state"] = uar(ys, s[f"{ship}_state"].to_numpy(), 3)
    r["uar_3state_ci95"] = speaker_boot(
        lambda g: uar(g.state.map({k: i for i, k in enumerate(TRAINED_STATES)}).to_numpy(),
                      g[f"{ship}_state"].to_numpy(), 3), s)
    r["uar_3state_chance"] = 1 / 3
    r["recall_3state"] = {k: float((s[f"{ship}_state"].to_numpy()[ys == i] == i).mean())
                          for i, k in enumerate(TRAINED_STATES) if (ys == i).any()}
    if f"{ship}_detail" in d:
        dd = d[d.detail.notna()]
        yd = dd.detail.map({k: i for i, k in enumerate(DETAIL_STATES)}).to_numpy()
        r["uar_5state"] = uar(yd, dd[f"{ship}_detail"].to_numpy(), 5)
        r["uar_5state_ci95"] = speaker_boot(
            lambda g: uar(g.detail.map({k: i for i, k in enumerate(DETAIL_STATES)}).to_numpy(),
                          g[f"{ship}_detail"].to_numpy(), 5), dd)
        r["uar_5state_chance"] = 1 / len(np.unique(yd))
        r["recall_5state"] = {k: float((dd[f"{ship}_detail"].to_numpy()[yd == i] == i).mean())
                              for i, k in enumerate(DETAIL_STATES) if (yd == i).any()}
        r["confusion_5state"] = pd.crosstab(dd.detail, dd[f"{ship}_detail"].map(dict(enumerate(DETAIL_STATES)))
                                            ).to_dict()
    # Distress
    y, p = s.distress.to_numpy(), s[f"{ship}_distress"].to_numpy()
    if len(np.unique(y)) == 2:
        r["distress_auroc"] = float(roc_auc_score(y, p))
        r["distress_auroc_ci95"] = speaker_boot(lambda g: roc_auc_score(g.distress, g[f"{ship}_distress"]), s)
        for far in FARS:
            rec, thr = recall_at_far(y, p, far)
            r[f"recall@far{far:.2f}"] = rec
            r[f"recall@far{far:.2f}_ci95"] = speaker_boot(
                lambda g, far=far: recall_at_far(g.distress.to_numpy(), g[f"{ship}_distress"].to_numpy(), far)[0], s)
        st = s.state.to_numpy()
        for thr in (0.4, 0.7):  # shipped de-escalate / handoff thresholds (chosen before this test)
            r[f"recall@thr{thr}"] = float((p[y == 1] >= thr).mean())
            r[f"far@thr{thr}"] = float((p[y == 0] >= thr).mean())
            r[f"quiet_recall@thr{thr}"] = float((p[st == "subdued_distress"] >= thr).mean())
            r[f"agitated_recall@thr{thr}"] = float((p[st == "agitated"] >= thr).mean())
        qm = st != "agitated"
        r["quiet_distress_auroc"] = float(roc_auc_score(st[qm] == "subdued_distress", p[qm]))
    else:
        r["distress_rate"] = float(y.mean())
        for thr in (0.4, 0.7):
            r[f"far@thr{thr}"] = float((p[y == 0] >= thr).mean()) if (y == 0).any() else None
    return r


def baselines_block(df: pd.DataFrame) -> dict:
    """Simple baselines on the same clips: chance, loudness-vs-own-baseline (no training), and the
    shipped eGeMAPS-only fallback (classical features)."""
    from sklearn.metrics import roc_auc_score

    d = df[df.has_speech & df.state.notna()]
    r: dict = {}
    y = d.distress.to_numpy()
    lz = d.base_loudness_z.to_numpy(float)
    dev = d.base_deviation.to_numpy(float)
    m = np.isfinite(lz) & np.isfinite(dev)
    if len(np.unique(y)) == 2 and m.sum() > 10:
        r["deviation_distress_auroc"] = float(roc_auc_score(y[m], dev[m]))
        for far in FARS:
            r[f"deviation_recall@far{far:.2f}"] = recall_at_far(y[m], dev[m], far)[0]
        r["loudness_distress_auroc"] = float(roc_auc_score(y[m], lz[m]))
        r["loudness_ccc_arousal"] = ccc(d.arousal_target.to_numpy(float)[m], np.tanh(lz[m] / 3))
        r["pretrained_ccc_arousal"] = ccc(d.arousal_target.to_numpy(float), d.pre_arousal.to_numpy(float))
        r["pretrained_ccc_valence"] = ccc(d.valence_target.to_numpy(float), d.pre_valence.to_numpy(float))
        r["chance_recall@far"] = {f"{f:.2f}": f for f in FARS}
    r["egemaps_fallback"] = score_block(df, "egemaps")
    return r


def content_invariance(crema_pred: pd.DataFrame, crema_root: Path) -> dict:
    """CREMA-D matched-text test.

    1. Text-only model: bag-of-words logistic regression on the transcript, trained on CREMA-D
       training actors (labels and sentence text only, no audio), scored on the locked actors.
    2. Our model per sentence: if it used words, accuracy would swing with the sentence; it should not.
    3. Leakage probe: can the sentence (i.e. the words) be recovered from EMOTE's outputs? Chance = 1/12.
    """
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict

    allc = load_crema(crema_root)
    allc = allc[allc.state.notna()]
    tr = allc[~allc.speaker.isin(set(crema_pred.speaker))]
    holdout.assert_clean(tr.speaker.unique())
    te = crema_pred[(crema_pred.subset == "locked") & crema_pred.state.notna() & crema_pred.has_speech].copy()
    vec = CountVectorizer(ngram_range=(1, 2))
    Xtr = vec.fit_transform(tr.sentence.map(CREMA_SENTENCES))
    Xte = vec.transform(te.sentence.map(CREMA_SENTENCES))
    r: dict = {"n_train_clips_text": int(len(tr)), "n_test_clips": int(len(te))}
    clf = LogisticRegression(max_iter=2000).fit(Xtr, tr.distress)
    pt = clf.predict_proba(Xte)[:, 1]
    r["text_only_distress_auroc"] = float(roc_auc_score(te.distress, pt))
    r["text_only_recall@far0.10"] = recall_at_far(te.distress.to_numpy(), pt, 0.10)[0]
    clf3 = LogisticRegression(max_iter=2000).fit(Xtr, tr.state.map({k: i for i, k in enumerate(TRAINED_STATES)}))
    yt = te.state.map({k: i for i, k in enumerate(TRAINED_STATES)}).to_numpy()
    r["text_only_uar_3state"] = uar(yt, clf3.predict(Xte), 3)
    r["audio_distress_auroc"] = float(roc_auc_score(te.distress, te.w2v2_distress))
    r["audio_uar_3state"] = uar(yt, te.w2v2_state.to_numpy(), 3)
    # per sentence
    per = {}
    for snt, g in te.groupby("sentence"):
        if g.distress.nunique() == 2:
            per[snt] = {"n": int(len(g)), "distress_auroc": float(roc_auc_score(g.distress, g.w2v2_distress)),
                        "uar_3state": uar(g.state.map({k: i for i, k in enumerate(TRAINED_STATES)}).to_numpy(),
                                          g.w2v2_state.to_numpy(), 3)}
    r["per_sentence"] = per
    a = np.array([v["distress_auroc"] for v in per.values()])
    r["per_sentence_auroc_min_max_sd"] = [float(a.min()), float(a.max()), float(a.std())]
    # leakage probe on EMOTE's outputs (what the decision layer sees)
    feats = te[["w2v2_distress", "w2v2_arousal", "w2v2_valence"]].to_numpy(float)
    feats = np.hstack([feats, np.eye(3)[te.w2v2_state.to_numpy().clip(0)]])
    ys = te.sentence.astype("category").cat.codes.to_numpy()
    cv = GroupKFold(n_splits=min(4, te.speaker.nunique()))
    k = len(np.unique(ys))
    pred = cross_val_predict(LogisticRegression(max_iter=2000, class_weight="balanced"), feats, ys,
                             groups=te.speaker, cv=cv)
    r["sentence_from_outputs_uar"] = uar(ys, pred, k)
    r["sentence_chance_uar"] = float(1 / k)
    # disclosure: the pretrained encoder's pooled embedding does carry phonetic content
    emb = np.load(DATA / "clean" / "crema_w2v2.npz", allow_pickle=True)
    pos = pd.Series(np.arange(len(emb["clip"])), index=emb["clip"])
    E = emb["emb"][pos.reindex(te["clip"]).to_numpy()]
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    probe = make_pipeline(StandardScaler(), PCA(64, random_state=SEED),
                          LogisticRegression(max_iter=3000, class_weight="balanced"))
    pe = cross_val_predict(probe, E, ys, groups=te.speaker, cv=cv)
    r["sentence_from_encoder_embedding_uar"] = uar(ys, pe, k)
    # does the distress score move with the words? mean score per sentence on calm clips only
    calm = te[te.state == "calm"]
    r["calm_distress_mean_by_sentence"] = calm.groupby("sentence").w2v2_distress.mean().round(3).to_dict()
    return r


def fairness(pred: pd.DataFrame, demo_csv: Path) -> dict:
    """Per-group distress AUROC, recall at the shipped de-escalate threshold and 3-state UAR, with
    speaker-bootstrap CIs, plus the gap (max - min) between groups."""
    from sklearn.metrics import roc_auc_score

    dem = pd.read_csv(demo_csv)
    dem["speaker"] = "crema_" + dem.ActorID.astype(str)
    dem["age_band"] = pd.cut(dem.Age, [0, 29, 49, 120], labels=["<30", "30-49", "50+"]).astype(str)
    dem["race_group"] = np.where(dem.Race == "Caucasian", "Caucasian", "African American / Asian")
    d = pred.merge(dem[["speaker", "Sex", "age_band", "race_group"]], on="speaker", how="left")
    d = d[d.has_speech & d.state.notna()]
    mapping = {k: i for i, k in enumerate(TRAINED_STATES)}

    def metrics(g: pd.DataFrame) -> dict:
        y, p = g.distress.to_numpy(), g.w2v2_distress.to_numpy()
        out = {"n_speakers": int(g.speaker.nunique()), "n_clips": int(len(g)),
               "distress_auroc": float(roc_auc_score(y, p)),
               "distress_auroc_ci95": speaker_boot(lambda h: roc_auc_score(h.distress, h.w2v2_distress), g),
               "recall@thr0.4": float((p[y == 1] >= 0.4).mean()),
               "far@thr0.4": float((p[y == 0] >= 0.4).mean()),
               "uar_3state": uar(g.state.map(mapping).to_numpy(), g.w2v2_state.to_numpy(), 3)}
        out["uar_3state_ci95"] = speaker_boot(lambda h: uar(h.state.map(mapping).to_numpy(), h.w2v2_state.to_numpy(), 3), g)
        out["recall@thr0.4_ci95"] = speaker_boot(
            lambda h: float((h.w2v2_distress[h.distress == 1] >= 0.4).mean()), g)
        return out

    res: dict = {}
    for scope, g0 in (("locked8", d[d.subset == "locked"]), ("unseen26", d)):
        res[scope] = {}
        for attr in ("Sex", "age_band", "race_group"):
            groups = {k: metrics(g) for k, g in g0.groupby(attr) if g.speaker.nunique() >= 1}
            gap = {m: float(max(v[m] for v in groups.values()) - min(v[m] for v in groups.values()))
                   for m in ("distress_auroc", "recall@thr0.4", "far@thr0.4", "uar_3state")}
            # bootstrap CI of the AUROC gap between the two largest groups
            big = sorted(groups, key=lambda k: -groups[k]["n_speakers"])[:2]
            if len(big) == 2:
                ga, gb = g0[g0[attr] == big[0]], g0[g0[attr] == big[1]]

                vals = _gap_boot(ga, gb)
                gap["auroc_gap_ci95"] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
                gap["auroc_gap_groups"] = big
            res[scope][attr] = {"groups": groups, "gap": gap}
    return res


def _resample_speakers(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    u = df.speaker.unique()
    return pd.concat([df[df.speaker == s] for s in rng.choice(u, len(u))])


def _gap_boot(ga: pd.DataFrame, gb: pd.DataFrame, n: int = 300) -> list[float]:
    """Bootstrap draws of AUROC(ga) - AUROC(gb), resampling speakers within each group."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        a_, b_ = _resample_speakers(ga, rng), _resample_speakers(gb, rng)
        if a_.distress.nunique() == 2 and b_.distress.nunique() == 2:
            vals.append(roc_auc_score(a_.distress, a_.w2v2_distress) - roc_auc_score(b_.distress, b_.w2v2_distress))
    return vals


def ravdess_gender(pred: pd.DataFrame) -> dict:
    """RAVDESS: odd actor numbers are male, even are female."""
    from sklearn.metrics import roc_auc_score

    d = pred[pred.has_speech & pred.state.notna()].copy()
    d["Sex"] = np.where(d.speaker.str[-2:].astype(int) % 2 == 1, "Male", "Female")
    return {k: {"n_speakers": int(g.speaker.nunique()), "distress_auroc": float(roc_auc_score(g.distress, g.w2v2_distress)),
                "recall@thr0.4": float((g.w2v2_distress[g.distress == 1] >= 0.4).mean())}
            for k, g in d.groupby("Sex")}


def cmd_score(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {"release": "AIR1Release1 (a85d3e1)", "models": str(a.models)}
    preds = {}
    for ch in ("clean", "telephone"):
        for name in ("crema", "ravdess", "meld"):
            if (DATA / ch / f"{name}_egemaps.parquet").exists():
                p = predict_corpus(DATA / ch, name, a.models)
                p.to_parquet(OUT / f"pred_{ch}_{name}.parquet")
                preds[(ch, name)] = p
                print("predicted", ch, name, len(p), flush=True)
    for (ch, name), p in preds.items():
        if name == "crema":
            sets = {"crema_locked": p[p.subset == "locked"], "crema_unseen18": p[p.subset == "unseen18"]}
        else:
            sets = {f"{name}_locked": p}
        for sname, sp in sets.items():
            key = f"{ch}/{sname}"
            res[key] = {"w2v2": score_block(sp), "baselines": baselines_block(sp)}
            print(key, {k: round(v, 3) for k, v in res[key]["w2v2"].items() if isinstance(v, float)}, flush=True)
    if ("clean", "crema") in preds:
        res["content_invariance"] = content_invariance(preds[("clean", "crema")], a.crema)
        res["fairness_crema"] = fairness(preds[("clean", "crema")], a.crema / "VideoDemographics.csv")
    if ("clean", "ravdess") in preds:
        res["fairness_ravdess_sex"] = ravdess_gender(preds[("clean", "ravdess")])
    if ("clean", "crema") in preds:
        res["ccc_blend_ablation"] = ccc_blend_ablation(preds)
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=_json))
    print("wrote", OUT / "results.json")


def ccc_blend_ablation(preds: dict) -> dict:
    """Could a fixed linear blend / rescale of the two shipped backends' arousal and valence raise CCC?
    Fitted on the 18 CREMA-D test actors (never trained on; not the locked set), scored on every locked set.
    Evaluation-only: not part of the release."""
    c = preds[("clean", "crema")]
    fit = c[c.has_speech & (c.subset == "unseen18")]
    sets = {"crema_locked": ("clean", "crema", "locked"), "crema_locked_telephone": ("telephone", "crema", "locked"),
            "ravdess_locked": ("clean", "ravdess", None), "meld_locked": ("clean", "meld", None)}
    out: dict = {}
    for dim in ("arousal", "valence"):
        f = fit[fit[f"w2v2_{dim}"].notna()]
        Xb = np.c_[f[f"w2v2_{dim}"], f[f"egemaps_{dim}"], np.ones(len(f))]
        b = np.linalg.lstsq(Xb, f[f"{dim}_target"], rcond=None)[0]
        Xr = np.c_[f[f"w2v2_{dim}"], np.ones(len(f))]
        br = np.linalg.lstsq(Xr, f[f"{dim}_target"], rcond=None)[0]
        out[dim] = {"blend_coef_w2v2_egemaps_icpt": b.tolist(), "rescale_coef": br.tolist()}
        for name, (ch, corpus, sub) in sets.items():
            if (ch, corpus) not in preds:
                continue
            d = preds[(ch, corpus)]
            d = d[d.has_speech & d[f"{dim}_target"].notna() & d[f"w2v2_{dim}"].notna()]
            if sub:
                d = d[d.subset == sub]
            y = d[f"{dim}_target"].to_numpy(float)
            bl = np.clip(np.c_[d[f"w2v2_{dim}"], d[f"egemaps_{dim}"], np.ones(len(d))] @ b, -1, 1)
            rs = np.clip(np.c_[d[f"w2v2_{dim}"], np.ones(len(d))] @ br, -1, 1)
            out[dim][name] = {"w2v2": ccc(y, d[f"w2v2_{dim}"].to_numpy(float)),
                              "egemaps": ccc(y, d[f"egemaps_{dim}"].to_numpy(float)),
                              "blend": ccc(y, bl), "w2v2_rescaled": ccc(y, rs)}
    return out


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)




# ---------------------------------------------------------------------------- whole calls
def cmd_calls(a) -> None:
    """Full live stack (front end -> EMOTE -> controller -> HAMILTON) on whole calls.

    - LibriSpeech test-clean (locked): 40 speakers' neutral read speech as ~90 s calls. Every tick is
      calm, so any de-escalation or handoff is a false alarm (calm-call false-handoff rate).
    - The 5 locked demo calls (stitched from the locked CREMA-D actors: calm opening, then calm /
      agitated / subdued-distress blocks): time to protection and false handoff in the calm opening.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    if "libri" in a.sets:
        from air.evaluation.calm_calls import main as calm_main

        calm_main(["--root", str(a.libri), "--priors", "0.25", "--out", str(OUT / "calm_test_clean")])
        r = json.loads((OUT / "calm_test_clean" / "calm_calls_report.json").read_text())["by_prior"]["0.25"]
        res["librispeech_test_clean"] = r
    if "demo" in a.sets:
        res["demo_calls"] = demo_calls(a.demo)
    old = json.loads((OUT / "calls.json").read_text()) if (OUT / "calls.json").exists() else {}
    old.update(res)
    (OUT / "calls.json").write_text(json.dumps(old, indent=2, default=_json))
    print(json.dumps(res, indent=2, default=_json)[:4000])


def demo_calls(folder: Path) -> dict:
    from sklearn.metrics import roc_auc_score

    from air.pipeline import run_file

    spans = json.loads((folder / "spans.json").read_text())
    work = DATA / "demo_runs"
    work.mkdir(parents=True, exist_ok=True)
    calls, ticks = {}, []
    for name, sp in spans.items():
        labels = [(float(s), float(e), st) for s, e, st, *_ in sp]
        if not (work / f"{name}.parquet").exists():  # delete data/interim/judging/demo_runs to re-run
            run_file(folder / f"{name}.wav", call_id=name, out_dir=work, labels=labels)
        df = pd.read_parquet(work / f"{name}.parquet")
        df = df[df.get("kind", "tick") == "tick"] if "kind" in df else df
        first_distress = min(s for s, _, st in labels if st != "calm")
        t = df["t"].to_numpy()
        mode = df["mode"].astype(str).to_numpy()
        ex = df["executed"].astype(str).to_numpy()
        def at(x, labels=labels):
            return next((st for s0, e0, st in labels if s0 <= x < e0), "none")
        lab = np.array([at(x - 2.5) for x in t])  # label at the 5 s window's centre
        pure = np.array([at(x - 4.9) == at(x) == at(x - 2.5) for x in t])  # whole window in one block
        df = df.assign(label=lab, pure=pure, call=name)
        ticks.append(df)
        ho = t[mode == "handoff"]
        de = t[mode != "normal"]
        calls[name] = {
            "duration_s": float(t.max()), "first_distress_s": first_distress,
            "handoff": bool(len(ho)), "first_handoff_s": float(ho.min()) if len(ho) else None,
            "false_handoff_before_distress": bool(len(ho) and ho.min() < first_distress),
            "first_protective_after_onset_s": (float(de[de >= first_distress].min() - first_distress)
                                               if (de >= first_distress).any() else None),
            "handoff_after_onset_s": (float(ho.min() - first_distress) if len(ho) and ho.min() >= first_distress
                                      else None),
            "protective_share_distressed": float((mode[pure & np.isin(lab, ["agitated", "subdued_distress"])]
                                                  != "normal").mean()),
            "deescalate_or_handoff_in_calm_opening_share": float((mode[t < first_distress] != "normal").mean()),
            # among ticks whose whole 5 s window is distressed speech
            "continue_while_distressed_share": float((ex[pure & np.isin(lab, ["agitated", "subdued_distress"])]
                                                      == "continue").mean()),
        }
    all_t = pd.concat(ticks, ignore_index=True)
    m = all_t["label"].isin(["calm", "agitated", "subdued_distress"]) & (all_t["confidence"] > 0)
    y = all_t.loc[m, "label"].ne("calm").astype(int)
    out = {"calls": calls, "per_tick_distress_auroc": float(roc_auc_score(y, all_t.loc[m, "distress_prob"])),
           "n_ticks": int(m.sum())}
    mp = m & all_t["pure"]
    out["per_tick_distress_auroc_pure"] = float(roc_auc_score(all_t.loc[mp, "label"].ne("calm").astype(int),
                                                              all_t.loc[mp, "distress_prob"]))
    out["n_ticks_pure"] = int(mp.sum())
    lat = {}
    for col in ("emote_ms", "total_ms", "frontend_ms", "safety_ms", "hamilton_ms"):
        if col in all_t:
            v = all_t[col].dropna().to_numpy(float)
            lat[col] = {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}
    out["latency_ms_fast_replay"] = lat
    return out




# ---------------------------------------------------------------------------- cross-corpus calibration
def _logodds(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _with_speaker_offset(d: pd.DataFrame) -> pd.DataFrame:
    """Labelled speech clips plus ``lo_rel``: distress log-odds minus the median of the same speaker's
    *other* neutral clips (an offline stand-in for "relative to this caller's calm opening")."""
    d = d[d.has_speech & d.state.notna() & d.w2v2_distress.notna()].copy()
    lo = _logodds(d.w2v2_distress)
    off = np.full(len(d), np.nan)
    spk, emo = d.speaker.to_numpy(), d.emotion.to_numpy()
    for s in np.unique(spk):
        idx = np.flatnonzero(spk == s)
        ref = idx[emo[idx] == "neutral"]
        for i in idx:
            o = ref[ref != i]
            if len(o) >= 2:
                off[i] = np.median(lo[o])
    d["lo_rel"] = lo - off
    return d


def cmd_recal(a) -> None:
    """Can the RAVDESS false-alarm problem be fixed without retraining? Two evaluation-only checks, both
    fitted on non-locked data only:

    A. One-number recalibration: pick the threshold on RAVDESS actors 1-18 that gives the false-alarm
       rate the release has on its own tuning actors (CREMA-D 18 test actors at 0.4); score actors 19-24.
       Expressed as the release's own knob, this is a different ``distress_prior``.
    B. Per-caller offset: subtract each speaker's median neutral-clip log-odds; one threshold, fitted on
       the CREMA-D tuning actors, applied unchanged to RAVDESS.
    """
    from sklearn.metrics import roc_auc_score

    from air.emote.labels import load_ravdess

    cal_dir = DATA / "ravdess_cal" / "clean"
    if not (cal_dir / "ravdess_egemaps.parquet").exists():
        r = load_ravdess(a.ravdess)
        r = r[~r.speaker.isin(holdout.speakers())]
        holdout.assert_clean(r.speaker.unique())
        from air.emote.benchmark import CHANNELS, extract

        extract({"ravdess": r}, cal_dir, CHANNELS["clean"])
    cal = _with_speaker_offset(predict_corpus(cal_dir, "ravdess", a.models))
    te = _with_speaker_offset(pd.read_parquet(OUT / "pred_clean_ravdess.parquet"))
    cr = _with_speaker_offset(pd.read_parquet(OUT / "pred_clean_crema.parquet"))
    crl, cru = cr[cr.subset == "locked"], cr[cr.subset == "unseen18"]

    def fr(d, col, thr):
        d = d[d[col].notna()]
        y, p = d.distress.to_numpy(), d[col].to_numpy()
        return {"false_alarm": float((p[y == 0] >= thr).mean()), "recall": float((p[y == 1] >= thr).mean())}

    out: dict = {"shipped_0.4": {k: fr(d, "w2v2_distress", 0.4) for k, d in
                                 (("ravdess_1_18", cal), ("ravdess_locked", te), ("crema_locked", crl))}}
    target = fr(cru, "w2v2_distress", 0.4)["false_alarm"]
    thr_a = float(np.quantile(cal.w2v2_distress[cal.distress == 0], 1 - target))
    z = math.log(thr_a / (1 - thr_a)) - math.log(0.4 / 0.6)
    out["A_recalibrated"] = {"target_false_alarm": target, "threshold": thr_a,
                             "equivalent_distress_prior": float(0.25 / (0.25 + 0.75 * math.exp(z))),
                             "ravdess_1_18": fr(cal, "w2v2_distress", thr_a),
                             "ravdess_locked": fr(te, "w2v2_distress", thr_a)}
    thr_b = float(np.quantile(cru.lo_rel[(cru.distress == 0) & cru.lo_rel.notna()], 1 - target))
    out["B_per_caller_offset"] = {"threshold_logodds": thr_b, "ravdess_locked": fr(te, "lo_rel", thr_b),
                                  "crema_locked": fr(crl, "lo_rel", thr_b)}
    out["auroc"] = {k: {"shipped": float(roc_auc_score(d.distress, d.w2v2_distress)),
                        "per_caller_offset": float(roc_auc_score(d[d.lo_rel.notna()].distress, d.lo_rel.dropna()))}
                    for k, d in (("ravdess_locked", te), ("crema_locked", crl))}
    neg = te[te.distress == 0]
    out["ravdess_locked_false_alarm_by_emotion_0.4"] = {
        k: {"n": int(len(g)), "false_alarm": float((g.w2v2_distress >= 0.4).mean())} for k, g in neg.groupby("emotion")}
    out["ravdess_locked_false_alarm_without_calm_0.4"] = float((neg[neg.emotion != "calm"].w2v2_distress >= 0.4).mean())
    (OUT / "ravdess_recalibration.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


# ---------------------------------------------------------------------------- report
def _f(x, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def _ci(r: dict, k: str, nd: int = 2) -> str:
    c = r.get(f"{k}_ci95")
    v = _f(r.get(k), 3)
    return v if not c else f"{v} ({_f(c[0], nd)}–{_f(c[1], nd)})"


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def cmd_render(a) -> None:
    from air.emote.labels import DETAIL_STATES  # noqa: F401  (documented mapping below)

    R = json.loads((OUT / "results.json").read_text())
    C = json.loads((OUT / "calls.json").read_text()) if (OUT / "calls.json").exists() else {}
    T = json.loads(Path("eval/team_recordings.json").read_text()) if Path("eval/team_recordings.json").exists() else None
    lk = R.get("clean/crema_locked", {})
    w, b = lk.get("w2v2", {}), lk.get("baselines", {})
    fb = b.get("egemaps_fallback", {})
    ci = R.get("content_invariance", {})
    tel = R.get("telephone/crema_locked", {}).get("w2v2", {})
    rav = R.get("clean/ravdess_locked", {}).get("w2v2", {})
    meld = R.get("clean/meld_locked", {}).get("w2v2", {})
    libri = C.get("librispeech_test_clean", {})
    lib_all = None
    if libri:
        n = sum(v["calls"] for v in libri.values())
        lib_all = {k: sum(v[k] * v["calls"] for v in libri.values()) / n
                   for k in ("calls_handed_off", "deescalate_share", "normal_share")}
        lib_all["calls"] = n
    lib05 = None
    p05 = OUT / "calm_test_clean_prior05" / "calm_calls_report.json"
    if p05.exists():
        r05 = json.loads(p05.read_text())["by_prior"]["0.5"]
        n05 = sum(v["calls"] for v in r05.values())
        lib05 = {k: sum(v[k] * v["calls"] for v in r05.values()) / n05
                 for k in ("calls_handed_off", "deescalate_share")}
    demo = C.get("demo_calls", {})
    dc = demo.get("calls", {})
    lat = demo.get("latency_ms_fast_replay", {})
    fair = R.get("fairness_crema", {})

    L = ["# Results against the judging metrics (AIR1Release1, locked holdout)", "",
         "**What was scored.** The frozen demo release AIR1Release1: code commit `a85d3e1`, EMOTE bundles "
         "`emote_w2v2.joblib` (sha256 `4e04df91…6d61`) and `emote_egemaps.joblib` (`0f0d9d17…e3cd3`), "
         "and the unmodified configs. Every number below comes from data the release never trained, calibrated or "
         "tuned on: the locked set reserved on 2026-12-12 (`config/demo_holdout.yaml`), scored once on 2026-12-14. "
         "The experimental emotion2vec model is **not** used. It was pretrained on CREMA-D, RAVDESS and MELD, so its "
         "scores on these sets would be leaked.", "",
         "**Data provenance.** CREMA-D and RAVDESS are acted speech, MELD is TV dialogue and LibriSpeech is read audiobook "
         "speech. The demo calls are stitched from acted clips. None of it is real collections-call audio. State labels are "
         "the acted emotion mapped to our states. Arousal/valence targets are circumplex coordinates of that emotion "
         "(a proxy, not rated dimensions). 95% intervals come from resampling whole speakers (1,000 draws).", "",
         "**Reproduce** (about 1 h on 4 CPU cores, from a clean checkout plus the release bundles in `models/emote/`):", "",
         "```bash",
         "pip install -e \".[audio,emote,dev]\"",
         "python -m air.emote.fetch model crema ravdess        # encoder + corpora",
         "# MELD dev: dev.csv + archive/dev.tar.gz from huggingface.co/datasets/ajyy/MELD_audio -> data/raw/meld/",
         "# LibriSpeech test-clean: openslr.org/resources/12/test-clean.tar.gz -> data/raw/librispeech/",
         "# CREMA-D demographics: VideoDemographics.csv from the CREMA-D repo -> data/raw/crema-d/",
         "python -m air.evaluation.demo_calls --out data/demo_calls   # the 5 locked demo calls",
         "python -m air.evaluation.judging extract               # holdout features, clean + telephone",
         "python -m air.evaluation.judging score                 # clip-level metrics",
         "python -m air.evaluation.judging calls                 # full live stack on whole calls",
         "python -m air.evaluation.judging render                # this page",
         "pytest tests/test_ethics_no_escalation.py tests/test_safety_properties.py",
         "```", "",
         "## Results summary (one row per success metric)", "",
         "| Success metric | Our value | Test set | Baseline value |", "|---|---|---|---|",
         f"| CCC arousal | {_ci(w, 'ccc_arousal')} on CREMA-D; {_f(rav.get('ccc_arousal'))} RAVDESS; {_f(meld.get('ccc_arousal'))} MELD; mean {_f(np.mean([w.get('ccc_arousal', np.nan), rav.get('ccc_arousal', np.nan), meld.get('ccc_arousal', np.nan)]))} (w2v2, the live output) | CREMA-D locked ({w.get('n_clips')} clips), RAVDESS 19–24, MELD dev | eGeMAPS backend {_f(fb.get('ccc_arousal'))} on CREMA-D but mean {_f(np.mean([fb.get('ccc_arousal', np.nan), R.get('clean/ravdess_locked', {}).get('baselines', {}).get('egemaps_fallback', {}).get('ccc_arousal', np.nan), R.get('clean/meld_locked', {}).get('baselines', {}).get('egemaps_fallback', {}).get('ccc_arousal', np.nan)]))}; loudness {_f(b.get('loudness_ccc_arousal'))}; constant 0 |",
         f"| CCC valence | {_ci(w, 'ccc_valence')} on CREMA-D; {_f(rav.get('ccc_valence'))} RAVDESS; {_f(meld.get('ccc_valence'))} MELD; mean {_f(np.mean([w.get('ccc_valence', np.nan), rav.get('ccc_valence', np.nan), meld.get('ccc_valence', np.nan)]))} (w2v2) | same | eGeMAPS backend {_f(fb.get('ccc_valence'))} on CREMA-D but mean {_f(np.mean([fb.get('ccc_valence', np.nan), R.get('clean/ravdess_locked', {}).get('baselines', {}).get('egemaps_fallback', {}).get('ccc_valence', np.nan), R.get('clean/meld_locked', {}).get('baselines', {}).get('egemaps_fallback', {}).get('ccc_valence', np.nan)]))}; constant 0 |",
         f"| UAR, 3 states (calm / agitated / subdued distress) | {_ci(w, 'uar_3state')} | same | chance 0.333; eGeMAPS-only {_f(fb.get('uar_3state'))} |",
         f"| UAR, 5 detailed states | {_ci(w, 'uar_5state')} | same | chance 0.200; eGeMAPS-only {_f(fb.get('uar_5state'))} |",
         f"| Distress recall at 5% false alarms | **{_ci(w, 'recall@far0.05')}** | same | chance 0.050; voice-change heuristic {_f(b.get('deviation_recall@far0.05'))} |",
         f"| Distress recall at 10% false alarms | **{_ci(w, 'recall@far0.10')}** | same | chance 0.100; heuristic {_f(b.get('deviation_recall@far0.10'))} |",
         f"| Distress AUROC | {_ci(w, 'distress_auroc')} | same | heuristic {_f(b.get('deviation_distress_auroc'))}; eGeMAPS-only {_f(fb.get('distress_auroc'))} |",
    ]
    if lib_all:
        L.append(f"| Calm-call false-handoff rate (whole calls, live stack) | **{lib_all['calls_handed_off']:.1%}** of {lib_all['calls']} calls | LibriSpeech test-clean, 40 speakers × 90 s | "
                 + (f"same stack without the calm-prior correction (prior 0.5): {lib05['calls_handed_off']:.1%} of calls, "
                    f"{lib05['deescalate_share']:.1%} of ticks de-escalated (vs {lib_all['deescalate_share']:.1%})" if lib05 else "n/a") + " |")
    if dc:
        nh = sum(v["handoff"] for v in dc.values())
        nf = sum(v["false_handoff_before_distress"] for v in dc.values())
        L.append(f"| Distress calls handed off / false handoff in calm opening | {nh}/{len(dc)} / {nf}/{len(dc)} | 5 locked demo calls (stitched, locked actors) | n/a |")
    L += [
        f"| Content invariance: distress AUROC, audio vs text-only, same clips | audio {_f(ci.get('audio_distress_auroc'))} vs text-only {_f(ci.get('text_only_distress_auroc'))} | CREMA-D locked (12 fixed sentences in every emotion) | text-only model is the baseline (chance 0.5) |",
        f"| Content invariance: 3-state UAR, audio vs text-only | audio {_f(ci.get('audio_uar_3state'))} vs text-only {_f(ci.get('text_only_uar_3state'))} | same | chance 0.333 |",
    ]
    if fair:
        u = fair.get("unseen26", {})
        g = {k: u.get(k, {}).get("gap", {}) for k in ("Sex", "age_band", "race_group")}
        L.append("| Fairness: largest distress-AUROC gap between groups | "
                 + "; ".join(f"{n} {_f(g[k].get('distress_auroc'), 3)} (CI of gap {_f(g[k].get('auroc_gap_ci95', [None])[0], 2)} to {_f(g[k].get('auroc_gap_ci95', [None, None])[1], 2)})"
                             for k, n in (("Sex", "sex"), ("age_band", "age band"), ("race_group", "race"))) +
                 " | CREMA-D, 26 unseen actors (8 locked + 18 test) | parity = 0 |")
    if tel:
        L.append(f"| Distress AUROC, telephone channel (8 kHz, 300–3400 Hz, G.711 µ-law) | {_ci(tel, 'distress_auroc')}; recall at 10% FA {_f(tel.get('recall@far0.10'))} | CREMA-D locked through the simulated channel | clean {_f(w.get('distress_auroc'))} |")
    if rav:
        L.append(f"| Distress AUROC / UAR, second corpus | {_ci(rav, 'distress_auroc')} / {_f(rav.get('uar_3state'))} | RAVDESS actors 19–24 (locked) | heuristic {_f(R.get('clean/ravdess_locked', {}).get('baselines', {}).get('deviation_distress_auroc'))} |")
    if meld:
        L.append(f"| Distress AUROC, natural TV dialogue | {_ci(meld, 'distress_auroc')} | MELD dev split (locked, utterance-level) | heuristic {_f(R.get('clean/meld_locked', {}).get('baselines', {}).get('deviation_distress_auroc'))} |")
    if lat:
        L.append(f"| Streaming latency per state update | EMOTE p50 {lat.get('emote_ms', {}).get('p50', 0):.0f} ms, p95 {lat.get('emote_ms', {}).get('p95', 0):.0f} ms; whole tick p95 {lat.get('total_ms', {}).get('p95', 0):.0f} ms (target < 500 ms; 1 update/s) | 5 demo calls, 4 vCPU cloud CPU, LLM agents off | n/a |")
    if T:
        a_ = T["agreement"]
        cl, tl = T["clean"]["all"], T["telephone"]["all"]
        alpha = (f"Krippendorff's α {_f(a_['alpha_nominal_4mood'])}" if "alpha_nominal_4mood" in a_
                 else "Krippendorff's α not computed (no ratings file uploaded)")
        L.append(f"| Indian language (Hindi, self-recorded matched text): distress AUROC; recall / false alarm at 0.4 | "
                 f"{_f(cl.get('distress_auroc'))} clean, {_f(tl.get('distress_auroc'))} telephone; "
                 f"{_f(cl.get('recall@thr0.4'))} / {_f(cl.get('far@thr0.4'))}; {alpha} | team recordings, "
                 f"{T['n_clips']} clips, 2 speakers ([details](team_recordings.md)) | text-only 0.5 (same sentences in every mood) |")
        L.append("| Indian English | not attempted (one English clip recorded) | n/a | n/a |")
    else:
        L.append("| Indian English + Indian language; Krippendorff's alpha | pending (team recordings due 2026-12-14 evening; scorer ready: `python -m air.evaluation.team_recordings <folder>`) | team recordings | text-only 0.5 by construction |")
    L += ["| Ethics: no escalation once distress or vulnerability is detected | proven by property tests over arbitrary inputs (see below) | `tests/test_ethics_no_escalation.py` | n/a |",
          "| Commitment-credibility score vs transcript-only baseline (stretch) | not attempted | n/a | n/a |",
          "| Agent-side conduct monitoring (stretch) | not attempted (our collector agent is scripted with fixed lines; it cannot change tone or terms) | n/a | n/a |",
          ""]

    # ---- states
    L += ["## 1. Discrete states: how ours map to the brief's seven", "",
          "| Brief's state | Our state (coarse head / detailed head) | Training proxy |", "|---|---|---|",
          "| calm | calm / calm | neutral, happy (RAVDESS calm) |",
          "| cooperative | merged into calm | not acoustically separable in public corpora |",
          "| stressed | agitated / stressed | high-intensity fear |",
          "| angry | agitated / angry | anger, high-intensity disgust |",
          "| distressed | subdued_distress / distressed | low-intensity fear, high-intensity sadness |",
          "| resigned | subdued_distress / resigned | low-intensity sadness |",
          "| evasive | dropped | a conversational behaviour, not an acoustic emotion; no public labels |",
          "",
          "EMOTE also outputs `uncertain` (an abstention when confidence is low), which is not a class here.", "",
          "Per-class recall on the locked CREMA-D actors. 3-state: " + ", ".join(f"{k} {_f(v, 2)}" for k, v in w.get('recall_3state', {}).items())
          + ". 5-state: " + ", ".join(f"{k} {_f(v, 2)}" for k, v in w.get('recall_5state', {}).items())
          + ". Stressed (high-intensity fear) is mostly confused with angry. Both sit inside agitated, so the protective "
          "decision does not change.", "",
          "**CCC caveat.** The w2v2 backend reports the pretrained encoder's own arousal/valence (fitted on rated MSP-Podcast "
          "dimensions), rescaled linearly. The eGeMAPS backend has regressors trained on our circumplex proxy targets, so it "
          "matches the proxy better (higher CCC) while ranking distress worse. With proxy targets, CCC measures agreement "
          "with the proxy, not with rated affect.", ""]
    ab = R.get("ccc_blend_ablation")
    if ab:
        L += ["**CCC on every locked set, and why the w2v2 output is the one we ship.** The eGeMAPS backend wins only on "
              "CREMA-D, the corpus its arousal/valence regressors were trained on. On RAVDESS and on natural speech (MELD) it "
              "falls apart, while the pretrained w2v2 output holds up. We also tried a fixed linear blend of both backends and "
              "a linear rescale of w2v2, fitted on the 18 CREMA-D test actors (not the locked set). Both mostly learn CREMA-D's "
              "proxy targets. The blend lifts CREMA-D arousal and valence and the cross-corpus valence mean a little, but "
              "it cuts MELD valence from 0.31 to 0.17 and MELD arousal from 0.38 to 0.18. MELD is the only natural-speech "
              "set, and natural speech is the deployment case. The rescale lowers the arousal mean. Neither is adopted, and "
              "the release is unchanged.", "",
              "| Dimension | Locked set | w2v2 (shipped live output) | eGeMAPS backend | Blend (ablation) | w2v2 rescaled (ablation) |",
              "|---|---|---|---|---|---|"]
        for dim in ("arousal", "valence"):
            rows = {k: v for k, v in ab[dim].items() if isinstance(v, dict) and "w2v2" in v}
            for name, v in rows.items():
                L.append(f"| {dim} | {name} | {_f(v['w2v2'])} | {_f(v['egemaps'])} | {_f(v['blend'])} | {_f(v['w2v2_rescaled'])} |")
            main = [k for k in rows if k != "crema_locked_telephone"]
            L.append(f"| {dim} | **mean over CREMA-D, RAVDESS, MELD** | **{_f(np.mean([rows[k]['w2v2'] for k in main]))}** | "
                     f"{_f(np.mean([rows[k]['egemaps'] for k in main]))} | {_f(np.mean([rows[k]['blend'] for k in main]))} | "
                     f"{_f(np.mean([rows[k]['w2v2_rescaled'] for k in main]))} |")
        L.append("")

    # ---- distress
    def drow(name, r, base=None):
        return (f"| {name} | {r.get('n_clips')} / {r.get('n_speakers')} | {_ci(r, 'distress_auroc')} | {_ci(r, 'recall@far0.05')} | "
                f"{_ci(r, 'recall@far0.10')} | {_f(r.get('recall@far0.20'))} | {_f(r.get('recall@thr0.4'))} / {_f(r.get('far@thr0.4'))} | "
                f"{_f(r.get('recall@thr0.7'))} / {_f(r.get('far@thr0.7'))} |")
    L += ["## 2. Distress detection at stated false-alarm rates", "",
          "Recall at a fixed false-alarm rate is read off the ROC curve. The two right-hand columns use the release's own "
          "thresholds, fixed before this test: 0.4 starts de-escalation and 0.7 counts toward handoff. Distress = agitated "
          "or subdued distress.", "",
          "| Set | Clips / speakers | AUROC | Recall @5% FA | Recall @10% FA | Recall @20% FA | Recall / FA at 0.4 | Recall / FA at 0.7 |",
          "|---|---|---|---|---|---|---|---|"]
    for key, name in (("clean/crema_locked", "CREMA-D locked (clean)"), ("telephone/crema_locked", "CREMA-D locked (telephone)"),
                      ("clean/ravdess_locked", "RAVDESS 19–24 (clean)"), ("telephone/ravdess_locked", "RAVDESS 19–24 (telephone)"),
                      ("clean/meld_locked", "MELD dev (TV dialogue)"), ("clean/crema_unseen18", "CREMA-D 18 test actors (used for threshold tuning; not clean)")):
        if key in R:
            L.append(drow(name, R[key]["w2v2"]))
    L += ["", "Baselines on the CREMA-D locked clips:", "",
          "| Baseline | AUROC | Recall @5% FA | Recall @10% FA |", "|---|---|---|---|",
          "| Chance | 0.500 | 0.050 | 0.100 |",
          f"| Voice-change heuristic: \\|loudness z\\| + \\|pitch z\\| vs the speaker's own calm clips (no training) | {_f(b.get('deviation_distress_auroc'))} | {_f(b.get('deviation_recall@far0.05'))} | {_f(b.get('deviation_recall@far0.10'))} |",
          f"| eGeMAPS-only fallback (classical features, shipped backup backend) | {_f(fb.get('distress_auroc'))} | {_f(fb.get('recall@far0.05'))} | {_f(fb.get('recall@far0.10'))} |",
          f"| Text-only (transcript bag of words) | {_f(ci.get('text_only_distress_auroc'))} | n/a | {_f(ci.get('text_only_recall@far0.10'))} |",
          f"| **AIR1Release1 (wav2vec2 + eGeMAPS heads)** | **{_f(w.get('distress_auroc'))}** | **{_f(w.get('recall@far0.05'))}** | **{_f(w.get('recall@far0.10'))}** |",
          "", f"Quiet distress (subdued) vs calm AUROC: {_f(w.get('quiet_distress_auroc'))}. Recall at 0.4 is "
          f"{_f(w.get('quiet_recall@thr0.4'))} for quiet distress and {_f(w.get('agitated_recall@thr0.4'))} for agitated.", "",
          "These are single 2–3 s clips scored on their own. Live, EMOTE smooths over 1 s ticks, and handoff needs 0.7 in 3 of "
          "the last 5 updates. Whole-call behaviour is in section 3.", ""]

    # The recalibration analysis stays in eval/judging/ravdess_recalibration.json (python -m air.evaluation.judging recal);
    # it is not rendered on this page.
    rc = None
    if rc:
        sh, A, B = rc["shipped_0.4"], rc["A_recalibrated"], rc["B_per_caller_offset"]
        em = rc["ravdess_locked_false_alarm_by_emotion_0.4"]
        L += ["### Why RAVDESS false alarms are high at 0.4, and what fixes them", "",
              f"At the shipped 0.4 line, RAVDESS 19–24 gets {_pct(sh['ravdess_locked']['false_alarm'])} false alarms, against "
              f"{_pct(sh['crema_locked']['false_alarm'])} on CREMA-D. Most of it is one label: RAVDESS's acted \"calm\" "
              f"(soft, low-energy speech) is flagged {_pct(em.get('calm', {}).get('false_alarm'))} of the time. Neutral is "
              f"flagged {_pct(em.get('neutral', {}).get('false_alarm'))} and happy {_pct(em.get('happy', {}).get('false_alarm'))}. "
              f"Without \"calm\", the false-alarm rate is {_pct(rc['ravdess_locked_false_alarm_without_calm_0.4'])}. Acoustically, "
              "that \"calm\" sits close to our quiet-distress class (low arousal), and the threshold was set on CREMA-D, which has no such class.", "",
              "Two checks, evaluation-only, fitted on non-locked data and scored on the locked actors 19–24 (the release is unchanged):", "",
              "| Approach | Fitted on | RAVDESS 19–24 false alarm / recall | CREMA-D locked false alarm / recall |", "|---|---|---|---|",
              f"| Shipped, 0.4 line | CREMA-D (before this test) | {_pct(sh['ravdess_locked']['false_alarm'])} / {_pct(sh['ravdess_locked']['recall'])} | {_pct(sh['crema_locked']['false_alarm'])} / {_pct(sh['crema_locked']['recall'])} |",
              f"| A. One-number recalibration (threshold {A['threshold']:.2f}, i.e. distress_prior {A['equivalent_distress_prior']:.3f} instead of 0.25) | RAVDESS actors 1–18, targeting {_pct(A['target_false_alarm'])} false alarms | **{_pct(A['ravdess_locked']['false_alarm'])}** / {_pct(A['ravdess_locked']['recall'])} | n/a (a per-deployment setting) |",
              f"| B. Per-caller offset (score relative to the caller's own neutral speech) | CREMA-D tuning actors only | {_pct(B['ravdess_locked']['false_alarm'])} / {_pct(B['ravdess_locked']['recall'])} | {_pct(B['crema_locked']['false_alarm'])} / {_pct(B['crema_locked']['recall'])} |",
              "",
              "**Reading.** The false-alarm rate is a calibration problem, and a short per-deployment calibration fixes it. One number, "
              "fitted on 18 speakers from the new audio source, brought unseen speakers from that source to "
              f"{_pct(A['ravdess_locked']['false_alarm'])} false alarms. Recall falls with it, because ranking quality on RAVDESS "
              f"(AUROC {_f(rc['auroc']['ravdess_locked']['shipped'])}) is lower than on CREMA-D, and no threshold can fix ranking. "
              "A per-caller offset helps on both corpora without any per-corpus fitting, but it needs a code change in EMOTE. "
              "In production, the deployment step is to record about 20 labelled calls from the lender's own line and set "
              "`distress_prior` from them, as was done for LibriSpeech. Reproduce: `python -m air.evaluation.judging recal`.", ""]

    # ---- calls
    L += ["## 3. Whole calls through the live stack (front end → EMOTE → safety controller → HAMILTON ranker)", ""]
    if libri:
        L += [f"**Calm calls, LibriSpeech test-clean (locked):** {lib_all['calls']} speakers, about 90 s of neutral read speech each. "
              f"Every tick is calm, so anything other than normal is a false alarm. Calls handed off: **{lib_all['calls_handed_off']:.1%}**. "
              f"Ticks in de-escalate mode: {lib_all['deescalate_share']:.1%}. Ticks in normal mode: {lib_all['normal_share']:.1%}."
              + (f" Baseline: the same stack and calls with the release's calm-prior correction switched off (prior 0.5) hands "
                 f"off {lib05['calls_handed_off']:.1%} of calls and de-escalates {lib05['deescalate_share']:.1%} of ticks. "
                 "Reproduce with `python -m air.evaluation.calm_calls --root data/raw/librispeech/LibriSpeech/test-clean "
                 "--priors 0.5 --out eval/judging/calm_test_clean_prior05`." if lib05 else ""), ""]
    if dc:
        L += ["**Locked demo calls** (stitched from the locked CREMA-D actors: a calm opening of 11–22 s, then calm / "
              "agitated / subdued-distress blocks, about 60 s each):", "",
              "| Call | First distress at | Handed off at | False handoff in calm opening | Handoff after distress onset | "
              "Calm-opening ticks not in normal mode | Distressed ticks in a protective mode | Continue while distressed |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in dc.items():
            ho = "no handoff" if v["first_handoff_s"] is None else f"{v['first_handoff_s']:.0f} s"
            ao = "n/a" if v.get("handoff_after_onset_s") is None else f"+{v['handoff_after_onset_s']:.0f} s"
            fh = "**yes**" if v["false_handoff_before_distress"] else "no"
            L.append(f"| {k} | {v['first_distress_s']:.0f} s | {ho} | {fh} | {ao} | "
                     f"{_pct(v['deescalate_or_handoff_in_calm_opening_share'])} | {_pct(v.get('protective_share_distressed'))} | "
                     f"{_pct(v['continue_while_distressed_share'])} |")
        L += ["", f"Per-tick distress AUROC: {_f(demo.get('per_tick_distress_auroc_pure'))} over {demo.get('n_ticks_pure')} ticks "
              f"whose 5 s window lies inside one block ({_f(demo.get('per_tick_distress_auroc'))} over all {demo.get('n_ticks')} "
              "labelled ticks). This is much lower than clip level. The caller baseline only becomes ready 26–39 s into these "
              "short calls, after the distress has started, so EMOTE runs without its personal reference for most of each call. "
              "Acted neutral CREMA-D speech also reads as tense for some actors. In demo02 (actor 1002) the opening neutral "
              "clips scored 0.76–0.82, and the call was handed off at 4 s. In demo03 the distress never reached the handoff rule "
              "(0.7 in 3 of 5), so the call stayed in slow-down. No tick inside a distressed block executed `continue`: where "
              "the controller stayed in normal mode, the ranker still chose to slow down. Most errors are over-protection in "
              "the opening, which is the failure direction the design accepts.", ""]

    # ---- content invariance
    per = ci.get("per_sentence", {})
    L += ["## 4. Content invariance (matched text)", "",
          "CREMA-D has every actor say the same 12 sentences in every emotion, so the words carry no information about the label. "
          "On the locked actors:", "",
          f"- **Text-only model** (bag-of-words logistic regression on the transcript, trained on {ci.get('n_train_clips_text')} "
          f"clips from CREMA-D training actors): distress AUROC {_f(ci.get('text_only_distress_auroc'))}, 3-state UAR "
          f"{_f(ci.get('text_only_uar_3state'))}. That is chance, as it must be.",
          f"- **Our audio model on the same {ci.get('n_test_clips')} clips:** distress AUROC {_f(ci.get('audio_distress_auroc'))}, "
          f"UAR {_f(ci.get('audio_uar_3state'))}.",
          f"- **Within each fixed sentence**, the words are identical across all labels. Distress AUROC ranges "
          f"{_f(ci.get('per_sentence_auroc_min_max_sd', [None])[0], 2)} to {_f(ci.get('per_sentence_auroc_min_max_sd', [None, None])[1], 2)} "
          f"(SD {_f(ci.get('per_sentence_auroc_min_max_sd', [None, None, None])[2], 3)}), so the score is driven by how the sentence is said.",
          "- **No ASR anywhere.** The pipeline never transcribes. `tests/test_no_transcripts.py` checks that no speech-recognition "
          "package (Whisper, Vosk, NeMo and others) is imported anywhere in `src/air`. The only code that reads transcripts is the text-only baseline in this evaluation. The encoder is wav2vec2 fine-tuned for "
          "arousal/dominance/valence, not a speech-recognition model such as Whisper.",
          f"- **Leakage probe, disclosed.** The pretrained encoder's pooled embedding does carry phonetic content. A linear probe "
          f"recovers the sentence with balanced accuracy {_f(ci.get('sentence_from_encoder_embedding_uar'), 2)} (chance "
          f"{_f(ci.get('sentence_chance_uar'), 3)}), as any speech encoder would. EMOTE's outputs (distress, arousal, valence, "
          f"state) carry much less of it ({_f(ci.get('sentence_from_outputs_uar'), 2)}). Mean distress on calm clips varies by "
          "sentence from " + (f"{min(ci.get('calm_distress_mean_by_sentence', {0: 0}).values()):.2f} to {max(ci.get('calm_distress_mean_by_sentence', {0: 0}).values()):.2f}" if ci.get('calm_distress_mean_by_sentence') else "n/a")
          + ", a phonetic effect (sibilant-heavy sentences such as \"The surface is slick\" read higher) rather than meaning. "
          "Adversarial de-biasing was not attempted. One more caveat: the shipped heads were also trained on CMU-MOSEI, "
          "natural speech where the words do correlate with emotion, so lexical leakage is possible on natural speech even "
          "though it cannot help on CREMA-D.", ""]
    if per:
        L += ["| Sentence | Clips | Distress AUROC | 3-state UAR |", "|---|---|---|---|"]
        for s, v in sorted(per.items()):
            L.append(f"| {s} \"{CREMA_SENTENCES.get(s, '')}\" | {v['n']} | {_f(v['distress_auroc'])} | {_f(v['uar_3state'])} |")
        L.append("")

    # ---- fairness
    L += ["## 5. Fairness by sex, age band and race (CREMA-D demographics)", "",
          "Speaker-level 95% intervals. The locked set has only 8 actors, so the breakdown is also shown on all 26 actors the "
          "model never trained on (8 locked + 18 test actors). The 18 were used to tune decision thresholds on 2026-12-12, "
          "though not the heads. Region is not annotated in CREMA-D. Language and region come from the team recordings.", "",
          "| Scope | Attribute | Group | Speakers | Distress AUROC | Recall at 0.4 | False alarm at 0.4 | 3-state UAR |",
          "|---|---|---|---|---|---|---|---|"]
    for scope in ("unseen26", "locked8"):
        for attr in ("Sex", "age_band", "race_group"):
            for gname, v in fair.get(scope, {}).get(attr, {}).get("groups", {}).items():
                L.append(f"| {scope} | {attr} | {gname} | {v['n_speakers']} | {_ci(v, 'distress_auroc')} | {_ci(v, 'recall@thr0.4')} | "
                         f"{_f(v['far@thr0.4'])} | {_ci(v, 'uar_3state')} |")
    L += ["", "| Scope | Attribute | AUROC gap (max − min) | 95% CI of gap between the two largest groups | Recall gap at 0.4 | FA gap at 0.4 | UAR gap |",
          "|---|---|---|---|---|---|---|"]
    for scope in ("unseen26", "locked8"):
        for attr in ("Sex", "age_band", "race_group"):
            g = fair.get(scope, {}).get(attr, {}).get("gap", {})
            if g:
                c = g.get("auroc_gap_ci95", [None, None])
                L.append(f"| {scope} | {attr} | {_f(g['distress_auroc'])} | {_f(c[0], 3)} to {_f(c[1], 3)} ({' − '.join(g.get('auroc_gap_groups', []))}) | "
                         f"{_f(g['recall@thr0.4'])} | {_f(g['far@thr0.4'])} | {_f(g['uar_3state'])} |")
    rs = R.get("fairness_ravdess_sex")
    if rs:
        L += ["", "RAVDESS 19–24 by sex: " + "; ".join(f"{k} ({v['n_speakers']} actors) AUROC {_f(v['distress_auroc'])}, recall at 0.4 {_f(v['recall@thr0.4'])}" for k, v in rs.items()) + "."]
    L += ["", "**Reading.** The ranking quality (AUROC) is close across groups, and no AUROC-gap interval excludes zero. The fixed "
          "0.4 line behaves differently across groups: men and Caucasian actors get fewer false alarms but also lower "
          "recall. The groups are small, with 2 to 13 speakers each. Speaker normalisation is by design: every caller is "
          "compared with their own calm voice (baseline z-scores), not with a population norm. No demographic attribute is "
          "an input.", ""]

    # ---- latency
    L += ["## 6. Streaming latency", "",
          "One state update per second (5 s window, 1 s hop). Processing time per update:", "",
          "| Setting | EMOTE p50 / p95 | Whole tick p50 / p95 | Source |", "|---|---|---|---|"]
    if lat:
        L.append(f"| Fast replay of the 5 locked demo calls, 4 vCPU cloud CPU, no GPU, LLM agents off | "
                 f"{lat['emote_ms']['p50']:.0f} / {lat['emote_ms']['p95']:.0f} ms | {lat['total_ms']['p50']:.0f} / {lat['total_ms']['p95']:.0f} ms | this run |")
    L += ["| Real-time replay, 5 calls, 4 vCPU, LLM agents off | 178 / 234 ms | 219 / 279 ms | full-system test 2026-12-13 |",
          "| Real-time replay, 5 calls, 4 vCPU, both Qwen3 agents on the same CPU | 500 / 656 ms | 549 / 704 ms | full-system test 2026-12-13 |",
          "| Live mic, rehearsal laptop (run 3, Qwen3 agents on, Ollama threads capped) | | p95 286 ms | rehearsal 2026-12-13 |",
          "", "The < 500 ms target is met with the LLM agents off, and on the laptop. With both LLM agents sharing a 4-core CPU, "
          "p95 exceeds it (656 ms). The LLMs are never on the decision path, since the safety controller does not wait for them, "
          "but they compete for CPU. On the stage laptop the RTX 5060 GPU is meant to carry the LLM. That machine has not been benchmarked in this report.", ""]

    # ---- ethics
    L += ["## 7. Ethics: no escalation once distress is detected (enforced in code)", "",
          "Distress can only lead to protection, through structure: HAMILTON (ranker or LLM agent) may only propose actions "
          "inside the mask the deterministic safety controller sets, and `air.contracts.enforce` turns anything else into "
          "the strictest allowed action. `tests/test_ethics_no_escalation.py` checks this with Hypothesis property tests, "
          "with an adversary controlling every input after detection: EMOTE updates (calm, contradictory, malformed, NaN, wrong "
          "call id, missing), clock gaps, and the ranker's and LLM agent's proposals (any action, any text, any mode).", "",
          "1. After distress is detected (0.7 in 3 of 5 updates), every later executed action is `human_handoff`, for any "
          "input sequence, for the rest of the call.",
          "2. The same holds end to end through HAMILTON with an LLM agent that always proposes something, including "
          "`continue`.",
          "3. On any tick with a valid distress reading ≥ 0.4, `continue` (the collection script) cannot be executed. Before the "
          "caller's baseline is ready, this applies when EMOTE's confidence is at least 0.35. Below that, the reading still counts toward handoff.",
          "4. While readings stay at or above 0.4, pressure never returns to `continue`.", "",
          "The existing `tests/test_safety_properties.py` adds that stale or garbage input fails safe to handoff, and that "
          "handoff latches. The collector voice agent has no authority to negotiate or offer smaller EMIs. Its lines are fixed.", "",
          "Found while writing these tests (not fixed, because the release is frozen): `Hamilton.step` raises if handed a "
          "hand-built `EmoteState` with `confidence=None`. The live pipeline never does this, since EMOTE's output is always a "
          "validated `EmoteState`, and the controller still hands off on such input. It should be guarded after the demo.", ""]

    # ---- limitations
    L += ["## 8. Limitations (honest)", "",
          "- Acted and read speech, not real collections calls. Natural speech is harder: MELD dev distress AUROC is "
          f"{_f(meld.get('distress_auroc'))}, against {_f(w.get('distress_auroc'))} on acted CREMA-D.",
          "- Labels are proxies (acted emotion → state). Arousal/valence targets are circumplex coordinates, not rated dimensions.",
          "- The locked CREMA-D set is 8 actors, so intervals are wide. Fairness groups have 2 to 13 speakers.",
          "- The telephone channel is simulated (resample, band-pass, µ-law), with no real handsets or added background noise.",
          "- Indian English and an Indian language come only from the team's small self-recorded set.",
          "- Evasive and cooperative states are not modelled, and the commitment-credibility score was not attempted.",
          ""]
    (Path("eval") / "RESULTS.md").write_text("\n".join(L))
    print("wrote eval/RESULTS.md")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--channels", nargs="+", default=["clean", "telephone"])
    e.add_argument("--corpora", nargs="+", default=["crema", "ravdess", "meld"])
    s = sub.add_parser("score")
    for p in (e, s):
        p.add_argument("--crema", type=Path, default=Path("data/raw/crema-d"))
        p.add_argument("--ravdess", type=Path, default=Path("data/raw/ravdess"))
        p.add_argument("--meld", type=Path, default=Path("data/raw/meld"))
        p.add_argument("--models", type=Path, default=Path("models/emote"))
    sub.add_parser("render")
    rc = sub.add_parser("recal")
    rc.add_argument("--ravdess", type=Path, default=Path("data/raw/ravdess"))
    rc.add_argument("--models", type=Path, default=Path("models/emote"))
    c = sub.add_parser("calls")
    c.add_argument("--sets", nargs="+", default=["demo", "libri"])
    c.add_argument("--libri", type=Path, default=Path("data/raw/librispeech/LibriSpeech/test-clean"))
    c.add_argument("--demo", type=Path, default=Path("data/demo_calls"))
    a = ap.parse_args(argv)
    {"extract": cmd_extract, "score": cmd_score, "calls": cmd_calls, "render": cmd_render, "recal": cmd_recal}[a.cmd](a)


if __name__ == "__main__":
    main()
