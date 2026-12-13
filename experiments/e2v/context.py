"""Longer context on natural speech: does the caller's recent history (previous segments within the
last 20-30 s of the same speaker) improve the current distress estimate?

CMU-MOSEI: consecutive segments of one speaker's video (start times in the clip id). The per-clip
distress of a bundle is combined with the mean / max / slope of the same bundle's distress on that
speaker's earlier segments that started within the last ``horizon`` seconds. The combination is a
logistic regression fitted on MOSEI *calibration* videos, scored on MOSEI test videos. MELD is
scored with the same weights using earlier utterances of the same speaker in the same dialogue.

    python experiments/e2v/context.py --bundle 'shipped_repro' --bundle 'w2v2+e2v[base]'
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_exp as E  # noqa: E402


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def history(df: pd.DataFrame, p: np.ndarray, key: str, order: str, horizon: float | None) -> np.ndarray:
    """[n_prev, mean_prev_logit, max_prev_logit, last_prev_logit] over earlier rows of the same key."""
    out = np.full((len(df), 4), np.nan)
    out[:, 0] = 0
    lg = logit(p)
    d = pd.DataFrame({"k": df[key].to_numpy(), "o": df[order].to_numpy(float), "i": np.arange(len(df))})
    for _, g in d.groupby("k"):
        g = g.sort_values("o")
        o, ix = g.o.to_numpy(), g.i.to_numpy()
        for j in range(len(g)):
            prev = (o < o[j]) & ((o[j] - o <= horizon) if horizon else True)
            prev &= np.isfinite(lg[ix])
            if prev.any():
                v = lg[ix[prev]]
                out[ix[j]] = (prev.sum(), v.mean(), v.max(), v[np.argmax(o[prev])])
    return out


def feats(p, h):
    lg = logit(p)
    has = (h[:, 0] > 0).astype(float)
    fill = lambda x: np.where(np.isfinite(x), x, lg)  # no history -> own estimate
    return np.column_stack([lg, has * fill(h[:, 1]), has * fill(h[:, 2]), has * fill(h[:, 3]), has])


def main() -> None:
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", action="append", required=True)
    ap.add_argument("--sizes", nargs="+", default=["base"])
    ap.add_argument("--horizons", default="10,20,30,0")
    ap.add_argument("--out", type=Path, default=Path("experiments/e2v/results/context_report.json"))
    a = ap.parse_args()
    E.SIZES[:] = a.sizes
    eg_cols, tr, cal, tests = E.assemble()
    mocal = E.T.subset(cal, (cal.corpus == "mosei").to_numpy())
    sets = {"mosei_cal": mocal, "mosei_test": tests["mosei_test"], "meld_test": tests["meld_test"]}
    for d in sets.values():
        if d.corpus.iloc[0] == "mosei":
            d["key"] = d.speaker
            d["order"] = d["clip"].str.rsplit("_", n=1).str[1].astype(float)
        else:
            d["key"] = d.speaker + "|" + d.sentence.astype(str)
            d["order"] = d["clip"].str.extract(r"utt(\d+)$")[0].astype(float) * 3.0  # ~3 s per utterance
    rep = {}
    for bn in a.bundle:
        b = joblib.load(Path("models/exp_e2v") / f"{bn}.joblib")
        r = {}
        for hz in (float(x) for x in a.horizons.split(",")):
            H = {}
            for name, d in sets.items():
                lab = (d.state.notna() & d.has_speech).to_numpy()
                p = np.full(len(d), np.nan)
                p[d.has_speech.to_numpy()] = b.predict(b.X_of(d)[d.has_speech.to_numpy()])["distress"]
                h = history(d, p, "key", "order", hz or None)
                H[name] = (feats(np.nan_to_num(p, nan=0.5), h)[lab], d.distress.to_numpy()[lab], p[lab])
            Xc, yc, _ = H["mosei_cal"]
            lr = LogisticRegression().fit(Xc, yc)
            rr = {"coef": lr.coef_[0].tolist()}
            for name in ("mosei_test", "meld_test"):
                X, y, p = H[name]
                rr[name] = {"now_only": float(roc_auc_score(y, p)),
                            "with_history": float(roc_auc_score(y, lr.predict_proba(X)[:, 1])),
                            "share_with_history": float((X[:, 4] > 0).mean())}
            r[f"horizon_{int(hz) if hz else 'all'}s"] = rr
            print(bn, hz, {k: v for k, v in rr.items() if k != "coef"}, flush=True)
        rep[bn] = r
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
