"""Paired speaker-bootstrap of the AUROC difference between two experimental bundles on the same clips."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_exp as E  # noqa: E402


def main(ref: str, others: list[str], sizes: list[str], n: int = 2000) -> dict:
    import joblib
    from sklearn.metrics import roc_auc_score

    E.SIZES[:] = sizes
    _, _, _, tests = E.assemble()
    load = lambda b: joblib.load(Path("models/exp_e2v") / f"{b}.joblib")
    R = load(ref)
    out = {}
    rng = np.random.default_rng(0)
    for name in ("meld_test", "meld_test_noncast", "mosei_test", "ravdess", "crema_test"):
        d = tests[name]
        m = (d.state.notna() & d.has_speech).to_numpy()
        d = E.T.subset(d, m)
        y, spk = d.distress.to_numpy(), d.speaker.to_numpy()
        uniq = np.unique(spk)
        by = {s: np.flatnonzero(spk == s) for s in uniq}
        draws = [np.concatenate([by[s] for s in rng.choice(uniq, len(uniq))]) for _ in range(n)]
        pr = R.predict(R.X_of(d))["distress"]
        for o in others:
            B = load(o)
            po = B.predict(B.X_of(d))["distress"]
            diffs = [roc_auc_score(y[ix], po[ix]) - roc_auc_score(y[ix], pr[ix]) for ix in draws if len(set(y[ix])) == 2]
            diffs = np.array(diffs)
            out.setdefault(o, {})[name] = {"diff": float(roc_auc_score(y, po) - roc_auc_score(y, pr)),
                                           "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                                           "p_le_0": float((diffs <= 0).mean())}
            print(o, name, out[o][name], flush=True)
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="shipped_repro")
    ap.add_argument("--other", action="append", required=True)
    ap.add_argument("--sizes", nargs="+", default=["base"])
    ap.add_argument("--out", type=Path, default=Path("experiments/e2v/results/paired.json"))
    a = ap.parse_args()
    res = main(a.ref, a.other, a.sizes)
    prev = json.loads(a.out.read_text()) if a.out.exists() else {}
    a.out.write_text(json.dumps(prev | res, indent=2))
