"""Benchmark the trained EMOTE bundles under a channel shift (the pretrained model is kept; its
accuracy on our domain is unproven, so we measure how it degrades).

``telephone``: 16 kHz -> 8 kHz -> 300-3400 Hz band-pass -> mu-law (G.711) -> back to 16 kHz, the
narrowband path a collections call usually takes. Applied to the held-out CREMA-D test actors and to
RAVDESS; the clean numbers come from ``eval/emote_report.json``. Acted speech under a simulated
channel: a stress test, not real-world validation.

    python -m air.emote.benchmark --channel telephone     # ~15 min on 4 cores -> eval/emote_benchmark.{json,md}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from air.emote.extract import egemaps_rows, w2v2_arrays
from air.emote.labels import load_crema, load_ravdess


def telephone(x: np.ndarray, sr: int = 16_000) -> np.ndarray:
    from scipy.signal import butter, resample_poly, sosfilt

    y = resample_poly(x, 1, 2)  # 8 kHz
    y = sosfilt(butter(4, [300, 3400], btype="band", fs=sr // 2, output="sos"), y)
    peak = max(1e-6, float(np.max(np.abs(y))))
    y = np.clip(y / peak * 0.7, -1, 1)
    mu = 255.0
    q = np.round((np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu) + 1) * 127.5) / 127.5 - 1  # 8-bit mu-law
    y = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu * peak / 0.7
    return resample_poly(y, 2, 1).astype(np.float32)


CHANNELS = {"telephone": telephone}


def extract(tables: dict[str, pd.DataFrame], out: Path, channel) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.drop(columns=["path"]).to_csv(out / f"{name}_labels.csv", index=False)
        np.savez_compressed(out / f"{name}_w2v2.npz", **w2v2_arrays(t, transform=channel))
        egemaps_rows(t, transform=channel).to_parquet(out / f"{name}_egemaps.parquet")


def evaluate_bundles(data: Path, models: Path) -> dict:
    import joblib

    from air.emote.features import bz_columns
    from air.emote.train import ADV, ADV_DELTA, add_bz, evaluate, load_corpus, mark_speech

    res = {}
    for name in ("crema", "ravdess"):
        df = load_corpus(data, name)
        for ship in ("w2v2", "egemaps"):
            b = joblib.load(models / f"emote_{ship}.joblib")
            cols = b.eg_cols
            d = mark_speech(add_bz(df, cols), cols)
            eg = d[cols].to_numpy(float)
            bz = d[bz_columns(cols)].to_numpy(float) if b.use_bz else None
            X = b.matrix(eg, bz, d[list(ADV)].to_numpy(float), d.attrs["emb"],
                         d[list(ADV_DELTA)].to_numpy(float), d.attrs["emb_delta"])
            res[f"{ship}/{'crema_test' if name == 'crema' else name}"] = evaluate(b, d, X)
    return res


KEYS = [("distress_auroc", "Distress AUROC"), ("quiet_distress_auroc", "Quiet-distress AUROC"),
        ("distress_false_alarm@0.5", "False alarm @0.5"), ("distress_recall@0.5", "Recall @0.5"),
        ("vad_miss_rate_subdued_distress", "VAD miss, quiet distress"), ("distress_ece", "ECE")]
SHIPPED = {"w2v2": "w2v2+egemaps+bz+w2v2delta", "egemaps": "egemaps+bz"}


def render(rep: dict, clean: dict, channel: str) -> str:
    L = [f"# EMOTE under a {channel} channel", "",
         "**Data provenance.** Acted speech (CREMA-D test actors, RAVDESS) passed through a simulated channel. "
         "A stress test of the pretrained model and our heads, not real-world validation.", "",
         "| Backend / corpus | " + " | ".join(k[1] + " clean → " + channel for k in KEYS) + " |",
         "|---|" + "---|" * len(KEYS)]
    for k, r in rep.items():
        ship, corpus = k.split("/")
        c = clean["variants"][SHIPPED[ship]][corpus]
        L.append(f"| {k} | " + " | ".join(f"{c[m]:.3f} → {r[m]:.3f}" for m, _ in KEYS) + " |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", choices=sorted(CHANNELS), default="telephone")
    ap.add_argument("--crema", type=Path, default=Path("data/raw/crema-d"))
    ap.add_argument("--ravdess", type=Path, default=Path("data/raw/ravdess"))
    ap.add_argument("--report", type=Path, default=Path("eval/emote_report.json"))
    ap.add_argument("--models", type=Path, default=Path("models/emote"))
    ap.add_argument("--skip-extract", action="store_true")
    a = ap.parse_args(argv)
    clean = json.loads(a.report.read_text())
    data = Path(f"data/interim/emote_{a.channel}")
    if not a.skip_extract:
        crema = load_crema(a.crema)
        crema = crema[crema.speaker.isin(clean["split"]["test_speaker_ids"])]
        extract({"crema": crema, "ravdess": load_ravdess(a.ravdess)}, data, CHANNELS[a.channel])
    rep = evaluate_bundles(data, a.models)
    Path("eval").mkdir(exist_ok=True)
    Path(f"eval/emote_benchmark_{a.channel}.json").write_text(json.dumps(rep, indent=2, default=float))
    md = render(rep, clean, a.channel)
    Path(f"eval/emote_benchmark_{a.channel}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
