"""Offline feature extraction for training: one row per clip.

Both feature sets are produced by the same code the live system runs, so training and serving see
the same numbers:

- eGeMAPS window statistics: each clip goes through ``air.audio.FrontEnd`` in 1 s hops and the last
  tick's ``Observation.features`` is kept (clips are shorter than the 5 s window, so it covers the
  whole clip).
- wav2vec2 arousal / dominance / valence and the pooled embedding from ``W2v2Encoder``.

    python -m air.emote.extract --crema data/raw/crema-d --ravdess data/raw/ravdess --out data/interim/emote
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from air.emote.encoder import SAMPLE_RATE, W2v2Encoder
from air.emote.labels import load_crema, load_ravdess


def load_audio(path: str) -> np.ndarray:
    """Read a clip as 16 kHz mono float32."""
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = np.gcd(sr, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return x


def egemaps_rows(table: pd.DataFrame, log_every: int = 500,
                 transform: Callable[[np.ndarray], np.ndarray] | None = None) -> pd.DataFrame:
    """Run every clip through the real FrontEnd and keep its window features (training/serving match)."""
    from air.audio.config import load_config
    from air.audio.frontend import FrontEnd
    from air.audio.vad import make_vad

    cfg = load_config()
    vad = make_vad(cfg.vad, cfg.sample_rate)
    fe = FrontEnd("clip", cfg, vad=vad)
    hop = int(cfg.hop_s * cfg.sample_rate)
    rows = []
    t0 = time.time()
    for i, (clip, path) in enumerate(zip(table["clip"], table["path"], strict=True)):
        x = load_audio(path)
        if transform is not None:
            x = transform(x)
        x = np.concatenate([x, np.zeros((-len(x)) % hop, dtype=np.float32)])
        fe.reset(clip)
        obs = None
        for j in range(0, len(x), hop):
            obs = fe.process_hop(x[j : j + hop])
        row = {"clip": clip, "duration_s": len(x) / cfg.sample_rate}
        if obs is not None:
            row.update(obs.features)
            row["audio_reliability"] = obs.audio_reliability
            for g, v in obs.gauges.items():
                row[f"gauge_{g}"] = v
        rows.append(row)
        if log_every and (i + 1) % log_every == 0:
            print(f"egemaps {i + 1}/{len(table)} {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def w2v2_arrays(table: pd.DataFrame, threads: int | None = None, log_every: int = 500,
                transform: Callable[[np.ndarray], np.ndarray] | None = None) -> dict:
    """wav2vec2 A/D/V and the 1024-d embedding for every clip."""
    enc = W2v2Encoder(threads=threads)
    adv = np.full((len(table), 3), np.nan, dtype=np.float32)
    emb = np.zeros((len(table), 1024), dtype=np.float32)
    t0 = time.time()
    for i, path in enumerate(table["path"]):
        x = load_audio(path)
        out = enc(transform(x) if transform is not None else x)
        if out is not None:
            adv[i] = (out.arousal, out.dominance, out.valence)
            emb[i] = out.embedding
        if log_every and (i + 1) % log_every == 0:
            print(f"w2v2 {i + 1}/{len(table)} {time.time() - t0:.0f}s", flush=True)
    return {"clip": table["clip"].to_numpy(), "adv": adv, "emb": emb}


def main(argv: list[str] | None = None) -> None:
    """CLI: extract eGeMAPS and wav2vec2 features for CREMA-D and RAVDESS."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--crema", type=Path)
    ap.add_argument("--ravdess", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/interim/emote"))
    ap.add_argument("--what", choices=["egemaps", "w2v2", "both"], default="both")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    corpora = []
    if a.crema:
        corpora.append(("crema", load_crema(a.crema)))
    if a.ravdess:
        corpora.append(("ravdess", load_ravdess(a.ravdess)))
    for name, table in corpora:
        table.drop(columns=["path"]).to_csv(a.out / f"{name}_labels.csv", index=False)
        if a.what in ("w2v2", "both"):
            np.savez_compressed(a.out / f"{name}_w2v2.npz", **w2v2_arrays(table, a.threads))
        if a.what in ("egemaps", "both"):
            egemaps_rows(table).to_parquet(a.out / f"{name}_egemaps.parquet")


if __name__ == "__main__":
    main()
