"""Extract emotion2vec+ features for the corpora EMOTE trains and tests on (single process).

    python experiments/e2v/extract.py --size base --corpus crema mosei ...
Writes data/interim/exp_e2v/<size>/<set>.npz with clip, emb, scores.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoders import E2vEncoder  # noqa: E402
from sets import table_for  # noqa: E402

from air.emote.extract import load_audio  # noqa: E402


def run(size: str, name: str, out: Path) -> None:
    f = out / size / f"{name}.npz"
    if f.exists():
        print("skip", f, flush=True)
        return
    t, transform = table_for(name)
    enc = E2vEncoder(size)
    emb = np.zeros((len(t), enc.dim), np.float32)
    sc = np.full((len(t), 9), np.nan, np.float32)
    t0 = time.time()
    for i, p in enumerate(t["path"]):
        x = load_audio(p)
        x = transform(x) if transform else x
        r = enc(x)
        if r is not None:
            emb[i], sc[i] = r
        if (i + 1) % 500 == 0:
            print(size, name, i + 1, len(t), f"{time.time() - t0:.0f}s", flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, clip=t["clip"].to_numpy(), emb=emb, scores=sc)
    print("done", size, name, len(t), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", nargs="+", default=["base"])
    ap.add_argument("--corpus", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("data/interim/exp_e2v"))
    a = ap.parse_args()
    for c in a.corpus:
        for s in a.size:
            run(s, c, a.out)
