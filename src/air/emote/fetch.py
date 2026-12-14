"""Download what EMOTE needs. Nothing here is committed to git.

    python -m air.emote.fetch model     # audEERING w2v2 ONNX (~610 MB zip) -> models/w2v2-msp-dim/
    python -m air.emote.fetch crema     # CREMA-D WAVs + rating tables     -> data/raw/crema-d/
    python -m air.emote.fetch ravdess   # RAVDESS speech (~200 MB zip)      -> data/raw/ravdess/

Licences: the model and RAVDESS are CC BY-NC-SA 4.0 (non-commercial); CREMA-D is ODbL / DbCL.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from air.emote.encoder import REPO

MODEL_ZIP = "https://zenodo.org/api/records/6221127/files/w2v2-L-robust-12.6bc4a7fd-1.1.0.zip/content"
RAVDESS_ZIP = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip"
CREMA_RAW = "https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/"
CREMA_LFS = "https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/"


def _get(url: str, dest: Path, tries: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    for i in range(tries):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.rename(dest)
            return dest
        except OSError:
            if i == tries - 1:
                raise
    return dest


def _unzip(zpath: Path, out: Path) -> None:
    with zipfile.ZipFile(zpath) as z:
        z.extractall(out)
    zpath.unlink()


def fetch_model(out: Path = REPO / "models" / "w2v2-msp-dim") -> None:
    """Download the audEERING wav2vec2 ONNX export (skipped if present)."""
    if (out / "model.onnx").exists():
        return
    _unzip(_get(MODEL_ZIP, out / "model.zip"), out)


def fetch_ravdess(out: Path = REPO / "data" / "raw" / "ravdess") -> None:
    """Download RAVDESS speech (skipped if present)."""
    if any(out.glob("Actor_*")):
        return
    _unzip(_get(RAVDESS_ZIP, out / "speech.zip"), out)


def fetch_crema(out: Path = REPO / "data" / "raw" / "crema-d", workers: int = 16) -> None:
    """Download CREMA-D audio and rater tables (skipped if present)."""
    import pandas as pd

    for f in ("finishedResponses.csv", "processedResults/summaryTable.csv"):
        _get(CREMA_RAW + f, out / f)
    names = pd.read_csv(out / "processedResults" / "summaryTable.csv").FileName
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda n: _get(f"{CREMA_LFS}{n}.wav", out / "AudioWAV" / f"{n}.wav"), names))


def main(argv: list[str] | None = None) -> None:
    """CLI: fetch the model and/or corpora."""
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["model", "crema", "ravdess"])
    for w in ap.parse_args(argv).what:
        {"model": fetch_model, "crema": fetch_crema, "ravdess": fetch_ravdess}[w]()
        print("ok", w)


if __name__ == "__main__":
    main()
