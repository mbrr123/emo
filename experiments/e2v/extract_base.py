"""Re-create the shipped model's eGeMAPS + wav2vec2 features in the dirs air.emote.train expects."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sets import table_for  # noqa: E402

from air.emote.benchmark import extract  # noqa: E402

DIRS = {"crema": ("emote", "crema"), "ravdess": ("emote", "ravdess"), "crema_tel": ("emote_telephone_trainval", "crema"),
        "mosei": ("emote_mosei", "mosei"), "meld_test": ("emote_clean", "meld")}

if __name__ == "__main__":
    for name in sys.argv[1:]:
        d, stem = DIRS[name]
        out = Path("data/interim") / d
        if (out / f"{stem}_egemaps.parquet").exists():
            print("skip", name, flush=True)
            continue
        t, tf = table_for(name)
        print("start", name, len(t), flush=True)
        extract({stem: t}, out, tf)
        print("done", name, flush=True)
