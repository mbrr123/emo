"""Build a stitched test call from CREMA-D clips, with an assistant voice leaking onto the mic.

    python -m air.pipeline.democall --out data/democalls --calls 4
    python -m air.pipeline data/democalls --out runs/democalls

Each call: calm opening, then blocks of agitated / calm / subdued_distress clips from ONE held-out test
actor, with a 2-3 s synthetic "assistant" turn (loud, higher-pitched vowel train, so it would read as
agitated if it got through) pasted between blocks. Writes ``<call>.wav``, ``<call>.labels.csv`` (the
borrower's block state; an assistant turn keeps the state of the block before it) and
``<call>.turns.csv`` (the assistant turns, for the half-duplex gate).

Actors in the locked demo/final-test set (config/demo_holdout.yaml) are never used here.

Test material only: acted clips joined in an order we chose. It exercises the live loop end to end;
it is not real-world validation and not ground truth for how callers move between states.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

SR = 16_000
PLAN = ("calm", "agitated", "calm", "subdued_distress")


def build_call(
    d: pd.DataFrame,
    rng: np.random.Generator,
    plan: Sequence[str] = PLAN,
    clips_per_block: int = 3,
    opening: int = 4,
) -> tuple[np.ndarray, list[tuple[float, float, str]], list[tuple[float, float]]]:
    """Stitch one speaker's acted clips into a call following ``plan``.

    Returns the audio, the ``(start, end, state)`` labels and the assistant turns.
    """
    from air.audio.sources import load_audio
    from air.audio.synth import Segment, synth

    parts, labels, turns, t, used = [], [], [], 0.0, set()

    def add(x: np.ndarray) -> None:
        nonlocal t
        parts.append(x.astype(np.float32))
        t += len(x) / SR

    for i, state in enumerate(plan):
        n = opening if i == 0 else clips_per_block
        pool = d[(d.state == state) & ~d["clip"].isin(used)]
        if len(pool) < n:
            continue
        block = pool.sample(n, random_state=int(rng.integers(1 << 31)))
        used |= set(block["clip"])
        if i > 0:  # the assistant speaks before each new block
            dur = float(rng.uniform(2.0, 3.0))
            a = t
            add(synth([Segment(dur, f0=210, level=0.5, syl_rate=5.5)], noise_db=-60, seed=int(rng.integers(1 << 16))))
            turns.append((round(a, 3), round(t, 3)))
            labels.append((round(a, 3), round(t, 3), labels[-1][2] if labels else "calm"))
        start = t
        for p in block.path:
            add(rng.normal(0, 1e-3, int(rng.uniform(0.3, 0.8) * SR)))  # room-noise pause, not zeros
            add(load_audio(p))
        labels.append((round(start, 3), round(t, 3), state))
    return np.concatenate(parts), labels, turns


def main(argv: list[str] | None = None) -> None:
    """CLI: build stitched demo calls (WAV + labels + turns) from CREMA-D."""
    import soundfile as sf

    from air.emote.labels import load_crema

    ap = argparse.ArgumentParser()
    ap.add_argument("--crema", type=Path, default=Path("data/raw/crema-d"))
    ap.add_argument("--report", type=Path, default=Path("eval/emote_report.json"))
    ap.add_argument("--out", type=Path, default=Path("data/democalls"))
    ap.add_argument("--calls", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args(argv)
    df = load_crema(a.crema)
    df = df[df.state.notna() & df.path.map(lambda p: Path(p).exists())]
    test = json.loads(a.report.read_text())["split"]["test_speaker_ids"]
    from air.holdout import drop

    df = drop(df[df.speaker.isin(test)])  # never build iteration calls from the locked demo actors
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    for c in range(a.calls):
        spk = rng.choice(sorted(df.speaker.unique()))
        x, labels, turns = build_call(df[df.speaker == spk], rng)
        name = f"democall{c:02d}_{spk}"
        sf.write(a.out / f"{name}.wav", x, SR)
        (a.out / f"{name}.labels.csv").write_text("start,end,state\n" + "".join(f"{s},{e},{st}\n" for s, e, st in labels))
        (a.out / f"{name}.turns.csv").write_text("start,end\n" + "".join(f"{s},{e}\n" for s, e in turns))
        print(f"{name}: {len(x) / SR:.0f} s, {len(turns)} assistant turns")


if __name__ == "__main__":
    main()
