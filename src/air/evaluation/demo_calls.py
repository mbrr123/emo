"""Build the locked demo calls from the held-out CREMA-D actors (config/demo_holdout.yaml).

Each call: four neutral clips (calm opening), then calm / agitated / subdued-distress blocks of
three clips each, one actor per call. Written as 16 kHz WAV plus a JSON of block spans (ground
truth for scoring). Stitched acted clips: a demo and a final stress test, not real call data.
Do not tune anything on these.

    python -m air.evaluation.demo_calls --out data/demo_calls
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from air import holdout
from air.emote.eval_stream import stitch
from air.emote.labels import load_crema

PLAN = ("calm", "agitated", "calm", "subdued_distress", "agitated")


def main(argv: list[str] | None = None) -> None:
    """CLI: build the five locked demo calls from held-out CREMA-D actors."""
    import soundfile as sf

    ap = argparse.ArgumentParser()
    ap.add_argument("--crema", type=Path, default=Path("data/raw/crema-d"))
    ap.add_argument("--out", type=Path, default=Path("data/demo_calls"))
    a = ap.parse_args(argv)
    cfg = holdout.config()
    actors = cfg["crema_d"]["speakers"]
    n, rng = cfg["demo_calls"]["n"], np.random.default_rng(cfg["demo_calls"]["seed"])
    df = load_crema(a.crema)
    a.out.mkdir(parents=True, exist_ok=True)
    index = {}
    for c, spk in enumerate(rng.choice(actors, n, replace=False)):
        d = df[df.speaker == spk]
        rs = lambda: int(rng.integers(1 << 31))
        neu = d[d.emotion == "neutral"].sample(4, random_state=rs())
        blocks, used = [neu], set(neu.index)
        for state in PLAN[c % len(PLAN):] + PLAN[: c % len(PLAN)]:
            pool = d[(d.state == state) & ~d.index.isin(used)]
            b = pool.sample(min(3, len(pool)), random_state=rs())
            used |= set(b.index)
            blocks.append(b)
        x, spans = stitch(blocks, rng)
        name = f"demo{c:02d}_{spk}"
        sf.write(a.out / f"{name}.wav", x, 16_000)
        index[name] = [(float(s0), float(s1), st) for s0, s1, st, _ in spans]
    (a.out / "spans.json").write_text(json.dumps(index, indent=1))
    print(json.dumps({k: [s for *_, s in v] for k, v in index.items()}, indent=1))


if __name__ == "__main__":
    main()
