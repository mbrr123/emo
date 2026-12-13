"""Record EMOTE's per-second output on stitched calls of real CREMA-D speech, with the true state.

This is the data the forecaster's observation model is fitted on (calibration actors) and evaluated
on (test actors, never used for EMOTE training, calibration or forecaster fitting). Each call is the
same construction as ``air.emote.eval_stream``: four neutral clips so the live baseline forms, then
blocks of three clips of one state. The block order is random, so these calls say nothing about
real conversational dynamics; they are used only for what EMOTE's output looks like in each state.

    python -m air.forecast.collect --split calib --calls 40 --out data/interim/forecast/calib.parquet
    python -m air.forecast.collect --split test  --calls 40 --out data/interim/forecast/test.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from air.emote.eval_stream import label_at, stitch
from air.emote.labels import load_crema


def state_at(spans: list[tuple[float, float, str, int]], t: float) -> str | None:
    """True state at time ``t``, if inside a block."""
    for a, b, s, _ in spans:
        if a <= t <= b:
            return s
    return None


LEGACY_BASELINE = {"baseline": {"commit_delay_ticks": 0, "distress_release_ticks": 0, "reanchor_max_distress": 1.1}}


def run(crema_root: Path, speakers, n_calls: int, n_blocks: int, seed: int, speech_clips: set[str],
        use_w2v2: bool = True, legacy: bool = False, prior: float = 0.25):
    """``legacy`` = the pre-2026-12-12 behaviour (no baseline contamination guards, baseline inputs
    used as soon as provisional, no distress prior shift, first estimate on any speech), for
    before/after comparisons."""
    from air.audio import FrontEnd, load_config
    from air.emote.model import EmoteTracker

    df = load_crema(crema_root)
    df = df[df.speaker.isin(speakers)].copy()
    df["has_speech"] = df["clip"].isin(speech_clips)
    rng = np.random.default_rng(seed)
    from air.emote.model import TrackerConfig

    tracker = EmoteTracker.load(use_w2v2=use_w2v2, cfg=TrackerConfig(
        baseline_inputs_when_ready_only=not legacy, distress_prior=None if legacy else prior,
        first_estimate_min_speech_s=0.0 if legacy else 1.5, feedback_uses_state_head=not legacy))
    cfg = load_config(**(LEGACY_BASELINE if legacy else {}))
    fe = FrontEnd("x", cfg)
    hop = int(cfg.hop_s * cfg.sample_rate)
    rows, call_spans = [], {}
    for c in range(n_calls):
        spk = rng.choice(sorted(df.speaker.unique()))
        d = df[df.speaker == spk]
        rs = lambda: int(rng.integers(1 << 31))
        neu = d[(d.emotion == "neutral") & d.has_speech].sample(4, random_state=rs())
        blocks, used = [neu], set(neu.index)
        for _ in range(n_blocks):
            state = rng.choice(["calm", "agitated", "subdued_distress"])
            pool = d[(d.state == state) & d.has_speech & ~d.index.isin(used)]
            if len(pool) < 3:
                continue
            b = pool.sample(3, random_state=rs())
            used |= set(b.index)
            blocks.append(b)
        x, spans = stitch(blocks, rng)
        call = f"{spk}-{c}"
        call_spans[call] = [(float(a), float(b), s) for a, b, s, _ in spans]
        fe.reset(call)
        tracker.reset()
        for j in range(0, len(x) - hop + 1, hop):
            obs = fe.process_hop(x[j : j + hop])
            st = tracker.update(obs, fe.window_audio() if tracker.primary is not None else None)
            fe.set_distress_feedback(tracker.baseline_feedback(st))
            window_state, _ = label_at(spans, obs.t - obs.window_s, obs.t)
            bu = getattr(fe, "last_baseline_update", None)
            # baseline contamination check: did any distress audio reach the baseline this tick?
            committed = [] if bu is None else [ct for ct in bu.committed_t if ct is not None]
            contaminated = sum(1 for ct in committed if any(
                s in ("agitated", "subdued_distress") and a < ct and ct - obs.window_s < b
                for a, b, s, _ in spans))
            rows.append({
                "call": call, "speaker": spk, "t": obs.t,
                "state_now": state_at(spans, obs.t),       # block containing the newest audio
                "state_window": window_state,              # block containing the whole 5 s window
                "distress_prob": st.distress_prob, "arousal": st.arousal, "valence": st.valence,
                "confidence": st.confidence, "audio_reliability": st.audio_reliability,
                "baseline_ready": st.baseline_ready, "pred": st.state.value,
                "emote_state": st.model_dump_json(),
                "baseline_committed": len(committed), "baseline_committed_distress": contaminated,
            })
    return pd.DataFrame(rows), call_spans


def main(argv: list[str] | None = None) -> None:
    """CLI: collect real EMOTE ticks on stitched calls for one split."""
    from air.emote.model import load_bundle

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["calib", "test"], required=True)
    ap.add_argument("--crema", type=Path, default=Path("data/raw/crema-d"))
    ap.add_argument("--report", type=Path, default=Path("eval/emote_report.json"))
    ap.add_argument("--data", type=Path, default=Path("data/interim/emote"))
    ap.add_argument("--calls", type=int, default=40)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--legacy", action="store_true", help="old baseline + early baseline inputs, for A/B")
    ap.add_argument("--prior", type=float, default=0.25, help="EmoteTracker distress_prior")
    a = ap.parse_args(argv)
    if a.split == "test":
        speakers = json.loads(a.report.read_text())["split"]["test_speaker_ids"]
    else:
        speakers = load_bundle("egemaps").meta["calib_speakers"]
    eg = pd.read_parquet(a.data / "crema_egemaps.parquet")
    speech = set(eg["clip"][eg.filter(like="__mean").notna().any(axis=1)])
    ticks, spans = run(a.crema, speakers, a.calls, a.blocks, a.seed + (a.split == "test"), speech,
                        legacy=a.legacy, prior=a.prior)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ticks.to_parquet(a.out)
    a.out.with_suffix(".spans.json").write_text(json.dumps(spans))
    print(f"{a.split}: {len(ticks)} ticks, {ticks.call.nunique()} calls, {ticks.speaker.nunique()} speakers")


if __name__ == "__main__":
    main()
