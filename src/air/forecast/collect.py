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


# Callers with different escalation speeds, for testing whether the adaptive filter learns them.
# Mean seconds spent calm before a distress episode, and mean length of an episode. Durations are
# drawn from an exponential and rounded to whole clips (~2.9 s each with the gap). These are OUR
# choices, so the resulting calls test adaptation, never real borrower dynamics.
SPEEDS = {"slow": {"calm_s": 75.0, "distress_s": 12.0},
          "medium": {"calm_s": 25.0, "distress_s": 12.0},
          "fast": {"calm_s": 8.0, "distress_s": 12.0}}


def dynamics_blocks(d: pd.DataFrame, rng: np.random.Generator, speed: str, call_s: float,
                    clip_s: float = 2.9) -> list[pd.DataFrame]:
    """Blocks after the neutral intro for one caller of the given speed: calm and distress episodes with
    exponential durations, starting calm, until ``call_s`` seconds. Clips are reused once a pool runs out."""
    sp = SPEEDS[speed]
    rs = lambda: int(rng.integers(1 << 31))
    used: set = set()

    def take(state: str, k: int) -> pd.DataFrame:
        pool = d[(d.state == state) & d.has_speech]
        fresh = pool[~pool.index.isin(used)]
        b = fresh.sample(min(k, len(fresh)), random_state=rs()) if len(fresh) else fresh
        if len(b) < k:
            b = pd.concat([b, pool.sample(k - len(b), replace=True, random_state=rs())])
        used.update(b.index)
        return b

    blocks, t, state = [], 0.0, "calm"
    while t < call_s:
        mean = sp["calm_s"] if state == "calm" else sp["distress_s"]
        k = max(1, int(round(rng.exponential(mean) / clip_s)))
        blocks.append(take(state, k))
        t += k * clip_s
        state = str(rng.choice(["agitated", "subdued_distress"])) if state == "calm" else "calm"
    return blocks


LEGACY_BASELINE = {"baseline": {"commit_delay_ticks": 0, "distress_release_ticks": 0, "reanchor_max_distress": 1.1}}


def run(crema_root: Path, speakers, n_calls: int, n_blocks: int, seed: int, speech_clips: set[str],
        use_w2v2: bool = True, legacy: bool = False, prior: float = 0.25, dynamics_s: float | None = None):
    """``legacy`` = the pre-2026-12-12 behaviour (no baseline contamination guards, baseline inputs
    used as soon as provisional, no distress prior shift, first estimate on any speech), for
    before/after comparisons.

    ``dynamics_s``: instead of random 3-clip blocks, give each call a caller speed (slow / medium /
    fast, in turn) and generate calm and distress episodes of that speed for about this many seconds.
    The speed and its mean durations per call are returned in ``call_meta``."""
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
    rows, call_spans, call_meta = [], {}, {}
    speeds = list(SPEEDS)
    for c in range(n_calls):
        spk = rng.choice(sorted(df.speaker.unique()))
        d = df[df.speaker == spk]
        rs = lambda: int(rng.integers(1 << 31))
        neu = d[(d.emotion == "neutral") & d.has_speech].sample(4, random_state=rs())
        blocks, used = [neu], set(neu.index)
        if dynamics_s is not None:
            speed = speeds[c % len(speeds)]
            blocks += dynamics_blocks(d[~d.index.isin(used)], rng, speed, dynamics_s)
            call_meta[f"{spk}-{c}"] = {"speed": speed, **SPEEDS[speed]}
        for _ in range(0 if dynamics_s is not None else n_blocks):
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
    return pd.DataFrame(rows), call_spans, call_meta


def speech_clips(egemaps_parquet: Path, crema_root: Path, speakers) -> set[str]:
    """Clips in which the front end found speech: from EMOTE's extracted features when present, else by
    running the same front end over these speakers' clips (same criterion: any eGeMAPS mean defined)."""
    if egemaps_parquet.exists():
        eg = pd.read_parquet(egemaps_parquet)
    else:
        from air.emote.extract import egemaps_rows

        df = load_crema(crema_root)
        eg = egemaps_rows(df[df.speaker.isin(list(speakers))], log_every=0)
    return set(eg["clip"][eg.filter(like="__mean").notna().any(axis=1)])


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
    ap.add_argument("--dynamics-s", type=float, default=None,
                    help="caller-speed calls (slow/medium/fast episodes) of about this many seconds")
    a = ap.parse_args(argv)
    from air import holdout

    if a.split == "test":
        speakers = json.loads(a.report.read_text())["split"]["test_speaker_ids"]
    else:
        speakers = load_bundle("egemaps").meta["calib_speakers"]
    speakers = [s for s in speakers if not holdout.is_held_out(s)]  # never touch the locked final test
    speech = speech_clips(a.data / "crema_egemaps.parquet", a.crema, speakers)
    seed = a.seed + (a.split == "test") + (0 if a.dynamics_s is None else 100)
    ticks, spans, meta = run(a.crema, speakers, a.calls, a.blocks, seed, speech,
                             legacy=a.legacy, prior=a.prior, dynamics_s=a.dynamics_s)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ticks.to_parquet(a.out)
    a.out.with_suffix(".spans.json").write_text(json.dumps(spans))
    if meta:
        a.out.with_suffix(".meta.json").write_text(json.dumps(meta))
    print(f"{a.split}: {len(ticks)} ticks, {ticks.call.nunique()} calls, {ticks.speaker.nunique()} speakers")


if __name__ == "__main__":
    main()
