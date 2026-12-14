"""Streaming check on stitched calls: the full live path, timed, on held-out speakers.

Each call joins clips of one CREMA-D *test* actor (never seen in training) with short pauses: four
neutral clips first, so the front end's own adaptive baseline forms as it would at the start of a
real call, then blocks of three clips of one state (about 9 s, so a state lasts longer than the
5 s window, as in a call). Every tick runs FrontEnd -> EmoteTracker exactly as live. A tick is
labelled only when its whole window lies inside one block; ticks straddling a change are unlabelled. Reports per-tick distress AUROC with the
*live* baseline (not the offline stand-in used in training) and per-tick CPU latency.

    python -m air.emote.eval_stream --crema data/raw/crema-d --calls 20 --out eval
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from air.emote.extract import load_audio
from air.emote.labels import load_crema


def stitch(
    blocks: list[pd.DataFrame],
    rng: np.random.Generator,
    gap_s: tuple[float, float] = (0.3, 0.8),
    sr: int = 16_000,
) -> tuple[np.ndarray, list[tuple[float, float, str, int]]]:
    """blocks: list of DataFrames, each the clips of one state. Returns audio and block spans."""
    parts, spans, t = [], [], 0.0
    for block in blocks:
        start = t
        for _, row in block.iterrows():
            # quiet room-noise pause (-60 dBFS), not digital zeros, which the front end flags as dropout
            g = (rng.normal(0, 1e-3, int(rng.uniform(*gap_s) * sr))).astype(np.float32)
            x = load_audio(row.path)
            parts += [g, x]
            t += (len(g) + len(x)) / sr
        spans.append((start, t, block.state.iloc[0], int(block.distress.iloc[0])))
    return np.concatenate(parts), spans


def label_at(spans: list[tuple[float, float, str, int]], t0: float, t1: float) -> tuple[str | None, int | None]:
    """Label of the block containing the whole window [t0, t1], else (None, None)."""
    for a, b, s, d in spans:
        if a <= t0 and t1 <= b + 0.3:
            return s, d
    return None, None


def run(crema_root: Path, n_calls: int, n_blocks: int, seed: int, use_w2v2: bool, test_speakers,
        speech_clips: set[str]):
    """Stream stitched calls through the live front end and EMOTE; returns per-tick rows and stage timings."""
    from air.audio import FrontEnd, load_config
    from air.emote.model import EmoteTracker

    df = load_crema(crema_root)
    df = df[df.speaker.isin(test_speakers)].copy()
    # clips the VAD hears as silence are left out here (their rate is reported in the clip-level eval)
    df["has_speech"] = df["clip"].isin(speech_clips)
    rng = np.random.default_rng(seed)
    tracker = EmoteTracker.load(use_w2v2=use_w2v2)
    cfg = load_config()
    fe = FrontEnd("x", cfg)
    hop = int(cfg.hop_s * cfg.sample_rate)
    rows, fe_ms, em_ms, tot_ms = [], [], [], []
    for c in range(n_calls):
        spk = rng.choice(sorted(df.speaker.unique()))
        d = df[df.speaker == spk]
        rs = lambda: int(rng.integers(1 << 31))
        neu = d[d.emotion == "neutral"].sample(4, random_state=rs())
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
        fe.reset(f"stitched-{c}")
        tracker.reset()
        for j in range(0, len(x) - hop + 1, hop):
            t0 = time.perf_counter()
            obs = fe.process_hop(x[j : j + hop])
            t1 = time.perf_counter()
            audio = fe.window_audio() if tracker.primary is not None else None
            st = tracker.update(obs, audio)
            fe.set_distress_feedback(tracker.baseline_feedback(st))
            t2 = time.perf_counter()
            fe_ms.append((t1 - t0) * 1e3)
            em_ms.append((t2 - t1) * 1e3)
            tot_ms.append((t2 - t0) * 1e3)
            s, dl = label_at(spans, obs.t - obs.window_s, obs.t)
            rows.append({"call": c, "t": obs.t, "state": s, "distress": dl, "p": st.distress_prob,
                         "conf": st.confidence, "pred": st.state.value, "baseline_ready": obs.baseline_ready,
                         "backend": tracker.last_backend})
    return rows, fe_ms, em_ms, tot_ms


def summarise(rows, fe_ms, em_ms, tot_ms) -> dict:
    """Streaming AUROC, abstention and latency percentiles from ``run``'s output."""
    from sklearn.metrics import roc_auc_score

    r = pd.DataFrame(rows)
    lab = r[r.state.notna()]
    after = lab[lab.baseline_ready] if lab.baseline_ready.any() else lab
    pct = lambda a, q: float(np.percentile(a, q))
    out = {
        "ticks": len(r), "labelled_ticks": len(lab),
        "distress_auroc_per_tick": float(roc_auc_score(after.distress.astype(int), after.p)),
        "quiet_distress_auroc_per_tick": float(roc_auc_score(
            (after[after.state != "agitated"].state == "subdued_distress").astype(int),
            after[after.state != "agitated"].p)),
        "agitated_auroc_per_tick": float(roc_auc_score(
            (after[after.state != "subdued_distress"].state == "agitated").astype(int),
            after[after.state != "subdued_distress"].p)),
        "labelled_ticks_scored": len(after),
        "baseline_ready_share": float(r.baseline_ready.mean()),
        "uncertain_share": float((r.pred == "uncertain").mean()),
        "mean_confidence": float(r.conf.mean()),
        "latency_ms": {
            "frontend_p50": pct(fe_ms, 50), "frontend_p95": pct(fe_ms, 95),
            "emote_p50": pct(em_ms, 50), "emote_p95": pct(em_ms, 95),
            "total_p50": pct(tot_ms, 50), "total_p95": pct(tot_ms, 95), "total_max": float(np.max(tot_ms)),
        },
        "backend_share": r.backend.value_counts(normalize=True).to_dict(),
    }
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI: stitched-call streaming evaluation, merged into ``eval/emote_report.json``."""
    import os

    ap = argparse.ArgumentParser()
    ap.add_argument("--crema", type=Path, default=Path("data/raw/crema-d"))
    ap.add_argument("--report", type=Path, default=Path("eval/emote_report.json"))
    ap.add_argument("--calls", type=int, default=20)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--data", type=Path, default=Path("data/interim/emote"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    rep = json.loads(a.report.read_text())
    test_speakers = rep["split"]["test_speaker_ids"]
    eg = pd.read_parquet(a.data / "crema_egemaps.parquet")
    speech = set(eg["clip"][eg.filter(like="__mean").notna().any(axis=1)])
    rep["stitched_calls"] = {"cpu": os.cpu_count(), "n_calls": a.calls, "blocks_per_call": a.blocks}
    for name, w in (("w2v2", True), ("egemaps", False)):
        res = summarise(*run(a.crema, a.calls, a.blocks, a.seed, w, test_speakers, speech))
        rep["stitched_calls"][name] = res
        print(name, json.dumps(res), flush=True)
    a.report.write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
