"""False alarms on neutral speech: how often does the live stack de-escalate or hand off a caller
who is simply talking normally?

Builds one ~90 s "call" per speaker from a public neutral-speech corpus (LibriSpeech dev-clean:
read audiobook speech, 40 speakers), joined with short room-noise pauses, and runs every tick
through FrontEnd -> EmoteTracker -> SafetyController -> HAMILTON exactly as live. Every tick is
labelled calm, so any de-escalation or handoff is a false alarm.

Then picks EMOTE's ``distress_prior`` on half the speakers (``--fit``) and checks it on the other
half, so the choice is never scored on the speakers it was fitted on. Read speech is calmer and
cleaner than a collections call: this is public-corpus validation of the false-alarm side only,
not real call data.

    python -m air.evaluation.calm_calls --root data/raw/librispeech/LibriSpeech/dev-clean
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROVENANCE = ("LibriSpeech dev-clean (read audiobook speech, CC BY 4.0) stitched into one call per speaker. "
              "Public-corpus check of false alarms on neutral speech; not real call data.")


def speaker_files(root: Path) -> dict[str, list[Path]]:
    """LibriSpeech FLAC files grouped by speaker."""
    out: dict[str, list[Path]] = {}
    for spk in sorted(p for p in root.iterdir() if p.is_dir()):
        out[spk.name] = sorted(spk.rglob("*.flac"))
    return out


def build_call(files: list[Path], seconds: float, rng: np.random.Generator, sr: int = 16_000) -> np.ndarray:
    """Join one speaker's read speech into a call of about ``seconds`` seconds."""
    from air.emote.extract import load_audio

    parts, n = [], 0
    for f in files:
        g = rng.normal(0, 1e-3, int(rng.uniform(0.3, 0.8) * sr)).astype(np.float32)
        x = load_audio(str(f))
        parts += [g, x]
        n += len(g) + len(x)
        if n >= seconds * sr:
            break
    return np.concatenate(parts)[: int(seconds * sr)]


def run_call(x: np.ndarray, call: str, tracker, fe, prior: float | None) -> list[dict]:
    """Run one neutral call through EMOTE, the controller and HAMILTON."""
    from air.evaluation.decisions import script_step
    from air.hamilton import Hamilton
    from air.safety import SafetyController

    tracker.cfg.distress_prior = prior
    fe.reset(call)
    tracker.reset()
    ctl = SafetyController(call_id=call, now=0.0)
    ham = Hamilton(use_configured_backend=False)
    hop = int(fe.cfg.hop_s * fe.cfg.sample_rate)
    rows = []
    for j in range(0, len(x) - hop + 1, hop):
        obs = fe.process_hop(x[j : j + hop])
        st = tracker.update(obs, fe.window_audio() if tracker.primary is not None else None)
        fe.set_distress_feedback(tracker.baseline_feedback(st))
        ctl.observe(st, obs.t)
        d = ctl.tick(obs.t)
        out = ham.step(d, st, script_step(obs.t))
        rows.append({"call": call, "t": obs.t, "distress_prob": st.distress_prob, "confidence": st.confidence,
                     "baseline_ready": st.baseline_ready, "mode": d.mode.value, "rule": d.rule.value,
                     "executed": out.executed.value})
    return rows


def summary(r: pd.DataFrame) -> dict:
    """False-alarm statistics for neutral calls."""
    calls = r.groupby("call")
    ho = calls.apply(lambda g: (g["mode"] == "handoff").any(), include_groups=False)
    return {
        "calls": int(r.call.nunique()), "ticks": int(len(r)),
        "normal_share": float((r["mode"] == "normal").mean()),
        "deescalate_share": float((r["mode"] == "deescalate").mean()),
        "calls_handed_off": float(ho.mean()),
        "continue_share": float((r.executed == "continue").mean()),
        "distress_median": float(r.distress_prob.median()),
        "distress_p90": float(r.distress_prob.quantile(0.9)),
        "share_distress_ge_0.4": float((r.distress_prob >= 0.4).mean()),
        "share_distress_ge_0.7": float((r.distress_prob >= 0.7).mean()),
    }


def main(argv: list[str] | None = None) -> None:
    """CLI: false alarms on neutral speech for several distress priors."""
    from air.audio import FrontEnd, load_config
    from air.emote.model import EmoteTracker

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/raw/librispeech/LibriSpeech/dev-clean"))
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--priors", type=float, nargs="+", default=[0.5, 0.35, 0.25])
    ap.add_argument("--out", type=Path, default=Path("eval"))
    ap.add_argument("--max-calls", type=int, default=40)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    spk = speaker_files(a.root)
    names = sorted(spk)[: a.max_calls]
    order = rng.permutation(len(names))
    fit = {names[i] for i in order[: len(names) // 2]}
    tracker, fe = EmoteTracker.load(), FrontEnd("x", load_config())
    calls = {n: build_call(spk[n], a.seconds, rng) for n in names}
    rows = []
    for prior in a.priors:
        for n in names:
            for r in run_call(calls[n], f"ls_{n}", tracker, fe, prior):
                rows.append({**r, "prior": prior, "half": "fit" if n in fit else "check"})
        print("prior", prior, "done", flush=True)
    df = pd.DataFrame(rows)
    rep: dict = {"provenance": PROVENANCE, "by_prior": {}}
    for (prior, half), g in df.groupby(["prior", "half"]):
        rep["by_prior"].setdefault(str(prior), {})[half] = summary(g)
    # choose: the largest prior (least shift) whose fit-half handoff rate is the minimum seen
    fit_ho = {p: rep["by_prior"][str(p)]["fit"]["calls_handed_off"] for p in a.priors}
    best = min(fit_ho.values())
    chosen = max(p for p, v in fit_ho.items() if v <= best + 1e-9)
    rep["chosen_prior"] = chosen
    rep["chosen_check_half"] = rep["by_prior"][str(chosen)]["check"]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "calm_calls_report.json").write_text(json.dumps(rep, indent=2))
    L = ["# False alarms on neutral speech", "", f"**Data provenance.** {PROVENANCE}", "",
         "Every tick is calm, so anything but normal mode is a false alarm. `fit` = the speakers the prior "
         "was chosen on; `check` = the other half.", "",
         "| distress_prior | Half | Calls | Normal share | De-escalate share | Calls handed off | Distress median | "
         "Distress p90 | Ticks ≥ 0.4 | Ticks ≥ 0.7 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for p, halves in rep["by_prior"].items():
        for h, s in sorted(halves.items(), reverse=True):
            L.append(f"| {p} | {h} | {s['calls']} | {s['normal_share']:.1%} | {s['deescalate_share']:.1%} | "
                     f"{s['calls_handed_off']:.0%} | {s['distress_median']:.2f} | {s['distress_p90']:.2f} | "
                     f"{s['share_distress_ge_0.4']:.1%} | {s['share_distress_ge_0.7']:.1%} |")
    L += ["", f"Chosen on the fit half: distress_prior = {chosen}. A lower prior also lowers sensitivity to real "
          "distress, so check it against the decision report before shipping it."]
    (a.out / "calm_calls_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
