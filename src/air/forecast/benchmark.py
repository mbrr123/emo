"""Forecaster benchmark: persistence vs EWMA vs HMM forward filter vs fixed-rate PF vs adaptive PF.

Two kinds of stitched calls of real CREMA-D speech from test actors (never used to train EMOTE or fit
the observation model; the locked final-test actors are excluded at collection):

- ``tuning``: the 40 tuning calls (random 3-clip blocks, every call has the same dynamics);
- ``speeds``: calls whose caller is slow, medium or fast to escalate (``collect --dynamics-s``).
  This is where per-caller adaptation should matter. We chose these dynamics, so the calls test
  whether the filter can learn a caller's speed, not how real borrowers behave.

Targets, from each tick t (baseline ready only):
- ``any``: the true state is distress at some time in (t, t + h]. Mostly decided by the current state.
- ``onset``: the caller is truly calm at t and a distress episode starts in (t, t + h]. This is the
  real forecasting question (persistence has nothing to go on except leakage of the 5 s window).

Also reported: how well the adaptive filter recovers each caller's escalation speed, a
speaker-grouped cross-validated logistic blend of persistence and the filters, and whether attaching
a forecast changes HAMILTON's executed action (and decision quality) versus no forecast.

    python -m air.forecast.benchmark --tuning data/interim/forecast/test.parquet \\
        --speeds data/interim/forecast/dynamics.parquet --out eval/forecast_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from air.contracts import EmoteState
from air.forecast import (
    AdaptiveParticleForecaster,
    EwmaForecaster,
    ForecastParams,
    HmmForwardForecaster,
    ParticleForecaster,
    PersistenceForecaster,
    load_params,
)

DISTRESS = {"agitated", "subdued_distress"}
HORIZONS = (5, 15, 30)


def makers(params: ForecastParams) -> dict:
    return {
        "persistence": PersistenceForecaster,
        "ewma": EwmaForecaster,
        "hmm_forward": lambda: HmmForwardForecaster(params),
        "fixed_pf": lambda: ParticleForecaster(params, seed=0),
        "adaptive_pf": lambda: AdaptiveParticleForecaster(params, seed=0),
    }


def load_calls(path: Path) -> tuple[pd.DataFrame, dict, dict, dict]:
    ticks = pd.read_parquet(path)
    spans = json.loads(path.with_suffix(".spans.json").read_text())
    mp = path.with_suffix(".meta.json")
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    calls = {c: [EmoteState.model_validate_json(j) for j in g.sort_values("t").emote_state]
             for c, g in ticks.groupby("call")}
    return ticks, spans, meta, calls


def labels(spans: list, t: float, h: float, window_s: float = 5.0) -> tuple[bool, bool | None]:
    """(any distress in (t, t+h], onset in (t, t+h] if the whole 5 s window ending at t is calm else None).

    The onset target needs the whole window calm: right after an episode ends EMOTE's window still holds
    distress speech, so those ticks would reward a method for lag, not for forecasting."""
    any_ = any(s in DISTRESS and a < t + h and b > t for a, b, s in spans)
    calm_window = any(s not in DISTRESS and a <= t - window_s and t <= b for a, b, s in spans)
    if not calm_window:
        return any_, None
    return any_, any(s in DISTRESS and t < a <= t + h for a, b, s in spans)


def run_forecasts(calls: dict, spans: dict, params: ForecastParams, meta: dict) -> tuple[pd.DataFrame, dict]:
    """Every method on every call; one row per (call, tick, method)."""
    rows, ms = [], {}
    for name, mk in makers(params).items():
        t0, n = time.perf_counter(), 0
        for call, states in calls.items():
            f = mk()
            f.reset()
            for s in states:
                fc = f.update(s, s.t)
                n += 1
                if fc is None:
                    continue
                row = {"method": name, "call": call, "speaker": call.rsplit("-", 1)[0], "t": s.t,
                       "ready": s.baseline_ready, "speed": meta.get(call, {}).get("speed"),
                       "esc": fc.escalation_per_min}
                for h in HORIZONS:
                    row[f"p{h}"] = getattr(fc, f"p_distress_{h}s")
                rows.append(row)
        ms[name] = 1e3 * (time.perf_counter() - t0) / max(n, 1)
    df = pd.DataFrame(rows)
    lab = {}
    for call, g in df[df.method == "persistence"].groupby("call"):
        for t in g.t:
            for h in HORIZONS:
                lab[(call, t, h)] = labels(spans[call], t, h)
    for h in HORIZONS:
        df[f"any{h}"] = [lab[(c, t, h)][0] for c, t in zip(df.call, df.t, strict=True)]
        df[f"onset{h}"] = [lab[(c, t, h)][1] for c, t in zip(df.call, df.t, strict=True)]
    return df[df.ready].reset_index(drop=True), ms


def add_blend(df: pd.DataFrame) -> pd.DataFrame:
    """Speaker-grouped 5-fold logistic blend of persistence, HMM and adaptive PF (per horizon and target)."""
    wide = df.pivot_table(index=["call", "speaker", "t"], columns="method", values=[f"p{h}" for h in HORIZONS])
    base = df[df.method == "persistence"].set_index(["call", "speaker", "t"])
    out = base.copy()
    out["method"] = "blend"
    lg = lambda x: np.log(np.clip(x, 1e-4, 1 - 1e-4) / (1 - np.clip(x, 1e-4, 1 - 1e-4)))
    groups = wide.index.get_level_values("speaker")
    for h in HORIZONS:
        X = np.column_stack([lg(wide[(f"p{h}", m)].to_numpy()) for m in ("persistence", "hmm_forward", "adaptive_pf")])
        y = base.loc[wide.index, f"any{h}"].astype(int).to_numpy()
        pred = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, groups):
            pred[te] = LogisticRegression(C=1.0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        out.loc[wide.index, f"p{h}"] = pred
    return pd.concat([df, out.reset_index()], ignore_index=True)


def scores(df: pd.DataFrame) -> dict:
    res: dict = {}
    for m, g in df.groupby("method", sort=False):
        res[m] = {}
        for target in ("any", "onset"):
            for h in HORIZONS:
                d = g[g[f"{target}{h}"].notna()]
                y, p = d[f"{target}{h}"].astype(int).to_numpy(), d[f"p{h}"].to_numpy()
                if len(np.unique(y)) < 2:
                    continue
                res[m][f"{target}_{h}s"] = {"auroc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)),
                                            "base_rate": float(y.mean()), "n": int(len(y))}
    return res


def paired_ci(df: pd.DataFrame, a: str, b: str, target: str, h: int, n: int = 200, seed: int = 0) -> tuple:
    """95 % speaker-bootstrap interval of AUROC(a) - AUROC(b)."""
    rng = np.random.default_rng(seed)
    col = f"{target}{h}"
    d = df[df.method.isin([a, b]) & df[col].notna()]
    spk = d.speaker.unique()
    by = {s: d[d.speaker == s] for s in spk}
    diffs = []
    for _ in range(n):
        x = pd.concat([by[s] for s in rng.choice(spk, len(spk))])
        try:
            da = x[x.method == a]
            db = x[x.method == b]
            diffs.append(roc_auc_score(da[col].astype(int), da[f"p{h}"]) - roc_auc_score(db[col].astype(int), db[f"p{h}"]))
        except ValueError:
            continue
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def adaptation(df: pd.DataFrame, meta: dict) -> dict:
    """Does the adaptive filter's learned escalation rate track the caller's true speed?"""
    pf = df[df.method == "adaptive_pf"]
    out: dict = {"by_speed": {}, "spearman": {}}
    true = {c: 60.0 / m["calm_s"] for c, m in meta.items()}
    for at in (60, 120, None):
        g = pf if at is None else pf[pf.t <= at]
        last = g.sort_values("t").groupby("call").esc.last()
        last = last[last.index.isin(true)]
        key = "end" if at is None else f"{at}s"
        rho = spearmanr([true[c] for c in last.index], last.to_numpy())
        out["spearman"][key] = {"rho": float(rho.statistic), "p": float(rho.pvalue), "n": int(len(last))}
        for sp in ("slow", "medium", "fast"):
            v = last[[meta[c]["speed"] == sp for c in last.index]]
            out["by_speed"].setdefault(sp, {"true_per_min": 60.0 / next(m["calm_s"] for m in meta.values()
                                                                    if m["speed"] == sp)})
            out["by_speed"][sp][key] = {"median": float(v.median()), "q25": float(v.quantile(0.25)),
                                        "q75": float(v.quantile(0.75))}
    return out


PREV_FORECAST_RISE = {"continue": -2.0, "slow_down_empathise": 1.5, "offer_restructuring": 0.5, "human_handoff": 1.0}


def hamilton_effect(ticks: pd.DataFrame, params: ForecastParams) -> dict:
    """Executed actions and decision quality with no forecast vs each forecaster attached."""
    from air.contracts import Action
    from air.evaluation.decisions import metrics, replay
    from air.hamilton import load_config as load_hamilton
    from air.safety import load_config as load_safety

    hcfg, scfg = load_hamilton(), load_safety()
    # The ranker's forecast_rise weights before they were set to 0 (2026-12-13), so this measurement
    # shows what reading the forecast WOULD change; with the shipped weights it changes nothing.
    w = {a: hcfg.weights[a].model_copy(update={"forecast_rise": PREV_FORECAST_RISE[a.value]}) for a in Action}
    hcfg = hcfg.model_copy(update={"weights": w})
    setups = {"none": None, "hmm_forward": lambda: HmmForwardForecaster(params),
              "adaptive_pf": lambda: AdaptiveParticleForecaster(params, seed=0)}
    runs = {k: replay(ticks, "emote", hcfg, scfg, make_forecaster=mk) for k, mk in setups.items()}
    ref = runs["none"]
    out = {}
    for k, r in runs.items():
        changed = r.executed.to_numpy() != ref.executed.to_numpy()
        out[k] = {**metrics(r), "executed_differs_from_none": float(changed.mean()),
                  "proposed_differs_from_none": float((r.proposed.to_numpy() != ref.proposed.to_numpy()).mean())}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tuning", type=Path, default=Path("data/interim/forecast/test.parquet"))
    ap.add_argument("--speeds", type=Path, default=Path("data/interim/forecast/dynamics.parquet"))
    ap.add_argument("--speeds-calib", type=Path, default=Path("data/interim/forecast/dynamics_calib.parquet"),
                    help="speed calls from calibration actors: an independent replicate")
    ap.add_argument("--out", type=Path, default=Path("eval/forecast_benchmark.json"))
    ap.add_argument("--no-hamilton", action="store_true")
    a = ap.parse_args(argv)
    params = load_params()
    rep: dict = {"params": {"source_emissions": params.source_emissions, "source_rates": params.source_rates,
                            "rate_prior_shape": params.rate_prior_shape, "n_particles": params.n_particles},
                 "sets": {}}
    for name, path in (("tuning", a.tuning), ("speeds", a.speeds), ("speeds_calib_actors", a.speeds_calib)):
        if not path.exists():
            continue
        ticks, spans, meta, calls = load_calls(path)
        df, ms = run_forecasts(calls, spans, params, meta)
        df = add_blend(df)
        s = {"n_calls": len(calls), "n_ticks": int(len(ticks)), "ms_per_tick": ms, "scores": scores(df),
             "auroc_diff_ci95": {}}
        for b in ("persistence", "hmm_forward"):
            for target, h in (("any", 15), ("onset", 15)):
                s["auroc_diff_ci95"][f"adaptive_pf-{b} {target}_{h}s"] = paired_ci(df, "adaptive_pf", b, target, h)
        if meta:
            s["adaptation"] = adaptation(df, meta)
            s["scores_by_speed"] = {sp: scores(df[df.speed == sp]) for sp in ("slow", "medium", "fast")}
        if not a.no_hamilton:
            s["hamilton"] = hamilton_effect(ticks, params)
        rep["sets"][name] = s
        print(name, json.dumps({k: v for k, v in s.items() if k in ("ms_per_tick", "auroc_diff_ci95", "adaptation")},
                               indent=1), flush=True)
    a.out.write_text(json.dumps(rep, indent=2))
    a.out.with_suffix(".md").write_text(render(rep))
    print(render(rep))


def render(rep: dict) -> str:
    p = rep["params"]
    L = ["# Forecaster benchmark: persistence vs HMM vs adaptive particle filter", "",
         "**Data provenance.** Stitched acted clips (CREMA-D test actors; the locked final-test actors are never "
         "used). We chose the block order and the caller speeds, so these calls test whether each method can track "
         "and learn the dynamics it is given. Nothing here validates the dynamics on real borrower calls.", "",
         f"- Observation model: {p['source_emissions']}.",
         f"- Transition rates: {p['source_rates']}. Adaptive filter: Gamma prior per rate, shape "
         f"{p['rate_prior_shape']}, {p['n_particles']} particles, conjugate rejuvenation every step.", "",
         "Methods: `persistence` = EMOTE's current distress_prob for every horizon; `ewma` = smoothed level + trend; "
         "`hmm_forward` = exact forward filter, fixed population rates; `fixed_pf` = the previous particle filter "
         "(one rate multiplier per call, jittered); `adaptive_pf` = particles carry their own six rates, learned "
         "from their own state path (conjugate Gamma posterior, redrawn every step); `blend` = speaker-grouped "
         "5-fold logistic regression on persistence, HMM and adaptive PF (trained on the `any` target).", "",
         "Sets: `tuning` = the 40 tuning calls (test actors, random 3-clip blocks, every caller has the same "
         "dynamics); `speeds` = 45 calls from the same test actors with slow / medium / fast callers; "
         "`speeds_calib_actors` = 45 speed calls from the 13 calibration actors (the observation model was fitted "
         "on these actors' random-block calls), an independent replicate. The adaptive filter's design was "
         "changed after its first version failed on `speeds`; its settings were then checked on "
         "`speeds_calib_actors`, not tuned on `speeds`.", "",
         "Targets: `any` = distress at some time in the next h s (mostly decided by the current state); `onset` = "
         "the caller has been calm for the whole 5 s window and a distress episode starts within h s (the actual "
         "forecasting question; persistence has no information about it beyond EMOTE noise).", ""]
    for name, s in rep["sets"].items():
        L += [f"## {name} calls ({s['n_calls']} calls, {s['n_ticks']} ticks)", "",
              "| Method | " + " | ".join(f"{t} {h}s AUROC" for t in ("any", "onset") for h in HORIZONS) +
              " | any 15s Brier | onset 15s Brier | ms/tick |",
              "|---|" + "---|" * 9]
        for m, r in s["scores"].items():
            cell = lambda k, f="auroc", r=r: f"{r[k][f]:.3f}" if k in r else "n/a"
            L.append(f"| {m} | " + " | ".join(cell(f"{t}_{h}s") for t in ("any", "onset") for h in HORIZONS) +
                     f" | {cell('any_15s', 'brier')} | {cell('onset_15s', 'brier')} | "
                     f"{s['ms_per_tick'].get(m, float('nan')):.2f} |")
        r0 = next(iter(s["scores"].values()))
        L += ["", "Base rates: " + ", ".join(f"{k} {v['base_rate']:.2f}" for k, v in r0.items()), "",
              "AUROC difference, 95 % speaker-bootstrap interval:", ""]
        for k, (lo, hi) in s["auroc_diff_ci95"].items():
            L.append(f"- {k}: [{lo:+.3f}, {hi:+.3f}]")
        if "adaptation" in s:
            ad = s["adaptation"]
            L += ["", "### Does the adaptive filter learn each caller's speed?", "",
                  "Escalation rate the filter has learned (exits from calm per minute, posterior mean), median "
                  "[IQR] over calls, against the rate the calls were generated with.", "",
                  "| Caller speed | True /min | after 60 s | after 120 s | end of call |", "|---|---|---|---|---|"]
            for sp, v in ad["by_speed"].items():
                f = lambda k, v=v: f"{v[k]['median']:.2f} [{v[k]['q25']:.2f}, {v[k]['q75']:.2f}]"
                L.append(f"| {sp} | {v['true_per_min']:.2f} | {f('60s')} | {f('120s')} | {f('end')} |")
            L += ["", "Spearman correlation of learned vs true rate: " + ", ".join(
                f"{k} rho={v['rho']:.2f} (p={v['p']:.3g}, n={v['n']})" for k, v in ad["spearman"].items()), ""]
            L += ["Onset AUROC at 15 s by caller speed:", "", "| Method | slow | medium | fast |", "|---|---|---|---|"]
            for m in s["scores"]:
                c = [s["scores_by_speed"][sp].get(m, {}).get("onset_15s") for sp in ("slow", "medium", "fast")]
                L.append(f"| {m} | " + " | ".join("n/a" if x is None else f"{x['auroc']:.3f}" for x in c) + " |")
        if "hamilton" in s:
            L += ["", "### Does the forecast change HAMILTON's action?", "",
                  "EMOTE's recorded output replayed through the safety controller and HAMILTON, with no forecast "
                  "attached vs each forecaster attached (as in the live pipeline). The controller ignores the "
                  "forecast (advisory). HAMILTON's ranker is run with its previous `forecast_rise` weights "
                  "(continue -2.0, slow down 1.5, restructuring 0.5, handoff 1.0) to measure what reading the "
                  "forecast would change. Because it gave no protection gain, the shipped weights are 0 "
                  "(`config/hamilton.yaml`): the forecast is display-only for HAMILTON.", "",
                  "| Forecast | Executed action differs from none | Proposed differs | Continue while distressed | "
                  "Median s to protect | Handoff before any distress | Calm intro: continue | Restructuring share | "
                  "Switches/min |", "|---|---|---|---|---|---|---|---|---|"]
            for k, r in s["hamilton"].items():
                fmt = lambda x, f: "n/a" if x is None else f.format(x)
                L.append(f"| {k} | {r['executed_differs_from_none']:.1%} | {r['proposed_differs_from_none']:.1%} | "
                         f"{fmt(r['pressure_on_distress'], '{:.1%}')} | {fmt(r['median_s_to_protect'], '{:.1f}')} | "
                         f"{fmt(r['false_handoff_calls'], '{:.0%}')} | {fmt(r['calm_intro_continue_share'], '{:.1%}')} | "
                         f"{r['restructuring_share']:.1%} | {fmt(r['action_switches_per_min'], '{:.1f}')} |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
