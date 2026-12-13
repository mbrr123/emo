"""Fit the forecaster's observation model on real EMOTE output (calibration actors only).

Fitted here: per-state mean and within-speaker covariance of y = (logit distress_prob, arousal),
the between-speaker covariance of a per-caller offset, and the lag-1 autocorrelation of y within a
state. Transition rates are NOT fitted: stitched calls have a random block order, so their dynamics
are ours, not a borrower's. They stay the stated prior in ``ForecastParams``.

    python -m air.forecast.fit data/interim/forecast/calib.parquet   # -> config/forecast.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from air.forecast.params import DEFAULT_PATH, STATES, Emission, ForecastParams, save_params

_EPS = 1e-4


def obs_matrix(df: pd.DataFrame) -> np.ndarray:
    """Observation matrix [logit(distress), arousal] for ticks."""
    p = df.distress_prob.clip(_EPS, 1 - _EPS).to_numpy()
    return np.column_stack([np.log(p / (1 - p)), df.arousal.to_numpy()])


def usable(df: pd.DataFrame, min_reliability: float) -> pd.DataFrame:
    """Ticks fit for fitting: labelled, baseline ready and reliable audio."""
    return df[df.state_window.notna() & df.baseline_ready & (df.audio_reliability >= min_reliability)].copy()


def fit(ticks: pd.DataFrame, base: ForecastParams | None = None) -> tuple[ForecastParams, dict]:
    """Fit the observation model (per-state emissions and speaker offset); transitions stay a prior."""
    base = base or ForecastParams()
    d = usable(ticks, base.min_reliability)
    Y = obs_matrix(d)
    d[["y0", "y1"]] = Y
    # speaker x state means, then the population mean per state is the mean over speakers
    ss = d.groupby(["speaker", "state_window"])[["y0", "y1"]].mean()
    state_mean = ss.groupby(level="state_window").mean()
    # per-speaker offset: average over that speaker's states of (speaker-state mean - state mean)
    dev = ss - state_mean.reindex(ss.index.get_level_values("state_window")).to_numpy()
    offsets = dev.groupby(level="speaker").mean()
    spk_cov = np.cov(offsets.to_numpy().T) if len(offsets) > 2 else np.diag([0.3, 0.02])
    # within-speaker residuals around the speaker-state mean
    d_res = d[["y0", "y1"]].to_numpy() - ss.loc[list(zip(d.speaker, d.state_window, strict=True))].to_numpy()
    d[["r0", "r1"]] = d_res
    emissions, info = {}, {"n_ticks": len(d), "n_speakers": int(d.speaker.nunique()), "per_state": {}}
    for s in STATES:
        r = d.loc[d.state_window == s, ["r0", "r1"]].to_numpy()
        cov = np.cov(r.T) + 1e-6 * np.eye(2)
        emissions[s] = Emission(mean=state_mean.loc[s].round(4).tolist(), cov=np.round(cov, 5).tolist(),
                                n_ticks=len(r))
        info["per_state"][s] = {"n_ticks": len(r), "mean": state_mean.loc[s].round(3).tolist(),
                                "sd": np.sqrt(np.diag(cov)).round(3).tolist()}
    # lag-1 autocorrelation of residuals inside a run of one state, consecutive ticks only
    d = d.sort_values(["call", "t"])
    same = (d.call == d.call.shift()) & (d.state_window == d.state_window.shift()) & ((d.t - d.t.shift()).round(3) == 1.0)
    r, rp = d[["r0", "r1"]].to_numpy(), d[["r0", "r1"]].shift().to_numpy()
    m = same.to_numpy()
    phis = [np.corrcoef(r[m, k], rp[m, k])[0, 1] for k in range(2)]
    phi = float(np.clip(np.mean(phis), 0.0, 0.98))
    info.update({"ar_phi_per_dim": np.round(phis, 3).tolist(), "speaker_sd": np.sqrt(np.diag(spk_cov)).round(3).tolist()})
    params = base.model_copy(update={
        "emissions": emissions, "speaker_cov": np.round(spk_cov, 5).tolist(), "ar_phi": round(phi, 4),
        "source_emissions": (f"fitted on {len(d)} real EMOTE ticks from {info['n_speakers']} CREMA-D calibration "
                             "actors (stitched calls, live front end + EMOTE)"),
    })
    return params, info


def main(argv: list[str] | None = None) -> None:
    """CLI: fit on calibration ticks and write ``config/forecast.yaml``."""
    ap = argparse.ArgumentParser()
    ap.add_argument("ticks", type=Path)
    ap.add_argument("--out", type=Path, default=DEFAULT_PATH)
    a = ap.parse_args(argv)
    params, info = fit(pd.read_parquet(a.ticks))
    save_params(params, a.out)
    print(info)


if __name__ == "__main__":
    main()
