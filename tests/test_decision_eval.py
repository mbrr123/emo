"""Decision-quality harness: runs end to end on a synthetic oracle replay (no data files needed)."""

import pandas as pd

from air.evaluation import decisions as D


def _ticks():
    rows = []
    for c in range(2):
        for t in range(1, 90):
            s = "calm" if t < 25 or 45 <= t < 60 else ("agitated" if t < 45 else "subdued_distress")
            rows.append({"call": f"c{c}", "t": float(t), "state_now": s, "emote_state": None})
    return pd.DataFrame(rows)


def test_oracle_policy_never_pressures_distress_and_continues_in_calm_intro():
    r = D.replay(_ticks(), "oracle", D.load_hamilton(), D.load_safety())
    m = D.metrics(r)
    assert m["pressure_on_distress"] <= 0.1  # only the ramp-up ticks may still be "continue"
    assert m["calm_intro_continue_share"] == 1.0
    assert m["median_s_to_protect"] <= 3.0


def test_oracle_ramp_is_bounded_and_reaches_targets():
    d = D.oracle_distress(_ticks().t.to_numpy()[:89], _ticks().state_now.tolist()[:89])
    assert d.min() >= 0.1 - 1e-9 and d.max() <= 0.85 + 1e-9
    assert abs(d[30] - 0.85) < 1e-9


def test_report_carries_provenance():
    md = D.render({"provenance": D.PROVENANCE, "results": {"oracle/ranker_v2": D.metrics(
        D.replay(_ticks(), "oracle", D.load_hamilton(), D.load_safety()))}})
    assert "not real-world validation" in md
