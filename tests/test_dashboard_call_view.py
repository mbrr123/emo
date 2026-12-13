"""Full call view helpers on synthetic tick records (no Streamlit, no models)."""

import json

from air.dashboard import call_view as cv
from air.dashboard.live_proc import RecordedRun


def _tick(t, mode="normal", executed="continue", pred="calm", **kw):
    r = {"kind": "tick", "t": float(t), "mode": mode, "executed": executed, "pred": pred, "distress_prob": 0.1,
         "p_distress_5s": 0.1, "p_distress_15s": 0.2, "p_distress_30s": 0.3, "confidence": 0.8,
         "allowed": "continue,human_handoff,offer_restructuring,slow_down_empathise", "rule": "5_normal",
         "triggers": json.dumps({"distress_prob": 0.1}), "is_speech": True, "baseline_ready": t > 2}
    r.update(kw)
    return r


def test_segments_merge_runs_and_skip_none():
    rows = [_tick(1), _tick(2), _tick(3, mode="deescalate"), _tick(4, mode=None), _tick(5, mode="handoff")]
    assert cv.segments(rows, "mode") == [(0.0, 2.0, "normal"), (2.0, 3.0, "deescalate"), (4.0, 5.0, "handoff")]


def test_panels_render_override_and_escape():
    r = _tick(9, mode="deescalate", executed="slow_down_empathise", proposed="continue",
              allowed="human_handoff,slow_down_empathise", rule="4_rising_risk",
              explanation="<b>x</b>", suggested_line="Take your time.")
    assert "safety gate overrode" in cv.hamilton_card(r)
    assert "&lt;b&gt;x&lt;/b&gt;" in cv.hamilton_text(r) and "Take your time." in cv.hamilton_text(r)
    chips = cv.allowed_chips(r)
    assert "class='off'>Continue" in chips and "class='on'>Human handoff" in chips
    assert "Rule 4" in cv.gate_card(r)
    assert "Watchdog" in cv.gate_card(r, {"kind": "watchdog", "mode": "handoff", "rule": "1_failsafe"})


def test_forecast_bands_and_timeline_tolerate_missing_fields():
    r = _tick(5, emote_state=json.dumps({"forecast": {"band_5s": [0.0, 0.2], "band_15s": [0.1, 0.3],
                                                      "band_30s": [0.2, 0.4], "regime_probs": {"stable": 0.9}}}))
    assert cv.forecast_bands(r)["bands"][15] == [0.1, 0.3]
    assert "stable" in cv.regime_text(r)
    cv.forecast_fig(r)
    cv.forecast_fig({})
    cv.scores_fig({})
    fig = cv.call_timeline([_tick(t) for t in range(1, 40)] + [_tick(40, pred=None, mode=None, executed=None)],
                           window_s=30, watchdog_ts=[12.0, None])
    assert fig.layout.xaxis.range[0] == 10.0
    cv.call_timeline([])


def test_summary_and_recorded_run(tmp_path):
    ticks = [_tick(1), _tick(2, mode="handoff", executed="human_handoff", distress_prob=0.9)]
    s = cv.call_summary(ticks)
    assert s["first_handoff_t"] == 2.0 and s["peak_distress"] == 0.9 and s["mode_s"] == {"normal": 1, "handoff": 1}
    p = tmp_path / "c.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in ticks + [{"kind": "watchdog", "t": None}]) + "\n{broken",
                 encoding="utf-8")
    run = RecordedRun(p)
    assert not run.alive and len(run.records) == 3 and [r["t"] for r in run.ticks()] == [1.0, 2.0]


def test_agent_trace_panels_render_and_escape():
    ev = [{"t": 7.0, "src": "HAMILTON agent", "dst": "tool:get_forecast", "kind": "tool_call", "text": "<script>"},
          {"t": 9.0, "src": "Safety gate", "dst": "HAMILTON", "kind": "gate", "text": "mode deescalate"}]
    recs = [_tick(8, agent_events=json.dumps(ev[:1])), _tick(9), _tick(10, agent_events=json.dumps(ev[1:])),
            {"kind": "trace", "t": 10.0, "agent_events": "not json"}]
    got = cv.trace_events(recs)
    assert [e["at"] for e in got] == [8.0, 10.0]
    html = cv.trace_html(got)
    assert "&lt;script&gt;" in html and "<script>" not in html
    assert "No agent messages yet" in cv.trace_html([])
    r = _tick(12, mode="deescalate", executed="offer_restructuring", agent_status="proposed",
              agent_action="offer_restructuring", proposal_source="agent", agent_verdict="accepted",
              agent_offer="extend by 12 months", agent_offer_plan="TENURE_EXT_12M", agent_line="We can lower it.",
              agent_requested_t=9.0, agent_tools="get_forecast,get_restructuring_options", agent_latency_ms=21000)
    a = cv.agent_html(r)
    assert "in use" in a and "MOCK policy" in a and "21.0 s" in a and "get_forecast, get_restructuring_options" in a
    assert "Qwen3 agent" in cv.hamilton_card(r)
    assert "LLM agents off" in cv.agent_html(_tick(1))
    assert cv.brief_html(_tick(1)) == ""
    b = cv.brief_html(_tick(20, handoff_brief="Trajectory: a\nTried: b\nOffer: c", brief_status="llm"))
    assert "written by Qwen3" in b and b.count("<div>") == 3
