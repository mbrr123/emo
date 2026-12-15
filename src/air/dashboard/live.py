"""AIR live screen: the whole call, second by second (EMOTE, forecast, safety gate, HAMILTON).

    python -m air.dashboard            # opens http://localhost:8501
    streamlit run src/air/dashboard/live.py

Starts ``python -m air.pipeline --mic`` (or a real-time replay of a WAV) in a child process and draws
its per-tick records: public state, arousal / valence, distress probability, confidence, the five
detailed estimates, the six acoustic indicators against the caller's own baseline, and audio quality.
The default "Full call" view puts the caller state, the advisory distress forecast, the safety
controller's gate and HAMILTON's recommended action side by side above a timeline of all four; the
"EMOTE detail" view is the original detector screen. "Open a finished run" redraws any saved
``runs/**/<call>.jsonl`` with a time slider and needs no models (a fallback if the laptop struggles).
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from air.dashboard import call_view as cv
from air.dashboard.live_proc import LiveRun, RecordedRun

REPO = Path(__file__).resolve().parents[3]
RUNS = REPO / "runs" / "live"
AUDIO_DIRS = [REPO / "demo_audio", REPO / "runs" / "uploads"]

STATE_COLOR = {"calm": "#2e9e5b", "agitated": "#d9480f", "subdued_distress": "#6741d9", "uncertain": "#868e96"}
STATE_LABEL = {"calm": "Calm", "agitated": "Agitated", "subdued_distress": "Subdued distress",
               "uncertain": "Uncertain / listening"}
DETAIL = ["calm", "stressed", "angry", "distressed", "resigned"]
DETAIL_COLOR = {"calm": "#2e9e5b", "stressed": "#f08c00", "angry": "#d9480f", "distressed": "#7048e8",
                "resigned": "#4c6ef5"}
GAUGES = [("f0", "Pitch (F0)", "Hz", "{:.0f}"), ("loudness", "Loudness", "", "{:.2f}"),
          ("speech_rate", "Speech rate", "syll/s", "{:.1f}"), ("jitter", "Jitter", "%", "{:.2f}"),
          ("shimmer", "Shimmer", "dB", "{:.2f}"), ("hnr", "Voice clarity (HNR)", "dB", "{:.1f}")]
WINDOW_S = 90  # seconds shown in the timeline
try:  # thresholds for the "right now" readout's tick marks
    from air.safety.config import load_config as _load_safety
    SAFETY = _load_safety()
except Exception:  # noqa: BLE001  (display only)
    from air.safety.config import SafetyConfig as _SC
    SAFETY = _SC()
try:  # does the voice agent decide once per answer (left meter = this answer's average)?
    from air.voiceagent.config import load_config as _voice_cfg
    VOICE_PER_ANSWER = _voice_cfg().decide_per_answer
except Exception:  # noqa: BLE001
    VOICE_PER_ANSWER = False

st.set_page_config(page_title="AIR live call", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 2.6rem; padding-bottom: 0.5rem;}
.tile {border-radius: 14px; padding: 14px 18px; color: white;}
.tile h1 {margin: 0; font-size: 2.6rem; line-height: 1.1; color: white;}
.tile p {margin: 2px 0 0 0; font-size: 1.0rem; opacity: 0.92;}
.kv {font-size: 0.95rem; color: #495057;}
</style>""", unsafe_allow_html=True)
st.markdown(cv.CSS, unsafe_allow_html=True)
st.markdown(cv.VOICE_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------------------- controls
@st.cache_data(ttl=30)
def _devices() -> list[dict]:
    try:
        from air.dashboard.miccheck import input_devices

        return input_devices()
    except Exception:
        return []


def _wavs() -> list[Path]:
    out: list[Path] = []
    for d in AUDIO_DIRS:
        if d.exists():
            out += sorted(p for p in d.rglob("*.wav"))
    return out


def _runs() -> list[Path]:
    root = REPO / "runs"
    return sorted(root.rglob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True) if root.exists() else []


def _default_model() -> str:
    from air.hamilton import load_config

    return load_config().explanation.model


@st.cache_data(ttl=10)
def _llm_status(model: str) -> tuple[bool, str]:
    from air.hamilton import load_config
    from air.hamilton.agentic import ping

    cfg = load_config().explanation
    if cfg.backend != "ollama":
        return True, f"LLM backend {cfg.backend} ({model})"
    return ping(cfg.base_url, model)


@st.cache_resource
def _active() -> dict:
    """Process-wide (all browser tabs and reloads): the live call this dashboard is running, if any."""
    return {}


def _run() -> LiveRun | RecordedRun | None:
    # One call at a time: a new tab or a reload adopts the running call (shows it, Start disabled, Stop
    # works) instead of getting a fresh Start button that would open a second pipeline on the same mic.
    act = _active().get("run")
    if act is not None and act.alive and st.session_state.get("run") is not act:
        st.session_state.run = act
    return st.session_state.get("run")


with st.sidebar:
    st.header("AIR live call")
    view = st.radio("View", ["Full call", "EMOTE detail"], horizontal=True)
    source = st.radio("Input", ["Microphone", "Replay a recording", "Open a finished run"])
    device = None
    wav = None
    saved = None
    if source == "Open a finished run":
        runs = _runs()
        if runs:
            saved = st.selectbox("Run", runs, format_func=lambda p: str(p.relative_to(REPO / "runs")))
        else:
            st.info("No runs yet under runs/.")
    elif source == "Microphone":
        devs = _devices()
        if devs:
            labels = [f"{d['index']}: {d['name']} ({d['hostapi']})" for d in devs]
            default = next((i for i, d in enumerate(devs) if d["is_default"]), 0)
            pick = st.selectbox("Microphone", labels, index=default)
            device = devs[labels.index(pick)]["index"]
        else:
            st.warning("No input devices found. Using the system default.")
    else:
        up = st.file_uploader("WAV file", type=["wav"])
        if up is not None:
            dest = REPO / "runs" / "uploads" / up.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(up.getbuffer())
        files = _wavs()
        if files:
            wav = st.selectbox("Recording", files, format_func=lambda p: p.name,
                               index=len(files) - 1 if up is not None else 0)
        else:
            st.info("Put WAV files in demo_audio/ or upload one.")
    voice = False
    sim_wav = None
    if source == "Microphone":
        voice = st.checkbox("Collector voice agent (talks to you)", value=True,
                            help="The agent speaks the collection script through the speakers and waits for you to "
                                 "answer (voice activity only, no words are recognised). It slows down and "
                                 "empathises in De-escalate and says it is transferring you on Handoff. "
                                 "Untick for the listen-only demo.")
    elif source == "Replay a recording" and wav is not None and Path(wav).with_suffix(".labels.csv").exists():
        if st.checkbox("Rehearse the voice agent with this recording as the borrower", value=False,
                       help="Each agent line is answered by the next labelled turn of the recording."):
            sim_wav = wav
    fast = st.checkbox("Light model (eGeMAPS only)", value=False,
                       help="Skips wav2vec2. Use if the laptop cannot keep up (tick time above ~800 ms).")
    use_llm = st.checkbox("Qwen3 agents (local LLM)", value=True,
                          help="HAMILTON's tool-using agent and the handoff briefing agent, on the local Qwen3 "
                               "through Ollama. They run in the background; the ranker and the safety gate "
                               "act every second without them.")
    llm_model = None
    if use_llm and source != "Open a finished run":
        default_model = _default_model()
        models = list(dict.fromkeys([default_model, "qwen3:1.7b", "qwen3:4b-instruct-2507-q4_K_M"]))
        llm_model = st.selectbox("Qwen3 model", models, index=0,
                                 help="qwen3:1.7b: ~25-30 s per agent decision on the i5 laptop. The 4B instruct "
                                      "build reasons better but is about twice as slow.")
        ok, msg = _llm_status(llm_model)
        (st.caption if ok else st.warning)(("✓ " if ok else "") + msg
                                           + ("" if ok else ". The call still runs; HAMILTON uses the ranker and templates."))
    show_forecast = st.checkbox("Show distress forecast (advisory, 5/15/30 s)", value=True)
    show_ctrl = st.checkbox("Show controller line in EMOTE detail", value=False)
    whole_call = st.checkbox("Timeline shows the whole call", value=True,
                             help="Untick to show only the last 90 s.")

    run = _run()
    c1, c2 = st.columns(2)
    if c1.button("Open" if saved is not None else "Start", type="primary", disabled=bool(run and run.alive),
                 width="stretch"):
        if source == "Open a finished run":
            if saved is not None:
                st.session_state.run = RecordedRun(saved)
                st.rerun()
        elif source == "Replay a recording" and wav is None:
            st.error("Pick a recording first.")
        else:
            call_id = datetime.now().strftime("live-%Y%m%d-%H%M%S")
            act = _active().get("run")
            if act is not None and act.alive:  # another tab started one in the meantime
                st.session_state.run = act
                st.warning("A call is already running; showing it.")
                st.rerun()
            st.session_state.run = _active()["run"] = LiveRun.start(
                call_id, RUNS, cwd=REPO, mic=source == "Microphone", device=device, wav=wav,
                egemaps_only=fast, llm=use_llm, llm_model=llm_model, voice_agent=voice, sim_borrower=sim_wav)
            st.rerun()
    if c2.button("Stop", disabled=not (run and run.alive), width="stretch"):
        run.stop()
        st.rerun()

    if run is not None and run.alive and getattr(run, "control_port", None):
        with st.expander("Operator backup"):
            st.caption("Forces the handoff if the live demo needs it. Logged as an operator handoff, not as "
                       "detected distress.")
            if st.button("Force handoff now", width="stretch"):
                run.send("handoff")
                st.toast("Handoff requested")

    t_cut = None
    if isinstance(run, RecordedRun) and run.ticks():
        ts = [r["t"] for r in run.ticks()]
        t_cut = st.slider("Call time (s)", min_value=float(ts[0]), max_value=float(ts[-1]), value=float(ts[-1]),
                          step=1.0)

    with st.expander("Mic check (3 s)"):
        if st.button("Record and measure", disabled=bool(run and run.alive)):
            from air.dashboard.miccheck import level_report, record, verdict

            with st.spinner("Recording: speak normally..."):
                x = record(3.0, device)
            rep = level_report(x)
            st.write(f"Peak {rep['peak_dbfs']:.1f} dBFS, speech {rep['speech_level_dbfs']:.1f} dBFS, "
                     f"noise {rep['noise_floor_dbfs']:.1f} dBFS, clipped {rep['clipped_pct']:.2f} %")
            for m in verdict(rep, None):
                st.write(m)
    st.caption("Talk calmly for about 30 s first: EMOTE compares you against your own baseline, "
               "which it learns at the start of the call.")


# ------------------------------------------------------------------------------- drawing
def _fmt(v: float | None, f: str = "{:.2f}") -> str:
    return "–" if v is None else f.format(v)


def tile(r: dict | None) -> None:
    """Big EMOTE state tile with confidence and the detailed state."""
    pred = (r or {}).get("pred") or "uncertain"
    conf = (r or {}).get("confidence")
    det = (r or {}).get("detail_top")
    sub = f"confidence {_fmt(conf)}" + (f" · closest detail: {det}" if det else "")
    provisional = r is not None and not r.get("baseline_ready")
    if provisional:
        sub += " · provisional until the baseline is ready"
    st.markdown(f"<div class='tile' style='background:{STATE_COLOR.get(pred, '#868e96')};"
                f"opacity:{0.6 if provisional else 1}'>"
                f"<p>Current state</p><h1>{STATE_LABEL.get(pred, pred)}</h1><p>{sub}</p></div>",
                unsafe_allow_html=True)


def distress_gauge(r: dict | None) -> go.Figure:
    """Gauge of the current distress probability."""
    v = (r or {}).get("distress_prob") or 0.0
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=100 * v, number={"suffix": " %", "font": {"size": 40}},
        title={"text": "Distress probability", "font": {"size": 15}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#c92a2a" if v >= 0.5 else "#495057"},
               "steps": [{"range": [0, 30], "color": "#ebfbee"}, {"range": [30, 60], "color": "#fff9db"},
                         {"range": [60, 100], "color": "#fff5f5"}]}))
    fig.update_layout(height=210, margin={"l": 35, "r": 35, "t": 40, "b": 0})
    return fig


def bands_for(r: dict | None) -> tuple[float, float]:
    """(de-escalate, handoff) levels the safety controller uses for this tick."""
    if (r or {}).get("baseline_ready"):
        return SAFETY.ready_distress_deescalate, SAFETY.ready_distress_handoff
    return SAFETY.distress_deescalate, SAFETY.distress_handoff


def last3(ticks: list[dict], n: int = 3) -> tuple[float | None, str | None, float | None]:
    """Average distress of the caller's last ``n`` scored seconds (silence and agent speech are not
    scored), the emotion seen most in them, and how many seconds ago the newest was."""
    got = [r for r in ticks if r.get("distress_raw") is not None][-n:]
    if not got:
        return None, None, None
    avg = sum(r["distress_raw"] for r in got) / len(got)
    states = [r.get("state_raw") for r in got if r.get("state_raw")]
    top = max(reversed(states), key=states.count) if states else None  # ties: the most recent
    return avg, top, ticks[-1]["t"] - got[-1]["t"]


def meter(value: float | None, title: str, state: str | None, bands: tuple[float, float], key: str,
          height: int = 200, note: str = "") -> None:
    """A distress gauge coloured by the controller's bands, with the emotion type under it (inline SVG, so
    it refreshes in the same render as the numbers below it)."""
    st.markdown(cv.gauge_svg(value, title, state, bands[0], bands[1], note), unsafe_allow_html=True)


def this_answer(ticks: list[dict]) -> tuple[float | None, str | None, int, bool]:
    """Average distress and most common emotion over the caller's current answer: the scored seconds since
    the agent last spoke. While the agent is speaking, the answer it is replying to. Returns (average,
    emotion, readings, answer still going)."""
    i = len(ticks)
    speaking = bool(ticks) and (ticks[-1].get("muted_fraction") or 0) >= 0.5
    if speaking:  # skip the agent's line, then take the answer before it
        while i > 0 and (ticks[i - 1].get("muted_fraction") or 0) >= 0.5:
            i -= 1
    j = i
    while j > 0 and (ticks[j - 1].get("muted_fraction") or 0) < 0.5:
        j -= 1
    got = [r for r in ticks[j:i] if r.get("distress_raw") is not None]
    if not got:
        return None, None, 0, not speaking
    avg = sum(r["distress_raw"] for r in got) / len(got)
    states = [r.get("state_raw") for r in got if r.get("state_raw")]
    top = max(reversed(states), key=states.count) if states else None
    return avg, top, len(got), not speaking


def two_meters(ticks: list[dict], key: str, height: int = 200, records: list[dict] | None = None) -> None:
    """Left: the score the decisions use (with the voice agent: this answer's average; otherwise the
    smoothed overall score). Right: the caller's last 3 seconds."""
    last = ticks[-1]
    bands = bands_for(last)
    turns = [r for r in (records or []) if r.get("kind") == "agent_turn" and r.get("event") == "borrower_turn_end"
             and "answer_n" in r]
    per_answer = bool(records and cv.voice_rows(records)) and VOICE_PER_ANSWER
    m1, m2 = st.columns(2)
    with m1:
        if per_answer:
            avg, top, n, going = this_answer(ticks)
            note = f"{n} reading{'s' if n != 1 else ''}" + (" so far" if going else "")
            if n and n < SAFETY.answer_min_readings:
                note += f" (needs {SAFETY.answer_min_readings} to decide)"
            if turns:
                tl = turns[-1]
                a = tl.get("answer_avg")
                note += (f" · last decided: {'–' if a is None else f'{a:.0%}'} -> "
                         f"{tl.get('answer_mode') or 'kept'}")
            meter(avg, "This answer, average (decides)", top, (SAFETY.answer_deescalate, SAFETY.answer_handoff),
                  f"{key}_answer", height, note)
        else:
            meter(last.get("distress_prob"), "Overall (drives decisions)",
                  last.get("pred") if last.get("backend") not in (None, "none") else None,
                  bands, f"{key}_overall", height)
    with m2:
        avg, top, age = last3(ticks)
        note = "" if age is None or age < 3 else f"last speech {age:.0f} s ago"
        meter(avg, "Last 3 s of speech", top, bands, f"{key}_last3", height, note)
    st.markdown(f"<div class='kv' style='text-align:center;opacity:.75'>green normal · orange de-escalate from "
                f"{bands[0]:.0%} · red handoff zone from {bands[1]:.0%}"
                + ("" if last.get("baseline_ready") else " (warm-up levels until the baseline is ready)") + "</div>",
                unsafe_allow_html=True)


def av_plane(ticks: list[dict]) -> go.Figure:
    """Arousal/valence plane with the last 20 seconds as a trail."""
    pts = [r for r in ticks[-20:] if r.get("arousal") is not None and r.get("backend") not in (None, "none")]
    fig = go.Figure()
    for x, y, txt in [(0.5, 0.5, "excited"), (-0.5, 0.5, "agitated"), (-0.5, -0.5, "subdued"), (0.5, -0.5, "calm")]:
        fig.add_annotation(x=x, y=y, text=txt, showarrow=False, font={"color": "#adb5bd", "size": 13})
    if pts:
        n = len(pts)
        fig.add_trace(go.Scatter(x=[p["valence"] for p in pts], y=[p["arousal"] for p in pts], mode="lines+markers",
                                 line={"color": "#adb5bd", "width": 1},
                                 marker={"size": [4 + 10 * (i + 1) / n for i in range(n)],
                                             "color": [STATE_COLOR.get(p.get("pred"), "#868e96") for p in pts],
                                             "opacity": [0.25 + 0.75 * (i + 1) / n for i in range(n)]},
                                 hoverinfo="skip"))
    fig.update_layout(height=260, margin={"l": 40, "r": 10, "t": 30, "b": 35}, showlegend=False,
                      title={"text": "Arousal × valence (last 20 s)", "font": {"size": 14}},
                      xaxis={"range": [-1, 1], "title": "valence", "zeroline": True, "zerolinecolor": "#dee2e6"},
                      yaxis={"range": [-1, 1], "title": "arousal", "zeroline": True, "zerolinecolor": "#dee2e6"})
    return fig


def timeline(ticks: list[dict], show_forecast: bool) -> go.Figure:
    """Rolling distress timeline, optionally with the advisory forecast."""
    if not ticks:
        return go.Figure().update_layout(height=280)
    t_end = ticks[-1]["t"]
    rows = [r for r in ticks if r["t"] >= t_end - WINDOW_S]
    t = [r["t"] for r in rows]
    fig = go.Figure()
    # state band along the bottom
    for r in rows:
        fig.add_shape(type="rect", x0=r["t"] - 1, x1=r["t"], y0=-1.0, y1=-0.9, line_width=0, layer="below",
                      fillcolor=STATE_COLOR.get(r.get("pred") or "uncertain", "#868e96"))
        if r.get("is_speech"):
            fig.add_shape(type="rect", x0=r["t"] - 1, x1=r["t"], y0=-0.88, y1=-0.84, line_width=0,
                          fillcolor="#ced4da", layer="below")
    fig.add_trace(go.Scatter(x=t, y=[r.get("distress_prob") for r in rows], name="distress prob",
                             line={"color": "#c92a2a", "width": 3}))
    fig.add_trace(go.Scatter(x=t, y=[r.get("arousal") for r in rows], name="arousal", line={"color": "#f08c00"}))
    fig.add_trace(go.Scatter(x=t, y=[r.get("valence") for r in rows], name="valence", line={"color": "#1c7ed6"}))
    fig.add_trace(go.Scatter(x=t, y=[r.get("confidence") for r in rows], name="confidence",
                             line={"color": "#868e96", "dash": "dot"}))
    if show_forecast and rows[-1].get("p_distress_30s") is not None:
        last = rows[-1]
        fig.add_trace(go.Scatter(x=[t_end, t_end + 5, t_end + 15, t_end + 30],
                                 y=[last.get("distress_prob"), last.get("p_distress_5s"), last.get("p_distress_15s"),
                                    last.get("p_distress_30s")],
                                 name="forecast", mode="lines+markers", line={"color": "#c92a2a", "dash": "dash"}))
    ready = next((r["t"] for r in ticks if r.get("baseline_ready")), None)
    if ready is not None and ready >= t_end - WINDOW_S:
        fig.add_vline(x=ready, line={"color": "#2e9e5b", "dash": "dot"}, annotation_text="baseline ready",
                      annotation_position="top left")
    fig.add_hline(y=0.5, line={"color": "#fa5252", "width": 1, "dash": "dot"})
    fig.update_layout(height=300, margin={"l": 40, "r": 10, "t": 10, "b": 30}, legend={"orientation": "h", "y": 1.08},
                      yaxis={"range": [-1.02, 1.02]},
                      xaxis={"range": [max(0, t_end - WINDOW_S), t_end + (31 if show_forecast else 1)],
                                 "title": "call time (s)"})
    return fig


def bars(names: list[str], vals: list[float], colors: list[str], title: str, labels: list[str] | None = None) -> go.Figure:
    """Horizontal probability bars."""
    fig = go.Figure(go.Bar(x=vals, y=labels or names, orientation="h", marker_color=colors,
                           text=[f"{100 * v:.0f}%" for v in vals], textposition="outside"))
    fig.update_layout(height=200, margin={"l": 10, "r": 30, "t": 30, "b": 10}, title={"text": title, "font": {"size": 14}},
                      xaxis={"range": [0, 1.15], "visible": False}, yaxis={"autorange": "reversed"})
    return fig


def indicators(r: dict | None) -> go.Figure:
    """The six acoustic indicators as z-scores against the caller's baseline."""
    r = r or {}
    names, zs, texts, colors = [], [], [], []
    for key, label, unit, fmt in GAUGES:
        v, z = r.get(key), r.get(f"{key}__z")
        if key == "jitter" and v is not None:
            v = 100 * v
        names.append(label)
        zs.append(0.0 if z is None or not r.get("baseline_ready") else max(-6, min(6, z)))
        texts.append(("–" if v is None else fmt.format(v) + (f" {unit}" if unit else ""))
                     + ("" if z is None or not r.get("baseline_ready") else f"  (z {z:+.1f})"))
        colors.append("#fa5252" if abs(zs[-1]) >= 2 else "#74c0fc")
    fig = go.Figure(go.Bar(x=zs, y=names, orientation="h", marker_color=colors, text=texts,
                           textposition="outside", cliponaxis=False))
    for x in (-2, 2):
        fig.add_vline(x=x, line={"color": "#ced4da", "dash": "dot"})
    fig.update_layout(height=270, margin={"l": 10, "r": 10, "t": 30, "b": 25}, xaxis={"range": [-6, 6], "title": "z vs your baseline"},
                      yaxis={"autorange": "reversed"},
                      title={"text": "Six acoustic indicators (value, and distance from your own baseline)",
                                 "font": {"size": 14}})
    return fig


def status_line(run: LiveRun, ticks: list[dict]) -> None:
    """Pipeline status: running, stalled, or stopped with its log."""
    last = ticks[-1] if ticks else None
    if not run.alive and not ticks:
        st.error("The pipeline stopped before its first tick. Log:")
        st.code(run.log_tail(), language="text")
        return
    if last is None and isinstance(run, RecordedRun):
        st.warning("This run has no ticks.")
        return
    if last is None:
        st.info(f"Loading models and opening the {'microphone' if run.control_port else 'recording'}... "
                f"({time.time() - run.started_wall:.0f} s; first start takes 10-30 s)")
        return
    speech_s = sum(1 for r in ticks if r.get("is_speech"))
    ready = bool(last.get("baseline_ready"))
    lag = time.time() - (last.get("wall_time") or time.time())
    cols = st.columns([3, 2, 2, 2, 2])
    if ready:
        cols[0].success("Baseline ready: readings are relative to this speaker")
    else:
        cols[0].warning(f"Learning your baseline: keep talking calmly ({speech_s} s of speech heard; "
                        "usually ready after 20-35 s)")
    cols[1].metric("Call time", f"{last['t']:.0f} s")
    cols[2].metric("Speech now", "yes" if last.get("is_speech") else "no")
    snr = last.get("snr_db")
    cols[3].metric("Audio reliability", _fmt(last.get("audio_reliability")),
                   help=None if snr is None else f"SNR {snr:.0f} dB")
    cols[4].metric("Tick time", f"{(last.get('total_ms') or 0):.0f} ms",
                   help=None if isinstance(run, RecordedRun) else f"display lag {lag:.1f} s")
    if isinstance(run, RecordedRun):
        st.caption(f"Finished run: {run.jsonl}")
    elif not run.alive:
        st.caption(f"Stopped (exit code {run.returncode}). Records: {run.jsonl}")


@st.fragment(run_every=1.0)
def live_view() -> None:
    """Main live screen: tails the pipeline's JSONL and redraws once a second."""
    run = _run()
    if run is None:
        st.info("Pick the input on the left and press Start.")
        return
    run.poll()
    records = run.records
    if t_cut is not None:
        records = [r for r in records if r.get("t") is None or r["t"] <= t_cut]
    ticks = [r for r in records if r.get("kind") == "tick"]
    status_line(run, ticks)
    if not ticks:
        return
    if view == "Full call":
        full_call(records, ticks)
    else:
        emote_detail(ticks)


def full_call(records: list[dict], ticks: list[dict]) -> None:
    """Full call view: EMOTE, forecast, safety gate and HAMILTON side by side."""
    last = ticks[-1]
    # a watchdog record newer than the last tick means the pipeline stalled and the controller acted alone
    wd = [r for r in records if r.get("kind") == "watchdog"]
    stalled = wd[-1] if wd and (wd[-1].get("wall_time") or 0) > (last.get("wall_time") or 0) else None
    if cv.voice_rows(records):
        v1, v2 = st.columns([1, 2.2])
        with v1:
            st.markdown(cv.voice_status_html(records, last.get("script_step")), unsafe_allow_html=True)
            st.markdown(cv.brief_html(last), unsafe_allow_html=True)
        with v2:
            st.markdown(cv.conversation_html(records), unsafe_allow_html=True)
    two_meters(ticks, "fc", height=190, records=records)
    a, b, c, d = st.columns([1, 1, 1.05, 1.25])
    with a:
        st.markdown(cv.emote_card(last), unsafe_allow_html=True)
        st.markdown(cv.now_html(last, SAFETY.agitation_z, SAFETY.ready_distress_deescalate if last.get("baseline_ready") else SAFETY.distress_deescalate), unsafe_allow_html=True)
    with b:
        st.plotly_chart(cv.forecast_fig(last if show_forecast else {}), width="stretch", key="fc_fore")
        st.markdown(f"<div class='kv'>{cv.regime_text(last) if show_forecast else 'forecast hidden'}<br>"
                    "Advisory only: no safety rule reads it. Red: adaptive Monte Carlo filter (learns this "
                    "caller's escalation speed); grey dashed: exact HMM forward filter (fixed population rates).</div>",
                    unsafe_allow_html=True)
    with c:
        st.markdown(cv.gate_card(last, stalled), unsafe_allow_html=True)
        st.markdown(cv.allowed_chips(stalled or last), unsafe_allow_html=True)
        st.markdown(cv.why_html(stalled or last), unsafe_allow_html=True)
        st.markdown(cv.triggers_text(stalled or last), unsafe_allow_html=True)
    with d:
        st.markdown(cv.hamilton_card(last), unsafe_allow_html=True)
        st.markdown(cv.hamilton_text(last), unsafe_allow_html=True)
        if any(last.get(f"score_{x}") is not None for x in cv.ACTIONS):
            st.plotly_chart(cv.scores_fig(last), width="stretch", key="fc_scores")
    e, f = st.columns([1.55, 1])
    with e:
        st.markdown("**Agent trace** · EMOTE → HAMILTON → safety gate → Qwen3 agents → tools", unsafe_allow_html=True)
        st.markdown(cv.trace_html(cv.trace_events(records)), unsafe_allow_html=True)
    with f:
        if not cv.voice_rows(records):  # with the voice agent the brief sits under its status card
            st.markdown(cv.brief_html(last), unsafe_allow_html=True)
        st.markdown(cv.agent_html(last), unsafe_allow_html=True)
    st.markdown(cv.legend_html(), unsafe_allow_html=True)
    st.plotly_chart(cv.call_timeline(ticks, None if whole_call else WINDOW_S, show_forecast,
                                     [r.get("t") for r in wd]),
                    width="stretch", key="fc_timeline")


def emote_detail(ticks: list[dict]) -> None:
    """EMOTE-only detail panels: state tile, gauge, A/V plane and indicators."""
    last = ticks[-1]
    a, b, c = st.columns([1.2, 1.0, 1.1])
    with a:
        tile(last)
        st.markdown(f"<div class='kv'>arousal <b>{_fmt(last.get('arousal'), '{:+.2f}')}</b> · "
                    f"valence <b>{_fmt(last.get('valence'), '{:+.2f}')}</b> · "
                    f"dominance <b>{_fmt(last.get('dominance'), '{:+.2f}')}</b> · "
                    f"backend <b>{last.get('backend') or '–'}</b></div>", unsafe_allow_html=True)
        if show_forecast and last.get("p_distress_30s") is not None:
            st.markdown(f"<div class='kv'>forecast P(distress) in 5 s <b>{_fmt(last.get('p_distress_5s'))}</b>"
                        f" · 15 s <b>{_fmt(last.get('p_distress_15s'))}</b>"
                        f" · 30 s <b>{_fmt(last.get('p_distress_30s'))}</b></div>", unsafe_allow_html=True)
        if show_ctrl:
            st.markdown(f"<div class='kv'>safety mode <b>{last.get('mode')}</b> ({last.get('rule')}) · "
                        f"HAMILTON <b>{last.get('executed')}</b></div>", unsafe_allow_html=True)
    with b:
        two_meters(ticks, "ed", height=170)
        st.markdown(cv.now_html(last, SAFETY.agitation_z, SAFETY.ready_distress_deescalate if last.get("baseline_ready") else SAFETY.distress_deescalate), unsafe_allow_html=True)
        if show_ctrl:
            st.markdown(cv.why_html(last), unsafe_allow_html=True)
    with c:
        st.plotly_chart(av_plane(ticks), width="stretch", key="av")
    st.plotly_chart(timeline(ticks, show_forecast), width="stretch", key="timeline")
    d, e, f = st.columns([1, 1, 1.6])
    pub = ["calm", "agitated", "subdued_distress", "uncertain"]
    with d:
        st.plotly_chart(bars(pub, [last.get(f"p_{s}") or 0.0 for s in pub], [STATE_COLOR[s] for s in pub],
                             "Public state", [STATE_LABEL[s] for s in pub]), width="stretch", key="pub")
    with e:
        st.plotly_chart(bars(DETAIL, [last.get(f"detail_{s}") or 0.0 for s in DETAIL],
                             [DETAIL_COLOR[s] for s in DETAIL], "Detailed estimate (internal)"),
                        width="stretch", key="det")
    with f:
        st.plotly_chart(indicators(last), width="stretch", key="ind")


live_view()
