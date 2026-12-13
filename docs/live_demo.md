# EMOTE live demo (Windows laptop, your own voice)

The live screen shows what EMOTE hears in one voice, second by second: the public state (calm,
agitated, subdued distress, uncertain), arousal and valence, the calibrated distress probability,
confidence, the five internal estimates (calm, stressed, angry, distressed, resigned), and the six
acoustic indicators (pitch, loudness, speech rate, jitter, shimmer, voice clarity) as distance from
your own baseline. No words are transcribed. The safety controller and HAMILTON run underneath but are
hidden unless you tick "Show controller".

## One-time setup (about 15 minutes, ~1 GB download)

1. Clone the repo and switch to the demo branch:
   `git clone https://github.com/mbrr123/emo.git` then `git checkout claude/project-thread-8zqygy`
   (or the branch the PR merges into).
2. Put the two EMOTE bundles, `emote_w2v2.joblib` and `emote_egemaps.joblib`, in your **Downloads**
   folder (they are not in git; get the latest from the project files `models/emote/`).
3. Double-click **`setup_windows.bat`** in the repo folder. It:
   - finds Python 3.12 64-bit (installs it with winget if missing; or install it from python.org with the
     "py launcher" box ticked),
   - creates `.venv` and installs pinned packages from `requirements-windows.txt` (CPU torch for the
     Silero VAD, onnxruntime for wav2vec2, openSMILE, LightGBM, Streamlit). scikit-learn is pinned to
     the version the bundles were trained with,
   - downloads the wav2vec2 emotion encoder from Zenodo (~610 MB, once; re-running resumes),
   - copies the bundles into `models\emote`,
   - runs the self-test (loads everything, times wav2vec2, runs 12 s through the real pipeline) and lists
     your microphones.

   - then installs Ollama, pulls Qwen3 1.7B (~1.4 GB) and benchmarks HAMILTON's agents
     (`setup_llm.bat`, which you can also run on its own; skip it with `setup_windows.bat -SkipLLM`).
     The demo runs without the LLM: HAMILTON then uses the ranker and templates only.

   If Windows blocks the script, run it from PowerShell:
   `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\setup.ps1 -Bundles C:\path\to\bundles`

## Before going on stage

- **Mic check**: double-click `miccheck.bat` and talk for 5 s. You want peaks between -25 and -3 dBFS,
  no clipping, and speech in most chunks. A headset or a USB mic 20-40 cm away works best; the laptop
  mic is fine in a quiet room.
- Turn off Windows "Audio enhancements" / voice-clarity noise suppression for the mic if you can
  (Settings > System > Sound > your mic > Audio enhancements: Off). They flatten pitch and loudness,
  which are exactly what EMOTE measures. Close Teams/Zoom/Discord so they do not grab the mic.
- Windows privacy: Settings > Privacy & security > Microphone > "Let desktop apps access your
  microphone" must be on.
- Plug the laptop in (battery saver slows the CPU and the model).
- Record a backup clip of yourself doing the script below:
  `.venv\Scripts\python -m air.dashboard.miccheck --record 120 demo_audio\my_voice.wav`
  If the live mic fails on stage, choose "Replay a recording" and play that clip: same pipeline, same
  screen, paced at real time.

## Running it

Double-click **`run_demo.bat`**. The browser opens http://localhost:8501. Pick the microphone, press
**Start**. The first start takes 10-30 s while models load. Press **Stop** to end the call; the
per-second records are saved in `runs\live\<call>.jsonl` and `.parquet`.

If "Tick time" stays above ~800 ms the laptop cannot keep up with wav2vec2; stop, tick "Light model
(eGeMAPS only)", and start again.

**Qwen3 agents.** "Qwen3 agents (local LLM)" is ticked by default and the sidebar says whether Ollama
and the model are ready. The **Agent trace** panel under the four cards shows EMOTE, the safety gate,
HAMILTON, the Qwen3 agents and their tool calls talking, live; the purple card shows the agent's latest
proposal and whether the validator let it through; after a handoff the red card shows the brief for
the human agent. An agent decision takes tens of seconds on a laptop CPU, while the gate and the
ranker keep acting every second. The default model is `qwen3:1.7b`; the 4B instruct build in the
"Qwen3 model" box reasons better but is about twice as slow. Details: [agents.md](agents.md).

### Full call view (default) and EMOTE detail

The **Full call** view shows four panels side by side, left to right in the order a decision flows:
EMOTE's caller state and distress probability; the advisory distress forecast at +5/+15/+30 s with its
uncertainty band and most likely trajectory; the safety controller's gate (mode, the rule that fired,
why, and which actions it allows); and HAMILTON's recommended action with its explanation, suggested
line and ranker scores (greyed when the gate blocks an action; if the ranker preferred something the
gate blocked, the card says so). Below them, one timeline: distress, the +15 s forecast and confidence
on top, and three lanes underneath for EMOTE state, gate mode and HAMILTON action over the whole call.
A black line on the lanes marks a watchdog decision (the pipeline stalled and the controller acted
without EMOTE). Switch **View** to **EMOTE detail** for the original detector screen (arousal x
valence, detailed estimates, six indicators).

On a 1366-wide laptop screen, collapse the sidebar (the `<<` at its top) once the call is running, or
zoom the browser to 80-90 %.

**Open a finished run** redraws any saved `runs\**\<call>.jsonl` with a call-time slider, without
loading models. It is the fallback if the laptop struggles on stage: run the call beforehand (live or
replay), then open it and scrub through.

## Demo script (about 2 minutes)

EMOTE judges you against **your own** baseline, which it learns from the first stretch of calm speech.
Until the banner turns green ("Baseline ready", usually after 20-35 s of talking) the state tile is
faded and marked provisional.

1. **Calm, 0:00-0:40.** Talk normally, as if on an ordinary phone call: introduce yourself, the team,
   what you had for breakfast. Keep talking with short natural pauses; silence does not count toward the
   baseline. Wait for the green banner. Expected: Calm, low distress, indicators near z 0.
2. **Agitated, 0:40-1:05.** Frustrated borrower: louder, faster, higher, clipped sentences. "I already
   paid this last week. Why do you keep calling me? This is ridiculous." Push your voice, do not shout
   into the mic (clipping hurts). Expected within 2-4 s: Agitated (detail stressed/angry), arousal up,
   distress probability up, loudness / pitch / speech-rate bars red (z above 2).
3. **Settle, 1:05-1:20.** Back to calm for a few sentences. Expected: distress falls back over a few
   seconds. The baseline stays frozen while you were upset, so it does not "learn" the agitation.
4. **Quiet distress, 1:20-1:50.** Slow, soft, low, with sighs and pauses. "I just... I don't know how
   I'm going to manage this month. I lost my job, and..." Expected: Subdued distress (detail distressed
   or resigned), arousal down, valence negative, loudness and speech rate below your baseline.
5. Stop. Point at the timeline: the colour band along the bottom is the state each second.

What to say about it: voice only, no transcript; 5 s window updated every second; personal baseline,
frozen during distress and bad audio; wav2vec2 dimensional encoder plus our own LightGBM heads on
eGeMAPS and baseline z-scores; calibrated distress probability with confidence and an explicit
"uncertain" state when there is too little speech or bad audio.

Honest limits, if asked: trained on acted English corpora (CREMA-D, RAVDESS), so an acted demo is
close to its training data and real calls are harder; quiet distress is harder than anger; readings
before the baseline is ready are provisional. Rehearse once so you know how strongly you need to act
each state for the model to pick it up.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "The pipeline stopped before its first tick" with a log | Usually the mic: pick another device (the MME entry of the same mic is the most forgiving), or close apps holding it. |
| Everything stays "Uncertain / listening" | The mic is too quiet or the wrong device: run `miccheck.bat`. |
| `InconsistentVersionWarning` / bundle load fails in the self-test | Bundles were trained with another scikit-learn; re-run setup after updating `requirements-windows.txt`. |
| Tick time above ~800 ms, display lags | Tick "Light model (eGeMAPS only)", plug in the charger, close other apps. |
| Sidebar: "Ollama not reachable" | Start Ollama from the Start menu (or run `setup_llm.bat`); the call still runs without it. |
| Agent trace shows "timeout" every time | Use `qwen3:1.7b` (not plain `qwen3:4b`, a slow thinking build), plug in the charger, close other apps. |
| Port 8501 busy | `.venv\Scripts\python -m air.dashboard --port 8502` |

## Setting up another laptop (e.g. the stage machine)

Same steps: clone, check out this branch, put the two bundles in Downloads, double-click
`setup_windows.bat` (it also installs Ollama and pulls `qwen3:1.7b` unless `-SkipLLM`). Then
double-click **`stagebench.bat`** (2-3 minutes). It prints the CPU / RAM / NVIDIA GPU / charger state
and times, on that machine:

- EMOTE alone (wav2vec2 on 3 s, the per-second cost of a speech tick),
- one HAMILTON agent decision and one handoff brief on Qwen3, with EMOTE running alongside,
- one EMOTE supervisor check on Qwen3, with EMOTE running alongside,

and ends with a verdict per component, saved to `runs\stagebench_<machine>.json`. The key line is
"EMOTE while Qwen3 runs": if its p95 is above ~850 ms, lower `num_thread` in `config/hamilton.yaml`
or demo EMOTE with the Light model. Reference (4-core cloud VM, qwen3:1.7b): EMOTE 150 ms alone and
~500 ms while Qwen3 runs; agent decision 32 s, brief 20 s, supervisor check 21 s.
