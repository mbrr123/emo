# Collector voice agent (live demo: you play the borrower)

The agent ("Asha from AIR Finance", a MOCK lender and account) phones you, speaks the collection
script out loud, and listens to *how* you sound. When you get upset it slows down and empathises; if
you stay upset the safety controller hands off, the agent says it is transferring you to a colleague,
stops talking, and the dashboard shows the handoff brief for the human agent.

It never hears your words. There is no speech recognition anywhere (`tests/test_no_transcripts.py`
still guards that). Turn-taking is on voice activity only: you speak, then pause about one second
(longer when it is de-escalating), and the agent says its next line.

## Run it

1. One-time: `setup_voice.bat` (installs Piper, downloads the voice, ~63 MB, pre-renders every line
   and plays a test sentence). Without Piper the agent uses the built-in Windows voice.
2. `run_demo.bat` → Input **Microphone** → keep **Collector voice agent (talks to you)** ticked → Start.
3. Command line alternative: `.venv\Scripts\python -m air.pipeline --mic --voice-agent`.

Untick the box (or leave out `--voice-agent`) for the original listen-only demo: nothing else changes.

## How to play the borrower (about 2-3 minutes)

| Time | You | What the screen should show |
|---|---|---|
| 0-40 s | Answer the greeting and the ID question calmly, in full sentences (2-3 sentences each). | EMOTE learns your baseline ("Learning your baseline" banner clears). Agent stays on the normal script. |
| 40-80 s | Get irritated when it mentions the overdue EMIs: louder, faster, short sentences. | De-escalate. Agent opens with an empathy line and switches to gentle lines. |
| 80-120 s | It asks about payment. Get really upset: shout, or sound tearful and shaky. Keep going for 5+ seconds. | Handoff (rule 2: distress ≥ 0.7 in 3 of 5 updates). Agent says "I'm going to transfer you now to a colleague…" and stops. Red banner + handoff brief. |

Tips: wait for the agent to finish before answering (the mic is muted while it talks, so it cannot
hear you interrupt). With laptop speakers keep the volume moderate; a headset is better.

**Backup:** sidebar → *Operator backup* → **Force handoff now**. It is logged as "Handoff requested by
operator (manual backup)", not as detected distress, so it is honest if used.

## What it says and why

The script follows HAMILTON's steps: greeting → identity check → reminder → payment discussion →
negotiation → closing, one line per borrower turn (`config/voice_agent.yaml`). The line variant
comes from the latest tick, which the safety controller has already gated:

- NORMAL + continue → the step's normal line
- DEESCALATE / slow down & empathise → empathy opener + the step's gentle line (spoken slower). If the
  Qwen agent's line for that turn is already rendered and passes the filter (no numbers, no plan or
  money words, none of HAMILTON's banned phrases) it is used instead; the agent never waits for it.
- Offer restructuring → the collector has **no authority** to change the EMI or offer a plan, so it only
  says it will note the request for a colleague who can review the options. No plan or amount is spoken.
  The MOCK plans stay on screen in the HAMILTON / brief panels as information for the human colleague.
- HANDOFF (any rule, or the operator button) → transfer line at your next pause (at most 2.5 s; it
  cuts its own line short if needed), then silence for the rest of the call.
- No answer for 9 s → "Are you still there?" (twice, then it moves on).
- After negotiation it does not close the call (`close_call: false`): it keeps asking open follow-up questions until a handoff or you press Stop, so there is always something to react to. Set `close_call: true` to end with the closing line.

The agent reports its real script step to HAMILTON (instead of the clock-based schedule), and the
JSONL gets `agent_say` / `agent_turn` rows (the agent's own text, and the borrower's turn timing and
distress: never content).

One safety change came with it: while the agent talks the borrower's mic is muted and EMOTE's
confidence decays, so muted updates no longer count towards rule 3's 15 s low-confidence timer
(otherwise a long agent line handed off calm callers in testing). All other rules are unchanged.

## Voices and speed

`config/voice_agent.yaml` → `tts`:

- `backend: auto` picks Piper (if `models/piper/<voice>.onnx` exists) → Windows SAPI → silent.
- Other Piper voices: `python -m air.voiceagent fetch --voice jenny` (British female) or `lessac` (US
  male), then set `piper_model`.
- Windows voices: `python -m air.voiceagent voices --tts sapi`, then `backend: sapi` and `voice: Zira`.
- `python -m air.voiceagent say "any text"` plays a line; `python -m air.voiceagent script` lists all.

## Rehearse without a person

`python -m air.pipeline --sim-borrower <tuning call>.wav --call-id rehearsal` (needs `<tuning call>.labels.csv` next to it)
(or in the dashboard: Replay a recording → tick "Rehearse the voice agent with this recording"). Each
agent line is answered with the next labelled turn of the recording; the agent's own voice leaks back
quietly to exercise the mute. Use tuning recordings only, never `demo_calls/`.

## Turn-taking settings (`turns:`)

`end_silence_s` 1.0 (normal) / `end_silence_deescalate_s` 1.6, `holdoff_s` 0.5 (mic stays muted after
the agent stops, for the speaker echo tail), `reprompt_after_s` 9, `handoff_max_wait_s` 2.5.
