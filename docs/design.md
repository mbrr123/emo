# Design decisions

Why AIR is built the way it is. Each section states the decision, the reason, and what it costs.

## Voice only, no transcripts

**Decision.** AIR uses acoustic features only: pitch, loudness, speech rate, voice quality (jitter, shimmer, HNR), pauses and response latency, plus a pretrained wav2vec2 model's emotion dimensions. There is no speech recognition anywhere, and [`tests/test_no_transcripts.py`](../tests/test_no_transcripts.py) fails the build if an ASR or text dependency appears.

**Why.**
- *Privacy.* What a borrower says about their finances, health or family is the most sensitive part of the call. A system that never turns speech into words cannot leak, log or be subpoenaed for them.
- *Language independence.* Indian collections calls switch between English, Hindi and regional languages mid-sentence. Prosody carries distress across languages; an ASR pipeline would need one model per language and would fail on code-switching.
- *Latency.* Acoustic features are ready every second on a laptop CPU; streaming ASR plus a text classifier would not be.
- *It is the problem statement.* Paralinguistic state detection was the brief.

**Cost.** Some states are about content, not sound. Evasiveness and cooperation depend on what is said, so EMOTE lists them as `unsupported` instead of guessing.

## Compare each caller with themselves

**Decision.** Every acoustic feature also gets a z-score against the caller's own running baseline (median and MAD of the first calm seconds), and the heads see both the raw value and the z-score.

**Why.** A naturally loud, fast speaker is not agitated; a quiet speaker who suddenly speeds up may be. Population thresholds confuse the two.

**Cost.** The baseline needs about 10 s of speech, and if the call starts upset, the baseline absorbs distress. The front end therefore freezes the baseline during silence, bad audio, atypical speech and whenever EMOTE's distress estimate is high, delays every commit by 3 ticks so the start of an episode cannot slip in, and EMOTE ignores provisional z-scores until the baseline is ready. 48% contamination remains (see the README's limitations).

## A deterministic safety gate between the models and the borrower

**Decision.** Machine-learned components *estimate*; a small rule-based state machine, [`air.safety`](../src/air/safety/controller.py), *decides* what the agent is allowed to do. Its four rules (fail-safe, sustained distress, sustained uncertainty, rising risk) and every threshold are in [`config/safety.yaml`](../config/safety.yaml).

**Why.**
- *Auditable.* Every decision carries the rule that fired, the reason and the triggering values, so a compliance team can replay a call and see why the agent stopped. A learned policy cannot give that.
- *Testable.* A state machine with a handful of states can be property-tested: Hypothesis generates random event streams and checks that handoff latches, that stale input always hands off, and that the executed action is always inside the mask ([`tests/test_safety_properties.py`](../tests/test_safety_properties.py)).
- *Asymmetric errors.* A missed distress episode harms a vulnerable person; a false de-escalation costs a slower call. The controller enters a stricter mode on the first tick it is triggered and leaves only after 10 s continuously below lower exit thresholds (hysteresis), and handoff latches for the rest of the call.
- *Fails safe.* Anything the controller does not understand, including its own internal errors, is a handoff. A watchdog thread evaluates it every 250 ms whether or not the pipeline produced a tick, so a crashed or stalled model still leads to a handoff within 3 s.

**Cost.** Thresholds are hand-set and tuned on stitched acted calls, not learned from outcomes. They need recalibrating on real calls.

## HAMILTON ranks, `enforce()` decides

**Decision.** HAMILTON scores only the actions the controller allows, with a linear model whose weights are in [`config/hamilton.yaml`](../config/hamilton.yaml). The speaking assistant acts on `enforce(mask, proposed)`, which returns the proposal only if it is a valid, allowed action and otherwise the strictest allowed one.

**Why.** The ranker adds judgement inside the safe set (for example, offering restructuring only once the call has reached the payment discussion, and slowing down instead while distress is still rising) without ever being able to widen it. A bug in HAMILTON can make the agent more cautious, never less. Uncertainty pushes away from both *continue* and *offer restructuring*: no financial offer on a guess.

## The LLM is off the hot path

**Decision.** A local Qwen3-4B (Ollama or llama.cpp) only *describes* a decision for the human agent: two sentences on why the mode changed, and a suggested empathetic line. It is called once per mode change, in a background thread, with a 3 s timeout and a JSON schema; a template explanation is shown at once and replaced if a valid reply arrives in time.

**Why.**
- LLM latency (hundreds of ms to seconds) and occasional failure must not delay protection.
- An LLM that chooses actions is hard to test and easy to prompt-inject; one that writes a caption is neither.
- `air.safety` imports nothing from `air.hamilton` or any LLM client, and [`tests/test_safety_isolation.py`](../tests/test_safety_isolation.py) enforces the import allowlist.
- The prompt holds labels and numbers only, no call id or other identifier ([`tests/test_hamilton_explain.py`](../tests/test_hamilton_explain.py)). The model runs on localhost; nothing leaves the machine.

## The forecast is advisory, and adaptive

**Decision.** The forecaster is an adaptive particle filter (Sequential Monte Carlo over each caller's own escalation and recovery rates, with the hidden state tracked exactly inside each particle), shown next to an exact HMM forward filter as a cross-check. Its P(distress in 5/15/30 s) is shown and logged, but under the default `forecast_policy: advisory` no controller rule reads it, and since 2026-12-13 HAMILTON's ranker gives it zero weight. A guard wraps it: it can only set `EmoteState.forecast`, never raises, and switches itself off for the call after 3 failures or slow steps.

**Why adaptive.** Callers differ: one stays calm for minutes, another flares up every few seconds. An HMM with one set of population rates cannot learn that during a call; a particle filter over the caller's rates can. On stitched calls with slow, medium and fast callers, the adaptive filter's learned escalation rate tracks the true one (Spearman rho 0.63 on test actors, 0.56 on a replicate from calibration actors, by the end of a call). Turning that into better ranking is weaker: predicting a new episode in a calm caller (onset AUROC at 15 s) it scores 0.61 vs 0.49 for persistence and 0.53 for the HMM on test actors, but 0.555 vs 0.525 and 0.564 on the replicate ([`eval/forecast_benchmark.md`](../eval/forecast_benchmark.md)). Where every caller has the same random dynamics (the 40 tuning calls) there is nothing to learn, and it ranks worse than persistence (0.62 vs 0.68) while being better calibrated. A first version that sampled state paths and learned rates from them did not learn caller speed at all on EMOTE's noisy output, which is why the state is integrated out exactly (Rao-Blackwellisation).

**Why advisory.** The dynamics it learns have only been tested on stitched acted calls whose dynamics we chose; no available dataset records second-by-second state changes in real calls. When HAMILTON's ranker read the forecast, it changed 2-4 % of executed actions with no protection gain (continue-while-distressed and time to protect unchanged) and made calm openings more cautious, so it now reads zero. Keeping the forecast, isolated, costs nothing (decisions are bit-identical with it on, off or crashing, [`eval/forecast_report.md`](../eval/forecast_report.md)) and leaves the slot ready for rates learned from real calls. An opt-in `deescalate_only` policy lets a high forecast trigger de-escalation, never relax it.

## Half-duplex audio

**Decision.** While the assistant speaks, and for 300 ms after, the microphone signal is replaced with -80 dBFS comfort noise.

**Why.** Otherwise EMOTE would analyse the assistant's own synthetic voice, and the baseline would learn it. Comfort noise rather than zeros, because digital silence trips the dropout check and skipped hops trip the staleness rule, both of which are (correctly) fail-safe handoffs. The cost: a borrower who talks over the assistant is not heard until the hold-off ends.

## Thresholds live in config, not code

Every threshold and weight is in `config/*.yaml`, validated by pydantic models that reject unknown keys and inconsistent hysteresis bands. Tuning never needs a code change, and a reviewer can see every number that affects a decision in one place.

## Privacy and licences

- No transcripts, no words, no ASR model in the dependency tree.
- The pipeline writes per-tick features and decisions (JSONL and Parquet), never raw audio. The only code that writes WAV files builds stitched test calls from public acted corpora, or records a mic check when the operator asks for one.
- The explanation LLM runs locally; prompts carry no identifiers.
- The dashboard binds to localhost only.
- Third-party components: openSMILE (audEERING, research / non-commercial licence), wav2vec2-large-robust-12-ft-emotion-msp-dim (audEERING, CC BY-NC-SA 4.0), Silero VAD (MIT), Qwen3 (Apache 2.0). Corpora: CREMA-D (ODbL), RAVDESS (CC BY-NC-SA 4.0), MELD (GPL-3.0), LibriSpeech (CC BY 4.0). The non-commercial components are fine for a hackathon and must be replaced before production use.
