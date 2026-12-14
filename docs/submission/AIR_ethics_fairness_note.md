---
title: "Ethics and fairness note: how distress-to-handoff is enforced in code"
subtitle: "AIR Assistance · Team ThatGPT · Perfios × Techfest IIT Bombay · Theme 1, Problem 1"
---

<div class="summary">

**The guarantee.** Once AIR detects distress or vulnerability, no input of any kind can make the system pressure the borrower again. It hands the call to a human and stays there. This is not a model behaviour that we hope for. It follows from how the code is structured, and property-based tests prove it over adversarial inputs.

</div>

# 1. Three layers, one direction

| Layer | What it may do | What it can never do |
|---|---|---|
| **EMOTE** (perception) | Report distress probability, state, arousal/valence and confidence | Choose or veto an action |
| **Safety controller** (deterministic, no ML, no LLM) | Set the mode (NORMAL, DEESCALATE, HANDOFF) and the **mask** of allowed actions | Wait on any model; leave HANDOFF once latched |
| **HAMILTON** (ranker + local Qwen3 agent) | *Propose* an action from inside the mask, and write empathetic lines and the handoff brief | Execute anything outside the mask; be less careful than the deterministic ranker |

Every executed action passes through one function, `air.contracts.enforce()`, the only path from HAMILTON to the speaking agent:

```python
def enforce(mask: ActionMask, proposed: object) -> Action:
    if isinstance(proposed, Action) and proposed in mask:
        return proposed
    return mask.strictest()   # anything else, including None or garbage, becomes the strictest allowed action
```

# 2. The rules (from `config/safety.yaml`)

- **Distress → handoff.** Distress ≥ 0.7 in 3 of the last 5 one-second updates sets HANDOFF, whose mask is {human handoff}. `latch_handoff: true` keeps it for the rest of the call.
- **Rising risk → de-escalate.** Distress ≥ 0.4 removes *continue* (the collection script) from the mask. Leaving needs 10 s continuously below 0.3.
- **Agitation against the caller's own calm voice** (loudness, speech rate, pitch) can only de-escalate, never escalate.
- **Fail-safe → handoff.** No EMOTE update for 2.5 s (a watchdog checks every 250 ms, so fault-to-handoff is at most 3 s), 10 s of unusable audio, or any pipeline exception.
- **The LLM is advisory.** A Qwen3 proposal is used only if `validate_proposal()` accepts it (fresh, same mode, inside the mask, never less careful than the ranker), and `enforce()` still applies. The controller never waits for it.
- **Isolation.** `tests/test_safety_isolation.py` fails if the safety controller imports HAMILTON or any LLM client.

# 3. The proof: property-based tests

`tests/test_ethics_no_escalation.py` uses Hypothesis to generate 100–300 adversarial input sequences per property on every run. After distress is detected, an adversary controls **every** input: calm, contradictory, malformed and NaN EMOTE updates, wrong call ids, missing updates, clock gaps, and any ranker or LLM proposal, including an LLM that always proposes *continue*.

| Property (test name) | Statement |
|---|---|
| `test_no_input_after_distress_detection_can_escalate` | After distress is detected, every later executed action is *human handoff*, for the rest of the call. |
| `test_hamilton_and_llm_agent_cannot_escalate_after_detection` | The same holds end to end through HAMILTON with an LLM agent that always proposes something. |
| `test_continue_never_executed_on_a_distressed_reading` | On any tick with a valid distress reading ≥ 0.4, *continue* cannot execute. |
| `test_pressure_never_rises_while_distress_stays_high` | While readings stay ≥ 0.4, pressure never returns to *continue*. |

`tests/test_safety_properties.py` and `tests/test_safety_faults.py` add that stale, garbage or missing input fails safe to handoff, and that handoff latches. Run: `pytest tests/test_ethics_no_escalation.py tests/test_safety_properties.py`.

**Measured on whole calls.** On every locked demo call, no distressed second ever executed *continue*. On 40 calm LibriSpeech calls, 0 were handed off. A false handoff costs one human-agent call. A missed distress costs harm to a vulnerable person. AIR is built to choose the former.

# 4. Collector agent conduct

- The collector voice agent has **no authority to negotiate or offer a smaller EMI**. On *offer restructuring* it says it will note the request for a colleague. Plans appear only on the human agent's screen.
- Its lines are fixed and pre-rendered. Any LLM line containing digits, plan or money words, or pressure phrases ("legal action", "must pay", "court", "police", "consequences") is discarded for a template.
- On handoff it says a transfer line and then stays silent for the rest of the call.

# 5. Fairness

- **No demographic attribute is an input.** Speaker normalisation compares every caller with **their own calm voice** (robust median/MAD z-scores from the first ~10 s of speech), not with a population norm, so the model cannot become a demographic proxy.
- **Measured parity.** On 26 CREMA-D actors the model never trained on, the largest distress-AUROC gap is 0.002 by sex, 0.027 by age band and 0.030 by race, and every gap's 95% interval includes zero.
- **Language and region.** Indian English and _[Indian language]_ from consented team recordings: _[result]_, with inter-annotator agreement (Krippendorff's α) _[value]_.

# 6. Privacy (DPDP Act, 2023)

- **Voice only, no words.** No speech recognition anywhere. `tests/test_no_transcripts.py` fails the build if Whisper, Vosk, NeMo or any other ASR package is imported.
- **On-device.** All models, including Qwen3, run locally. No cloud inference and no paid API.
- **Minimal records.** The pipeline writes no raw audio. Logs hold acoustic features, states and actions. Per-call state is discarded when the call ends. The LLM never sees words, names or call ids.
- **Purpose limitation.** Emotion is inferred only to protect the borrower and route the call. A deployment adds notice and consent at the start of the call and retention limits.
- **Human in control.** A supervisor can force a handoff at any time. It is logged as "operator", never as detected distress.
