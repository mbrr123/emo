# HAMILTON's LLM agents

AIR has two layers of decision-making on top of EMOTE:

1. A **deterministic layer that acts every second**: the safety controller sets the mode and the
   allowed actions, the linear ranker picks one inside that mask, and `enforce()` makes sure nothing
   outside the mask can reach the assistant. This layer never waits on a model or an LLM, and it is
   the only thing that can hand a call off.
2. An **agentic layer on a local Qwen3** that reasons over the call when something changes and
   proposes what to do and say next. It runs in background threads. Its proposals are checked by
   deterministic code on every tick before they can be used, and `enforce()` still has the last word.

This page describes the second layer and exactly what it can and cannot do.

```mermaid
flowchart LR
    E["EMOTE<br/>state, distress, confidence"] --> S["Safety controller<br/>mode + mask"]
    S --> R["HAMILTON ranker<br/>(deterministic)"]
    R --> V{"validate_proposal()<br/>(deterministic)"}
    V --> X{"enforce(mask)"}
    X --> A["Assistant / human agent"]
    R -. "trigger: mode, state<br/>or script-step change" .-> HA["HAMILTON agent<br/>Qwen3, background thread"]
    HA <-. "tool calls" .-> T["Tools: EMOTE history, forecast,<br/>actions tried, MOCK account,<br/>MOCK restructuring policy"]
    HA -. "proposal: action, script line,<br/>restructuring plan, rationale" .-> V
    S -. "handoff" .-> B["Briefing agent<br/>Qwen3, background thread"]
    B -. "3-line brief" .-> HU["Human agent"]
```

## The HAMILTON agent (`air.hamilton.agentic.HamiltonAgent`)

**When it runs.** On a safety-mode change (normal to de-escalate, say), when EMOTE's public state
changes and holds for 3 readings, and when the script reaches the payment discussion or negotiation.
At most one run is in flight. A trigger that arrives meanwhile is remembered, and the next run starts
from a snapshot taken when it starts, so the agent never reasons about facts that were old before it
began. A safety-mode change cancels the run in flight (its proposal would be stale on arrival) and
restarts it on the new mode. It never runs in handoff (the controller has decided).

**What it does.** Qwen3 gets the system prompt (decision guide, allowed actions, rules on tone) and the
call facts (mode, allowed actions, the ranker's choice, script step, caller state, distress and
confidence; no call id, no words, no audio). It then calls tools, usually several in one turn:

| Tool | Returns | Source |
|---|---|---|
| `get_emote_history(seconds)` | distress every ~10 s, mean, max, trend per 10 s, share of time distressed, state counts | HAMILTON's own record of EMOTE updates |
| `get_forecast()` | P(distress) in 5, 15, 30 s | the advisory particle filter |
| `get_actions_tried()` | what the assistant has executed so far, with times | HAMILTON's history |
| `get_borrower_account()` | outstanding, EMI, tenure, days past due, arrears | **MOCK** `config/mock_borrower.yaml` |
| `get_restructuring_options()` | the plans the policy allows on this call, with amounts | **MOCK** policy, eligibility computed deterministically in `tools.eligible_plans` |

After the tool results come back it answers with JSON: an action, a script line for the assistant,
a plan id from the eligible plans (or `none`), and a one-sentence rationale. One round of (parallel)
tool calls, then a final round with the JSON schema enforced and no tools (`agent.max_rounds`; on the
laptop a second tool round cost 16-20 s and mostly repeated the same calls). The whole run has a time budget
(`agent.timeout_s`, 60 s); the request is streamed so a timeout or a cancel drops the connection
and Ollama stops generating.

**Reply checks** (`check_reply`): the action must be one of the four, the script line non-empty and
short, no banned phrase (legal action, court, consequences, ...) in the line or the rationale, an
`offer_restructuring` must name an eligible plan, and any other action's line must not quote a plan's
amounts (that would be an offer that skipped the offer checks). Anything else is rejected and logged in the trace.

**Validation on every tick** (`validate_proposal`, deterministic). A proposal is used only if all hold:

1. the safety mode is the one it was requested in (otherwise it is stale);
2. it is younger than `agent.proposal_ttl_s` (90 s of call time since it was requested);
3. the action is in the controller's mask;
4. it is **never less careful than the ranker's own choice on this tick**, by the action strictness
   order (continue < offer restructuring < slow down < handoff). The single exception: a validated
   restructuring offer may replace *slow down and empathise*, because turning empathy into a concrete,
   policy-checked offer is the point of the agent;
5. a restructuring offer names an eligible plan and EMOTE's confidence is at least
   `agent.offer_min_confidence`.

Then `enforce(mask, action)` runs as always. If the caller's distress rises after the proposal, the
ranker's choice becomes stricter and rule 4 sends the decision back to the ranker on that very tick.
`tests/test_hamilton_agentic.py` checks rules 3 and 4 exhaustively over every mode, ranker choice and
proposed action, and with random model output over random calls.

**What it changes.** When a proposal is in use, HAMILTON executes the agent's action and the record's
`suggested_line` is the agent's script line (with the plan's real amounts when it offers). The
record says `proposal_source: agent`, and the dashboard says "chosen by the Qwen3 agent, validated and
enforced". When the agent is on, the old explainer stays on templates so the two do not compete for
the one local model.

## The handoff briefing agent (`HandoffBriefer`)

When the controller hands off, HAMILTON cancels any agent run in flight (the briefing needs the
model) and the briefer writes three one-sentence lines for the human agent:

- **Trajectory**: how the caller's voice-only state evolved, with times;
- **Tried**: what the assistant already did;
- **Offer**: the single most suitable eligible plan or first step.

A deterministic brief built from the same facts is shown immediately and stays if the LLM is
missing, slow, malformed or uses a banned phrase. The briefer is given its facts directly (one LLM
call, for speed); the trace shows which facts it was given.

## The agent trace

Every message between components goes into `AgentTrace`: EMOTE's stable state changes, the safety
gate's mode changes, HAMILTON's executed action, each agent trigger, each Qwen3 round with token
counts and seconds, each tool call and result, the proposal, the validator's verdict, cancellations
and errors, and the brief. Each tick record carries the messages since the previous tick
(`agent_events`, JSON); messages that land after the last tick go in a final `trace` record. The
dashboard's **Agent trace** panel shows them as a live conversation, next to the agent's status and
proposal and, after a handoff, the brief.

## Running it

```bash
ollama pull qwen3:1.7b                                # once; the default model
python -m air.hamilton.agentbench --runs 2            # latency and output on this machine
python -m air.pipeline call.wav --speed 1 --llm       # one call, agents on
python -m air.dashboard                               # "Qwen3 agents (local LLM)" is ticked by default
```

On Windows, `setup_llm.bat` installs Ollama, pulls the model and runs the benchmark
(`setup_windows.bat` calls it at the end unless run with `-SkipLLM`). `config/hamilton.yaml` holds the
model, the Ollama thread cap (`num_thread: 4`, to leave cores for EMOTE) and every agent setting.

## Latency (CPU only)

| Machine | Model | Agent decision (2 rounds) | Handoff brief |
|---|---|---|---|
| Cloud container, 4 vCPU, nothing else running, 3 tool rounds allowed | qwen3:4b (hybrid, Q4_K_M) | 25-35 s | 10-17 s |
| same, with EMOTE (wav2vec2) running a real-time replay | qwen3:4b | 40-55 s, sometimes over the 60 s budget | 20-45 s |
| Cloud, idle, one tool round (current setting) | qwen3:1.7b Q8_0 | ~14.5 s, 2/2 accepted | ~10 s |
| i5-1145G7 laptop, 3 tool rounds allowed | Ollama `qwen3:4b` (thinking build) | 0/4, round 1 alone 45-49 s, then timeout | 27 s (1 of 2) |
| same | qwen3:1.7b | 47 s median; 1/4 accepted (others older than the old 45 s limit) | 15 s |
| i5-1145G7, one tool round (current setting), CPU | qwen3:1.7b | 23.7 s median (22.0 s with 2 busy processes); 8/8 accepted | 10-13 s |
| same, Intel Iris Xe GPU (`OLLAMA_VULKAN=1 OLLAMA_IGPU_ENABLE=1`) | qwen3:1.7b | 20.1 s; 8/8 accepted | 10 s |
| same, CPU | qwen3:4b-instruct-2507-q4_K_M | 45 s median, 2 of 4 over the 60 s budget | 45 s timeout |

On a real-time 61 s call on the laptop, EMOTE's tick went from 575 ms (p50, LLM off) to 907 ms with
the agents on the CPU and 1148 ms with them on the iGPU (the iGPU shares memory bandwidth with the
CPU, so EMOTE slows down and the call fell 8 s behind). Keep Ollama on the CPU for the demo.

Ollama's plain `qwen3:4b` tag is now a thinking-only build: it reasons before answering even with
`think: false`, at about 5 tokens/s on the laptop, so it never reaches a tool call in time. Use
`qwen3:1.7b` (default), or `qwen3:4b-instruct-2507-q4_K_M` if a 4B model is wanted and the laptop
keeps up.

Most of the time is prompt evaluation of the tool results and generating the tool calls; tokens
per second on a laptop CPU are the limit. That is why the agent is triggered on changes rather than
every tick, why the deterministic layer acts meanwhile, and why the trace shows the agent's progress
live.

## What is deterministic and what is not

| Part | Deterministic? |
|---|---|
| Safety mode, mask, handoff, watchdog | yes, always |
| HAMILTON ranker | yes |
| Eligibility of restructuring plans (MOCK policy) | yes |
| Whether an agent proposal is used (`validate_proposal`, `enforce`) | yes |
| Which action the agent proposes, the script line, which eligible plan, the rationale, the brief text | no (Qwen3, temperature 0.2) |

So the LLM can make the assistant more careful, or turn "slow down" into a specific offer the policy
allows; it can never relax the safety gate, invent a plan, or delay a tick.

## Mock data

`config/mock_borrower.yaml` is invented: one personal loan with two missed EMIs and an invented
hardship policy (tenure extension up to 12 months with a floor on the EMI, a one-month EMI holiday
under 60 days past due, arrears spread over 3 or 6 months, a late-fee waiver, no offers past 90 days
past due). Every tool result built from it carries `"mock": true`, and the dashboard labels offers
"MOCK policy". A deployment would replace `get_borrower_account` and `get_restructuring_options`
with the lender's systems; nothing else changes.

## Limits

- The agents' decision quality is not evaluated; the decision-quality report scores the deterministic
  layer. The agent's proposals are logged per tick (`agent_action`, `agent_verdict`), so they can be.
- On a laptop CPU the agent needs tens of seconds per decision. It refines the deterministic decision;
  it is not a real-time controller and is not presented as one.
- Qwen3-4B sometimes produces a script line that is generic, or a brief that misquotes a number from
  the facts. The checks catch format and tone problems, not factual slips; the dashboard labels whether
  the brief on screen came from Qwen3 or from the deterministic template.

## The EMOTE supervisor (`air.emote.supervisor`)

A third agent watches EMOTE itself. EMOTE's 1 s scoring is unchanged; the supervisor only judges
whether the current reading is trustworthy and can take one of three bounded actions on EMOTE.

```mermaid
flowchart LR
    F["FrontEnd"] --> E["EMOTE tracker<br/>(1 s ticks, unchanged)"]
    E --> S["Safety controller"]
    E -. "per-tick history" .-> C{"deterministic checks<br/>every 5 s"}
    C -. "only if a check fires" .-> Q["EMOTE supervisor<br/>Qwen3, background thread"]
    Q <-. "tool calls" .-> T["Tools: confidence, audio quality,<br/>baseline status, w2v2-vs-heads disagreement"]
    Q -. "one candidate action or none<br/>+ one-line why" .-> V{"validate()<br/>(deterministic, on the tick)"}
    V -. "bounded action" .-> E
```

**When it runs.** Every `interval_s` (5 s) of call time the tick thread runs three cheap checks. Only
if one fires does Qwen3 get a run, and at most one run is in flight. A run is also skipped while
EMOTE's median tick is slower than `max_emote_ms` (700 ms), so the supervisor never adds LLM load
when EMOTE is already struggling.

**Tools.** `get_confidence(seconds)`, `get_audio_quality(seconds)` (reliability, SNR, whether
`use_fallback` is allowed), `get_baseline_status()` (ready, size, frozen and why, whether
`reanchor_baseline` is allowed), `get_model_disagreement(seconds)` (wav2vec2's own distress / arousal
/ valence vs the LightGBM heads, whether `mark_low_confidence` is allowed). Numbers and labels only.

**Actions.** The model must pick one of the candidates the checks produced, or `none`, and give one
sentence. The proposal is validated again in code on the tick where it would apply (enabled in
config, not stale, not already in force, precondition still true). Then:

| Action | What it does | Bound | Shipped |
|---|---|---|---|
| `use_fallback` | EMOTE skips the wav2vec2 encoder and uses its eGeMAPS bundle | 15 s, only while most recent speech ticks have bad audio | **off** |
| `reanchor_baseline` | removes from the caller's baseline (and EMOTE's wav2vec2 reference) the ticks learned during a recent stretch that, in hindsight, looked like distress | must keep the baseline ready, at least 8 ticks, at most half removed | **off** |
| `mark_low_confidence` | caps EMOTE's reported confidence at 0.45 | 10 s, only while wav2vec2 and the heads disagree by > 0.35 | on |

The low-confidence cap sits above the controller's low-confidence handoff line (0.4), so the mark can
make HAMILTON more careful but cannot by itself hand a call off. No action changes a distress
probability or a threshold, and `air.emote.supervisor` does not import the safety controller
(`tests/test_emote_supervisor.py` checks this).

**Explaining.** Each applied action writes one line to the agent trace, for example "EMOTE supervisor
→ EMOTE: marked readings low-confidence (cap 0.45) for 10 s. Why: wav2vec2 alone says distress 0.71,
the heads say 0.22". Rejections and skips are one line too. The EMOTE card shows when a mark or the
fallback is in force; tick records carry `sup_status`, `sup_fallback`, `sup_low_conf`, `sup_purged`,
`sup_line`.

**Effect on accuracy** (`eval/supervisor_report.md`, `python -m air.evaluation.supervisor_eval`):
measured with every action forced on whenever its check fires (the most the LLM could do), on the 40
stitched calls, the same calls with noise, and 24 LibriSpeech neutral calls; never the locked holdout.
On the CREMA-D + MOSEI model the eGeMAPS fallback cut distress AUROC (0.918 to 0.914 clean, 0.788 to
0.771 noisy), so it ships off. The re-anchor helped detection a little (+0.003 / +0.008) but made
HAMILTON slow down more on neutral speech (continue 46.2% to 44.1%), so it ships off too. The
low-confidence mark moved nothing. With the shipped defaults the supervisor does not change EMOTE's
accuracy or any call decision.

**Sharing the model with HAMILTON.** Both agents use the same Ollama, and on a laptop CPU two
requests at once take CPU from EMOTE and slow each other down. Every request goes through one
`LLMGate` per model server (`air.hamilton.llm`): HAMILTON's agent and briefer have priority and wait;
the supervisor never waits (skipped if the model is busy), and a HAMILTON request cancels a supervisor
request in flight (the stream is closed at the next token, which stops Ollama). So at most one LLM
request competes with EMOTE at any time, and HAMILTON never queues behind the supervisor.

Measured in the cloud container (4 vCPU, qwen3:1.7b Q8_0, CREMA-D + MOSEI model, real-time replay
of two noisy stitched calls with every supervisor action switched on, the worst case): EMOTE's tick
p50 was 165-169 ms with no LLM and 457-510 ms with both agents; p95 177-188 ms vs 617-681 ms. The gate
never let the two agents run at once: HAMILTON pre-empted the supervisor once and the supervisor was
turned away 3 times. Supervisor runs took about 15-18 s; one proposed the fallback (applied, with a
one-line reason in the trace), one proposed a re-anchor that the validator rejected because the
stretch had already left the baseline. Safety modes were tick-for-tick the same with and without the
agents. (On the MELD model, HAMILTON's agents alone gave p50 185 ms and p95 670-760 ms, because they were
idle after the early handoff.) On the i5 laptop,
where EMOTE's tick is about 575 ms without the LLM, expect the 700 ms `max_emote_ms` guard to hold the
supervisor back whenever HAMILTON's agent is running. With the shipped defaults only the
low-confidence check is on, and it fired about once every four stitched calls, so the supervisor
rarely uses the model at all.

```bash
python -m air.pipeline call.wav --speed 1 --llm                     # both agents (supervisor per config)
python -m air.pipeline call.wav --speed 1 --llm --supervisor off    # HAMILTON's agents only
python -m air.pipeline call.wav --supervisor rules                  # supervisor without the LLM (deterministic)
```
