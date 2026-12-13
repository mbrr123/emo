# AIR Assistance: developer knowledge transfer and technical handover

Written 12 December 2026 (evening IST), about three days before the judged demo (around 15 December 2026).

This folder is a complete handover of the AIR Assistance project (repository `mbrr123/emo`, team ThatGPT, Perfios x Techfest IIT Bombay, "Agentic AI in BFSI", debt collections track). It is written for the developer who owns the system and needs to explain, defend, debug and extend it without help.

## How to read it

| Part | File | Spec sections |
|---|---|---|
| 1 | [01-overview-and-history.md](01-overview-and-history.md) | 1. Project overview and vision; 2. Everything done so far (timeline) |
| 2 | [02-architecture.md](02-architecture.md) | 3. Complete system architecture |
| 3 | [03-technology-stack.md](03-technology-stack.md) | 4. Complete technology stack |
| 4 | [04-end-to-end-workflow.md](04-end-to-end-workflow.md) | 5. End-to-end workflow, numbered pipeline, flowcharts |
| 5 | [05-ai-and-algorithms.md](05-ai-and-algorithms.md) | 6. AI and intelligence system |
| 6 | [06-data-flow-and-schemas.md](06-data-flow-and-schemas.md) | 7. Complete data flow, schemas, records |
| 7 | [07-feature-inventory.md](07-feature-inventory.md) | 8. Every feature and what it actually does |
| 8 | [08-problems-and-debt.md](08-problems-and-debt.md) | 9. Problems, bugs and technical debt |
| 9 | [09-codebase-walkthrough.md](09-codebase-walkthrough.md) | 10. Codebase walkthrough |
| 10 | [10-apis-and-integrations.md](10-apis-and-integrations.md) | 11. APIs and external integrations |
| 11 | [11-configuration-and-operations.md](11-configuration-and-operations.md) | 12. Configuration and execution |
| 12 | [12-performance-reliability-security.md](12-performance-reliability-security.md) | 13. Performance, reliability and security |
| 13 | [13-roadmap.md](13-roadmap.md) | 14. What we are aiming to build next |
| 14 | [14-developer-checklist.md](14-developer-checklist.md) | 15. Developer knowledge checklist |
| 15 | [15-final-handover.md](15-final-handover.md) | 16. Final handover and concise technical reference |

If you read only one file, read Part 15. If you read two, add Part 4.

## Ground rules this document follows

**Sources.** Everything here was checked against one of these:

1. The code at the top of the pull-request stack: branch `claude/project-thread-xjuhwu` (PR #10), commit `f478687`, which contains every other open PR. Every module, config file, test and report on that branch was read.
2. The test suite, run on that commit in a cloud container on 12 December 2026: **207 passed, 1 skipped** (the skip is `tests/test_emote.py`, "models not trained", because the trained bundles are not in git), and `ruff check .` clean. This ran on Python 3.13; CI is configured for 3.11 and 3.12.
3. The generated reports in `eval/` (each states the script and data it came from).
4. The project chat, the work threads, and the project memory notes, for history and decisions.

**Status vocabulary.** Every feature is labelled with exactly one of these:

| Label | Meaning |
|---|---|
| **Merged** | On `main`. Only PR #1 (audio front end) and PR #2 (safety controller) are merged. |
| **Implemented (open PR)** | Code exists and is tested on the PR stack (PRs #3 to #10) but is not on `main`. |
| **Partial** | Code exists but a stated part of the requirement is missing or unverified. |
| **In progress** | Work running right now in another thread (the generalisation retrain). |
| **Planned** | Agreed and scheduled, no code yet. |
| **Deferred** | Agreed to postpone; no code. |
| **Abandoned / replaced** | Was in the original plan and was dropped or replaced, with the reason. |
| **Unverified** | Code exists but has never been exercised in the setting it is meant for. |

**Numbers.** "Measured" means a number from a report in `eval/`, from a test, or from a timed run that a thread reported. "Expected" or "target" means nobody has measured it. Every accuracy number in this project is on acted, read, TV or stitched speech, never on a real collection call.

**What there is not.** AIR has no database, no user accounts, no authentication, no web backend or REST API of its own, no cloud deployment and no message queue. It is a Python package that runs on one machine: files in, a Streamlit page on `localhost` and JSONL/Parquet files out, with an optional local LLM over `localhost` HTTP. The sections on databases, auth and deployment say this plainly instead of inventing structure.

## The PR stack at the time of writing

```mermaid
flowchart BT
    main["main<br/>skeleton 6d9c9fc + PR #2 safety + PR #1 audio"]
    p3["PR #3 HAMILTON<br/>branch …fntsr5"]
    p4["PR #4 EMOTE<br/>branch …j6oy6d"]
    p5["PR #5 forecaster<br/>branch …ntbklb"]
    p7["PR #7 component decisions + accuracy fixes<br/>branch …6xd36w (merges 3, 4, 5)"]
    p6["PR #6 end-to-end runner<br/>branch …jcb85c"]
    p8["PR #8 live screen + Windows setup<br/>branch …8zqygy"]
    p9["PR #9 full call dashboard<br/>branch …7wqdke"]
    p10["PR #10 repo polish (README, docs, CI)<br/>branch …xjuhwu = top of stack"]
    p3 --> main
    p4 --> main
    p5 --> p4
    p7 --> main
    p6 --> p7
    p8 --> p6
    p9 --> p8
    p10 --> p9
    h["this handover<br/>branch …02dmv2"] --> p10
```

Merge order agreed in the threads: #4, #5, #3, #7, #6, #8, #9, then #10 last. Merging #7 alone brings in #3, #4 and #5. Branch names all start with `claude/project-thread-`.
