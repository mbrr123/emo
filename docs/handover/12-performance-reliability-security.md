# Part 12. Performance, reliability and security

## 13.1 Performance: measured

All numbers below were measured by a project thread or are printed in a committed report. "Cloud" = the 4-core Linux container used for development.

| What | Value | Where measured | Source |
|---|---|---|---|
| Live tick on the demo laptop (i5-1145G7, w2v2 backend) | p50 ~520 ms | laptop, `selftest` + live run | live-demo thread, 2026-12-12 |
| Full tick in the runner, real models | p95 ~300 ms; ~4× real time in fast replay | cloud | runner thread |
| Example tick breakdown (sample call, tick 29) | front end 42 ms, EMOTE 209 ms, forecast 0.9 ms, safety 0.05 ms, HAMILTON 0.09 ms, total 253 ms | cloud | `runner/sample/*.jsonl` |
| Front end per hop | p95 ~86 ms with Silero | cloud | PR #1 |
| EMOTE per tick | p95 376 ms (4 cores, 5 s encoder window at the time) | cloud | PR #4 |
| wav2vec2 encoder | ~0.25 s for 3 s of audio vs ~0.42 s for 5 s | cloud | PR #7 (reason for the 3 s window) |
| Dashboard replay | ~200 ms per tick | cloud, Playwright | dashboard thread |
| Ranker | < 1 ms | tests | PR #3 |
| Fault → handoff | ≤ 3 s (2.5 s stale + 0.25 s watchdog) | tests incl. a real killed thread | `test_safety_faults.py` |
| Laptop setup | ~27 min (mostly downloads) | laptop | live-demo thread |
| Model load on first start | 10 to 30 s | laptop / cloud | dashboard status text |
| Test suite | 68 s, 207 passed / 1 skipped | cloud, 2026-12-12 | this audit |

## 13.2 Performance: theoretical or unmeasured

- **Budget.** One tick per second; a tick must finish in < 1 s on average or the ring falls behind (30 s buffer, then `Overrun` skips audio). Laptop p50 520 ms leaves ~2× headroom; **p95/p99 on the laptop are not measured**.
- **Display lag** on the dashboard (poll every 1 s + tick time) is expected at 1 to 2 s; not measured on the laptop.
- **LLM latency** on the laptop unknown (Qwen3 never run).
- **Memory use** not measured anywhere.
- **Throughput.** One call per process. There is no multi-call server; scaling to many concurrent calls is not designed.

## 13.3 Reliability safeguards: present

| Safeguard | Mechanism | Tested |
|---|---|---|
| Safety never depends on a model | controller imports only allow-listed modules | `test_safety_isolation.py` |
| Fail-safe on crash, bad values, staleness, no first update, bad audio | rule 1 | `test_safety_faults.py`, `test_failsafe_pipeline.py` |
| Watchdog independent of the pipeline thread | `SafetyLoop` every 0.25 s | real-thread kill test |
| Executed action always allowed | `enforce()` after ranking | Hypothesis property |
| Handoff latches | controller | Hypothesis property |
| Hysteresis against flicker | 10 s exit dwell, lower exit thresholds | rule tests |
| Forecaster cannot break decisions | guard, advisory policy | `test_broken_forecaster_changes_no_decision` |
| LLM cannot block or change decisions | background thread, timeout, validation | `test_slow_llm_never_delays_a_tick`, explain tests |
| Abstention when unsure | confidence < 0.4 → `uncertain` | emote tests |
| Baseline protection | freeze reasons, commit delay, re-anchor guard | baseline tests (contamination still 48%) |
| Half-duplex | gate + comfort noise (not zeros, which would look like dropout) | `test_gate_comfort_noise_is_not_a_dropout` |
| Records survive a crash | JSONL flushed per line | |
| Stage fallbacks | eGeMAPS backend, paced replay, finished-run view | manual |
| Locked test speakers cannot leak into training | `holdout.assert_clean` raises | `test_holdout.py` |
| No transcripts | banned ASR imports | `test_no_transcripts.py` |
| CI | ruff + pytest on 3.11/3.12 | GitHub Actions (PR #10) |

## 13.4 Reliability safeguards: missing

- Mic over/underflow count not surfaced (Part 8 B1).
- No auto-recovery after a transient fault (sticky by design).
- No health metrics, log rotation or alerting; the child's log is a plain file.
- No laptop load test (long calls, p99 latency, thermal throttling).
- No check that the deployed bundles match the code version (beyond the scikit-learn version check in `selftest`).
- No end-to-end test with real models in CI (models not downloadable in CI; one test skips).

## 13.5 Security and privacy

| Topic | Current state |
|---|---|
| Secrets | none used or stored; no API keys, tokens or passwords in code or config |
| Network exposure | Streamlit on `localhost` only; UDP control on `127.0.0.1`; LLM servers on `127.0.0.1` |
| Authentication / authorisation | none (single-user local tool) |
| Untrusted input | audio files (parsed by soundfile/openSMILE), uploaded via the dashboard; model bundles are pickles (`joblib.load` can execute code: load only trusted bundles) |
| Data minimisation | no ASR; records hold acoustic features, not words; but WAV recordings themselves are personal data |
| LLM content safety | banned-phrase filter; no identifiers sent; output only shown to a supervisor |
| Dependency licences | several non-commercial (Part 8 L1) |
| Supply chain | downloads over HTTPS from Zenodo/GitHub/PyPI without checksum verification of the model zip |

Missing for any real deployment: authentication, encryption at rest for recordings, retention policy, consent handling for recorded borrowers, audit log of handoffs, checksum pinning of downloaded models.
