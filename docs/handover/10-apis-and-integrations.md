# Part 10. APIs and integrations

AIR has **no public API, no web backend, no cloud AI service and no API keys**. "Integrations" are: one-time downloads, two optional local LLM servers, a local UDP control port, local hardware (microphone) and file interfaces. Each is listed with provider, endpoint, method, request/response, auth, limits, errors, retries, where it is called and what happens when it is unavailable.

## 11.1 Summary

| # | Integration | Direction | When | Required for demo? |
|---|---|---|---|---|
| 1 | Zenodo: wav2vec2 ONNX zip | download | setup | yes (else eGeMAPS fallback) |
| 2 | Zenodo: RAVDESS | download | training/eval only | no |
| 3 | GitHub raw / media (LFS): CREMA-D | download | training/eval only | no |
| 4 | Silero VAD weights | bundled in the `silero-vad` pip package | runtime | yes (else energy VAD) |
| 5 | PyPI | pip install | setup | yes |
| 6 | Ollama `/api/chat` (local) | HTTP on 127.0.0.1 | mode change, only with `--llm` | no |
| 7 | llama.cpp `/v1/chat/completions` (local) | HTTP on 127.0.0.1 | same | no |
| 8 | UDP control port (local) | datagram on 127.0.0.1 | live mic | used by the dashboard Stop button |
| 9 | Microphone (PortAudio via sounddevice) | audio in | live mic | yes for live |
| 10 | Streamlit server (local) | HTTP on localhost:8501 | dashboard | yes |
| 11 | MELD, LibriSpeech | manual download | evaluation only | no |
| 12 | GitHub (repo, CI) | git / Actions | development | no |

## 11.2 Details

### 1 to 3. Downloads (`air.emote.fetch`)

- **Provider / endpoint.**
  - Model: `GET https://zenodo.org/api/records/6221127/files/w2v2-L-robust-12.6bc4a7fd-1.1.0.zip/content` (~610 MB ONNX after unzip into `models/w2v2-msp-dim/`).
  - RAVDESS: `GET https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip`.
  - CREMA-D: `https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/` (metadata) and `https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/` (LFS audio).
- **Request / response.** Plain HTTPS GET via `urllib.request`, binary body streamed to `<dest>.part`, renamed when complete.
- **Auth.** None (public).
- **Rate limits.** Not handled explicitly; Zenodo and GitHub may throttle large or repeated downloads.
- **Errors / retries.** Up to 4 tries on `OSError`, 120 s socket timeout, no backoff; an existing non-empty file is skipped (so a truncated file that was renamed would not be re-fetched, but the `.part` scheme prevents that).
- **Where called.** `fetch.py` CLI; the Windows setup script fetches the model the same way.
- **Unavailable.** Without the ONNX, `EmoteTracker.load` silently uses the eGeMAPS bundle (lower accuracy, AUROC 0.832 vs 0.915). Without corpora, training and benchmarks cannot run; the live demo is unaffected.

### 4. Silero VAD

- `silero_vad.load_silero_vad()` loads weights shipped inside the pip package (no network at runtime). If torch or the model fails, `make_vad` falls back to `EnergyVad`.

### 6 and 7. Local LLM servers (`hamilton/llm.py`)

| | Ollama | llama.cpp `llama-server` |
|---|---|---|
| Endpoint | `POST {base_url}/api/chat`, default `http://127.0.0.1:11434` | `POST {base_url}/v1/chat/completions`, default `http://127.0.0.1:8080` |
| Request | `{model, messages:[system,user], stream:false, think:false, format: REPLY_SCHEMA, options:{temperature, num_predict}}` | `{model, messages, max_tokens, temperature, response_format:{type:"json_schema", json_schema:{name:"hamilton_explanation", schema}}}` |
| Response used | `message.content` → strip `<think>` → JSON | `choices[0].message.content` → strip → JSON |
| Reply schema | `{explanation: str, suggested_line: str}` | same |
| Auth | none (local) | none |
| Timeout | `timeout_s` 3.0 | 3.0 |
| Retries | none (one attempt per mode change) | none |
| Client | `httpx` (imported lazily; not in the Windows pins) | same |
| Called from | `Explainer` background thread, only on mode changes, only with `--llm` or `python -m air.hamilton` | same |
| Unavailable / slow / bad | template explanation stays; status `timeout`, `error` or `rejected`; the tick is never delayed (tested by `test_slow_llm_never_delays_a_tick`) | same |
| Cost | none | none |

### 8. UDP control port (`pipeline/run.py`)

- **Endpoint.** `127.0.0.1:<port>` given by `--control-port`; the dashboard picks a free port.
- **Messages.** ASCII datagrams: `start` (assistant TTS started, mute input), `end` (TTS ended, start hold-off), `stop` (end the call cleanly).
- **Response.** None. **Auth.** None. **Errors.** Unknown words ignored.
- **Unavailable.** Without it the dashboard falls back to terminating the child; turns cannot be reported, so the half-duplex gate stays idle.

### 9. Microphone

- `sounddevice.InputStream` at 16 kHz (or the device default, resampled), callback writes into the ring. Device chosen by index or name (`--device`); the laptop's default is MME index 1 "Realtek Microphone Array".
- PortAudio status flags increment `status_errors` (not used, Part 8 B1).
- **Unavailable.** Open fails → the child exits before the first tick and the dashboard shows the log. Disconnected mid-call → digital silence → dropout → reliability 0 → HANDOFF after 10 s; or the ring stalls → staleness → HANDOFF within ~3 s.

### 10. Streamlit

- Local web UI on `localhost:8501`, usage statistics off, no authentication. Browser ↔ Streamlit uses Streamlit's own websocket protocol; nothing custom.

### 11. MELD and LibriSpeech

- No fetch code in the repo. They were downloaded in the cloud by the component-decisions thread (hosts `us.aws.cdn.hf.co` and `www.openslr.org` were allowed by MBRR) into `data/raw/meld` and `data/raw/librispeech`. Used only by `benchmark --meld` and `evaluation.calm_calls`.

### 12. GitHub

- Repo `mbrr123/emo`; CI in `.github/workflows/ci.yml` on push/PR: Python 3.11 and 3.12, CPU torch, `ruff check`, `pytest`. CI does not download models, so model-dependent tests skip.

## 11.3 What is *not* integrated

- No telephony (SIP, Twilio, Exotel, etc.): handoff is not an actual transfer.
- No CRM or loan system: HAMILTON's script steps are a time-based stand-in; "offer restructuring" carries no real offer.
- No speech-to-text, by design.
- No text-to-speech (assistant voice deferred).
- No remote logging, metrics or alerting.
