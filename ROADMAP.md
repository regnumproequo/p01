# Jarvis — Development Roadmap

**Project:** Smart Home / local voice assistant  
**Updated:** 2026-11-01  
**Status:** v0.4.0-beta reported working by the user; v0.4.1-beta DDGS web/news search passes independent live retrieval and isolated tests; voice/hardware verification pending

## Vision
Build a locally powered, ChatGPT-Voice-like assistant with natural turn-taking, interruption, memory, and opt-in access to current information. Keep the speech, reasoning, and voice components modular so each can be upgraded independently.

**Privacy:** Wake-word detection, VAD, transcription, GPT-OSS inference, memory and speech synthesis run locally. Any future online tools must be explicitly enabled and narrowly permissioned.

## Tested baseline — v0.2.2

- **Wake:** openWakeWord, `hey_jarvis` (CPU).
- **Speech detection:** Silero VAD (CPU); microphone stays open across wake/sleep and conversation; speech pre-roll retained.
- **Transcription:** faster-whisper Base (GPU), English `language="en"`, `beam_size=5`.
- **Reasoning:** Ollama `gpt-oss:20b`, medium reasoning; preloaded/warmed up before Whisper due to intermittent CUDA startup failures. `keep_alive=-1`.
- **Speech:** Piper `en_GB-cori-high` (CPU), playing through Sony headphones; no speaker echo cancellation.
- **Conversation:** unlimited turns and wake cycles, last six spoken exchanges retained in-memory.
- **Interruptions:** Silero detects user speech while Cori speaks; audio playback stops, user utterance preserved for Whisper.
- **Memory after interruptions:** full answer is retained but tagged with approximate played time and an explicit note that not all was heard.
- **Validated:** three successful barge-ins, interruption with `Go to sleep`, zero callback warnings and queue drops in the reported tests; a continuation test resumed sensibly after an interruption.

**Open limitations:** No acoustic echo cancellation for external speakers; no interruption while GPT-OSS is still generating; fixed pause threshold rather than semantic end-of-turn detection; approximate time-based rather than word-aligned speech history; context memory is not persistent across kernel restarts. GPT-OSS may make factual errors. These are tracked separately and are not considered evidence that v0.2.2 failed.

## v0.3 — Streaming and lower latency

**Goal:** Start speaking before GPT-OSS has generated its entire answer.

- Stream Ollama `gpt-oss:20b` answer content, keeping reasoning content separate from speech.
- Segment at suitable sentence/phrase boundaries and synthesize/play Cori incrementally.
- Keep continuous microphone, wake/sleep, barge-in and interruption-aware memory intact.
- Support clean cancellation of the remaining text stream after a barge-in. Avoid thread/stream leaks and deadlocks.
- Record time to first speech, between-sentence gaps, and interruption responsiveness.

**Acceptance test:** On the actual Windows machine, the first spoken sentence starts while later text is still generating, with intelligible continuity, successful interruption and sleep, and no device warnings or queue-drop regressions.

**Status:** Streaming and barge-in are carried forward in v0.4.0-beta, reported working by the user on 2026-11-01. The v0.2.2 tested checkpoint remains preserved.

## v0.4 — Connected intelligence

- Add explicit, read-only allowlisted tools for current weather (e.g., Open-Meteo), then web search and page reading.
- Use GPT-OSS tool calls routed through Python; provide clear provenance and distinguish live facts from training knowledge.
- Gracefully handle unavailable network services and keep ordinary conversation local.
- No unrestricted browsing, shell execution, private-account access or external side effects by default.

**Acceptance test:** Jarvis can speak a sourced live weather answer and summarize a current online topic without breaking offline conversation.

**v0.4.0-beta baseline:** User reports working Open-Meteo weather, sentence streaming, barge-in and six-exchange interruption-aware memory. Exact notebook checkpoint: `backups/20261101_smarthome_llm_speech_v04.v0.4.0-beta.ipynb`.

**v0.4.1-beta DDGS verification (2026-11-01):** Replaced the API-key search adapter with the already-installed `ddgs==9.16.1`; no reinstall or upgrade. Independent live checks returned five general web results using Yahoo and five news results using Bing before notebook integration. Yahoo news returned no results and was not selected. The existing `web_search(query, freshness)` interface remains valid, with optional `search_type="news"`. Search needs no key; both types share a two-request turn budget, with timeouts, graceful errors, source output and untrusted-result handling. Both cells compile and 29 isolated tests pass, including protected audio/weather/memory comparisons. Exact pre-change checkpoint: `backups/20261101_smarthome_llm_speech_v04.v0.4.1-beta.before_ddgs.ipynb`. See `JARVIS_V041_NOTES.md`, `requirements.txt` and `tests/test_jarvis_v041_notebook.py`.

**Pending:** Actual GPT-OSS tool choices, source/date accuracy, latency, Windows voice/barge-in/sleep and audio-regression checks. Provider dates/filters can be approximate, and free services may block/rate-limit requests. No microphone loop or live inference was run during development. v0.4.1-beta is not yet hardware-verified or a completed connected-intelligence milestone. Page reading remains future work.

## v0.5 — Personal assistant

- Persist user-approved memory/summaries locally with review and deletion controls.
- Investigate speaker recognition to distinguish addressed requests from ambient conversations.
- Explore optional smart-home, calendar and other account tools with explicit consent and confirmation for consequential actions.
- Evaluate more expressive local voices within the available CPU/GPU resources.

**Acceptance test:** Jarvis can resume useful context after restart and use explicitly approved personal tools safely.

## Engineering workflow

1. Preserve the latest verified notebook as a checkpoint; develop the next version separately or with a recoverable backup.
2. Keep two numbered notebook cells: model initialization, then Jarvis application.
3. One change at a time; preserve known-working audio thresholds unless diagnosis warrants adjustment.
4. Have Codex review source and run isolated/static tests, but do not automatically start an endless microphone session.
5. Report latency and errors from real user tests; do not treat untested code as a completed milestone.
6. Keep private audio, transcripts, memories and credentials local by default. Require explicit approval for any online/tool integration.

## Long-term aspiration

Approach the *experience* of ChatGPT Voice, while acknowledging the difference between a text-mediated Whisper → GPT-OSS → Piper system and an integrated speech-native model. Full-duplex audio, semantic turn detection and expressive prosody may require substantial architecture/model changes.
