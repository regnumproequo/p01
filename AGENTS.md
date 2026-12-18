# Jarvis — Codex project instructions

## Mission and source of truth
Build a locally powered, ChatGPT-Voice-like assistant on Windows. Read `ROADMAP.md` at the start of every substantial task; it contains the milestones, current status, acceptance tests, and privacy principles. Work only on the milestone the user requests. Do not silently expand scope.

## Existing environment
- Development is in VS Code/Jupyter in `C:\Users\PH\Python\p01`, using the existing `.venv` (Python 3.11).
- Keep the **two-cell notebook** workflow: Cell 1 initializes CUDA and models, including warming `gpt-oss:20b` before Whisper; Cell 2 runs the assistant.
- Models/components: Ollama `gpt-oss:20b` with `think="medium"`, openWakeWord (`hey_jarvis`), Silero VAD (CPU), faster-whisper Base (GPU, English, beam_size=5), Piper Cori High (CPU).
- Hardware/audio: RTX 5070 Ti 16 GB; Logitech C920 input; Sony WH-1000XM5 headphones as output. External speakers have **no acoustic echo cancellation** yet.
- Preserve continuous microphone capture, wake/sleep commands, barge-in during Cori playback, and interruption-aware memory.

## Development rules
1. Preserve the latest **tested** checkpoint (v0.2.2) before implementing experimental v0.3 streaming changes. Never overwrite a backup.
2. Make small, reviewable changes, one functional improvement at a time; explain exactly which notebook cell(s) and section(s) change.
3. Treat the notebook as the current source of truth. Do not migrate the assistant into a script/package, introduce new models, or add dependencies without asking.
4. Do not automatically execute the assistant's infinite microphone loop or record audio. Real microphone, speaker, and wake-word tests require the user's participation.
5. Static validation and isolated automated tests (e.g., sentence segmentation, queue handoff, cancellation, memory bookkeeping) are encouraged. Mock audio and Ollama where possible.
6. Preserve `think="medium"`, local inference, `keep_alive=-1`, and the GPT-OSS warm-up order unless explicitly asked to change them.
7. Any future online tools must be explicitly authorized, read-only by default, and narrowly scoped. Never send recorded speech, transcripts, private conversation history, or credentials to an external service by default.
8. Avoid changing working VAD and barge-in thresholds without evidence. Report trade-offs, tests run, and tests requiring hardware verification.
9. Keep `AGENTS.md` concise and `ROADMAP.md` up to date after a milestone has been **verified**, not merely coded.

## Current priority
v0.3: Stream GPT-OSS answer text by sentence to Cori, reduce time to first speech, and maintain reliable cancellation/barge-in and truthful interruption-aware memory. Review potential thread, queue, stream shutdown, and partial-output issues before changing working code. Do not mark v0.3 done until tested on the user's Windows hardware.
