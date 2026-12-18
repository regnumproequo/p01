# Jarvis Voice Assistant – Recommendations

## Quick Summary
Jarvis is a fully local, Windows‑only voice assistant that combines:

| Component | Role | Status |
|-----------|------|--------|
| **GPU GPT‑OSS** (`gpt-oss:20b`) | Core reasoning | Warm‑up completed, stays resident |
| **Silero VAD** | Speech detection | Ready on CPU |
| **OpenWakeWord** | Wake‑word detection | “hey_jarvis” on CPU |
| **Whisper Base** | Transcription | GPU‑accelerated |
| **Piper Cori High** | Text‑to‑speech | CPU‑based |
| **Benchmark cell** | Quality & efficiency testing | Configurable, no real inference by default |

## Strengths

1. **Full local inference** – No external API calls; keeps privacy intact.
2. **GPU acceleration for the heavy work** – GPT‑OSS and Whisper use CUDA, keeping latency low.
3. **Modular configuration** – All tunables (router reasoning, temperature, repeat counts, etc.) are exposed in a single config block.
4. **Robust diagnostics** – JSON‑based diagnostic logs make regression testing easy.

## Areas for Improvement

| Issue | Recommendation | Why |
|-------|----------------|-----|
| **Benchmark cell runs only a summary** | Set `BENCHMARK_SMOKE_TEST = False` and uncomment the inference loop to run real measurements. | Enables actual performance data. |
| **Missing global guard** | Add a check early in the benchmark cell that lists any undefined globals before printing the summary. | Prevents runtime errors when running the cell in isolation. |
| **Hard‑coded output path** | Use an explicit notebook‑level variable (`BENCHMARK_OUTPUT_DIR = Path.cwd() / "benchmarks"`) and document its purpose. | Avoids confusion if the notebook is moved. |
| **Large result storage** | Optionally prune `BENCHMARK_RESULTS` (e.g., remove raw token counts) or compress the JSON after saving. | Keeps storage manageable for many runs. |
| **Unit tests** | Add a lightweight test that verifies the init cell loads all required globals (`globals()` check). | Catch missing dependencies early. |
| **Documentation** | Create a short README or “Project Overview” section in the notebook explaining the two‑cell workflow, dependencies, and how to run the benchmark. | Helps new contributors. |
| **Latency feedback** | Add a simple timer around the TTS call to log “time to first speech” in diagnostics. | Quantifies the goal of v0.3. |

## Next Steps for v0.3

1. **Uncomment and run the full benchmark** – Confirm that the `chat()` calls succeed and that timings are recorded.
2. **Validate diagnostics** – Run `jarvis_save_diagnostics()` after a session and inspect the JSON for any missing events.
3. **Add a smoke‑test wrapper** – A small helper that can be toggled to run only a subset of prompts for quick CI checks.
4. **Document the workflow** – A short markdown cell at the top of the notebook or a separate `README.md` should explain:
   * How to start the notebook (activate venv, run cell 1 first).
   * Which environment variables or additional packages (e.g., `ddgs`) are optional.
   * How to adjust the benchmark parameters.

## Quick Checklist

- [ ] Toggle `BENCHMARK_SMOKE_TEST` to `False` and confirm the benchmark runs.
- [ ] Add a guard for missing globals.
- [ ] Ensure `benchmarks/` directory exists and is writable.
- [ ] Run a smoke test (`python -m unittest` or a simple script) to verify init cell loads all globals.
- [ ] Commit the `project_recommendations.md` file and update the notebook’s documentation section.
