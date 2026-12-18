"""Behavior checks using synthetic audio; no microphone, GPU, or Ollama server."""

import contextlib
import io
import json
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import numpy as np

import jarvis


class FakeVAD:
    def reset_states(self):
        pass

    def __call__(self, samples, rate):
        return SimpleNamespace(item=lambda: 0.9 if np.any(samples.numpy()) else 0.0)


class FakeMicrophone:
    def __init__(self, samples):
        self.samples = np.asarray(samples, dtype=np.int16)

    def read(self, count):
        if len(self.samples) < count:
            raise AssertionError("The listener requested more audio than expected.")
        result, self.samples = self.samples[:count], self.samples[count:]
        return result


class FakeVoice:
    config = SimpleNamespace(sample_rate=16000)

    def synthesize_wav(self, answer, wav):
        wav.writeframes(np.full(1600, 1000, dtype=np.int16).tobytes())


def make_models():
    return jarvis.JarvisModels(Mock(), FakeVAD(), Mock(), FakeVoice())


def feed(microphone, samples, overflow=False):
    samples = np.asarray(samples, dtype=np.int16)
    microphone._callback(samples[:, None], len(samples), None,
                         SimpleNamespace(input_overflow=overflow))


class JarvisTests(unittest.TestCase):
    def setUp(self):
        self.output = io.StringIO()
        self.redirect = contextlib.redirect_stdout(self.output)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)
        self.config = jarvis.JarvisConfig()
        self.models = make_models()
        self.app = jarvis.Jarvis(self.config, self.models)

    def notebook_sources(self):
        notebook = Path(__file__).resolve().parents[1] / "20261024_smarthome_llm_speech_v01.ipynb"
        data = json.loads(notebook.read_text(encoding="utf-8"))
        self.assertEqual(len(data["cells"]), 2)
        return [compile("".join(cell["source"]), f"cell_{i}", "exec")
                for i, cell in enumerate(data["cells"])]

    def test_notebook_reruns_preserve_history_and_step_one_resets_it(self):
        initialize, run = self.notebook_sources()
        namespace = {}
        with patch.object(jarvis, "load_models", return_value=self.models), \
             patch.object(jarvis.Jarvis, "run") as run_app:
            exec(initialize, namespace)
            exec(run, namespace)
            client = Mock()
            client.chat.return_value = SimpleNamespace(message=SimpleNamespace(content="Hello"))
            namespace["jarvis"].respond("Hi", client)
            previous = namespace["jarvis"]
            exec(run, namespace)
            self.assertIsNot(namespace["jarvis"], previous)
            self.assertEqual(namespace["jarvis"].history, previous.history)
            exec(initialize, namespace)
            self.assertIsNone(namespace["jarvis"])
        self.assertEqual(run_app.call_count, 2)

    def test_failed_notebook_initialization_invalidates_previous_models(self):
        initialize, run = self.notebook_sources()
        namespace = {"models": self.models, "jarvis": self.app}
        with patch.object(jarvis, "load_models", side_effect=RuntimeError("model failed to load")):
            with self.assertRaisesRegex(RuntimeError, "model failed"):
                exec(initialize, namespace)
        self.assertIsNone(namespace["models"])
        self.assertIsNone(namespace["jarvis"])
        with self.assertRaisesRegex(RuntimeError, "Run JARVIS Step 1 successfully"):
            exec(run, namespace)

    def test_notebook_rejects_step_two_in_fresh_kernel(self):
        _, run = self.notebook_sources()
        with self.assertRaisesRegex(RuntimeError, "Run JARVIS Step 1 successfully"):
            exec(run, {})

    def test_config_rejects_incompatible_audio_and_thresholds(self):
        for options in ({"rate": 8000}, {"speech_chunk": 480}, {"wake_chunk": 512},
                        {"end_threshold": 0.9}, {"memory_exchanges": 0},
                        {"inactivity_seconds": 0}, {"llm_timeout_seconds": float("inf")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                replace(self.config, **options)

    def test_sleep_commands_require_complete_utterance(self):
        for text in ("Go to sleep.", "Please, go back to sleep, Jarvis!",
                     "Hey Jarvis, stop listening please.", "Goodnight Jarvis",
                     "  GOOD NIGHT, JARVIS.  "):
            with self.subTest(text=text):
                self.assertTrue(jarvis.is_sleep_command(text))
        for text in ("Don't go to sleep.", "Please do not stop listening!",
                     "Explain why people go to sleep", 'Say "go to sleep".',
                     "Go to sleep means what?", "I said goodnight Jarvis", ""):
            with self.subTest(text=text):
                self.assertFalse(jarvis.is_sleep_command(text))

    def test_microphone_reads_different_frame_sizes_without_loss(self):
        microphone = jarvis.Microphone(self.config)
        microphone.resume()
        expected = np.arange(4096, dtype=np.int16)
        for chunk in np.split(expected, 8):
            feed(microphone, chunk)
        actual = np.concatenate([microphone.read(n) for n in (1280, 512, 1280, 1024)])
        np.testing.assert_array_equal(actual, expected)

    def test_wake_handoff_replays_preroll_and_keeps_unread_live_samples(self):
        microphone = jarvis.Microphone(self.config)
        microphone.resume()
        expected = np.arange(5120, dtype=np.int16)
        for chunk in np.split(expected, 10):
            feed(microphone, chunk)
        self.models.wake.predict.side_effect = [
            {"hey_jarvis": 0.1}, {"hey_jarvis": 0.2}, {"hey_jarvis": 0.9},
        ]
        self.app.wait_for_wake(microphone)
        actual = np.concatenate([microphone.read(512) for _ in range(10)])
        np.testing.assert_array_equal(actual, expected)
        self.models.wake.reset.assert_called_once()

    def test_pausing_discards_reply_audio_and_late_old_callbacks(self):
        microphone = jarvis.Microphone(self.config)
        microphone.resume()
        old_epoch = microphone._epoch
        feed(microphone, np.full(512, 1))
        microphone.read(100)  # Leave both a pending partial frame and queued audio.
        feed(microphone, np.full(512, 2))
        microphone.pause()
        feed(microphone, np.full(512, 3))  # Playback must be ignored.
        microphone.resume()
        microphone._queue.put_nowait((old_epoch, np.full(512, 4, dtype=np.int16)))
        feed(microphone, np.full(512, 5))
        np.testing.assert_array_equal(microphone.read(512), np.full(512, 5))

    def test_device_and_queue_overflow_raise_instead_of_using_broken_audio(self):
        for device_overflow in (True, False):
            with self.subTest(device_overflow=device_overflow):
                microphone = jarvis.Microphone(self.config)
                microphone.resume()
                count = 1 if device_overflow else microphone._queue.maxsize + 1
                for _ in range(count):
                    feed(microphone, np.zeros(512), overflow=device_overflow)
                with self.assertRaises(jarvis.AudioCaptureError):
                    microphone.read(512)

    def test_capture_timeout_is_finite(self):
        microphone = jarvis.Microphone(self.config)
        microphone.resume()
        with patch.object(jarvis.time, "monotonic", side_effect=[0.0, 6.0]):
            with self.assertRaises(jarvis.AudioCaptureError):
                microphone.read(512)

    def test_stream_cleanup_when_start_fails(self):
        stream = Mock()
        stream.start.side_effect = jarvis.sd.PortAudioError("device unavailable")
        with patch.object(jarvis.sd, "InputStream", return_value=stream):
            with self.assertRaises(jarvis.sd.PortAudioError):
                with jarvis.Microphone(self.config):
                    self.fail("Capture should not start.")
        stream.close.assert_called_once()

    def test_vad_preserves_speech_onset_and_stops_after_silence(self):
        config = replace(self.config, preroll_seconds=0.096, silence_seconds=0.064)
        app = jarvis.Jarvis(config, self.models)
        samples = np.repeat(np.array([100, 200, 300, 0, 0], dtype=np.int16), 512)
        audio = app.listen(FakeMicrophone(samples))
        np.testing.assert_array_equal(audio, samples.astype(np.float32) / 32768.0)

    def test_vad_requires_consecutive_start_frames(self):
        config = replace(self.config, preroll_seconds=0.096, silence_seconds=0.064)
        app = jarvis.Jarvis(config, self.models)
        samples = np.repeat(np.array([50, 0, 100, 200, 300, 0, 0], dtype=np.int16), 512)
        audio = app.listen(FakeMicrophone(samples))
        np.testing.assert_array_equal(audio, samples[1024:].astype(np.float32) / 32768.0)

    def test_max_recording_duration_counts_samples_including_replayed_audio(self):
        config = replace(self.config, max_recording_seconds=0.128)
        app = jarvis.Jarvis(config, self.models)
        audio = app.listen(FakeMicrophone(np.ones(4096, dtype=np.int16)))
        self.assertEqual(len(audio), 2048)

    def test_silent_input_returns_to_standby_after_inactivity(self):
        config = replace(self.config, inactivity_seconds=1.0)
        app = jarvis.Jarvis(config, self.models)
        with patch.object(jarvis.time, "monotonic", side_effect=[0.0, 0.5, 1.0]):
            self.assertIsNone(app.listen(FakeMicrophone(np.zeros(1024, dtype=np.int16))))

    def test_wake_prefix_is_removed_only_from_first_utterance(self):
        self.models.whisper.transcribe.side_effect = lambda *args, **kwargs: (
            iter([SimpleNamespace(text="Hey Jarvis, what time is it?")]), None)
        self.assertEqual(self.app.transcribe(np.zeros(512), strip_wake=True), "what time is it?")
        self.assertEqual(self.app.transcribe(np.zeros(512)), "Hey Jarvis, what time is it?")
        self.models.whisper.transcribe.return_value = None
        self.models.whisper.transcribe.side_effect = lambda *args, **kwargs: (
            iter([SimpleNamespace(text="Hey Jarvis.")]), None)
        self.assertEqual(self.app.transcribe(np.zeros(512), strip_wake=True), "")

    def test_history_retains_system_prompt_and_complete_recent_exchanges(self):
        config = replace(self.config, memory_exchanges=2)
        app = jarvis.Jarvis(config, self.models)
        client = Mock()
        client.chat.return_value = SimpleNamespace(message=SimpleNamespace(content="Answer"))
        for question in ("One", "Two", "Three"):
            app.respond(question, client)
        self.assertEqual([m["role"] for m in app.history], ["system", "user", "assistant", "user", "assistant"])
        self.assertEqual([m["content"] for m in app.history[1::2]], ["Two", "Three"])
        restored = jarvis.Jarvis(replace(config, memory_exchanges=1), self.models, history=app.history)
        self.assertEqual(restored.history[1]["content"], "Three")
        self.assertIsNot(restored.history[1], app.history[-2])
        self.assertEqual(client.chat.call_args.kwargs["think"], "medium")

    def test_failed_request_does_not_change_history(self):
        for error in (ConnectionError("offline"), httpx.ReadTimeout("timeout"),
                      jarvis.ResponseError("unavailable", status_code=503)):
            with self.subTest(error=type(error).__name__):
                client = Mock()
                client.chat.side_effect = error
                before = [dict(message) for message in self.app.history]
                with self.assertRaises(type(error)):
                    self.app.respond("Hello", client)
                self.assertEqual(self.app.history, before)

    def test_conversation_recovers_from_ollama_failure_without_speaking(self):
        microphone = Mock()
        client = Mock()
        client.chat.side_effect = httpx.ReadTimeout("timeout")
        with patch.object(self.app, "listen", side_effect=[np.zeros(512), None]), \
             patch.object(self.app, "transcribe", return_value="Hello"), \
             patch.object(self.app, "speak") as speak:
            self.app.conversation(microphone, client)
        speak.assert_not_called()
        microphone.resume.assert_called_once()
        self.assertEqual(microphone.pause.call_count, 2)

    def test_conversation_recovers_from_playback_failure(self):
        microphone = Mock()
        client = Mock()
        client.chat.return_value = SimpleNamespace(message=SimpleNamespace(content="Hello"))
        with patch.object(self.app, "listen", side_effect=[np.zeros(512), None]), \
             patch.object(self.app, "transcribe", return_value="Hi"), \
             patch.object(self.app, "speak", side_effect=jarvis.sd.PortAudioError("disconnected")), \
             patch.object(jarvis.sd, "stop") as stop:
            self.app.conversation(microphone, client)
        stop.assert_called_once()
        microphone.resume.assert_called_once()

    def test_wake_only_and_sleep_commands_are_not_sent_to_llm(self):
        microphone = Mock()
        client = Mock()
        with patch.object(self.app, "listen", side_effect=[np.zeros(512), np.zeros(512)]), \
             patch.object(self.app, "transcribe", side_effect=["", "Go to sleep."]):
            self.app.conversation(microphone, client)
        client.chat.assert_not_called()
        microphone.resume.assert_called_once()

    def test_unexpected_programming_errors_remain_visible(self):
        client = Mock()
        client.chat.side_effect = TypeError("unexpected bug")
        with patch.object(self.app, "listen", return_value=np.zeros(512)), \
             patch.object(self.app, "transcribe", return_value="Hi"):
            with self.assertRaises(TypeError):
                self.app.conversation(Mock(), client)

    def test_piper_audio_format_and_fade_are_preserved(self):
        with patch.object(jarvis.sd, "play") as play, patch.object(jarvis.sd, "wait") as wait:
            self.app.speak("Hello")
        audio = play.call_args.args[0]
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(len(audio), 1600 + 4000)
        self.assertAlmostEqual(float(audio[0]), 1000 / 32768.0)
        self.assertEqual(audio[1599], 0.0)
        np.testing.assert_array_equal(audio[1600:], np.zeros(4000))
        self.assertEqual(play.call_args.kwargs, {"samplerate": 16000, "device": 3})
        wait.assert_called_once()

    def test_empty_tts_audio_does_not_attempt_playback(self):
        self.models.voice.synthesize_wav = lambda answer, wav: None
        with patch.object(jarvis.sd, "play") as play:
            self.app.speak("Hello")
        play.assert_not_called()

    def test_run_reuses_stream_across_sessions_and_cleans_up_on_interrupt(self):
        with patch.object(jarvis.sd, "check_input_settings"), \
             patch.object(jarvis.sd, "check_output_settings"), \
             patch.object(jarvis.sd, "stop") as stop, \
             patch.object(jarvis, "Client") as client_factory, \
             patch.object(jarvis, "Microphone") as microphone_factory, \
             patch.object(self.app, "wait_for_wake", side_effect=[None, KeyboardInterrupt]), \
             patch.object(self.app, "conversation"):
            self.app.run()
        microphone_factory.assert_called_once()
        microphone_factory.return_value.__exit__.assert_called_once()
        client_factory.return_value.__exit__.assert_called_once()
        stop.assert_called_once()
        timeout = client_factory.call_args.kwargs["timeout"]
        self.assertEqual(timeout.read, 120.0)
        self.assertEqual(timeout.connect, 5.0)

    def test_run_limits_repeated_capture_failures(self):
        with patch.object(jarvis.sd, "check_input_settings"), \
             patch.object(jarvis.sd, "check_output_settings"), \
             patch.object(jarvis.sd, "stop"), \
             patch.object(jarvis, "Client"), \
             patch.object(jarvis, "Microphone") as microphone_factory, \
             patch.object(jarvis.time, "sleep") as sleep:
            microphone_factory.return_value.__enter__.side_effect = jarvis.AudioCaptureError("lost audio")
            self.app.run()
        self.assertEqual(microphone_factory.call_count, 3)
        self.assertEqual(sleep.call_count, 2)


if __name__ == "__main__":
    unittest.main()
