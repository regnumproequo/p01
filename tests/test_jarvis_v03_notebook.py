r"""Isolated notebook tests: no model imports, devices, or top-level cell execution.

Run: .\.venv\Scripts\python.exe -B -m unittest discover -s tests
     -p test_jarvis_v03_notebook.py -v
"""

import ast
from collections import deque
import contextlib
import hashlib
import io
import itertools
import json
from pathlib import Path
from queue import Empty, Full, Queue
import re
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import wave

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "20261101_smarthome_llm_speech_v022.ipynb"
CANDIDATE = ROOT / "20261101_smarthome_llm_speech_v03.ipynb"
BASELINE_SHA256 = "fd7bbdd5e2a3e37a4b4726b99c6f2ac8153f717f1e4b8e020e844c1b8036f230"


def read_notebook(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_functions(path):
    """Extract definitions and literal constants, never execute either cell."""
    source = "".join(read_notebook(path)["cells"][1]["source"])
    tree = ast.parse(source)
    namespace = dict(np=np, io=io, wave=wave, deque=deque,
                     Empty=Empty, Full=Full, Queue=Queue, re=re)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    namespace[target.id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    exec(compile(ast.Module(body=definitions, type_ignores=[]), f"{path.name}:cell2", "exec"),
         namespace)
    # This specific assignment only compiles the notebook's command regex.
    sleep_pattern = next(node for node in tree.body if isinstance(node, ast.Assign)
                         and isinstance(node.targets[0], ast.Name)
                         and node.targets[0].id == "SLEEP_PATTERN")
    exec(compile(ast.Module(body=[sleep_pattern], type_ignores=[]), f"{path.name}:cell2", "exec"),
         namespace)
    return namespace


def environment(path=CANDIDATE, frames=(), probabilities=(), channels=1,
                empty=False, sample_width=2):
    ns = load_functions(path)
    pending = deque(frames)
    clock = itertools.count(0.0, 0.125)
    ns["time"] = SimpleNamespace(perf_counter=lambda: 0.0,
                                 monotonic=lambda: next(clock))
    pcm = np.full((32000, channels), 4000, dtype="<i2")

    def synthesize(answer, output):
        output.setnchannels(channels)
        output.setsampwidth(sample_width)
        output.setframerate(16000)
        output.writeframes(b"" if empty else pcm.tobytes())

    ns["cori"] = SimpleNamespace(synthesize_wav=Mock(side_effect=synthesize))
    stream = type("FakePlayback", (), {"active": property(lambda self: bool(pending))})()
    ns["sd"] = Mock(spec=["check_output_settings", "play", "get_stream", "wait", "stop"])
    ns["sd"].get_stream.return_value = stream
    ns["sd"].wait.return_value = None
    ns["silero"] = SimpleNamespace(reset_states=Mock())
    ns["audio_queue"] = Queue(maxsize=ns["AUDIO_QUEUE_FRAMES"])
    ns["jarvis_get_audio"] = Mock(side_effect=lambda **kwargs: pending.popleft())
    ns["jarvis_silero_probability"] = Mock(side_effect=probabilities)
    ns["jarvis_start_capture"] = Mock(wraps=ns["jarvis_start_capture"])
    ns["jarvis_stop_capture"] = Mock(wraps=ns["jarvis_stop_capture"])
    ns["jarvis_history"] = [{"role": "system", "content": "test prompt"}]
    return ns, pcm


class NotebookRefactorTests(unittest.TestCase):
    def setUp(self):
        redirect = contextlib.redirect_stdout(io.StringIO())
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def test_baseline_unchanged_and_cell_one_identical(self):
        self.assertEqual(hashlib.sha256(BASELINE.read_bytes()).hexdigest(), BASELINE_SHA256)
        baseline, candidate = read_notebook(BASELINE), read_notebook(CANDIDATE)
        self.assertEqual(len(candidate["cells"]), 2)
        self.assertEqual(candidate["cells"][0], baseline["cells"][0])
        self.assertEqual(candidate["cells"][1]["outputs"], [])
        self.assertIsNone(candidate["cells"][1]["execution_count"])
        for i, cell in enumerate(candidate["cells"], 1):
            self.assertEqual(cell["cell_type"], "code")
            compile("".join(cell["source"]), f"cell_{i}", "exec")

    def test_only_speech_section_and_cell_two_labels_changed(self):
        original = "".join(read_notebook(BASELINE)["cells"][1]["source"])
        candidate = "".join(read_notebook(CANDIDATE)["cells"][1]["source"])
        original = original.replace("JARVIS v0.2.2-beta", "JARVIS v0.3.0-beta")
        self.assertEqual(original.split("# 7. SPEAK")[0], candidate.split("# 7. SPEAK")[0])
        self.assertEqual(original.split("# 8. CONVERSATION")[1],
                         candidate.split("# 8. CONVERSATION")[1])
        self.assertEqual(candidate.count("JARVIS v0.3.0-beta"), 2)

    def test_synthesis_prepares_identical_mono_and_stereo_pcm_without_devices(self):
        for channels in (1, 2):
            with self.subTest(channels=channels):
                ns, pcm = environment(channels=channels)
                speech, rate, duration = ns["jarvis_synthesize_audio"]("Hello")
                expected = pcm.astype(np.float32) / 32768.0
                expected[-480:] *= np.linspace(1, 0, 480, dtype=np.float32)[:, None]
                expected = np.concatenate((expected, np.zeros((4000, channels), np.float32)))
                np.testing.assert_array_equal(speech, expected)
                self.assertEqual((rate, duration), (16000, 2.0))
                self.assertEqual(speech.dtype, np.float32)
                self.assertEqual(ns["sd"].mock_calls, [])
                ns["silero"].reset_states.assert_not_called()
                ns["jarvis_start_capture"].assert_not_called()

    def test_playback_never_calls_piper(self):
        ns, _ = environment()
        result = ns["jarvis_play_audio"](np.zeros((32000, 1), np.float32), 16000, 2.0)
        ns["cori"].synthesize_wav.assert_not_called()
        self.assertFalse(result["interrupted"])
        self.assertEqual(result["played_seconds"], 2.0)

    def test_playback_and_barge_in_match_baseline(self):
        loud = np.full(512, 0.1, np.float32)
        quiet = np.full(512, 0.001, np.float32)
        cases = [
            ("completed mono", {}, False),
            ("completed stereo", {"channels": 2}, False),
            ("empty", {"empty": True}, False),
            ("guard and barge in", {"frames": [loud] * 6,
                                    "probabilities": [0.9] * 4}, True),
            ("consecutive reset", {"frames": [loud] * 8,
                                   "probabilities": [0.9, 0.9, 0.1, 0.9, 0.9, 0.9]}, False),
            ("low RMS", {"frames": [quiet] * 7, "probabilities": [0.9] * 5}, False),
            ("temporarily missing frame", {"frames": [None, loud, loud],
                                           "probabilities": []}, False),
        ]
        for name, kwargs, interrupted in cases:
            with self.subTest(name=name):
                before, _ = environment(BASELINE, **kwargs)
                after, _ = environment(CANDIDATE, **kwargs)
                expected = before["jarvis_speak"]("Hello")
                actual = after["jarvis_speak"]("Hello")
                self.assertEqual(actual["interrupted"], interrupted)
                for key in expected:
                    if isinstance(expected[key], np.ndarray):
                        np.testing.assert_array_equal(actual[key], expected[key])
                    else:
                        self.assertEqual(actual[key], expected[key])
                self.assertEqual(after["capture_enabled"], before["capture_enabled"])
                self.assertEqual(after["capture_enabled"], interrupted)
                self.assertEqual(after["audio_stats"], before["audio_stats"])
                for method in ("check_output_settings", "get_stream", "wait", "stop"):
                    self.assertEqual(getattr(after["sd"], method).call_args_list,
                                     getattr(before["sd"], method).call_args_list)
                for method in ("jarvis_start_capture", "jarvis_stop_capture",
                               "jarvis_get_audio"):
                    self.assertEqual(after[method].call_args_list, before[method].call_args_list)
                self.assertEqual(after["silero"].reset_states.call_count,
                                 before["silero"].reset_states.call_count)
                if not kwargs.get("empty"):
                    np.testing.assert_array_equal(after["sd"].play.call_args.args[0],
                                                  before["sd"].play.call_args.args[0])
                    self.assertEqual(after["sd"].play.call_args.kwargs,
                                     before["sd"].play.call_args.kwargs)
                else:
                    self.assertEqual(after["sd"].mock_calls, [])

    def test_failures_preserve_baseline_cleanup(self):
        for stage in ("synthesis", "synthesis before header", "format", "output settings",
                      "play", "monitor", "interrupt"):
            with self.subTest(stage=stage):
                environments = []
                for path in (BASELINE, CANDIDATE):
                    ns, _ = environment(path, sample_width=1 if stage == "format" else 2,
                                        frames=[np.zeros(512)])
                    error_type = KeyboardInterrupt if stage == "interrupt" else RuntimeError
                    error = error_type("mock failure")
                    if stage == "synthesis":
                        def fail_after_header(answer, output, failure=error):
                            output.setnchannels(1)
                            output.setsampwidth(2)
                            output.setframerate(16000)
                            raise failure
                        ns["cori"].synthesize_wav.side_effect = fail_after_header
                    elif stage == "synthesis before header":
                        ns["cori"].synthesize_wav.side_effect = error
                    elif stage == "output settings":
                        ns["sd"].check_output_settings.side_effect = error
                    elif stage == "play":
                        ns["sd"].play.side_effect = error
                    elif stage in ("monitor", "interrupt"):
                        ns["jarvis_get_audio"].side_effect = error
                    expected_error = (wave.Error if stage == "synthesis before header" else
                                      ValueError if stage == "format" else error_type)
                    with self.assertRaises(expected_error):
                        ns["jarvis_speak"]("Hello")
                    environments.append(ns)
                before, after = environments
                self.assertFalse(after["capture_enabled"])
                self.assertEqual(after["sd"].stop.call_count, before["sd"].stop.call_count)
                self.assertEqual(after["jarvis_stop_capture"].call_count,
                                 before["jarvis_stop_capture"].call_count)

    def test_memory_distinguishes_completed_interrupted_and_empty(self):
        for interrupted, duration in ((False, 2.0), (True, 2.0), (False, 0.0)):
            with self.subTest(interrupted=interrupted, duration=duration):
                ns, _ = environment()
                status = dict(interrupted=interrupted, played_seconds=0.5,
                              total_seconds=duration, interruption_audio=None)
                for i in range(7):
                    ns["jarvis_remember_exchange"](f"Question {i}", "Full draft", status)
                history = ns["jarvis_history"]
                self.assertEqual(len(history), 13)
                self.assertEqual(history[0]["role"], "system")
                self.assertEqual(history[1]["content"], "Question 1")
                memory = history[-1]["content"]
                if interrupted:
                    self.assertIn("NOT fully spoken", memory)
                elif duration == 0:
                    self.assertIn("reply was not spoken", memory)
                else:
                    self.assertEqual(memory, "Full draft")

    def test_conversation_hands_interruption_to_listener_then_sleeps(self):
        ns, _ = environment()
        interruption = np.ones(512, np.float32)
        wake_tail = np.zeros(128, np.float32)
        status = dict(interrupted=True, interruption_audio=interruption,
                      played_seconds=0.5, total_seconds=2.0)
        ns["jarvis_listen"] = Mock(side_effect=[np.zeros(512), np.ones(512)])
        ns["jarvis_transcribe"] = Mock(side_effect=["Hello", "Go to sleep."])
        ns["jarvis_respond"] = Mock(return_value="Full draft")
        ns["jarvis_speak"] = Mock(return_value=status)
        ns["jarvis_conversation"](wake_tail)
        self.assertIs(ns["jarvis_listen"].call_args_list[0].kwargs["initial_audio"], wake_tail)
        self.assertIs(ns["jarvis_listen"].call_args_list[1].args[0], interruption)
        self.assertTrue(ns["jarvis_listen"].call_args_list[1].kwargs["speech_already_started"])
        ns["jarvis_respond"].assert_called_once_with("Hello")
        self.assertIn("NOT fully spoken", ns["jarvis_history"][-1]["content"])

    def test_ollama_remains_nonstreaming_medium_and_resident(self):
        ns, _ = environment()
        ns["chat"] = Mock(return_value=SimpleNamespace(message=SimpleNamespace(content="Hello")))
        self.assertEqual(ns["jarvis_respond"]("Hi"), "Hello")
        kwargs = ns["chat"].call_args.kwargs
        self.assertEqual(kwargs["model"], "gpt-oss:20b")
        self.assertEqual(kwargs["think"], "medium")
        self.assertEqual(kwargs["keep_alive"], -1)
        self.assertFalse(kwargs.get("stream", False))
        self.assertEqual(len(ns["jarvis_history"]), 1)


if __name__ == "__main__":
    unittest.main()
