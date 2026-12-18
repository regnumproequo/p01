"""Local Jarvis voice assistant; importing this module does not start any devices.

The notebook configures and loads models in Step 1, then runs Jarvis in Step 2.
Model inference stays sequential. The microphone callback only buffers audio.
"""

import ctypes
import io
import math
import os
import re
import sys
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Any

import httpx
import numpy as np
import sounddevice as sd
from ollama import Client, ResponseError


@dataclass(frozen=True)
class JarvisConfig:
    microphone: int | str = 1          # Logitech C920
    speakers: int | str = 3            # Sony WH-1000XM5; 5 = Gigabyte M28U
    rate: int = 16000
    wake_word: str = "hey_jarvis"
    wake_chunk: int = 1280             # 80 ms
    wake_threshold: float = 0.50
    speech_chunk: int = 512            # Silero ONNX expects 512 samples at 16 kHz
    start_threshold: float = 0.60
    end_threshold: float = 0.35
    start_frames: int = 3
    preroll_seconds: float = 1.0
    silence_seconds: float = 0.8
    inactivity_seconds: float = 15.0
    max_recording_seconds: float = 30.0
    model: str = "gpt-oss:20b"
    reasoning: str = "medium"
    memory_exchanges: int = 6
    ollama_host: str = "http://127.0.0.1:11434"
    llm_timeout_seconds: float = 120.0  # Allows time for a cold model load
    keep_alive: str = "10m"
    whisper_model: str = "base"
    voice_path: Path = Path("voices/en_GB-cori-high.onnx")
    cuda_dir: Path = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin")

    def __post_init__(self):
        if self.rate != 16000 or self.speech_chunk != 512:
            raise ValueError("This pipeline requires 16000 Hz and 512-sample Silero frames.")
        if self.wake_chunk <= 0 or self.wake_chunk % 1280:
            raise ValueError("wake_chunk must be a positive multiple of 1280.")
        if not 0 <= self.end_threshold < self.start_threshold <= 1:
            raise ValueError("Require 0 <= end_threshold < start_threshold <= 1.")
        if not 0 < self.wake_threshold <= 1:
            raise ValueError("wake_threshold must be in (0, 1].")
        if self.start_frames < 1 or self.memory_exchanges < 1:
            raise ValueError("start_frames and memory_exchanges must be positive.")
        for name in ("preroll_seconds", "silence_seconds", "inactivity_seconds",
                     "max_recording_seconds", "llm_timeout_seconds"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive, finite duration.")
        if self.reasoning not in {"low", "medium", "high"}:
            raise ValueError("reasoning must be 'low', 'medium', or 'high'.")


@dataclass
class JarvisModels:
    wake: Any
    vad: Any
    whisper: Any
    voice: Any
    # Keep Windows DLL handles alive for as long as the models are alive.
    cuda_handles: list = field(default_factory=list, repr=False)
    cuda_preloads: list = field(default_factory=list, repr=False)


def load_models(config):
    """Return a complete model bundle, or raise without publishing partial state."""
    voice_path = Path(config.voice_path)
    for path in (voice_path, Path(str(voice_path) + ".json")):
        if not path.is_file():
            raise FileNotFoundError(f"Voice file missing: {path}. Run from the p01 folder.")

    cuda_base = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    cublas_dir = cuda_base / "cublas" / "bin"
    cuda_paths = [cublas_dir, cuda_base / "cudnn" / "bin", Path(config.cuda_dir)]
    for path in cuda_paths:
        if not path.is_dir():
            raise FileNotFoundError(f"Required CUDA directory missing: {path}")

    # Rerunning Step 1 must not keep adding the same directories to PATH.
    path_entries = [str(path) for path in cuda_paths] + os.environ.get("PATH", "").split(os.pathsep)
    unique_paths = {}
    for entry in path_entries:
        unique_paths.setdefault(os.path.normcase(os.path.normpath(entry)), entry)
    os.environ["PATH"] = os.pathsep.join(unique_paths.values())

    handles = []
    try:
        for path in cuda_paths:
            handles.append(os.add_dll_directory(str(path)))
        preloads = [ctypes.WinDLL(str(cublas_dir / name))
                    for name in ("cublasLt64_12.dll", "cublas64_12.dll")]
        print("CUDA libraries registered.")

        # Import GPU-dependent libraries only after registering the Windows DLLs.
        from openwakeword.model import Model
        from openwakeword.utils import download_models
        from silero_vad import load_silero_vad
        from faster_whisper import WhisperModel
        from piper import PiperVoice

        download_models(model_names=[config.wake_word])
        wake = Model(wakeword_models=[config.wake_word], inference_framework="onnx")
        print("Wake-word model ready (CPU).")
        vad = load_silero_vad(onnx=True)
        print("Silero ready (CPU).")
        whisper = WhisperModel(config.whisper_model, device="cuda", compute_type="float16")
        print(f"Whisper {config.whisper_model} ready (GPU).")
        voice = PiperVoice.load(str(voice_path))
        print(f"Piper ready (CPU): {voice_path.stem}")
        return JarvisModels(wake, vad, whisper, voice, handles, preloads)
    except BaseException:
        # Cleanup also applies if initialization is interrupted in Jupyter.
        for handle in handles:
            handle.close()
        raise


SYSTEM_PROMPT = """
You are Jarvis, a friendly local voice assistant on a Windows PC.
Your Python application detects the wake phrase "Hey Jarvis" using
openWakeWord, detects speech boundaries with Silero, transcribes
speech with Whisper, generates replies with GPT-OSS, and speaks them
using Piper Cori High (British English).

You receive text transcriptions, not live microphone audio.
Always respond in natural, conversational English.
Usually answer in one to three sentences unless more detail is requested.
Do not output Markdown, bullet lists, emojis, or stage directions.
Keep responses suitable for speaking aloud. Use conversation context.
The Python application controls wake and sleep modes. Do not claim
that you have changed an operating mode unless the application does so.
""".strip()

SLEEP_PATTERN = re.compile(
    r"(?:(?:hey )?jarvis )?(?:please )?"
    r"(?:go (?:back )?to sleep|stop listening|good ?night)"
    r"(?: jarvis)?(?: please)?"
)
WAKE_PREFIX = re.compile(r"^(?:hey[\s,]+jarvis|jarvis)\b[\s,.!?:;\-]*", re.IGNORECASE)


def is_sleep_command(text):
    # Whole-command matching rejects negations and commands quoted in a sentence.
    normalized = re.sub(r"[,.!?:;]+", " ", text.casefold())
    normalized = " ".join(normalized.split())
    return SLEEP_PATTERN.fullmatch(normalized) is not None


class AudioCaptureError(RuntimeError):
    """Input stopped arriving or audio was lost; restart capture from standby."""


class Microphone:
    """One stream, with a bounded queue and lossless 1280/512-sample reads.

    Capture is ignored during model responses and speaker playback. Epoch tags
    also reject a callback that finishes after capture was paused or resumed.
    """

    def __init__(self, config):
        self.config = config
        self._queue = Queue(maxsize=math.ceil(5 * config.rate / config.speech_chunk))
        self._pending = np.empty(0, dtype=np.int16)
        self._epoch = None
        self._overflow_epoch = None
        self._stream = None

    def _callback(self, indata, frames, time_info, status):
        epoch = self._epoch
        if epoch is None:
            return
        if status.input_overflow:
            self._overflow_epoch = epoch
        try:
            self._queue.put_nowait((epoch, indata[:, 0].copy()))
        except Full:
            self._overflow_epoch = epoch

    def _clear(self):
        self._pending = np.empty(0, dtype=np.int16)
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                return

    def pause(self):
        self._epoch = None
        self._clear()

    def resume(self):
        self._epoch = None
        self._clear()
        self._overflow_epoch = None
        self._epoch = object()

    def prepend(self, samples):
        """Replay wake pre-roll before any unread live audio, without losing either."""
        self._pending = np.concatenate((samples, self._pending))

    def read(self, count):
        if self._epoch is None:
            raise RuntimeError("Resume microphone capture before reading.")
        deadline = time.monotonic() + 5.0
        while len(self._pending) < count:
            if self._overflow_epoch is self._epoch:
                raise AudioCaptureError("Microphone audio overflowed.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AudioCaptureError("No microphone audio received for five seconds.")
            try:
                epoch, samples = self._queue.get(timeout=min(remaining, 0.1))
            except Empty:
                continue  # Short waits keep Jupyter interruption responsive on Windows.
            if epoch is self._epoch:
                self._pending = np.concatenate((self._pending, samples))
        if self._overflow_epoch is self._epoch:
            raise AudioCaptureError("Microphone audio overflowed.")
        result, self._pending = self._pending[:count], self._pending[count:]
        return result

    def __enter__(self):
        self._stream = sd.InputStream(
            samplerate=self.config.rate, channels=1, dtype="int16",
            device=self.config.microphone, blocksize=self.config.speech_chunk,
            callback=self._callback,
        )
        self.resume()
        try:
            self._stream.start()
        except BaseException:
            self.pause()
            self._stream.close()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.pause()
        try:
            self._stream.stop()
        finally:
            self._stream.close()


class Jarvis:
    def __init__(self, config, models, history=None):
        self.config = config
        self.models = models
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            # Keep complete exchanges when rerunning Step 2 with a smaller limit.
            messages = history[1:]
            if len(messages) % 2 or any(
                message.get("role") != ("user" if i % 2 == 0 else "assistant")
                or not isinstance(message.get("content"), str)
                for i, message in enumerate(messages)
            ):
                raise ValueError("History must contain complete user/assistant exchanges.")
            self.history.extend(dict(message) for message in messages[-2 * config.memory_exchanges:])

    def wait_for_wake(self, microphone):
        cfg = self.config
        self.models.wake.reset()
        preroll = deque(maxlen=max(1, math.ceil(cfg.preroll_seconds * cfg.rate / cfg.wake_chunk)))
        print("\nSleeping... Say 'Hey Jarvis'.")
        while True:
            frame = microphone.read(cfg.wake_chunk)
            preroll.append(frame)
            score = float(self.models.wake.predict(frame).get(cfg.wake_word, 0.0))
            if score >= cfg.wake_threshold:
                # The callback keeps capturing during this handoff.
                microphone.prepend(np.concatenate(preroll)[-int(cfg.preroll_seconds * cfg.rate):])
                print(f"Hey Jarvis detected ({score:.3f}). Awake!")
                return

    def listen(self, microphone):
        import torch

        cfg = self.config
        self.models.vad.reset_states()
        preroll = deque(maxlen=max(cfg.start_frames, math.ceil(cfg.preroll_seconds * cfg.rate / cfg.speech_chunk)))
        recorded = []
        speech_started = False
        start_count = silence_count = 0
        waiting_since = time.monotonic()
        max_samples = int(cfg.max_recording_seconds * cfg.rate)
        print("\nListening...")
        while True:
            samples = microphone.read(cfg.speech_chunk).astype(np.float32) / 32768.0
            with torch.no_grad():
                probability = float(self.models.vad(torch.from_numpy(samples), cfg.rate).item())
            if not speech_started:
                preroll.append(samples)
                start_count = start_count + 1 if probability >= cfg.start_threshold else 0
                if start_count >= cfg.start_frames:
                    speech_started = True
                    recorded.extend(preroll)
                    print("Speech detected.")
                elif time.monotonic() - waiting_since >= cfg.inactivity_seconds:
                    return None
            else:
                recorded.append(samples)
                silence_count = silence_count + 1 if probability < cfg.end_threshold else 0
                if silence_count * cfg.speech_chunk / cfg.rate >= cfg.silence_seconds:
                    print("End of speech detected.")
                    break
            if speech_started and len(recorded) * cfg.speech_chunk >= max_samples:
                print("Maximum recording duration reached.")
                break
        return np.concatenate(recorded)[:max_samples]

    def transcribe(self, audio, strip_wake=False):
        started = time.perf_counter()
        segments, _ = self.models.whisper.transcribe(
            audio, beam_size=5, language="en", condition_on_previous_text=False,
        )
        question = " ".join(segment.text.strip() for segment in segments).strip()
        if strip_wake:
            question = WAKE_PREFIX.sub("", question).strip()
        print(f"You: {question}")
        print(f"Whisper {self.config.whisper_model}: {time.perf_counter() - started:.2f}s")
        return question

    def respond(self, question, client):
        started = time.perf_counter()
        response = client.chat(
            model=self.config.model, think=self.config.reasoning,
            keep_alive=self.config.keep_alive,
            messages=self.history + [{"role": "user", "content": question}],
        )
        answer = (response.message.content or "").strip()
        if not answer:
            answer = "Sorry, I couldn't generate a response."
        # Failed requests never add an unmatched user message to history.
        self.history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ])
        self.history = self.history[:1] + self.history[1:][-2 * self.config.memory_exchanges:]
        print(f"\nGPT-OSS: {answer}")
        print(f"LLM: {time.perf_counter() - started:.2f}s")
        return answer

    def speak(self, answer):
        started = time.perf_counter()
        with io.BytesIO() as buffer:
            with wave.open(buffer, "wb") as wav:
                # A valid empty WAV also lets us handle a voice producing no chunks.
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(self.models.voice.config.sample_rate)
                self.models.voice.synthesize_wav(answer, wav)
            buffer.seek(0)
            with wave.open(buffer, "rb") as wav:
                sample_rate = wav.getframerate()
                speech = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
                speech = speech.astype(np.float32) / 32768.0
        if not len(speech):
            print("Piper generated no audio.")
            return
        fade = min(int(0.03 * sample_rate), len(speech))
        if fade:
            speech[-fade:] *= np.linspace(1.0, 0.0, fade)
        speech = np.concatenate((speech, np.zeros(int(0.25 * sample_rate), dtype=np.float32)))
        print(f"Piper: {time.perf_counter() - started:.2f}s. Speaking...")
        sd.play(speech, samplerate=sample_rate, device=self.config.speakers)
        sd.wait()

    def conversation(self, microphone, client):
        print("\nConversation mode. Say 'Go to sleep' when finished.")
        first_utterance = True
        while True:
            audio = self.listen(microphone)
            microphone.pause()
            if audio is None:
                print("Inactivity detected. Returning to standby.")
                return
            question = self.transcribe(audio, strip_wake=first_utterance)
            first_utterance = False
            if not question:
                print("No request detected.")
            elif is_sleep_command(question):
                print("Sleep command recognized.")
                return
            else:
                try:
                    answer = self.respond(question, client)
                except (ConnectionError, httpx.RequestError, ResponseError) as exc:
                    print(f"Ollama request failed: {exc}. You can try again or say 'Go to sleep'.")
                else:
                    try:
                        self.speak(answer)
                    except sd.PortAudioError as exc:
                        sd.stop()
                        print(f"Playback failed: {exc}. The reply is printed above.")
            microphone.resume()

    def run(self):
        cfg = self.config
        print("\nJARVIS v0.2.0")
        print(f"Wake word: {cfg.wake_word.replace('_', ' ')}")
        print(f"Voice: {Path(cfg.voice_path).stem}")
        print(f"Model: {cfg.model} | Reasoning: {cfg.reasoning}")
        print(f"Conversation memory: Last {cfg.memory_exchanges} exchanges")
        print("Language: English | Interrupt this Jupyter cell to shut down.")
        try:
            # Check device support before entering an endless listening loop.
            sd.check_input_settings(device=cfg.microphone, channels=1, dtype="int16", samplerate=cfg.rate)
            sd.check_output_settings(device=cfg.speakers, channels=1, dtype="float32",
                                     samplerate=self.models.voice.config.sample_rate)
            timeout = httpx.Timeout(cfg.llm_timeout_seconds, connect=5.0)
            with Client(host=cfg.ollama_host, timeout=timeout) as client:
                failures = 0
                while True:
                    try:
                        with Microphone(cfg) as microphone:
                            while True:
                                self.wait_for_wake(microphone)
                                self.conversation(microphone, client)
                                failures = 0
                                microphone.resume()
                    except (AudioCaptureError, sd.PortAudioError) as exc:
                        failures += 1
                        if failures >= 3:
                            print(f"Audio failed three times: {exc}. Check devices and rerun Step 2.")
                            return
                        print(f"Audio interrupted: {exc}. Restarting capture ({failures}/3).")
                        time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nJarvis shutting down.")
        finally:
            sd.stop()
            print("Audio stopped.")
