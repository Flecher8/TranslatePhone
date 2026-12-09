"""Installed local speech and translation weights and their non-llama.cpp runtimes."""

import json
import multiprocessing
import os
import threading
import time
from multiprocessing.connection import wait
from pathlib import Path

import numpy as np

from .dialogue_context import SummaryCutoff


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASR_MODEL = "OpenAI Whisper large-v3-turbo"
GERMAN_WHISPER = "primeline Whisper large-v3-turbo-german"
LARGE_WHISPER = "OpenAI Whisper large-v3"
MOONSHINE = "Moonshine Small Streaming German"
DEFAULT_TRANSLATION_MODEL = "Tencent Hy-MT3-7B"
HY_SMALL = "Tencent Hy-MT3-1.8B"
GEMMA = "Google TranslateGemma 4B IT"
OPUS = "Helsinki-NLP OPUS-MT tc-big-de-zle"

ASR_FOLDERS = {
    DEFAULT_ASR_MODEL: "whisper", GERMAN_WHISPER: "whisper-large-v3-turbo-german",
    LARGE_WHISPER: "whisper-large-v3", MOONSHINE: "moonshine-small-streaming-de",
}
TRANSLATION_PATHS = {
    DEFAULT_TRANSLATION_MODEL: "Hy-MT3-7B-Q4_K_M.gguf", HY_SMALL: "Hy-MT3-1.8B-Q4_K_M.gguf",
    GEMMA: "translategemma-4b-it-Q4_K_M.gguf", OPUS: "opus-mt-tc-big-de-zle",
}
WHISPER_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.json", "preprocessor_config.json")
MOONSHINE_FILES = ("adapter.ort", "cross_kv.ort", "decoder_kv.ort", "encoder.ort", "frontend.model.ort",
                   "frontend.weights.ort", "streaming_config.json", "tokenizer.bin")
OPUS_FILES = ("encoder_model_int8.onnx", "decoder_model_int8.onnx", "config.json", "source.spm",
              "target.spm", "vocab.json")


def installed_asr_models(root=ROOT):
    folder = Path(root) / "models"
    installed = []
    for name, path in ASR_FOLDERS.items():
        if name in (GERMAN_WHISPER, MOONSHINE) and DEFAULT_ASR_MODEL not in installed:
            continue
        files = MOONSHINE_FILES if name == MOONSHINE else WHISPER_FILES
        if all((folder / path / file).is_file() for file in files):
            installed.append(name)
    return installed


def installed_translation_models(root=ROOT):
    folder = Path(root) / "models"
    installed = [name for name, path in TRANSLATION_PATHS.items() if name != OPUS and (folder / path).is_file()]
    if HY_SMALL in installed and all((folder / TRANSLATION_PATHS[OPUS] / file).is_file() for file in OPUS_FILES):
        installed.append(OPUS)
    return installed


def load_whisper(folder, *, gpu):
    from faster_whisper import WhisperModel

    for file in WHISPER_FILES:
        if not (folder / file).is_file():
            raise FileNotFoundError(f"Отсутствует {folder.name}/{file}. Запустите подготовку локальных моделей.")
    recognizer = WhisperModel(str(folder), device="cuda" if gpu else "cpu",
                             compute_type="float16" if gpu else "int8", local_files_only=True, cpu_threads=6)
    # Complete the first encoder pass before accepting live input.
    segments, _ = recognizer.transcribe(np.zeros(16000, dtype=np.float32), language="de", beam_size=1,
                                       without_timestamps=True, condition_on_previous_text=False, temperature=0.0)
    list(segments)
    return recognizer


def _moonshine_worker(folder, channel):
    # The native Windows model loader needs an ASCII path. Change only this child's cwd.
    try:
        os.chdir(folder)
        from moonshine_voice import ModelArch, Transcriber

        with Transcriber(".", ModelArch.SMALL_STREAMING) as recognizer:
            channel.send((True, ""))
            while (audio := channel.recv()) is not None:
                result = recognizer.transcribe_without_streaming(audio.tolist(), 16000)
                text = " ".join(line.text.strip() for line in result.lines if line.text.strip())
                channel.send((True, text))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        channel.send((False, str(exc)))
    finally:
        channel.close()


class MoonshineRecognizer:
    def __init__(self, folder, *, closing=None):
        ctx = multiprocessing.get_context("spawn")
        self.channel, child_channel = ctx.Pipe()
        self.process = ctx.Process(target=_moonshine_worker, args=(folder.resolve(), child_channel), daemon=True)
        try:
            self.process.start()
            child_channel.close()
            # Loading native DLLs and weights from a busy HDD can take several minutes.
            self._receive(300, closing=closing)
        except BaseException:
            child_channel.close()
            self.close()
            raise

    def _receive(self, timeout, *, closing=None):
        deadline = time.monotonic() + timeout
        while True:
            if closing is not None and closing():
                raise RuntimeError("Локальные модели закрыты.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise TimeoutError(f"Истекло время ожидания {MOONSHINE}.")
            ready = wait([self.channel, self.process.sentinel], min(remaining, 0.25) if closing else remaining)
            if ready:
                break
        if self.channel not in ready:
            raise RuntimeError(f"Процесс {MOONSHINE} неожиданно завершился.")
        try:
            success, result = self.channel.recv()
        except EOFError as exc:
            raise RuntimeError(f"Процесс {MOONSHINE} неожиданно завершился.") from exc
        if not success:
            raise RuntimeError(f"Ошибка распознавания {MOONSHINE}: {result}")
        return result

    def transcribe(self, audio):
        self.channel.send(audio)
        return self._receive(60)

    def close(self):
        # The pipe carries audio only in process memory. Closing it also wakes a waiting worker.
        self.channel.close()
        if self.process.pid is not None:
            self.process.join(1)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join()


def gemma_payload(text, *, reverse=False):
    source, source_code, target, target_code = (("Russian", "ru", "German", "de") if reverse
                                                else ("German", "de", "Russian", "ru"))
    prompt = (f"<start_of_turn>user\nYou are a professional {source} ({source_code}) to {target} ({target_code}) "
              f"translator. Your goal is to accurately convey the meaning and nuances of the original {source} text "
              f"while adhering to {target} grammar, vocabulary, and cultural sensitivities. Produce only the {target} "
              f"translation, without any additional explanations or commentary. Please translate the following "
              f"{source} text into {target}:\n\n{text}<end_of_turn>\n<start_of_turn>model\n")
    return {"prompt": prompt, "n_predict": 384, "temperature": 0, "cache_prompt": True, "stop": ["<end_of_turn>"]}


class OpusTranslator:
    """German to Russian Marian encoder/decoder with greedy autoregressive decoding on CPU."""

    def __init__(self, folder):
        self.folder = folder
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._sessions = None

    def warm(self):
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError(f"Локальная модель {OPUS} остановлена.")
            if self._sessions is not None:
                return self._sessions
            import onnxruntime as ort
            import sentencepiece as sp

            options = ort.SessionOptions()
            options.intra_op_num_threads = 6
            options.inter_op_num_threads = 1
            sessions = [ort.InferenceSession(str(self.folder / file), options, providers=["CPUExecutionProvider"])
                        for file in ("encoder_model_int8.onnx", "decoder_model_int8.onnx")]
            self.source, self.target = [sp.SentencePieceProcessor(model_proto=(self.folder / file).read_bytes())
                                        for file in ("source.spm", "target.spm")]
            self.vocab = json.loads((self.folder / "vocab.json").read_text(encoding="utf-8"))
            self.ids = {index: piece for piece, index in self.vocab.items()}
            self.config = json.loads((self.folder / "config.json").read_text(encoding="utf-8"))
            self._sessions = sessions
            return sessions

    def translate(self, text, stop=None):
        if stop is not None and stop.is_set():
            return ""
        encoder, decoder = self.warm()
        pieces = [">>rus<<", *self.source.encode(text, out_type=str), "</s>"]
        if len(pieces) > self.config["max_position_embeddings"]:
            raise ValueError(f"Фрагмент превышает длину входа {OPUS}.")
        ids = np.array([[self.vocab.get(piece, self.vocab["<unk>"]) for piece in pieces]], np.int64)
        mask = np.ones_like(ids)
        enc = encoder.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        output = [self.config["decoder_start_token_id"]]
        logits_name = decoder.get_outputs()[0].name
        for _ in range(min(self.config["max_length"], len(pieces) * 3 + 32)):
            if self._closed.is_set() or (stop is not None and stop.is_set()):
                return ""
            feed = {"input_ids": np.array([output], np.int64), "encoder_attention_mask": mask,
                    "encoder_hidden_states": enc}
            logits = decoder.run([logits_name], feed)[0][0, -1]
            logits[self.config["pad_token_id"]] = -np.inf
            token = int(np.argmax(logits))
            if token == self.config["eos_token_id"]:
                return self.target.decode([self.ids[n] for n in output[1:]]).strip()
            output.append(token)
        raise SummaryCutoff(f"{OPUS} исчерпал лимит длины перевода.")

    def close(self):
        self._closed.set()
        with self._lock:
            self._sessions = None
