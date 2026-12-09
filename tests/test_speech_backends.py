import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from translatephone import models


TURBO = "OpenAI Whisper large-v3-turbo"
GERMAN = "primeline Whisper large-v3-turbo-german"
LARGE = "OpenAI Whisper large-v3"
MOON = "Moonshine Small Streaming German"
HY7 = "Tencent Hy-MT3-7B"
HY1 = "Tencent Hy-MT3-1.8B"
GEMMA = "Google TranslateGemma 4B IT"
OPUS = "Helsinki-NLP OPUS-MT tc-big-de-zle"
WHISPER_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.json", "preprocessor_config.json")
MOON_FILES = ("adapter.ort", "cross_kv.ort", "decoder_kv.ort", "encoder.ort", "frontend.model.ort",
              "frontend.weights.ort", "streaming_config.json", "tokenizer.bin")
OPUS_FILES = ("encoder_model_int8.onnx", "decoder_model_int8.onnx", "config.json", "source.spm",
              "target.spm", "vocab.json")


class SpeechBackendsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def files(self, directory, names):
        path = self.root / "models" / directory
        path.mkdir(parents=True, exist_ok=True)
        for name in names:
            (path / name).write_bytes(b"fixture")
        return path

    def model(self, **kwargs):
        model = models.Models(self.root, **kwargs)
        self.addCleanup(model.close)
        return model

    def test_defaults_and_offline_catalog_require_complete_local_weights(self):
        self.assertEqual(getattr(models, "DEFAULT_ASR_MODEL", None), TURBO)
        self.assertEqual(models.DEFAULT_TRANSLATION_MODEL, HY7)
        self.files("whisper", WHISPER_FILES)
        self.files("whisper-large-v3-turbo-german", WHISPER_FILES)
        self.files("whisper-large-v3", WHISPER_FILES)
        moon = self.files("moonshine-small-streaming-de", MOON_FILES)
        self.files("", ("Hy-MT3-7B-Q4_K_M.gguf", "Hy-MT3-1.8B-Q4_K_M.gguf",
                        "translategemma-4b-it-Q4_K_M.gguf"))
        opus = self.files("opus-mt-tc-big-de-zle", OPUS_FILES)
        self.assertEqual(models.installed_asr_models(self.root), [TURBO, GERMAN, LARGE, MOON])
        self.assertEqual(models.installed_translation_models(self.root), [HY7, HY1, GEMMA, OPUS])
        (moon / "frontend.weights.ort").unlink()
        (opus / "source.spm").unlink()
        self.assertNotIn(MOON, models.installed_asr_models(self.root))
        self.assertNotIn(OPUS, models.installed_translation_models(self.root))
        self.files("moonshine-small-streaming-de", ("frontend.weights.ort",))
        (self.root / "models/whisper/model.bin").unlink()
        self.assertEqual(models.installed_asr_models(self.root), [LARGE])
        self.files("opus-mt-tc-big-de-zle", ("source.spm",))
        (self.root / "models/Hy-MT3-1.8B-Q4_K_M.gguf").unlink()
        self.assertNotIn(OPUS, models.installed_translation_models(self.root))

    def test_german_whisper_keeps_english_microphone_and_russian_dictation(self):
        self.files("whisper", WHISPER_FILES)
        german = self.files("whisper-large-v3-turbo-german", WHISPER_FILES)
        model = self.model(asr_model=GERMAN)
        whisper = {}

        def load(path, **kwargs):
            instance = Mock()
            instance.detect_language.return_value = ("en", .95, [("en", .95), ("de", .05)])
            instance.transcribe.side_effect = lambda audio, *, language, **options: (
                [SimpleNamespace(text=Path(path).name + "-" + language)], None)
            whisper[Path(path)] = (instance, kwargs)
            return instance

        with (patch("faster_whisper.WhisperModel", side_effect=load),
              patch("ctranslate2.get_cuda_device_count", return_value=1),
              patch.object(model._mt, "warm"), patch.object(model, "translate", return_value="Добрый день.")):
            audio = np.zeros(16000, dtype=np.float32)
            self.assertEqual(model.transcribe(audio, "Собеседник"), german.name + "-de")
            self.assertEqual(model.transcribe(audio, "Я"), "whisper-en")
            self.assertEqual(model.transcribe_dictation(audio), "whisper-ru")
            self.assertEqual(whisper[self.root / "models/whisper"][1]["device"], "cpu")

    def test_gemma_uses_native_prompt_and_selected_translation_direction(self):
        model = self.model(translation_model=GEMMA)
        calls = []

        def complete(payload, **kwargs):
            calls.append(payload)
            return " Готово "

        with patch.object(model._mt, "complete", side_effect=complete):
            self.assertEqual(model.translate("um halb vier"), "Готово")
            self.assertEqual(model.translate_dictation("Когда?"), "Готово")
        self.assertIn("German (de) to Russian (ru)", calls[0]["prompt"])
        self.assertIn("3:30 Uhr", calls[0]["prompt"])
        self.assertIn("Russian (ru) to German (de)", calls[1]["prompt"])
        self.assertIn("Когда?<end_of_turn>", calls[1]["prompt"])

    def test_gemma_transport_uses_native_result_and_reports_token_cutoff(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.path, payload))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"content": "Готово", "stop_type": "limit"}).encode())

            def log_message(self, *args):
                pass

        model = self.model(translation_model=GEMMA)
        with HTTPServer(("127.0.0.1", 0), Handler) as listener, patch.object(model._mt, "warm"):
            model._mt.port = listener.server_port
            worker = threading.Thread(target=listener.serve_forever, daemon=True)
            worker.start()
            try:
                self.assertEqual(model.translate("Guten Tag."), "Готово")
                with self.assertRaises(models.SummaryCutoff):
                    model.translate_dictation("Добрый день.")
            finally:
                listener.shutdown()
                worker.join()
        self.assertEqual([route for route, payload in received], ["/completion", "/completion"])

    def test_moonshine_and_multilingual_microphone_receive_their_own_audio(self):
        model = self.model(asr_model=MOON)
        remote = Mock()
        remote.transcribe.return_value = "An die Hochschule."
        mic = Mock()
        mic.transcribe.return_value = ([SimpleNamespace(text="Мой вопрос.")], None)
        audio = np.full(1600, .25, dtype=np.float32)
        with (patch("translatephone.models.load_whisper", return_value=mic),
              patch("translatephone.models.MoonshineRecognizer", return_value=remote),
              patch("ctranslate2.get_cuda_device_count", return_value=0),
              patch.object(model._mt, "warm"), patch.object(model, "translate", return_value="Добрый день.")):
            self.assertEqual(model.transcribe(audio, "remote"), "An die Hochschule.")
            self.assertEqual(model.transcribe_dictation(audio), "Мой вопрос.")
        self.assertEqual(mic.transcribe.call_args.kwargs["language"], "ru")
        self.assertTrue(mic.transcribe.call_args.kwargs["vad_filter"])
        model.close()
        remote.close.assert_called_once_with()

    def test_opus_private_phrase_uses_local_hy_reverse_translator(self):
        model = self.model(translation_model=OPUS)
        invoked = []

        def complete(server, payload, **kwargs):
            invoked.append((server.filename, payload["messages"][0]["content"]))
            return "Wann genau?"

        with patch.object(models._TextServer, "complete", complete):
            self.assertEqual(model.translate_dictation("Когда именно?"), "Wann genau?")
        self.assertEqual(invoked[0][0], "Hy-MT3-1.8B-Q4_K_M.gguf")
        self.assertIn("Когда именно?", invoked[0][1])

    def test_cancelled_opus_gloss_releases_translation_slot_before_loading_cpu_weights(self):
        model = self.model(translation_model=OPUS)
        stopped = threading.Event()
        stopped.set()
        self.assertEqual(model._translate("Wann ist der Termin?", stop=stopped), "")

    def test_unknown_model_never_substitutes_another(self):
        for keyword in ("asr_model", "translation_model"):
            with self.subTest(keyword=keyword), self.assertRaises(ValueError):
                self.model(**{keyword: "unsupported"})
