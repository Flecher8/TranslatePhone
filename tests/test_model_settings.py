import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QPushButton, QTabWidget

from translatephone import model_picker
from translatephone.engine import Engine
from translatephone.models import DEFAULT_REPLY_MODEL, Models
from translatephone.ui import MainWindow


class DesktopModelSettingsTests(unittest.TestCase):
    def test_turn_pause_defaults_to_three_and_survives_reopening_and_reaches_active_engine(self):
        factory = lambda b: Engine(b, None)
        with patch('translatephone.ui.QSettings', return_value=self.settings):
            for expected in (3.0, 1.5):
                with patch('translatephone.ui.QStandardPaths.writableLocation', return_value=str(self.root)):
                    window = MainWindow(factory, lambda: ([], []))
                try:
                    self.assertEqual(window.turn_pause.accessibleName(), 'Пауза перед новой репликой')
                    self.assertEqual(window.turn_pause.value(), expected)
                    with patch.object(Engine, 'start'):
                        window.start_file('test.wav')
                    self.assertEqual(window.engine.turn_pause, expected)
                    window.turn_pause.setValue(1.5)
                    self.assertEqual(window.engine.turn_pause, 1.5)
                    window.bridge.ended.emit()
                finally:
                    window.close()

    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp)
        (self.root / "models").mkdir()
        for filename in ("Qwen3-4B-Q4_K_M.gguf", "Qwen3-VL-8B-Instruct-Q4_K_M.gguf", "gpt-oss-20b-MXFP4.gguf"):
            (self.root / "models" / filename).touch()
        self.path = str(self.root / "desktop.ini")
        self.settings = QSettings(self.path, QSettings.Format.IniFormat)
        self.asr = ["OpenAI Whisper large-v3-turbo", "primeline Whisper large-v3-turbo-german"]
        self.mt = ["Tencent Hy-MT3-7B", "Google TranslateGemma 4B IT"]
        for function, options in [("installed_asr_models", self.asr), ("installed_translation_models", self.mt)]:
            self.enterContext(patch.object(model_picker, function, return_value=options, create=True))

    def test_settings_tab_protects_live_speech_and_applies_idle_selection_without_restart(self):
        models = model_picker.startup_models(self.settings, root=self.root)
        self.addCleanup(models.close)
        picker = model_picker.ReplyModelPicker(models, self.settings)
        self.addCleanup(lambda: picker.models.close())
        window = MainWindow(lambda bridge: Engine(bridge, picker.models), lambda: ([], []),
                            self.root / "archive", reply_picker=picker)
        self.addCleanup(window.close)
        window.show()
        with patch.object(Engine, "start"):
            window.start_file("example.wav")
        self.addCleanup(lambda: window.bridge and window.bridge.ended.emit())
        original_call, engine = window.active, window.engine
        tabs = window.findChild(QTabWidget)
        self.assertIsNotNone(tabs, "Настройки должны открываться в отдельной вкладке")
        names = [tabs.tabText(i) for i in range(tabs.count())]
        tabs.setCurrentIndex(names.index("Настройки"))
        page = tabs.currentWidget()
        combos = {combo.accessibleName(): combo for combo in page.findChildren(QComboBox)}
        asr = combos["Распознавание немецкой речи"]
        mt = combos["Перевод с немецкого на русский"]
        self.assertEqual([asr.itemText(i) for i in range(asr.count())], self.asr)
        self.assertEqual([mt.itemText(i) for i in range(mt.count())], self.mt)
        self.assertIs(picker.combo, combos["Модель подсказок"])
        reply_names = [picker.combo.itemText(i) for i in range(picker.combo.count())]
        self.assertIn("OpenAI gpt-oss-20b", reply_names)
        self.assertEqual(picker.combo.itemData(reply_names.index("OpenAI gpt-oss-20b")), "gpt-oss-20b")
        self.assertIn("Qwen3-VL-8B-Instruct", reply_names)
        captions = [x.text() for x in page.findChildren(QLabel) if "По умолчанию" in x.text()]
        for name in (self.asr[0], self.mt[0], DEFAULT_REPLY_MODEL):
            self.assertTrue(any(name in caption for caption in captions))
        self.assertFalse(asr.isEnabled())
        self.assertFalse(mt.isEnabled())
        self.assertTrue(picker.combo.isEnabled())
        self.assertIn("завершения сеанса", " ".join(x.text() for x in page.findChildren(QLabel)))
        window.bridge.transcript.emit("1", "Собеседник", 1., "Danke.", "Спасибо.", True)
        self.assertIs(window.active, original_call)
        self.assertIs(window.engine, engine)
        self.assertEqual(models.asr_model, self.asr[0])
        self.assertEqual(models.translation_model, self.mt[0])
        self.assertEqual(window.archive.history(window.selected)[-1]["translation"], "Спасибо.")
        window.bridge.ended.emit()
        asr.setCurrentIndex(1)
        mt.setCurrentIndex(1)
        apply = next(b for b in page.findChildren(QPushButton) if b.text() == "Применить модели")
        entered, done = threading.Event(), threading.Event()

        def prepare(_models):
            self.assertTrue(models._closed)
            entered.set()
            self.assertTrue(done.wait(20))

        with patch.object(Models, "prepare", autospec=True, side_effect=prepare):
            apply.click()
            self.assertTrue(entered.wait(20))
            self.assertFalse(window.start_btn.isEnabled())
            self.assertFalse(picker.combo.isEnabled())
            self.assertFalse(apply.isEnabled())
            self.assertIsNone(self.settings.value("asrModel"))
            done.set()
            until = time.monotonic() + 20
            while window.preparing and time.monotonic() < until:
                self.app.processEvents()
                time.sleep(0.005)
        self.assertFalse(window.preparing)
        self.assertTrue(window.start_btn.isEnabled())
        self.assertEqual((picker.models.asr_model, picker.models.translation_model), (self.asr[1], self.mt[1]))
        with patch.object(Engine, "start"):
            window.start_file("following.wav")
        self.assertIs(window.engine.models, picker.models)
        window.bridge.ended.emit()
        reopened = QSettings(self.path, QSettings.Format.IniFormat)
        reopened.setValue("replyModel", "Qwen3-VL-8B-Instruct")
        next_models = model_picker.startup_models(reopened, root=self.root, reply_override="Qwen3-4B")
        self.addCleanup(next_models.close)
        self.assertEqual((next_models.asr_model, next_models.translation_model), (self.asr[1], self.mt[1]))
        self.assertEqual(next_models.reply_model, "Qwen3-4B")
        self.assertEqual(reopened.value("replyModel"), "Qwen3-VL-8B-Instruct")

    def test_failed_replacement_restores_working_models_and_preserves_preferences(self):
        old = Models(self.root)
        picker = model_picker.ReplyModelPicker(old, self.settings)
        self.addCleanup(lambda: picker.models.close())
        with patch.object(Models, "prepare", side_effect=[RuntimeError("нет памяти"), None]):
            message = picker.backend.replace(self.asr[1], self.mt[1])
        self.assertIn("нет памяти", message)
        self.assertEqual((picker.models.asr_model, picker.models.translation_model), (self.asr[0], self.mt[0]))
        self.assertFalse(picker.models._closed)
        self.assertTrue(old._closed)
        self.assertIsNone(self.settings.value("translationModel"))

    def test_startup_prefers_named_defaults_and_recovers_from_removed_weights(self):
        self.asr.reverse()
        self.mt.reverse()
        self.settings.setValue("asrModel", "removed")
        self.settings.setValue("translationModel", "removed")
        self.settings.setValue("replyModel", "gpt-oss-20b")
        models = model_picker.startup_models(self.settings, root=self.root)
        self.addCleanup(models.close)
        self.assertEqual(models.asr_model, "OpenAI Whisper large-v3-turbo")
        self.assertEqual(models.translation_model, "Tencent Hy-MT3-7B")
        self.assertEqual(models.reply_model, "gpt-oss-20b")
