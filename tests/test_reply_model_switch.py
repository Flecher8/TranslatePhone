import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import ANY, Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from translatephone.audio import REMOTE
from translatephone.engine import Engine, ReplyChoices, Revision, Utterance
from translatephone.model_picker import ReplyModelPicker, initial_reply_model
from translatephone.models import Models, REPLY_MODELS, _TextServer, installed_reply_models
from translatephone.ui import MainWindow


class ModelSwitchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "models").mkdir()
        self.first, self.second, self.third = "Qwen3-4B", "Qwen3.5-4B", "Qwen3.5-9B"
        for name in (self.first, self.second):
            (self.root / "models" / f"{name}-Q4_K_M.gguf").touch()
        self.models = Models(self.root)
        self.addCleanup(self.models.close)

    def test_saved_preference_missing_weight_and_cli_override(self):
        (self.root / "models" / f"{self.third}-Q4_K_M.gguf.part").touch()
        installed = installed_reply_models(self.root)
        self.assertEqual(installed, [self.first, self.second])
        self.assertEqual(initial_reply_model(installed, self.second), self.second)
        self.assertEqual(initial_reply_model(installed, self.third), self.first)
        self.assertEqual(initial_reply_model(installed, self.second, self.first), self.first)
        with self.assertRaisesRegex(ValueError, self.third):
            initial_reply_model(installed, self.first, self.third)

    def test_switch_cancels_old_request_and_keeps_live_translation_available_during_warmup(self):
        generating, loading, release = (threading.Event() for _ in range(3))
        model = self.models
        old_replies, mt = model._replies, model._mt
        recognizer = model._whisper = object()

        def generate(_context, _history, _de, _ru, stop, server, _memory, _on_update):
            self.assertIs(server, old_replies)
            generating.set()
            self.assertTrue(stop.wait(3))
            return [("Obsolete", "Устарело")]

        def warm(server):
            self.assertTrue(old_replies._closed)
            self.assertEqual(server.name, self.second)
            loading.set()
            self.assertTrue(release.wait(3))

        with (patch.object(model, "_generate_suggestions", side_effect=generate),
              patch.object(_TextServer, "warm", warm),
              patch.object(mt, "complete", return_value="Новый перевод"), ThreadPoolExecutor(2) as pool):
            result = pool.submit(model.suggest, "", [], "Frage?", "")
            self.assertTrue(generating.wait(1))
            switch = pool.submit(model.switch_reply_model, self.second)
            self.assertTrue(loading.wait(1))
            self.assertEqual(result.result(1), [])
            self.assertEqual(model.suggest("", [], "Noch einmal?", ""), [])
            self.assertEqual(model.translate("Neue Sprache"), "Новый перевод")
            release.set()
            switch.result(2)
        self.assertEqual(model.reply_model, self.second)
        self.assertIs(model._mt, mt)
        self.assertIs(model._whisper, recognizer)

    def test_failed_load_restores_a_restartable_previous_model(self):
        before = self.models._replies
        with patch.object(_TextServer, "warm", side_effect=RuntimeError("out of memory")):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                self.models.switch_reply_model(self.second)
        self.assertTrue(before._closed)
        self.assertEqual(self.models.reply_model, self.first)
        self.assertFalse(self.models._replies._closed)
        with patch.object(_TextServer, "warm"):
            self.models.switch_reply_model(self.second)
        self.assertEqual(self.models.reply_model, self.second)

    def test_close_aborts_pending_load_before_it_can_install_a_new_process(self):
        loading, release = threading.Event(), threading.Event()
        new_servers = []

        def warm(server):
            new_servers.append(server)
            loading.set()
            self.assertTrue(release.wait(3))

        with patch.object(_TextServer, "warm", warm), ThreadPoolExecutor(1) as pool:
            switch = pool.submit(self.models.switch_reply_model, self.second)
            self.assertTrue(loading.wait(1))
            self.models.close()
            self.assertTrue(new_servers[0]._closed)
            release.set()
            with self.assertRaisesRegex(RuntimeError, "закрыты"):
                switch.result(2)
            self.assertEqual(self.models.suggest("", [], "Frage?", ""), [])

    def test_picker_persists_only_a_successful_user_selection(self):
        app = QApplication.instance() or QApplication([])
        settings = QSettings(str(self.root / "desktop.ini"), QSettings.Format.IniFormat)
        picker = ReplyModelPicker(self.models, settings)
        picker.show()
        self.addCleanup(picker.close)
        completed = []
        picker.switch_finished.connect(completed.append)
        self.assertEqual([picker.combo.itemText(i) for i in range(picker.combo.count())],
                         [self.first, self.second])
        for error, expected in [(RuntimeError("warmup failed"), self.first), (None, self.second)]:
            with patch.object(_TextServer, "warm", side_effect=error):
                picker.combo.setCurrentIndex(1)
                picker.combo.activated.emit(1)
                self.assertTrue(picker.switching)
                picker.wait_for_switch()
                app.processEvents()
            self.assertEqual(picker.combo.currentText(), expected)
            self.assertEqual(completed[-1], error is None)
            self.assertEqual(settings.value("replyModel"), None if error else self.second)
            self.assertIn(str(error) if error else "", picker.status.text())

    def test_window_rejects_already_queued_old_choices_and_keeps_the_same_call(self):
        app = QApplication.instance() or QApplication([])
        picker = ReplyModelPicker(self.models, None)
        window = MainWindow(lambda bridge: Engine(bridge, self.models), lambda: ([], []),
                            self.root / "archive", reply_picker=picker)
        self.addCleanup(window.close)
        with patch.object(Engine, "start"):
            window.start_file("example.wav")
        self.addCleanup(window.bridge.ended.emit)
        engine, active = window.engine, window.active
        bridge = window.bridge
        original = ReplyChoices([("Wie bitte?", "Повторите?")], engine.reply_model_generation)
        bridge.suggestions.emit(original)
        self.assertEqual(window.live_tips, original)
        # The old generation is already queued in Qt when the user opens the picker.
        with ThreadPoolExecutor(1) as pool:
            pool.submit(bridge.suggestions.emit, original).result(2)
        with patch.object(_TextServer, "warm"):
            picker.combo.setCurrentIndex(1)
            picker.combo.activated.emit(1)
            picker.wait_for_switch()
            app.processEvents()
        self.assertEqual(window.live_tips, [])
        self.assertIs(window.active, active)
        self.assertIs(window.engine, engine)
        new = ReplyChoices([("Wann genau?", "Когда именно?")], engine.reply_model_generation)
        bridge.suggestions.emit(new)
        self.assertEqual(window.live_tips, new)


class EngineSwitchTests(unittest.TestCase):
    def setUp(self):
        self.bridge = Mock()
        self.models = Mock()
        self.models.suggest.return_value = [("Was genau?", "Что именно?")]
        self.engine = Engine(self.bridge, self.models)
        turn = Utterance("remote-1", REMOTE, 0., 1., None, True, False)
        self.question = Revision(turn, 0, "Am Dienstag?", "Во вторник?")

    def test_model_switch_between_streamed_pairs_blocks_the_remaining_updates(self):
        first = [("Wann genau?", "Когда именно?")]
        stale = first + [("Bis wann?", "До какого срока?")]

        def stream(*_args, on_update):
            on_update(first)
            self.engine.begin_reply_model_switch()
            on_update(stale)
            return stale

        self.models.suggest.side_effect = stream
        self.engine._emit(self.question, True)
        self.engine._tips.close()
        self.engine._suggest()
        visible = [call.args[0] for call in self.bridge.suggestions.emit.call_args_list]
        self.assertEqual(visible, [first, []])
        self.assertLess(visible[0].display_generation, self.engine.reply_display_generation)
        self.assertEqual(visible[1].display_generation, self.engine.reply_display_generation)

    def test_current_question_is_retried_and_tagged_with_new_model_generation(self):
        self.engine._emit(self.question, True)
        self.engine.begin_reply_model_switch()
        self.engine.finish_reply_model_switch(True)
        self.engine._tips.close()
        self.engine._suggest()
        self.models.suggest.assert_called_once_with("", [], "Am Dienstag?", "Во вторник?", on_update=ANY)
        choices = self.bridge.suggestions.emit.call_args.args[0]
        self.assertEqual(choices, self.models.suggest.return_value)
        self.assertEqual(choices.model_generation, 1)

    def test_remote_final_during_loading_waits_for_new_model(self):
        key = self.question.turn.key
        self.engine._epochs[key] = self.question.epoch
        self.engine._current[key] = self.question
        self.engine.begin_reply_model_switch()
        self.engine._emit(self.question, True)
        self.engine.finish_reply_model_switch(True)
        self.engine._tips.close()
        self.engine._suggest()
        self.models.suggest.assert_called_once_with("", [], "Am Dienstag?", "Во вторник?", on_update=ANY)

    def test_confirmed_microphone_speech_during_load_discards_old_question(self):
        self.engine._emit(self.question, True)
        self.engine.begin_reply_model_switch()
        self.engine._invalidate_tips(clear_display=False)
        self.engine.finish_reply_model_switch(True)
        self.engine._tips.close()
        self.engine._suggest()
        self.models.suggest.assert_not_called()
