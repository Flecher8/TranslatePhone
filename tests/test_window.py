import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QDialog, QInputDialog, QMessageBox, QPlainTextEdit

from translatephone.ui import MainWindow


class FakeEngine:
    def __init__(self, bridge):
        self.bridge = bridge

    def start(self, output, mic, file, context, history):
        self.history = history
        self.context = context

    def set_context(self, context):
        self.context = context

    def stop(self):
        self.bridge.ended.emit()


class WindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.window = MainWindow(FakeEngine, lambda: ([(9, "USB")], [(2, "Mic")]), Path(temp.name))
        self.addCleanup(self.window.close)
        self.window.show()
        self.app.processEvents()

    def test_archive_navigation_does_not_redirect_live_turns(self):
        w = self.window
        other = w.archive.new_chat("Другой разговор", "старый контекст")
        w.start_file("example.wav")
        live = w.active.chat_id
        w.show_chat(other.id)
        w.bridge.transcript.emit("1", "Собеседник", 1.1, "Noch nicht.", "Ещё нет.", True)
        w.bridge.suggestions.emit([("Warum?", "Почему?")])
        self.app.processEvents()
        self.assertFalse(w.tips.isVisible())
        self.assertEqual(w.archive.history(other.id), [])
        self.assertEqual(w.archive.history(live)[0]["original"], "Noch nicht.")
        w.show_chat(live)
        self.assertTrue(w.tips.isVisible())
        w.bridge.suggestions.emit([])
        self.app.processEvents()
        self.assertFalse(w.tips.isVisible())
        w.engine.stop()
        self.app.processEvents()
        w.new_chat()
        w.start_file("another.wav")
        self.assertEqual(w.engine.history, [])
        w.engine.stop()
        self.app.processEvents()

    def history_menu(self, index, choice):
        w = self.window
        point = w.chats.visualItemRect(w.chats.item(index)).center()
        viewport = w.chats.viewport()
        seen = []

        def pick():
            menu = QApplication.activePopupWidget()
            seen.extend((action.text(), action.isEnabled()) for action in menu.actions())
            for action in menu.actions():
                if action.text() == choice and action.isEnabled():
                    menu.setActiveAction(action)
                    QTest.keyClick(menu, Qt.Key.Key_Return)
                    return
            QTest.keyClick(menu, Qt.Key.Key_Escape)

        QTimer.singleShot(0, pick)
        QTest.mouseClick(viewport, Qt.MouseButton.RightButton, pos=point)
        if not seen:
            event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, viewport.mapToGlobal(point))
            QApplication.sendEvent(viewport, event)
        self.assertEqual([name for name, _ in seen], ["Переименовать", "Удалить"])
        return dict(seen)

    def test_background_editor_saves_four_fields_for_this_chat_and_updates_live_engine(self):
        w = self.window
        labels = ["Что известно", "Чего я хочу", "Что нужно спросить", "Инструкции"]
        values = ["Я окончил B1.", "Записаться на B2.", "Когда подать заявку?", "Обращайся на Sie."]

        def edit(dialog):
            fields = {dialog.layout().labelForField(field).text(): field
                      for field in dialog.findChildren(QPlainTextEdit)}
            self.assertEqual(list(fields), labels)
            for name, value in zip(labels, values):
                fields[name].setPlainText(value)
            return 1

        with patch.object(QDialog, "exec", edit):
            w.edit_context()
        chat = w.archive.chat(w.selected)
        self.assertEqual([chat.background.facts, chat.background.goal, chat.background.questions,
                          chat.background.instructions], values)
        w.start_file("session.wav")
        self.assertEqual(w.engine.context, chat.background)
        values[2] = "Где проходит экзамен?"
        values[3] = "Используй простые слова."
        with patch.object(QDialog, "exec", edit):
            w.edit_context()
        self.assertEqual(w.engine.context.questions, values[2])
        self.assertEqual(w.engine.context.instructions, values[3])
        w.engine.stop()
        w.new_chat()
        w.start_file("new.wav")
        self.assertEqual(w.engine.context.questions, "")
        self.assertEqual(w.engine.context.instructions, "")
        w.engine.stop()

    def test_legacy_notes_can_be_kept_verbatim_or_cleared_after_moving_them_to_a_field(self):
        w = self.window
        notes = "  Почему B2?\r\nПока ожидаю решение.  "
        chat = w.archive.new_chat("Старая тема", notes)
        w.show_chat(chat.id)
        with patch.object(QDialog, "exec", return_value=1):
            w.edit_context()
        self.assertEqual(w.archive.chat(chat.id).context, notes)

        def move_notes(dialog):
            fields = {dialog.layout().labelForField(field).text(): field
                      for field in dialog.findChildren(QPlainTextEdit)}
            original = fields["Прежняя предыстория"]
            self.assertFalse(original.isReadOnly())
            self.assertEqual(fields["Что известно"].toPlainText(), "")
            fields["Что известно"].setPlainText("Пока ожидаю решение.")
            original.clear()
            return 1

        w.start_file("session.wav")
        with patch.object(QDialog, "exec", move_notes):
            w.edit_context()
        self.assertEqual(w.archive.chat(chat.id).context, "")
        self.assertEqual(w.engine.context.legacy, "")
        self.assertEqual(w.engine.context.facts, "Пока ожидаю решение.")
        w.engine.stop()

    def test_rename_from_history_preserves_timestamp_order_and_selected_chat(self):
        w = self.window
        older = w.archive.new_chat("Старая тема", "Учебный контекст")
        w.start_file("example.wav")
        active = w.active
        before = w.chats.itemWidget(w.chats.item(1)).text()
        self.assertRegex(before, r"\d{2}\.\d{2}\.\d{4}.*\d{2}:\d{2}")
        with patch.object(QInputDialog, "exec", lambda dialog: dialog.setTextValue(" Новая тема ") or 1):
            self.history_menu(1, "Переименовать")
        self.assertEqual(w.selected, active.chat_id)
        self.assertEqual(w.archive.chat(older.id).title, "Новая тема")
        self.assertEqual(w.archive.chat(older.id).updated, older.updated)
        self.assertEqual(w.archive.chat(older.id).context, older.context)
        self.assertEqual(w.chats.item(1).text(), "Новая тема")
        self.assertEqual(w.chats.itemWidget(w.chats.item(1)).text(), before)
        self.assertFalse(self.history_menu(0, "Удалить")["Удалить"])
        with patch.object(QInputDialog, "exec", lambda dialog: dialog.setTextValue("Активная тема") or 1):
            self.history_menu(0, "Переименовать")
        self.assertEqual(w.active, active)
        self.assertEqual(w.title.text(), "Активная тема")
        self.assertEqual(w.live_title, w.title.text())
        w.engine.stop()
        self.assertTrue(Path(w.archive.calls(active.chat_id)[0].export_path).read_text("utf-8").startswith("# Активная тема"))

    def test_delete_from_history_requires_confirmation_and_removes_only_target(self):
        w = self.window
        w.start_file("first.wav")
        old_chat = w.active.chat_id
        w.bridge.transcript.emit("1", "Я", 0, "Hallo", "", True)
        w.engine.stop()
        exported = Path(w.archive.calls(old_chat)[0].export_path)
        w.new_chat()
        w.start_file("second.wav")
        live = w.active
        w.show_chat(old_chat)

        def answer(box, title, confirmed):
            self.assertIn(title, box.text())
            self.assertIn("Markdown", box.text())
            self.assertEqual(box.defaultButton().text(), "Отмена")
            action = QMessageBox.StandardButton.Yes if confirmed else QMessageBox.StandardButton.Cancel
            box.button(action).click()
            return box.result()

        with patch.object(QMessageBox, "exec", lambda box: answer(box, "first", False)):
            self.history_menu(1, "Удалить")
        self.assertEqual(w.selected, old_chat)
        with patch.object(QMessageBox, "exec", lambda box: answer(box, "first", True)):
            self.history_menu(1, "Удалить")
        self.assertEqual(w.selected, live.chat_id)
        self.assertEqual(w.active, live)
        self.assertEqual([chat.id for chat in w.archive.chats()], [live.chat_id])
        self.assertIn("Hallo", exported.read_text("utf-8"))
        w.engine.stop()
        with patch.object(QMessageBox, "exec", lambda box: answer(box, "second", True)):
            self.history_menu(0, "Удалить")
        self.assertIsNone(w.selected)
        self.assertEqual(w.chats.count(), 0)
        self.assertEqual(w.timeline.cards, {})

    def test_final_russian_replaces_draft_and_reopen_reads_history(self):
        w = self.window
        w.start_file("example.wav")
        chat = w.active.chat_id
        w.bridge.transcript.emit("1", "Собеседник", 1, "Montag", "Понедельник", False)
        w.bridge.transcript.emit("1", "Собеседник", 1, "Dienstag", "", False)
        self.app.processEvents()
        self.assertEqual(next(iter(w.timeline.cards.values())).translation.text(), "")
        w.bridge.transcript.emit("1", "Собеседник", 1, "Dienstag", "Вторник", True)
        w.engine.stop()
        self.app.processEvents()
        self.assertEqual(len(w.timeline.cards), 1)
        self.assertIn("Вторник", Path(w.archive.calls(chat)[0].export_path).read_text("utf-8"))
        w.start_file("again.wav")
        self.assertEqual(w.engine.history[-1]["translation"], "Вторник")
        w.engine.stop()
        self.app.processEvents()

    def test_scrolling_back_preserves_position_while_new_speech_arrives(self):
        w = self.window
        w.start_file("example.wav")
        for i in range(45):
            w.bridge.transcript.emit(str(i), "Собеседник", i, f"Satz {i}", f"Фраза {i}", True)
        for _ in range(4):
            self.app.processEvents()
        bar = w.timeline.scroll.verticalScrollBar()
        self.assertGreater(bar.maximum(), 250)
        self.assertEqual(bar.value(), bar.maximum())
        bar.setValue(140)
        w.bridge.transcript.emit("46", "Собеседник", 46, "Test.", "Проверка.", False)
        for _ in range(4):
            self.app.processEvents()
        self.assertLess(abs(bar.value() - 140), 3)
        self.assertTrue(w.timeline.latest.isVisible())
        w.timeline.to_bottom()
        self.assertEqual(bar.value(), bar.maximum())
        w.engine.stop()

    def test_three_readable_choices_stay_with_live_own_caption(self):
        w = self.window
        w.start_file("read-aloud.wav")
        choices = [("Bis wann?", "До какого срока?"), ("Welcher Kurs?", "Какой курс?"),
                   ("Welche Schule?", "Какая школа?")]
        w.bridge.suggestions.emit(choices)
        for de, final in [("Bis", False), ("Bis wann?", True)]:
            w.bridge.transcript.emit("mic-1", "Я", 2.5, de, "", final)
            self.app.processEvents()
            self.assertTrue(w.tips.isVisible())
            shown = [w.tip_box.itemAt(i).widget().text() for i in range(1, w.tip_box.count())]
            self.assertEqual(shown, [label for pair in choices for label in pair])
            self.assertEqual(w.timeline.cards[(w.active.id, "mic-1")].original.text(), de)
        w.engine.stop()

    def test_more_replies_leave_the_first_pair_in_place(self):
        w = self.window
        w.resize(810, 570)
        w.start_file("progressive.wav")
        choices = [("Bis wann?", "До какого срока?"),
                   ("An welche Adresse soll ich meine Unterlagen schicken?", "По какому адресу отправить документы?"),
                   ("Könnten Sie mir das bitte schriftlich bestätigen?", "Можете подтвердить это письменно?")]
        positions = []
        for count in (1, 2, 3):
            w.bridge.suggestions.emit(choices[:count])
            self.app.processEvents()
            de, ru = w.tip_labels[0]
            positions.append((de.mapToGlobal(de.rect().topLeft()), ru.mapToGlobal(ru.rect().topLeft())))
            self.assertEqual(sum(pair[0].isVisible() for pair in w.tip_labels), count)
        self.assertEqual(positions, [positions[0]] * 3)
        w.engine.stop()

    def test_can_export_from_memory_when_regular_save_fails(self):
        w = self.window
        w.start_file("example.wav")
        w.bridge.transcript.emit("1", "Я", 3, "Können Sie das wiederholen?", "", False)
        with patch.object(w.archive, "finish_call", side_effect=PermissionError("locked")):
            w.engine.stop()
            self.assertTrue(w.failed_save)
            self.assertTrue(w.rescue_btn.isVisible())
            backup = w.archive.folder / "alternative.md"
            with patch("translatephone.ui.QFileDialog.getSaveFileName", return_value=(str(backup), "")):
                w.save_alternative()
        self.assertIn("Können Sie das wiederholen?", backup.read_text("utf-8"))
        self.assertFalse(w.failed_save)

    def test_long_call_scroll_after_stop_and_reopening(self):
        w = self.window
        for follow in (True, False):
            with self.subTest(follow=follow):
                w.new_chat()
                w.start_file("long-call.wav")
                chat_id = w.selected
                for i in range(32):
                    w.bridge.transcript.emit(str(i), "Собеседник", i, f"Satz {i}", f"Фраза {i}", True)
                for _ in range(4):
                    self.app.processEvents()
                bar = w.timeline.scroll.verticalScrollBar()
                self.assertGreater(bar.maximum(), 600)
                if not follow:
                    bar.setValue(400)
                position = bar.value()
                w.start_btn.click()
                for _ in range(4):
                    self.app.processEvents()
                self.assertIsNone(w.active)
                self.assertEqual(bar.value(), bar.maximum() if follow else position)
                self.assertEqual(w.timeline.latest.isVisible(), not follow)
                w.new_chat()
                w.show_chat(chat_id)
                for _ in range(4):
                    self.app.processEvents()
                self.assertEqual(bar.value(), bar.maximum())
                self.assertFalse(w.timeline.latest.isVisible())

    def test_last_file_suggestions_remain_visible_but_are_not_archived_as_speech(self):
        w = self.window
        w.start_file("example.wav")
        chat = w.active.chat_id
        w.bridge.suggestions.emit([("Wie bitte?", "Повторите, пожалуйста?")])
        w.engine.stop()
        self.app.processEvents()
        self.assertTrue(w.tips.isVisible())
        self.assertNotIn("Wie bitte?", Path(w.archive.calls(chat)[0].export_path).read_text("utf-8"))
        w.new_chat()
        self.assertFalse(w.tips.isVisible())

    def test_reply_setting_survives_restart_and_cannot_enable_benchmark_replies(self):
        folder = self.window.archive.folder
        settings_path = str(folder / "preferences.ini")
        backend_default = False

        class ConfiguredEngine(FakeEngine):
            def __init__(self, bridge):
                super().__init__(bridge)
                self.enable_suggestions = backend_default

            def start(self, *args):
                super().start(*args)
                self.replies_at_start = self.enable_suggestions
                self.bridge.transcript.emit("1", "Собеседник", 0, "Guten Tag.", "Добрый день.", True)

        def launch():
            settings = QSettings(settings_path, QSettings.Format.IniFormat)
            settings.setValue("archive", str(folder))
            with patch("translatephone.ui.QSettings", return_value=settings):
                window = MainWindow(ConfiguredEngine, lambda: ([], []))
            self.addCleanup(window.close)
            return window

        def turn_off(dialog):
            control = dialog.findChild(QCheckBox)
            self.assertEqual(control.text(), "Предлагать ответы после паузы")
            self.assertTrue(control.isChecked())
            control.setChecked(False)
            return QDialog.DialogCode.Accepted

        first = launch()
        first.start_file("example.wav")
        self.assertFalse(first.engine.replies_at_start)
        first.engine.stop()
        with patch.object(QDialog, "exec", turn_off):
            first.configure()
        self.assertIn("offerReplies=false", Path(settings_path).read_text("utf-8"))
        self.assertTrue(first.close())
        backend_default = True
        second = launch()
        second.start_file("example.wav")
        self.assertFalse(second.engine.replies_at_start)
        self.assertEqual(second.archive.history(second.selected)[-1]["translation"], "Добрый день.")
        second.engine.stop()

    def test_startup_load_is_async_retryable_and_never_opens_audio(self):
        gate = threading.Event()
        attempts = []

        def prepare():
            attempts.append(threading.get_ident())
            gate.wait(5)
            if len(attempts) == 1:
                raise RuntimeError("нет весов")

        def no_devices():
            self.fail("Подготовка моделей не должна обращаться к устройствам")

        w = MainWindow(FakeEngine, no_devices, self.window.archive.folder, prepare_models=prepare)
        self.addCleanup(w.close)
        w.show()
        self.assertFalse(w.start_btn.isEnabled())
        self.assertIn("модел", w.state.text())
        gate.set()
        self.wait_until(lambda: w.start_btn.isEnabled())
        self.assertIn("нет весов", w.state.text())
        self.assertIn("Повторить", w.start_btn.text())
        w.start_btn.click()
        self.wait_until(lambda: w.start_btn.isEnabled())
        self.assertIn("готов", w.state.text().lower())
        self.assertEqual(len(attempts), 2)
        self.assertNotIn(threading.get_ident(), attempts)

    def test_close_during_startup_waits_for_worker(self):
        gate = threading.Event()
        w = MainWindow(FakeEngine, lambda: ([], []), self.window.archive.folder,
                       prepare_models=lambda: gate.wait(5))
        w.show()
        self.assertFalse(w.close())
        self.assertTrue(w.isVisible())
        gate.set()
        self.wait_until(lambda: not w.isVisible())

    def wait_until(self, condition):
        until = time.monotonic() + 5
        while time.monotonic() < until:
            self.app.processEvents()
            if condition():
                return
            time.sleep(0.005)
        self.fail("Истекло время ожидания события окна")
