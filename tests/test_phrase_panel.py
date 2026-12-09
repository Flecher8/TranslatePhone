import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QEvent, QObject, QPoint, Qt, Signal
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QCheckBox

from translatephone.ui import MainWindow


class Session:
    def __init__(self, bridge):
        self.bridge = bridge
        self.actions = []
        self.suppressing = False
        self.sequence = 0

    def start(self, *args):
        pass

    def stop(self):
        self.bridge.ended.emit()

    def begin_dictation(self, *, suppress_only=False):
        self.suppressing = suppress_only
        if suppress_only:
            return 0
        self.actions.append("begin")
        self.sequence += 1
        return self.sequence

    def finish_dictation(self):
        self.actions.append("finish")

    def cancel_dictation(self):
        if not self.suppressing:
            self.actions.append("cancel")
        self.suppressing = False

    def translate_dictation_text(self, text):
        self.actions.append(("translate", text))
        self.sequence += 1
        return self.sequence


class CallMuteStub(QObject):
    acquired = Signal()
    failed = Signal(str)
    restored = Signal(str)

    def __init__(self):
        super().__init__()
        self.busy = False
        self.releases = 0

    def begin(self):
        self.busy = True
        return True

    def release(self):
        if self.busy:
            self.releases += 1

    def confirm_restore(self, result="ok"):
        self.busy = False
        self.restored.emit(result)

    def shutdown(self):
        self.busy = False


class PhraseWindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.mute = CallMuteStub()
        self.window = MainWindow(Session, lambda: ([(1, "USB")], [(2, "Mic")]), Path(folder.name),
                                 call_mute=self.mute)
        self.addCleanup(self.close_window)
        self.window.show()
        self.window.start_btn.click()
        self.app.processEvents()
        self.panel = self.window.phrase

    def close_window(self):
        if self.window.engine is not None:
            self.window.engine.stop()
        self.window.close()

    def test_single_hold_waits_for_actual_mute_then_release_outside_restores(self):
        p, w = self.panel, self.window
        self.assertTrue(p.hold.isEnabled())
        self.assertIsNone(p.findChild(QCheckBox))
        QTest.mousePress(p.hold, Qt.MouseButton.LeftButton)
        self.assertTrue(self.mute.busy)
        self.assertTrue(w.engine.suppressing)
        self.assertEqual(w.engine.actions, [])
        self.mute.acquired.emit()
        self.assertEqual(p.hold.text(), "Говорите")
        QTest.mouseMove(p.hold, QPoint(-4, 4))
        self.assertEqual(w.engine.actions, ["begin"])
        QTest.mouseRelease(p.hold, Qt.MouseButton.LeftButton, pos=QPoint(-4, 4))
        self.assertEqual(w.engine.actions, ["begin", "finish"])
        self.assertFalse(p.hold.isEnabled())
        self.assertEqual(self.mute.releases, 1)
        self.mute.confirm_restore()
        self.assertTrue(p.hold.isEnabled())
        w.bridge.dictation.emit(1, "translating", "Когда?", "")
        w.bridge.dictation.emit(1, "ready", "Когда?", "Wann?")
        self.app.processEvents()
        self.assertEqual(p.source.toPlainText(), "Когда?")
        self.assertEqual(p.german.text(), "Wann?")
        chat = w.active.chat_id
        w.engine.stop()
        self.assertEqual(w.archive.history(chat), [])
        self.assertNotIn("Wann?", Path(w.archive.calls(chat)[0].export_path).read_text("utf-8"))
        self.assertEqual(p.german.text(), "")

    def test_keyboard_hold_focus_loss_cancels_and_rejects_late_result(self):
        p, w = self.panel, self.window
        p.hold.setFocus()
        QTest.keyPress(p.hold, Qt.Key.Key_Space)
        self.mute.acquired.emit()
        QApplication.sendEvent(p.hold, QEvent(QEvent.Type.WindowDeactivate))
        QTest.keyRelease(p.hold, Qt.Key.Key_Space)
        self.assertEqual(w.engine.actions, ["begin", "cancel"])
        self.assertEqual(self.mute.releases, 1)
        self.mute.confirm_restore("kept_muted")
        self.assertIn("остаётся выключенным", p.mic_status.text())
        w.bridge.dictation.emit(1, "ready", "Отменено", "Zu spät.")
        self.app.processEvents()
        self.assertEqual(p.german.text(), "")
        self.assertEqual(p.source.toPlainText(), "")

    def test_physical_mouse_hold_survives_activation_change_and_finishes_outside(self):
        p, w = self.panel, self.window
        with patch.object(p.hold, "_physically_down", return_value=True) as down:
            QTest.mousePress(p.hold, Qt.MouseButton.LeftButton)
            QApplication.sendEvent(w, QEvent(QEvent.Type.WindowDeactivate))
            self.assertTrue(p.waiting_for_mute)
            self.mute.acquired.emit()
            QApplication.sendEvent(p.hold, QEvent(QEvent.Type.UngrabMouse))
            QTest.mouseRelease(p.hold, Qt.MouseButton.LeftButton)
            self.assertTrue(p.recording)
            self.assertTrue(p.hold.isDown())
            self.assertEqual(self.mute.releases, 0)
            # Windows delivers the actual mouse-up to the other window.
            finished = QSignalSpy(p.hold.finished)
            down.return_value = False
            self.assertTrue(finished.wait(500))
            self.assertFalse(p.recording)
            QTest.mouseRelease(p.hold, Qt.MouseButton.LeftButton)
        self.assertEqual(w.engine.actions, ["begin", "finish"])
        self.assertEqual(self.mute.releases, 1)

    def test_explicit_cancel_while_physical_key_still_held(self):
        p, w = self.panel, self.window
        with patch.object(p.hold, "_physically_down", return_value=True):
            QTest.keyPress(p.hold, Qt.Key.Key_Space)
            self.mute.acquired.emit()
            QApplication.sendEvent(p.hold, QEvent(QEvent.Type.WindowDeactivate))
            self.assertTrue(p.recording)
            QTest.keyClick(p.hold, Qt.Key.Key_Escape)
            QTest.keyRelease(p.hold, Qt.Key.Key_Space)
        self.assertEqual(w.engine.actions, ["begin", "cancel"])
        self.assertEqual(self.mute.releases, 1)

    def test_release_outside_just_before_mute_confirmation_skips_recording(self):
        p, w = self.panel, self.window
        with patch.object(p.hold, "_physically_down", return_value=True) as down:
            QTest.mousePress(p.hold, Qt.MouseButton.LeftButton)
            down.return_value = False
            self.mute.acquired.emit()
            QTest.mouseRelease(p.hold, Qt.MouseButton.LeftButton)
        self.assertFalse(p.recording)
        self.assertEqual(w.engine.actions, [])
        self.assertEqual(self.mute.releases, 1)

    def test_editing_rejects_stale_result_and_history_clears_private_text(self):
        p, w = self.panel, self.window
        p.source.setPlainText("Первый вопрос")
        p.submit.click()
        p.source.setPlainText("Второй вопрос")
        w.bridge.dictation.emit(1, "ready", "Первый вопрос", "Erste Frage")
        self.app.processEvents()
        self.assertEqual(p.german.text(), "")
        self.assertEqual(p.source.toPlainText(), "Второй вопрос")
        p.submit.click()
        w.bridge.dictation.emit(2, "ready", "Второй вопрос", "Zweite Frage")
        self.app.processEvents()
        self.assertEqual(p.german.text(), "Zweite Frage")
        w.show_chat(w.archive.new_chat("Архив").id)
        self.assertEqual(p.german.text(), "")
        self.assertEqual(p.source.toPlainText(), "")
        self.assertFalse(p.submit.isEnabled())

    def test_file_allows_typing_without_microphone(self):
        w, p = self.window, self.panel
        w.engine.stop()
        w.start_file("sample.wav")
        self.assertFalse(p.hold.isEnabled())
        p.source.setPlainText("Когда?")
        p.submit.click()
        self.assertEqual(w.engine.actions, [("translate", "Когда?")])

    def test_private_phrase_keeps_spoken_self_and_remote_turns_in_archive(self):
        w = self.window
        bridge, call = w.bridge, w.active
        bridge.transcript.emit("r", "Собеседник", 0., "Guten Tag", "Добрый день", True)
        bridge.transcript.emit("l", "Я", .4, "Ja", "", False)
        QTest.mousePress(w.phrase.hold, Qt.MouseButton.LeftButton)
        self.mute.acquired.emit()
        bridge.transcript.emit("l", "Я", .4, "Ja, gerne.", "", True)
        QTest.mouseRelease(w.phrase.hold, Qt.MouseButton.LeftButton)
        self.mute.confirm_restore()
        bridge.dictation.emit(1, "ready", "Кому отправить документы?", "An wen soll ich die Unterlagen schicken?")
        self.app.processEvents()
        self.assertEqual(set(w.timeline.cards), {(call.id, "r"), (call.id, "l")})
        w.engine.stop()
        self.assertEqual([row["original"] for row in w.archive.history(call.chat_id)], ["Guten Tag", "Ja, gerne."])

    def test_short_press_and_missing_call_never_start_capture(self):
        p, w = self.panel, self.window
        QTest.mouseClick(p.hold, Qt.MouseButton.LeftButton)
        self.mute.acquired.emit()
        self.mute.confirm_restore()
        self.assertEqual(w.engine.actions, [])
        QTest.mousePress(p.hold, Qt.MouseButton.LeftButton)
        self.mute.failed.emit("Разверните окно звонка")
        self.mute.confirm_restore()
        QTest.mouseRelease(p.hold, Qt.MouseButton.LeftButton)
        self.assertIn("Разверните", p.mic_status.text())
        self.assertEqual(w.engine.actions, [])
        self.assertTrue(p.hold.isEnabled())
        self.assertFalse(w.engine.suppressing)

    def test_lost_mute_cancels_capture_and_keeps_warning_visible(self):
        p, w = self.panel, self.window
        QTest.mousePress(p.hold, Qt.MouseButton.LeftButton)
        self.mute.acquired.emit()
        self.mute.failed.emit("Состояние микрофона изменилось")
        self.mute.confirm_restore("lost")
        QTest.mouseRelease(p.hold, Qt.MouseButton.LeftButton)
        self.assertEqual(w.engine.actions, ["begin", "cancel"])
        self.assertIn("Проверьте", p.mic_status.text())
        self.assertTrue(p.mic_status.isVisible())

    def test_restore_warning_survives_successful_translation(self):
        p, w = self.panel, self.window
        QTest.mousePress(p.hold, Qt.MouseButton.LeftButton)
        self.mute.acquired.emit()
        QTest.mouseRelease(p.hold, Qt.MouseButton.LeftButton)
        self.mute.confirm_restore("restore_failed")
        w.bridge.dictation.emit(1, "ready", "Когда?", "Wann?")
        self.app.processEvents()
        self.assertEqual(p.german.text(), "Wann?")
        self.assertIn("Проверьте", p.mic_status.text())
