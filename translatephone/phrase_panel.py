"""Private phrase composer. Only the current session owns its draft and result."""

import ctypes
import sys

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QFrame, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy,
    QVBoxLayout, QWidget,
)

from .call_mute import CallMute
from .dictation import MAX_SECONDS, MAX_TEXT
from .ui_widgets import button, label


VK_LBUTTON, VK_RBUTTON, VK_SPACE = 0x01, 0x02, 0x20
SM_SWAPBUTTON = 23


class HoldButton(QPushButton):
    held = Signal()
    finished = Signal()
    cancelled = Signal()

    def __init__(self):
        super().__init__("Удерживать и говорить")
        self.setObjectName("holdButton")
        self.setToolTip(f"Удерживайте левую кнопку мыши или пробел до {MAX_SECONDS} секунд. Esc отменяет запись.")
        self.setAccessibleDescription(self.toolTip())
        self._trigger = None
        self._hold_timer = QTimer(self)
        self._hold_timer.setInterval(20)
        self._hold_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._hold_timer.timeout.connect(self.check_release)

    def _physically_down(self):
        if sys.platform != "win32" or QGuiApplication.platformName() != "windows":
            return False
        user32 = ctypes.windll.user32
        # GetAsyncKeyState uses physical button numbers, including for left-handed mice.
        key = VK_SPACE
        if self._trigger == "mouse":
            key = VK_RBUTTON if user32.GetSystemMetrics(SM_SWAPBUTTON) else VK_LBUTTON
        return bool(user32.GetAsyncKeyState(key) & 0x8000)

    def check_release(self):
        if self._hold_timer.isActive() and not self._physically_down():
            self._end()

    def _begin(self, trigger):
        if self._trigger is None:
            self._trigger = trigger
            if self._physically_down():
                self._hold_timer.start()
            self.setDown(True)
            self.held.emit()

    def _end(self, *, cancel=False):
        if getattr(self, "_trigger", None) is not None:
            self._trigger = None
            self._hold_timer.stop()
            self.setDown(False)
            (self.cancelled if cancel else self.finished).emit()

    def abort(self):
        self._end(cancel=True)

    def _released(self):
        if self._hold_timer.isActive():
            self.check_release()
        else:
            self._end()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._begin("mouse")
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._trigger == "mouse":
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._trigger == "mouse" and event.button() == Qt.MouseButton.LeftButton:
            self._released()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self._end(cancel=True)
        elif event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat():
                self._begin("space")
        else:
            return super().keyPressEvent(event)
        event.accept()

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            if self._trigger == "space" and not event.isAutoRepeat():
                self._released()
            event.accept()
        else:
            super().keyReleaseEvent(event)

    def event(self, event):
        kind = event.type()
        if kind == QEvent.Type.Hide or (kind == QEvent.Type.EnabledChange and not self.isEnabled()):
            self.abort()
        elif kind in (QEvent.Type.FocusOut, QEvent.Type.WindowDeactivate, QEvent.Type.UngrabMouse):
            if getattr(self, "_trigger", None) is not None:
                if self._hold_timer.isActive():
                    # Phone Link can take focus while acknowledging mute.
                    self.check_release()
                    handled = super().event(event)
                    if self._trigger is not None:
                        self.setDown(True)
                    return handled
                self.abort()
        return super().event(event)


class PhrasePanel(QScrollArea):
    def __init__(self, reply_picker=None, call_mute=None):
        super().__init__()
        self.setObjectName("phrasePanel")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.engine = None
        self.request_id = None
        self.has_mic = False
        self.call_mute = call_mute if call_mute is not None else CallMute(self)
        self.waiting_for_mute = False
        self.recording = False
        self.showing_restore_progress = False
        page = QWidget(objectName="phrasePage")
        self.setWidget(page)
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.setContentsMargins(16, 16, 16, 12)
        layout.setSpacing(8)
        layout.addWidget(label("Сказать по-немецки", "phraseHeading"))
        layout.addWidget(label("Удерживайте кнопку. Начните говорить, когда появится «Говорите». "
                               "При отпускании микрофон звонка вернётся в прежнее состояние.",
                               "subtitle", wrap=True))
        self.hold = HoldButton()
        layout.addWidget(self.hold)
        self.mic_status = label(name="phraseStatus", wrap=True)
        self.mic_status.hide()
        layout.addWidget(self.mic_status)
        self.status = label(name="phraseStatus", wrap=True)
        layout.addWidget(self.status)
        layout.addSpacing(3)
        layout.addWidget(label("Ваша фраза по-русски", "sectionLabel"))
        self.source = QPlainTextEdit()
        self.source.setAccessibleName("Ваша фраза по-русски")
        self.source.setTabChangesFocus(True)
        self.source.setPlaceholderText("Можно напечатать или исправить фразу")
        self.source.setFixedHeight(74)
        layout.addWidget(self.source)
        self.submit = button("Перевести на немецкий", self.translate_text)
        layout.addWidget(self.submit)
        layout.addSpacing(3)
        layout.addWidget(label("Немецкий для ответа", "sectionLabel"))
        self.german = label(name="phraseGerman", wrap=True)
        german_policy = self.german.sizePolicy()
        german_policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
        self.german.setSizePolicy(german_policy)
        self.german.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.german)
        layout.addStretch(1)
        if reply_picker is not None:
            layout.addSpacing(8)
            layout.addWidget(reply_picker)
        self.call_mute.acquired.connect(self._muted_for_dictation)
        self.call_mute.failed.connect(self._mute_failed)
        self.call_mute.restored.connect(self._mute_restored)
        self.source.textChanged.connect(self._edited)
        self.hold.held.connect(self._begin)
        self.hold.finished.connect(self._finish)
        self.hold.cancelled.connect(self._cancel_hold)
        self.set_session(None, False)

    def set_session(self, engine, has_mic):
        if engine is not self.engine:
            self._invalidate()
            self._set_source("")
            self.german.clear()
            self.status.setText("")
            if not self.call_mute.busy:
                self._mic_message("")
        self.engine, self.has_mic = engine, has_mic
        if engine is None:
            self.status.setText("Откройте текущий сеанс перевода, чтобы подготовить свою фразу.")
        elif not has_mic and self.request_id is None:
            self.status.setText("В этом сеансе доступен ввод с клавиатуры.")
        self._controls()

    def _controls(self):
        available = self.engine is not None
        holding = self.waiting_for_mute or self.recording
        self.hold.setEnabled(available and self.has_mic and (holding or not self.call_mute.busy))
        self.source.setEnabled(available and not holding)
        self.submit.setEnabled(available and not holding and bool(self.source.toPlainText().strip()))

    def _mic_message(self, text, *, restoring=False):
        self.showing_restore_progress = restoring
        self.mic_status.setText(text)
        self.mic_status.setVisible(bool(text))

    def _set_source(self, text):
        self.source.blockSignals(True)
        try:
            self.source.setPlainText(text)
        finally:
            self.source.blockSignals(False)

    def _invalidate(self):
        self.disarm()
        if self.request_id is not None and self.engine is not None:
            self.engine.cancel_dictation()
        self.request_id = None
        self.recording = False
        self.hold.setText("Удерживать и говорить")

    def _edited(self):
        self._invalidate()
        self.german.clear()
        self.status.setText("")
        self._controls()

    def _begin(self):
        if self.engine is None or not self.has_mic or self.call_mute.busy:
            self.hold.abort()
            return
        self.request_id = self.engine.begin_dictation(suppress_only=True)
        if self.request_id is None:
            self._mute_failed("Вход распознавания пока недоступен. Можно ввести фразу с клавиатуры.")
            return
        self.waiting_for_mute = True
        self.status.clear()
        self._mic_message("Выключаю микрофон звонка…")
        self.hold.setText("Подождите…")
        self._controls()
        if not self.call_mute.begin():
            self._mute_failed("Микрофон звонка ещё занят. Отпустите кнопку и попробуйте снова.")

    def _muted_for_dictation(self):
        if not self.waiting_for_mute or self.engine is None:
            self.call_mute.release()
            return
        self.hold.check_release()
        if not self.waiting_for_mute:
            return
        self.request_id = self.engine.begin_dictation()
        if self.request_id is None:
            self._mute_failed("Вход распознавания пока недоступен. Можно ввести фразу с клавиатуры.")
            return
        self.waiting_for_mute = False
        self.recording = True
        self._set_source("")
        self.german.clear()
        self._mic_message("Микрофон звонка выключен.")
        self.hold.setText("Говорите")
        self._controls()

    def _finish(self):
        if not (self.waiting_for_mute or self.recording):
            return
        self.waiting_for_mute = False
        if self.recording:
            self.engine.finish_dictation()
            self.status.setText("Распознаю русскую фразу…")
        else:
            self.engine.cancel_dictation()
            self.request_id = None
            self.status.setText("Кнопка отпущена до начала диктовки.")
        self.recording = False
        self.hold.setText("Удерживать и говорить")
        self._mic_message("Возвращаю микрофон звонка…", restoring=True)
        self.call_mute.release()
        self._controls()

    def _cancel_hold(self):
        if not (self.recording or self.waiting_for_mute):
            return
        self.engine.cancel_dictation()
        self.request_id = None
        self.recording = self.waiting_for_mute = False
        self.hold.setText("Удерживать и говорить")
        self.status.setText("Диктовка отменена.")
        self._mic_message("Возвращаю микрофон звонка…", restoring=True)
        self.call_mute.release()
        self._controls()

    def _mute_failed(self, message):
        self.hold.abort()
        self._cancel_hold()
        self.status.clear()
        self._mic_message(message)

    def _mute_restored(self, result):
        if result == "kept_muted":
            self._mic_message("Микрофон звонка был выключен до диктовки и остаётся выключенным.")
        elif result in ("restore_failed", "lost"):
            self._mic_message("Проверьте значок микрофона в окне звонка. Его состояние не удалось подтвердить.")
        elif self.showing_restore_progress:
            self._mic_message("")
        self._controls()

    def disarm(self):
        self.hold.abort()
        self._cancel_hold()

    def translate_text(self):
        if self.engine is None or self.recording or self.waiting_for_mute:
            return
        text = self.source.toPlainText().strip()
        if not text or len(text) > MAX_TEXT:
            self.status.setText(f"Введите короткую фразу, до {MAX_TEXT} знаков.")
            return
        self.request_id = self.engine.translate_dictation_text(text)
        self.german.clear()
        self.status.setText("Перевожу на немецкий…" if self.request_id is not None
                            else "Сеанс ещё не готов. Повторите через секунду.")

    def update_phrase(self, request_id, phase, russian, result):
        if self.request_id != request_id or self.engine is None:
            return
        if russian:
            self._set_source(russian)
        if phase == "recognizing":
            self.status.setText("Распознаю русскую фразу…")
        elif phase == "translating":
            self.status.setText("Перевожу на немецкий…")
        elif phase == "ready":
            self.german.setText(result)
            self.status.setText("Перевод готов.")
        elif phase == "error":
            self.status.setText(result)
        self._controls()
