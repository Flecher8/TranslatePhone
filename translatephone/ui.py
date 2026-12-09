"""TranslatePhone desktop window. Engine events arrive on the Qt GUI thread."""

import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, QSettings, QStandardPaths, QTimer, QUrl, Qt, Signal, Slot
from PySide6.QtGui import QCloseEvent, QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
    QInputDialog, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QPlainTextEdit,
    QProgressBar, QScrollArea, QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
)

from .engine import DEFAULT_TURN_PAUSE
from .model_picker import SpeechModelPicker
from .models import REPLY_CONTEXT_CHARS
from .phrase_panel import PhrasePanel
from .storage import Archive, Call, ChatBackground, Turn, write_transcript
from .ui_widgets import HistoryList, Timeline, button, label, voice_icon


SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "Jobcenter.wav"
STORAGE_ERRORS = (sqlite3.Error, OSError)


class Bridge(QObject):
    transcript = Signal(str, str, float, str, str, bool)
    dictation = Signal(int, str, str, str)
    suggestions = Signal(object)
    status = Signal(str)
    problem = Signal(str)
    level = Signal(str, float)
    ended = Signal()


class MainWindow(QMainWindow):
    transcript_painted = Signal(str, str, str, bool, float)
    session_ended = Signal()
    preparation_finished = Signal(str, str)

    def __init__(self, engine_factory: Callable, list_devices: Callable, archive_dir=None,
                 *, prepare_models: Callable | None = None, reply_picker=None, call_mute=None):
        super().__init__()
        self.engine_factory = engine_factory
        self.list_devices = list_devices
        self.prepare_models = prepare_models
        self.preparing = False
        self.replacing_models = False
        self.preparation_error = ""
        self.preparation_finished.connect(self._prepared)
        self.settings = QSettings("TranslatePhone", "Desktop") if archive_dir is None else None
        self.offer_replies = self.settings.value("offerReplies", True, type=bool) if self.settings is not None else True
        documents = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation))
        self.archive = Archive(Path(archive_dir or self.preference("archive", str(documents / "TranslatePhone"))))
        self.selected = None
        self.active: Call | None = None
        self.engine = None
        self.mic_selected = False
        self.reply_picker = reply_picker
        self.bridge = None
        self.live_turns = {}
        self.live_tips = []
        self.stopping = False
        self.failed_save = False
        self.closing = False
        self.issue = ""
        self.live_title = ""
        self.file_mode = False
        self.last_demo_tips = None
        self.setWindowTitle("TranslatePhone")
        self.setWindowIcon(voice_icon())
        self.resize(1240, 770)
        self.setMinimumSize(790, 550)
        self._layout_window(call_mute)
        if reply_picker is not None:
            reply_picker.switch_started.connect(self._reply_switch_started)
            reply_picker.switch_finished.connect(self._reply_switch_finished)
        self.setStyleSheet(Path(__file__).with_name("desktop.qss").read_text("utf-8"))
        self.show_chat(None)
        if prepare_models:
            self._prepare()

    def _prepare(self, asr=None, translation=None):
        if self.preparing or self.active or (self.reply_picker and self.reply_picker.switching):
            return
        replacement = asr is not None and translation is not None
        if not replacement and self.prepare_models is None:
            return
        self.preparing = True
        self.replacing_models = replacement
        self.preparation_error = ""
        self._refresh_actions()
        self.state.setText("Загрузка моделей распознавания и перевода…")

        def run():
            try:
                warning = ""
                if replacement:
                    warning = self.reply_picker.backend.replace(asr, translation)
                else:
                    self.prepare_models()
            except Exception as exc:
                self.preparation_finished.emit(str(exc) or type(exc).__name__, "")
            else:
                self.preparation_finished.emit("", warning)

        threading.Thread(target=run, name="model-preload").start()

    @Slot(str, str)
    def _prepared(self, error, warning):
        self.preparing = False
        self.preparation_error = error
        if self.replacing_models:
            self.speech_models.finished(error, warning)
            self.replacing_models = False
        elif self.reply_picker is not None:
            self.speech_models.show_result(error)
        self._refresh_actions()
        self.state.setText(warning or self._idle_message())
        if self.closing:
            QTimer.singleShot(0, self.close)

    def _idle_message(self):
        if self.preparing:
            return "Загрузка моделей распознавания и перевода…"
        if self.preparation_error:
            return f"Не удалось подготовить модели. {self.preparation_error}"
        return "Модели готовы к переводу" if self.prepare_models else "Готово к запуску"

    def preference(self, key, default=""):
        return self.settings.value(key, default) if self.settings is not None else default

    def _layout_window(self, call_mute):
        shell = QWidget()
        outer = QHBoxLayout(shell)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.setCentralWidget(shell)
        sidebar = QFrame(objectName="sidebar")
        self.sidebar = sidebar
        sidebar.setFixedWidth(226)
        nav = QVBoxLayout(sidebar)
        nav.setContentsMargins(15, 24, 15, 14)
        nav.setSpacing(10)
        wordmark = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(voice_icon().pixmap(30, 30))
        wordmark.addWidget(logo)
        wordmark.addWidget(label("TranslatePhone", "brand"))
        wordmark.addStretch()
        nav.addLayout(wordmark)
        nav.addSpacing(15)
        nav.addWidget(button("+   Новый чат", self.new_chat, "newChat"))
        nav.addSpacing(10)
        nav.addWidget(label("История диалогов", "sectionLabel"))
        self.chats = HistoryList()
        self.chats.setAccessibleName("История диалогов")
        self.chats.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.chats.currentItemChanged.connect(self._on_select)
        self.chats.menu_requested.connect(self._history_menu)
        nav.addWidget(self.chats, 1)
        self.back = button("↩   К текущему диалогу", self._return_live, "quiet")
        nav.addWidget(self.back)
        nav.addWidget(button("Открыть папку записей", lambda: self._open_path(self.archive.folder), "navAction"))
        outer.addWidget(sidebar)

        view = QWidget(objectName="view")
        body = QVBoxLayout(view)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        top = QFrame(objectName="top")
        header = QHBoxLayout(top)
        header.setContentsMargins(24, 15, 20, 15)
        heading = QVBoxLayout()
        heading.setSpacing(2)
        self.title = label(name="heading")
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        heading.addWidget(self.title)
        heading.addWidget(label("Немецкий  →  Русский", "subtitle"))
        header.addLayout(heading, 1)
        header.addWidget(button("Предыстория…", self.edit_context, "secondary"))
        self.phrase_toggle = button("Моя фраза", self._toggle_phrase, "panelToggle")
        self.phrase_toggle.setCheckable(True)
        self.phrase_toggle.setChecked(True)
        header.addWidget(self.phrase_toggle)
        body.addWidget(top)

        self.context_hint = label(name="contextLine")
        self.context_hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        body.addWidget(self.context_hint)
        self.timeline = Timeline()
        self.timeline.painted.connect(self.transcript_painted)
        conversation = QVBoxLayout()
        conversation.setContentsMargins(0, 0, 0, 0)
        conversation.setSpacing(0)
        conversation.addWidget(self.timeline, 1)
        self.tips = QScrollArea(objectName="tips")
        self.tips.setWidgetResizable(True)
        self.tips.setFrameShape(QFrame.Shape.NoFrame)
        self.tips.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Keep both the panel's top edge and text width stable as more replies arrive.
        self.tips.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.tips.setFixedHeight(34 + 9 * self.fontMetrics().lineSpacing())
        tip_page = QWidget(objectName="tipPage")
        self.tips.setWidget(tip_page)
        self.tip_box = QVBoxLayout(tip_page)
        self.tip_box.setContentsMargins(24, 9, 24, 10)
        self.tip_box.setSpacing(2)
        self.tip_box.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.tip_heading = label(name="sectionLabel")
        self.tip_box.addWidget(self.tip_heading)
        self.tip_labels = []
        for _ in range(3):
            pair = (label(name="replyDe", wrap=True), label(name="replyRu", wrap=True))
            self.tip_labels.append(pair)
            for field in pair:
                field.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                self.tip_box.addWidget(field)
        conversation.addWidget(self.tips)
        middle = QHBoxLayout()
        middle.setSpacing(0)
        middle.addLayout(conversation, 1)
        reply_shortcut = button("Модель подсказок…", self._open_reply_settings, "quiet") if self.reply_picker else None
        self.phrase = PhrasePanel(reply_shortcut, call_mute)
        self.phrase.setFixedWidth(292)
        middle.addWidget(self.phrase)
        body.addLayout(middle, 1)

        dock = QFrame(objectName="dock")
        controls = QVBoxLayout(dock)
        controls.setContentsMargins(24, 12, 20, 14)
        controls.setSpacing(7)
        state = QHBoxLayout()
        self.state = label("Готово к запуску", "state", True)
        self.state.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        state.addWidget(self.state, 1)
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setToolTip("Уровень входящего звука")
        self.meter.setTextVisible(False)
        self.meter.setFixedSize(70, 6)
        state.addWidget(self.meter)
        controls.addLayout(state)
        actions = QHBoxLayout()
        actions.setSpacing(7)
        self.start_btn = button("Начать перевод", self._primary_action, "primary")
        self.file_btn = button("Аудиофайл…", self.choose_file, "secondary")
        self.demo_btn = button("Пробный диалог", lambda: self.start_file(str(SAMPLE)), "quiet")
        self.export_btn = button("Открыть запись", self.open_export, "quiet")
        self.rescue_btn = button("Сохранить в другую папку…", self.save_alternative, "secondary")
        actions.addWidget(self.start_btn)
        actions.addWidget(self.file_btn)
        actions.addWidget(self.demo_btn)
        actions.addWidget(self.export_btn)
        actions.addWidget(self.rescue_btn)
        actions.addStretch()
        controls.addLayout(actions)
        body.addWidget(dock)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(view, "Диалог")
        self.tabs.addTab(self._settings_page(), "Настройки")
        self.tabs.currentChanged.connect(self._tab_changed)
        self.chats.itemClicked.connect(lambda _: self.tabs.setCurrentIndex(0))
        outer.addWidget(self.tabs, 1)

    def _settings_page(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        page = QWidget()
        scroll.setWidget(page)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.setSpacing(12)
        pause_title = label("Пауза перед новой репликой", "sectionLabel")
        self.turn_pause = QDoubleSpinBox()
        self.turn_pause.setAccessibleName(pause_title.text())
        pause_title.setBuddy(self.turn_pause)
        self.turn_pause.setDecimals(1)
        self.turn_pause.setRange(.3, 10.)
        self.turn_pause.setSingleStep(.1)
        self.turn_pause.setSuffix(" с")
        self.turn_pause.setKeyboardTracking(False)
        try:
            saved_pause = float(self.preference("turnPauseSeconds", DEFAULT_TURN_PAUSE))
        except (ValueError, TypeError):
            saved_pause = DEFAULT_TURN_PAUSE
        self.turn_pause.setValue(saved_pause if .3 <= saved_pause <= 10 else DEFAULT_TURN_PAUSE)
        self.turn_pause.valueChanged.connect(self._set_turn_pause)
        layout.addWidget(pause_title)
        layout.addWidget(self.turn_pause, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(label("Если собеседник продолжит раньше, текст останется в той же карточке. "
                               "Субтитры и перевод появляются по ходу речи.", "state", wrap=True))
        if self.reply_picker is not None:
            layout.addWidget(label("Модели звонка", "heading"))
            self.speech_models = SpeechModelPicker(self.reply_picker.backend, self.reply_picker.settings)
            self.speech_models.setMaximumWidth(560)
            self.speech_models.apply_requested.connect(self._prepare)
            layout.addWidget(self.speech_models)
            layout.addSpacing(8)
            self.reply_picker.setMaximumWidth(560)
            layout.addWidget(self.reply_picker)
            layout.addSpacing(8)
        self.settings_button = button("Настройки звука и архива…", self.configure, "secondary")
        layout.addWidget(self.settings_button, alignment=Qt.AlignmentFlag.AlignLeft)
        return scroll

    def _set_turn_pause(self, seconds):
        if self.settings is not None:
            self.settings.setValue("turnPauseSeconds", seconds)
        if self.engine is not None:
            self.engine.turn_pause = seconds

    def _open_reply_settings(self):
        self.tabs.setCurrentIndex(1)
        self.tabs.currentWidget().ensureWidgetVisible(self.reply_picker.combo)
        self.reply_picker.combo.setFocus()

    def _tab_changed(self, index):
        if index == 1:
            self.phrase.disarm()

    def _toggle_phrase(self, checked):
        if not checked:
            self.phrase.disarm()
        self.phrase.setVisible(checked)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "phrase"):
            narrow = self.width() < 1020
            self.sidebar.setFixedWidth(216 if narrow else 226)
            self.phrase.setFixedWidth(260 if narrow else 292)

    def _refresh_sidebar(self):
        self.chats.blockSignals(True)
        try:
            self.chats.clear()
            for chat in self.archive.chats():
                item = self.chats.add_chat(chat)
                if self.selected == chat.id:
                    self.chats.setCurrentItem(item)
        finally:
            self.chats.blockSignals(False)

    def _on_select(self, item, _previous):
        if item is not None:
            self.tabs.setCurrentIndex(0)
            self.show_chat(item.data(Qt.ItemDataRole.UserRole), refresh_sidebar=False)

    def _history_menu(self, chat_id, point):
        menu = QMenu(self)
        rename = menu.addAction("Переименовать")
        delete = menu.addAction("Удалить")
        delete.setEnabled(self.active is None or self.active.chat_id != chat_id)
        selected = menu.exec(point)
        try:
            if selected is rename:
                self._rename_chat(chat_id)
            elif selected is delete and delete.isEnabled():
                self._delete_chat(chat_id)
        except (sqlite3.Error, OSError, KeyError) as exc:
            self._issue(f"Не удалось изменить историю диалогов. {exc}")
        finally:
            menu.deleteLater()

    def _rename_chat(self, chat_id):
        chat = self.archive.chat(chat_id)
        dialog = QInputDialog(self)
        dialog.setWindowTitle("Переименовать диалог")
        dialog.setLabelText("Название диалога")
        dialog.setTextValue(chat.title)
        dialog.findChild(QLineEdit).setMaxLength(100)
        dialog.setOkButtonText("Сохранить")
        dialog.setCancelButtonText("Отмена")
        accepted = dialog.exec()
        title = dialog.textValue().strip()
        dialog.deleteLater()
        if not accepted or not title or title == chat.title:
            return
        self.archive.rename_chat(chat_id, title)
        if self.active and self.active.chat_id == chat_id:
            self.live_title = title
        if self.selected == chat_id:
            self.title.setText(title)
            self.title.setToolTip(title)
        self._refresh_sidebar()

    def _delete_chat(self, chat_id):
        if self.active and self.active.chat_id == chat_id:
            return
        chat = self.archive.chat(chat_id)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Удалить диалог из истории?")
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(f"Удалить «{chat.title}» из истории? Из приложения будут удалены предыстория "
                    "и все реплики этого диалога. Уже сохранённые файлы Markdown останутся на диске.")
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        box.button(QMessageBox.StandardButton.Yes).setText("Удалить")
        cancel = box.button(QMessageBox.StandardButton.Cancel)
        cancel.setText("Отмена")
        box.setDefaultButton(cancel)
        result = box.exec()
        box.deleteLater()
        if result != QMessageBox.StandardButton.Yes:
            return
        self.archive.delete_chat(chat_id)
        if self.last_demo_tips and self.last_demo_tips[0] == chat_id:
            self.last_demo_tips = None
        if self.selected == chat_id:
            self.show_chat(self.active.chat_id if self.active else None)
        else:
            self._refresh_sidebar()

    def _return_live(self):
        if self.active:
            self.tabs.setCurrentIndex(0)
            self.show_chat(self.active.chat_id)

    def show_chat(self, chat_id, *, refresh_sidebar=True):
        self.selected = chat_id
        self.timeline.reset()
        self.live_header = None
        chat = self.archive.chat(chat_id) if chat_id else None
        self.title.setText(chat.title if chat else "Новый диалог")
        self.title.setToolTip(self.title.text())
        preview = (chat.goal or chat.facts or chat.questions or chat.instructions or chat.context) if chat else ""
        self.context_hint.setVisible(bool(preview))
        self.context_hint.setText("Предыстория   ·   " + " ".join(preview.split())[:110])
        self.shown_calls = self.archive.calls(chat_id) if chat_id else []
        if not self.shown_calls:
            self.timeline.empty("Начните перевод разговора",
                                "Примите звонок на компьютере и нажмите «Начать перевод».")
        for call in self.shown_calls:
            current = self.active is not None and call.id == self.active.id
            heading = self.timeline.begin_group(self._call_heading(call, current))
            if current:
                self.live_header = heading
            turns = self.live_turns.values() if current else self.archive.turns(call.id)
            for turn in turns:
                self.timeline.put(call.id, turn)
        if refresh_sidebar:
            self._refresh_sidebar()
        self._refresh_actions()
        self._show_tips()

    @staticmethod
    def _call_heading(call, current=False):
        prefix = "Текущий сеанс" if current else ("Звонок" if call.ended else "Незавершённый сеанс")
        day = datetime.fromisoformat(call.started).strftime("%d.%m.%Y   %H:%M")
        return f"{prefix}   ·   {day}"

    def _refresh_actions(self):
        engaged = self.active is not None
        current = engaged and self.active.chat_id == self.selected
        self.phrase.set_session(self.engine if current and not self.stopping else None, self.mic_selected)
        self.back.setVisible(engaged and not current)
        self.settings_button.setEnabled(not engaged)
        self._refresh_model_controls()
        self.file_btn.setVisible(not engaged)
        self.demo_btn.setVisible(not engaged and SAMPLE.is_file())
        can_start_file = not self.preparing and not self.preparation_error
        self.file_btn.setEnabled(can_start_file)
        self.demo_btn.setEnabled(can_start_file)
        self.export_btn.setVisible(not engaged and bool(self.shown_calls))
        self.rescue_btn.setVisible(self.failed_save)
        self.meter.setVisible(bool(current))
        self.start_btn.setEnabled(not self.stopping and not self.preparing)
        if self.preparation_error:
            action = "Повторить загрузку"
        elif self.failed_save:
            action = "Повторить сохранение"
        elif self.stopping:
            action = "Завершаем…"
        elif current:
            action = "Завершить"
        elif engaged:
            action = "К текущему диалогу"
        elif self.shown_calls:
            action = "Продолжить диалог"
        else:
            action = "Начать перевод"
        self.start_btn.setText(action)

    def _refresh_model_controls(self):
        if self.reply_picker is not None:
            self.reply_picker.setEnabled(not self.preparing)
            self.speech_models.set_availability(self.active is not None, self.preparing, self.reply_picker.switching)

    def new_chat(self):
        self.tabs.setCurrentIndex(0)
        if self.active:
            self.state.setText("Чтобы создать новый чат, завершите текущий сеанс.")
            self._return_live()
            return
        self.issue = ""
        self.last_demo_tips = None
        self.state.setText(self._idle_message())
        self.show_chat(None)

    def edit_context(self):
        chat = self.archive.chat(self.selected) if self.selected else None
        background = chat.background if chat else ChatBackground()
        dialog = QDialog(self)
        dialog.setWindowTitle("Предыстория диалога")
        dialog.resize(570, 570 if background.legacy else 480)
        form = QFormLayout(dialog)
        title = QLineEdit(chat.title if chat else "")
        title.setPlaceholderText("Например, финансирование курса B2")
        title.setMaxLength(100)
        form.addRow("Тема", title)
        fields = []
        for caption, text, example in (
            ("Что известно", background.facts, "Например, я сдал экзамен B1."),
            ("Чего я хочу", background.goal, "Например, получить финансирование курса B2."),
            ("Что нужно спросить", background.questions, "Например, какие документы нужны для заявки?"),
            ("Инструкции", background.instructions, "Например, отвечай коротко, на «Sie», простыми словами уровня B1."),
        ):
            field = QPlainTextEdit(text)
            field.setAccessibleName(caption)
            field.setPlaceholderText(example)
            field.setTabChangesFocus(True)
            form.addRow(caption, field)
            fields.append(field)
        if background.legacy:
            original = QPlainTextEdit(background.legacy)
            original.setTabChangesFocus(True)
            original.setAccessibleName("Прежняя предыстория")
            initial_notes = original.toPlainText()
            form.addRow("Прежняя предыстория", original)
            original.setToolTip("Можно перенести сведения в подходящие поля и очистить прежнюю заметку.")
        form.addRow("", label("В чате сохраняется весь текст. На заполненные поля вместе отводится "
                              f"до {REPLY_CONTEXT_CHARS} символов в запросе подсказок.", "subtitle", wrap=True))
        form.addRow(self._dialog_buttons(dialog))
        if not dialog.exec():
            return
        facts, goal, questions, instructions = (field.toPlainText() for field in fields)
        legacy = background.legacy
        if legacy and original.toPlainText() != initial_notes:
            legacy = original.toPlainText()
        updated = ChatBackground(facts, goal, questions, legacy, instructions)
        name = title.text().strip() or "Новый диалог"
        try:
            if self.selected is None:
                self.selected = self.archive.new_chat(name, updated).id
            else:
                self.archive.update_chat(self.selected, name, updated)
            if self.active and self.active.chat_id == self.selected:
                self.live_title = name
                if self.engine:
                    self.engine.set_context(updated)
            self.show_chat(self.selected)
        except STORAGE_ERRORS as exc:
            self._issue(f"Не удалось сохранить предысторию. {exc}")

    @staticmethod
    def _dialog_buttons(dialog):
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("Сохранить")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Отмена")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        return buttons

    def configure(self):
        if self.active:
            return
        try:
            outputs, mics = self.list_devices()
        except Exception as exc:
            outputs, mics = [], []
            self._issue(f"Не удалось получить список устройств. {exc}")
        dialog = QDialog(self)
        dialog.setWindowTitle("Настройки звука и архива")
        dialog.setMinimumWidth(480)
        form = QFormLayout(dialog)
        out = self._device_combo(outputs, self.preference("output"), "Устройство Windows по умолчанию")
        mic = self._device_combo(mics, self.preference("mic"), "Микрофон Windows по умолчанию")
        mic.addItem("Выключен", "__off__")
        if self.preference("mic") == "__off__":
            mic.setCurrentIndex(mic.count() - 1)
        form.addRow("Голос собеседника", out)
        form.addRow("Мой микрофон", mic)
        replies = QCheckBox("Предлагать ответы после паузы")
        replies.setChecked(self.offer_replies)
        form.addRow("", replies)
        folder = QLineEdit(str(self.archive.folder))
        folder.setReadOnly(True)
        folder_row = QHBoxLayout()
        folder_row.addWidget(folder)

        def choose():
            path = QFileDialog.getExistingDirectory(dialog, "Папка диалогов", folder.text())
            if path:
                folder.setText(path)

        folder_row.addWidget(button("Выбрать…", choose))
        form.addRow("Папка диалогов", folder_row)
        form.addRow(self._dialog_buttons(dialog))
        if not dialog.exec():
            return
        if Path(folder.text()) != self.archive.folder:
            try:
                other = Archive(Path(folder.text()))
            except STORAGE_ERRORS as exc:
                self._issue(f"Не удалось открыть папку. {exc}")
                return
            self.archive.close()
            self.archive = other
            self.show_chat(None)
        self.offer_replies = replies.isChecked()
        if not self.offer_replies:
            self.last_demo_tips = None
            self._show_tips()
        if self.settings is not None:
            self.settings.setValue("offerReplies", self.offer_replies)
            for key, value in (("archive", folder.text()), ("output", out.currentData()), ("mic", mic.currentData())):
                self.settings.setValue(key, value)
            self.settings.sync()
            if self.settings.status() != QSettings.Status.NoError:
                self._issue("Настройки действуют до закрытия окна. Windows не удалось сохранить их на следующий запуск.")
                return
        self.state.setText(self._idle_message() if self.preparing or self.preparation_error else "Настройки сохранены")

    @staticmethod
    def _device_combo(devices, saved, default):
        combo = QComboBox()
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.addItem(default, "")
        for _, name in devices:
            combo.addItem(name, name)
        index = combo.findData(saved)
        combo.setCurrentIndex(max(0, index))
        return combo

    def _device_indices(self):
        outputs, mics = self.list_devices()
        if not outputs:
            raise RuntimeError("Windows не показала выход WASAPI. Подключите гарнитуру или откройте аудиофайл.")

        def resolve(devices, name):
            if not name:
                return devices[0][0] if devices else None
            for index, device_name in devices:
                if device_name == name:
                    return index
            raise RuntimeError(f"Устройство «{name}» недоступно. Выберите устройство в настройках.")

        mic = self.preference("mic")
        return resolve(outputs, self.preference("output")), None if mic == "__off__" else resolve(mics, mic)

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Немецкая речь", "",
                                              "Медиафайлы (*.wav *.mp3 *.ogg *.flac *.m4a *.mp4 *.mkv);;Все файлы (*)")
        if path:
            self.start_file(path)

    def start_file(self, path):
        self._start(str(path))

    def _primary_action(self):
        if self.preparation_error:
            self._prepare()
        elif self.failed_save:
            self._finish()
        elif self.active and self.active.chat_id != self.selected:
            self._return_live()
        elif self.active:
            self._stop()
        else:
            self._start(None)

    def _start(self, path):
        if self.active or self.preparing or self.preparation_error:
            return
        self.issue = ""
        try:
            output, mic = (None, None) if path else self._device_indices()
            if not self.selected:
                title = Path(path).stem if path else "Разговор " + datetime.now().strftime("%d.%m %H:%M")
                self.selected = self.archive.new_chat(title).id
            chat = self.archive.chat(self.selected)
            self.live_title = chat.title
            self.file_mode = bool(path)
            self.mic_selected = mic is not None and not path
            self.last_demo_tips = None
            self.active = self.archive.begin_call(self.selected)
            self.live_turns = {}
            self.live_tips = []
            self.show_chat(self.selected)
            self.state.setText("Подготовка моделей…")
            self.meter.setValue(0)
            self.bridge = Bridge(self)
            self.bridge.transcript.connect(self._transcript)
            self.bridge.dictation.connect(self._dictation, Qt.ConnectionType.QueuedConnection)
            self.bridge.suggestions.connect(self._suggestions)
            self.bridge.status.connect(self._status)
            self.bridge.level.connect(self._level)
            self.bridge.problem.connect(self._problem)
            self.bridge.ended.connect(self._ended)
            self.engine = self.engine_factory(self.bridge)
            self.engine.turn_pause = self.turn_pause.value()
            if not self.offer_replies and hasattr(self.engine, "enable_suggestions"):
                self.engine.enable_suggestions = False
            if self.reply_picker is not None and self.reply_picker.switching:
                self.engine.begin_reply_model_switch()
            self.engine.start(output, mic, path, chat.background, self.archive.history(chat.id))
            self._refresh_actions()
        except Exception as exc:
            self._issue(f"Не удалось начать перевод. {exc}")
            if self.active:
                self._ended()

    def _stop(self):
        if self.engine and not self.stopping:
            self.stopping = True
            self._refresh_actions()
            self.state.setText("Завершаем распознавание последних реплик…")
            self.engine.stop()

    def _current_event(self):
        return self.active is not None and self.sender() is self.bridge

    @Slot(int, str, str, str)
    def _dictation(self, request_id, phase, russian, result):
        if self._current_event():
            self.phrase.update_phrase(request_id, phase, russian, result)

    @Slot()
    def _reply_switch_started(self):
        self._refresh_model_controls()
        if self.engine is not None:
            self.engine.begin_reply_model_switch()
        self.live_tips = []
        self.last_demo_tips = None
        self._show_tips()

    @Slot(bool)
    def _reply_switch_finished(self, ok):
        self._refresh_model_controls()
        if self.engine is not None:
            self.engine.finish_reply_model_switch(ok)

    @Slot(str, str, float, str, str, bool)
    def _transcript(self, key, role, start, original, ru, final):
        if not self._current_event():
            return
        turn = Turn(key, role, start, original, ru, final)
        self.live_turns[key] = turn
        if self.selected == self.active.chat_id:
            self.timeline.put(self.active.id, turn)
        if final:
            try:
                self.archive.save_turn(self.active.id, turn)
            except STORAGE_ERRORS as exc:
                self._issue(f"Запись приостановлена. Текст остаётся в окне. {exc}")

    @Slot(object)
    def _suggestions(self, tips):
        if self.offer_replies and self._current_event():
            generation = getattr(tips, "model_generation", None)
            if generation is not None and generation != self.engine.reply_model_generation:
                return
            display = getattr(tips, "display_generation", None)
            if display is not None and display != self.engine.reply_display_generation:
                return
            self.live_tips = list(tips or [])[:3]
            self._show_tips()

    def _show_tips(self):
        choices = []
        if self.active and self.selected == self.active.chat_id:
            choices = self.live_tips
        elif self.last_demo_tips and self.selected == self.last_demo_tips[0]:
            choices = self.last_demo_tips[1]
        if not choices or self.tip_labels[0][0].text() != choices[0][0]:
            self.tips.verticalScrollBar().setValue(0)
        self.tip_heading.setText("Варианты ответа" if self.active else "Варианты ответа к последней реплике")
        for index, labels in enumerate(self.tip_labels):
            filled = index < len(choices)
            for field, value in zip(labels, choices[index] if filled else ("", "")):
                if field.text() != value:
                    field.setText(value)
                field.setVisible(filled)
        self.tips.setVisible(bool(choices))

    @Slot(str)
    def _status(self, message):
        if self._current_event() and not self.issue:
            self.state.setText(message)

    @Slot(str)
    def _problem(self, message):
        if self._current_event():
            self._issue(message)

    def _issue(self, message):
        self.issue = message
        self.state.setText(message)
        self.state.setToolTip(message)

    @Slot(str, float)
    def _level(self, role, rms):
        if self._current_event() and role in ("remote", "Собеседник"):
            self.meter.setValue(min(100, int(max(0, rms) ** 0.5 * 150)))

    @Slot()
    def _ended(self):
        if isinstance(self.sender(), Bridge) and self.sender() is not self.bridge:
            return
        if not self.active:
            return
        self.stopping = False
        self.engine = None
        if self.bridge:
            self.bridge.deleteLater()
            self.bridge = None
        self._finish()

    def _finish(self):
        if not self.active:
            return
        try:
            self.archive.save_turns(self.active.id, self.live_turns.values())
            self.archive.finish_call(self.active.id)
        except STORAGE_ERRORS as exc:
            self.failed_save = True
            self.closing = False
            self._refresh_actions()
            self._issue(f"Не удалось сохранить запись. Текст остаётся в окне. {exc}")
            return
        self.failed_save = False
        saved_id = self.active.id
        if self.file_mode and self.live_tips:
            self.last_demo_tips = (self.active.chat_id, self.live_tips.copy())
        self.active = None
        self.live_tips = []
        self.live_turns = {}
        if self.issue.startswith(("Не удалось сохранить запись.", "Запись приостановлена.")):
            self.issue = ""
        self.shown_calls = self.archive.calls(self.selected) if self.selected else []
        if self.live_header is not None:
            saved = next(call for call in self.shown_calls if call.id == saved_id)
            self.live_header.setText(self._call_heading(saved))
            self.live_header = None
        self._refresh_sidebar()
        self._refresh_actions()
        self._show_tips()
        self.state.setText(self.issue or "Текст сохранён в папке диалогов")
        self.session_ended.emit()
        if self.closing:
            QTimer.singleShot(0, self.close)

    def save_alternative(self):
        if not self.failed_save or not self.active:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить текст разговора", "Разговор.md",
                                               "Документ Markdown (*.md)")
        if not path:
            return
        try:
            write_transcript(Path(path), self.live_title, self.active.started, self.live_turns.values())
        except OSError as exc:
            self._issue(f"Не удалось записать файл. {exc}")
            return
        self.active = None
        self.failed_save = False
        self.live_turns = {}
        self.live_tips = []
        try:
            self.show_chat(self.selected)
        except STORAGE_ERRORS:
            self._refresh_actions()
            self._show_tips()
        self._issue(f"Текст сохранён в {path}")
        self.session_ended.emit()

    def open_export(self):
        if not self.shown_calls:
            return
        call = self.shown_calls[-1]
        try:
            path = Path(call.export_path) if call.export_path else None
            if not path or not path.is_file():
                path = self.archive.export_call(call.id)
            self._open_path(path)
        except STORAGE_ERRORS as exc:
            self._issue(f"Не удалось открыть запись. {exc}")

    def _open_path(self, path):
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self._issue(f"Windows не удалось открыть {path}")

    def closeEvent(self, event: QCloseEvent):
        if self.preparing:
            event.ignore()
            self.closing = True
            self.setEnabled(False)
            self.state.setText("Завершаем подготовку моделей перед закрытием…")
        elif self.failed_save:
            event.ignore()
            self._finish()
            if not self.failed_save:
                QTimer.singleShot(0, self.close)
        elif self.active:
            event.ignore()
            self.closing = True
            self._stop()
        else:
            self.phrase.call_mute.shutdown()
            self.archive.close()
            super().closeEvent(event)
