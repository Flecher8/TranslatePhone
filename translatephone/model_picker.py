"""Desktop model selection, activation and saved preferences."""

import threading

from PySide6.QtCore import QSettings, Qt, Signal, Slot
from PySide6.QtWidgets import QComboBox, QVBoxLayout, QWidget

from .models import (
    DEFAULT_ASR_MODEL, DEFAULT_REPLY_MODEL, DEFAULT_TRANSLATION_MODEL, ROOT, Models,
    installed_asr_models, installed_reply_models, installed_translation_models,
)
from .ui_widgets import button, label


def _initial_model(installed, saved, default):
    if saved in installed:
        return saved
    if default in installed:
        return default
    return next(iter(installed), default)


def initial_reply_model(installed, saved, override=None):
    if override is not None:
        if override not in installed:
            raise ValueError(f"Модель подсказок {override} не установлена.")
        return override
    return _initial_model(installed, saved, DEFAULT_REPLY_MODEL)


def startup_models(settings, *, root=ROOT, reply_override=None):
    return Models(
        root=root,
        reply_model=initial_reply_model(installed_reply_models(root), settings.value("replyModel"), reply_override),
        asr_model=_initial_model(installed_asr_models(root), settings.value("asrModel"), DEFAULT_ASR_MODEL),
        translation_model=_initial_model(installed_translation_models(root), settings.value("translationModel"),
                                         DEFAULT_TRANSLATION_MODEL),
    )


class DesktopModels:
    def __init__(self, models):
        self.current = models

    def replace(self, asr, translation):
        """Called only between sessions on the preparation worker."""
        old = self.current
        root, reply = old.root, old.reply_model
        # The constructor creates handles only. Keep a retryable previous configuration
        # even if the new constructor or the rollback warmup fails.
        previous = Models(root=root, reply_model=reply, asr_model=old.asr_model,
                          translation_model=old.translation_model)
        old.close()
        self.current = previous
        candidate = None
        try:
            candidate = Models(root=root, reply_model=reply, asr_model=asr, translation_model=translation)
            candidate.prepare()
        except Exception as exc:
            if candidate is not None:
                candidate.close()
            try:
                previous.prepare()
            except Exception as fallback:
                raise RuntimeError(f"Ошибка новых моделей — {exc}. Ошибка восстановления прежних — {fallback}.") from fallback
            return f"Не удалось применить модели. {exc}. Прежние модели готовы к работе."
        self.current = candidate
        previous.close()
        return ""


class SpeechModelPicker(QWidget):
    apply_requested = Signal(str, str)

    def __init__(self, backend, settings):
        super().__init__()
        self.backend = backend
        self.settings = settings
        models = backend.current
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        self.asr = self._selector(layout, "Распознавание немецкой речи", installed_asr_models(models.root),
                                  models.asr_model, DEFAULT_ASR_MODEL)
        layout.addSpacing(10)
        self.translation = self._selector(layout, "Перевод с немецкого на русский",
                                          installed_translation_models(models.root), models.translation_model,
                                          DEFAULT_TRANSLATION_MODEL)
        layout.addSpacing(6)
        self.apply = button("Применить модели", self._apply, "primary")
        layout.addWidget(self.apply, alignment=Qt.AlignmentFlag.AlignLeft)
        self.hint = label(name="state", wrap=True)
        layout.addWidget(self.hint)
        self.result = label(name="state", wrap=True)
        self.result.hide()
        layout.addWidget(self.result)
        self.asr.currentIndexChanged.connect(self._selection_changed)
        self.translation.currentIndexChanged.connect(self._selection_changed)
        self.set_availability(False, False, False)

    @staticmethod
    def _selector(layout, caption, choices, selected, default):
        title = label(caption, "sectionLabel")
        combo = QComboBox()
        combo.setAccessibleName(caption)
        title.setBuddy(combo)
        combo.setPlaceholderText("Нет установленных моделей")
        combo.addItems(choices)
        combo.setCurrentIndex(combo.findText(selected))
        layout.addWidget(title)
        layout.addWidget(combo)
        layout.addWidget(label(f"По умолчанию — {default}", "subtitle", wrap=True))
        return combo

    def set_availability(self, active, preparing, reply_switch):
        self.available = not (active or preparing or reply_switch)
        self.asr.setEnabled(self.available and self.asr.count() > 1)
        self.translation.setEnabled(self.available and self.translation.count() > 1)
        if active:
            hint = "Распознаватель и переводчик можно сменить после завершения сеанса."
        elif preparing or reply_switch:
            hint = "Идёт загрузка моделей…"
        else:
            hint = "Нажмите «Применить модели», чтобы загрузить выбранную пару для следующего звонка."
        self.hint.setText(hint)
        self._update_apply()

    def _update_apply(self):
        selected = self.asr.currentText(), self.translation.currentText()
        current = self.backend.current
        changed = selected != (current.asr_model, current.translation_model)
        self.apply.setEnabled(self.available and all(selected) and changed)

    def _selection_changed(self):
        self.result.hide()
        self._update_apply()

    def _apply(self):
        self.apply_requested.emit(self.asr.currentText(), self.translation.currentText())

    def finished(self, error, warning):
        models = self.backend.current
        self.asr.setCurrentIndex(self.asr.findText(models.asr_model))
        self.translation.setCurrentIndex(self.translation.findText(models.translation_model))
        message = error or warning or "Модели загружены."
        if not (error or warning) and self.settings is not None:
            self.settings.setValue("asrModel", models.asr_model)
            self.settings.setValue("translationModel", models.translation_model)
            self.settings.sync()
            if self.settings.status() != QSettings.Status.NoError:
                message = "Модели загружены. Windows не удалось сохранить выбор для следующего запуска."
        self.show_result(message)

    def show_result(self, message):
        self.result.setText(message)
        self.result.setVisible(bool(message))


class ReplyModelPicker(QWidget):
    switch_started = Signal()
    switch_finished = Signal(bool)
    _load_result = Signal(str)

    def __init__(self, models, settings):
        super().__init__()
        self.backend = DesktopModels(models)
        self.settings = settings
        self.switching = False
        self.worker = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        title = label("Модель подсказок", "sectionLabel")
        layout.addWidget(title)
        self.combo = QComboBox()
        self.combo.setAccessibleName(title.text())
        title.setBuddy(self.combo)
        for name in installed_reply_models(models.root):
            title_text = "OpenAI gpt-oss-20b" if name == "gpt-oss-20b" else name
            self.combo.addItem(title_text, name)
        self.combo.setCurrentIndex(self.combo.findData(models.reply_model))
        self.combo.setEnabled(self.combo.count() > 1)
        layout.addWidget(self.combo)
        layout.addWidget(label(f"По умолчанию — {DEFAULT_REPLY_MODEL}", "subtitle", wrap=True))
        layout.addWidget(label("Выбранная модель подсказок загружается сразу, в том числе во время звонка.",
                               "state", wrap=True))
        self.status = label(name="state", wrap=True)
        layout.addWidget(self.status)
        self._status("Модели подсказок не установлены." if not self.combo.count() else "")
        self.combo.activated.connect(self._choose)
        self._load_result.connect(self._loaded)

    @property
    def models(self):
        return self.backend.current

    def _status(self, message):
        self.status.setText(message)
        self.status.setVisible(bool(message))

    @Slot(int)
    def _choose(self, index):
        name = self.combo.itemData(index)
        if not self.isEnabled() or self.switching or name == self.models.reply_model:
            return
        self.switching = True
        self.combo.setEnabled(False)
        self._status(f"Загружается {self.combo.itemText(index)}…")
        self.switch_started.emit()

        def load():
            try:
                self.models.switch_reply_model(name)
            except Exception as exc:
                self._load_result.emit(str(exc) or type(exc).__name__)
            else:
                self._load_result.emit("")

        self.worker = threading.Thread(target=load, name="reply-model-switch")
        self.worker.start()

    @Slot(str)
    def _loaded(self, error):
        self.switching = False
        selected = self.models.reply_model
        self.combo.setCurrentIndex(self.combo.findData(selected))
        self.combo.setEnabled(self.combo.count() > 1)
        message = ""
        if error:
            message = f"{error} Выбрана {self.combo.currentText()}."
        elif self.settings is not None:
            self.settings.setValue("replyModel", selected)
            self.settings.sync()
            if self.settings.status() != QSettings.Status.NoError:
                message = "Модель выбрана для этого запуска. Не удалось сохранить выбор в Windows."
        self._status(message)
        self.switch_finished.emit(not error)

    def wait_for_switch(self):
        if self.worker is not None:
            self.worker.join()
