"""Start the local desktop application."""
import argparse
import sys

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from .audio import list_devices
from .engine import Engine
from .model_picker import ReplyModelPicker, startup_models
from .models import REPLY_MODELS
from .ui import MainWindow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reply-model", choices=REPLY_MODELS, help="Модель подсказок для этого запуска.")
    options, qt_args = parser.parse_known_args()
    app = QApplication([sys.argv[0], *qt_args])
    app.setOrganizationName("TranslatePhone")
    app.setApplicationName("TranslatePhone")
    settings = QSettings("TranslatePhone", "Desktop")
    try:
        picker = ReplyModelPicker(startup_models(settings, reply_override=options.reply_model), settings)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        replies_installed = picker.combo.count() > 0
        window = MainWindow(lambda bridge: Engine(bridge, picker.models, enable_suggestions=replies_installed),
                            list_devices, prepare_models=lambda: picker.models.prepare(), reply_picker=picker)
        window.show()
        return app.exec()
    finally:
        picker.models.close()
        picker.wait_for_switch()


if __name__ == "__main__":
    sys.exit(main())
