"""Hold the Windows Phone Link call mute through a single helper process."""

import os
import subprocess
import time
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread

from PySide6.QtCore import QCoreApplication, QObject, QTimer, Signal


HELPER_COMMAND = [str(Path(__file__).resolve().parents[1] / "runtime" / "PhoneLinkMute.exe")]
CHECK_INTERVAL = .18
CHECK_TIMEOUT = .8
ACQUIRE_TIMEOUT = 3.
RESTORE_TIMEOUT = 4.
RESTORE_RESULTS = {"ok", "kept_muted", "lost", "restore_failed"}

MISSING = ("Откройте окно текущего звонка в «Связи с телефоном» и проверьте, "
           "видна ли кнопка микрофона. Можно ввести фразу с клавиатуры.")
UNVERIFIED = ("Не удалось подтвердить выключение микрофона звонка. "
              "Проверьте его в «Связи с телефоном» или введите фразу с клавиатуры.")
LOST = ("Диктовка остановлена. Состояние микрофона звонка больше не подтверждено. "
        "Проверьте микрофон в «Связи с телефоном».")


class _Hold:
    """Own both pipes independently of the window and the Qt event loop."""

    def __init__(self):
        self.stop = Event()
        self.events = SimpleQueue()
        self.process = None
        self.buffer = bytearray()
        self.pending = None
        self.attempted = False
        self.failure_reported = False

    def release(self):
        self.stop.set()

    def _reply(self, deadline, *, interruptible):
        while time.monotonic() < deadline:
            if interruptible and self.stop.is_set():
                return None
            line, separator, remainder = self.buffer.partition(b"\n")
            if separator:
                self.buffer = remainder
                return line.rstrip(b"\r").decode("ascii")
            if len(self.buffer) > 64:
                raise ValueError("Invalid helper response")
            try:
                chunk = os.read(self.process.stdout.fileno(), 128)
            except BlockingIOError:
                if interruptible:
                    self.stop.wait(.015)
                else:
                    time.sleep(.015)
                continue
            if not chunk:
                raise EOFError
            self.buffer.extend(chunk)
        raise TimeoutError

    def _command(self, command, timeout):
        self.pending = command
        self.process.stdin.write(command)
        reply = self._reply(time.monotonic() + timeout, interruptible=True)
        if reply is not None:
            self.pending = None
        return reply

    def _monitor(self):
        self.attempted = True
        result = self._command(b"acquire\n", ACQUIRE_TIMEOUT)
        if result is None:
            return
        if result != "ok":
            self.fail(MISSING if result == "missing" else UNVERIFIED)
            return
        self.events.put(("acquired", ""))
        while not self.stop.wait(CHECK_INTERVAL):
            result = self._command(b"check\n", CHECK_TIMEOUT)
            if result is None:
                return
            if result != "ok":
                self.fail(LOST)
                return

    def fail(self, message):
        self.stop.set()
        if not self.failure_reported:
            self.failure_reported = True
            self.events.put(("failed", message))

    def _restore(self):
        # Queue release even if acquire/check hasn't returned. EOF is a second
        # cleanup path in the helper, including when the Python process exits.
        try:
            if self.attempted:
                self.process.stdin.write(b"release\n")
        finally:
            self.process.stdin.close()
        if not self.attempted:
            return "ok"
        deadline = time.monotonic() + RESTORE_TIMEOUT
        if self.pending is not None:
            pending_result = self._reply(deadline, interruptible=False)
            if self.pending == b"check\n" and pending_result != "ok":
                self.fail(LOST)
        result = self._reply(deadline, interruptible=False)
        return result if result in RESTORE_RESULTS else "restore_failed"

    def run(self, command):
        result = "ok"
        try:
            self.process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                bufsize=0, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            os.set_blocking(self.process.stdout.fileno(), False)
            if not self.stop.is_set():
                self._monitor()
        except FileNotFoundError:
            self.fail("Отсутствует PhoneLinkMute.exe. Запустите tools/build_launcher.ps1 "
                      "или введите фразу с клавиатуры.")
        except (OSError, EOFError, ValueError):
            if not self.stop.is_set():
                self.fail("Помощник управления микрофоном не отвечает. Проверьте значок "
                          "микрофона в окне звонка и введите фразу с клавиатуры.")
        finally:
            self.stop.set()
            if self.process is not None:
                try:
                    result = self._restore()
                except (OSError, EOFError, ValueError):
                    result = "restore_failed" if self.attempted else "ok"
                # Typically EOF exits the helper immediately. After a timeout it
                # may still be in a Windows UIA call. Leave it alive to restore.
                try:
                    self.process.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    pass
            self.events.put(("restored", result))
            if self.process is not None:
                self.process.wait()
                self.process.stdout.close()


class CallMute(QObject):
    acquired = Signal()
    failed = Signal(str)
    restored = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hold = None
        self._previous = None
        self._closed = False
        self._timer = QTimer(self)
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._report)
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.shutdown)

    @property
    def busy(self):
        return self._hold is not None

    def begin(self):
        if self._closed or self.busy:
            return False
        hold = self._hold = _Hold()
        self.destroyed.connect(hold.release)
        if self._previous is not None and self._previous.poll() is None:
            hold.fail("Помощник ещё завершает предыдущее переключение. "
                      "Проверьте микрофон звонка и пока введите фразу с клавиатуры.")
            hold.events.put(("restored", "restore_failed"))
        else:
            self._previous = None
            Thread(target=hold.run, args=(HELPER_COMMAND,), name="PhoneLink mute", daemon=True).start()
        self._timer.start()
        return True

    def release(self):
        if self._hold is not None:
            self._hold.release()

    def shutdown(self):
        self._closed = True
        self.release()

    def _report(self):
        hold = self._hold
        while hold is not None and self._hold is hold:
            try:
                event, value = hold.events.get_nowait()
            except Empty:
                return
            if event == "acquired":
                if not hold.stop.is_set():
                    self.acquired.emit()
            elif event == "failed":
                self.failed.emit(value)
            elif event == "restored":
                self._timer.stop()
                self.destroyed.disconnect(hold.release)
                if hold.process is not None:
                    self._previous = hold.process
                self._hold = None
                self.restored.emit(value)
