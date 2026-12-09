import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QCoreApplication, QEvent, QObject
from PySide6.QtWidgets import QApplication

from translatephone.call_mute import CallMute


# A real pipe peer with the same protocol as the Windows helper. The gate lets
# tests release the button or close the window while its acquire call is running.
HELPER = """
import sys, time
from pathlib import Path
folder, mode = Path(sys.argv[1]), sys.argv[2]
for line in sys.stdin:
    command = line.strip()
    with (folder / "commands").open("a") as log:
        print(command, file=log)
    if (command, mode) in (("acquire", "delayed"), ("check", "delayed_check_lost")):
        while not (folder / "continue").exists():
            time.sleep(.01)
    if command == "check" and mode == "crash":
        sys.exit(2)
    if command == "acquire" and mode == "missing":
        reply = "missing"
    elif command == "check" and mode in ("lost", "delayed_check_lost"):
        reply = "lost"
    elif command == "release" and mode == "premuted":
        reply = "kept_muted"
    elif command == "release" and mode == "restore_error":
        reply = "restore_failed"
    else:
        reply = "ok"
    print(reply, flush=True)
(folder / "eof").touch()
"""


class CallMuteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.folder = Path(directory.name)
        self.addCleanup(directory.cleanup)
        self.mute = CallMute()
        self.events = []
        self.mute.acquired.connect(lambda: self.events.append(("acquired", "")))
        self.mute.failed.connect(lambda message: self.events.append(("failed", message)))
        self.mute.restored.connect(lambda result: self.events.append(("restored", result)))
        self.addCleanup(self.close)

    def wait(self, condition, *, pump=True):
        end = time.monotonic() + 4
        while not condition() and time.monotonic() < end:
            if pump:
                self.app.processEvents()
            time.sleep(.005)
        self.assertTrue(condition(), self.events)

    def close(self):
        self.mute.shutdown()
        (self.folder / "continue").touch()
        self.wait(lambda: not self.mute.busy)

    def commands(self):
        log = self.folder / "commands"
        return log.read_text().splitlines() if log.exists() else []

    def start(self, mode):
        helper = [sys.executable, "-u", "-c", HELPER, str(self.folder), mode]
        self.enterContext(patch("translatephone.call_mute.HELPER_COMMAND", helper))
        self.assertTrue(self.mute.begin())
        self.assertTrue(self.mute.busy)
        self.assertFalse(self.mute.begin())

    def test_hold_checks_until_release_and_preserves_premuted(self):
        self.start("premuted")
        self.wait(lambda: "check" in self.commands())
        self.assertEqual(self.events, [("acquired", "")])
        self.mute.release()
        self.mute.release()
        self.wait(lambda: not self.mute.busy)
        self.assertEqual(self.events[-1], ("restored", "kept_muted"))
        self.assertEqual(self.commands().count("release"), 1)

    def test_release_before_ack_suppresses_stale_acquired(self):
        self.start("delayed")
        self.wait(lambda: "acquire" in self.commands())
        self.mute.release()
        self.assertFalse(self.mute.begin())
        (self.folder / "continue").touch()
        self.wait(lambda: not self.mute.busy)
        self.assertEqual(self.events, [("restored", "ok")])
        self.assertEqual(self.commands(), ["acquire", "release"])
        self.assertTrue(self.mute.begin())
        self.wait(lambda: ("acquired", "") in self.events)
        self.mute.release()
        self.wait(lambda: not self.mute.busy)
        self.assertEqual(self.events[-1], ("restored", "ok"))

    def test_shutdown_pending_restore_without_qt_event_loop(self):
        self.start("delayed")
        self.wait(lambda: "acquire" in self.commands())
        self.mute.shutdown()
        (self.folder / "continue").touch()
        self.wait(lambda: (self.folder / "eof").exists(), pump=False)
        self.assertEqual(self.commands(), ["acquire", "release"])
        self.wait(lambda: not self.mute.busy)
        self.assertEqual(self.events, [("restored", "ok")])
        self.assertFalse(self.mute.begin())

    def test_release_suppresses_confirmation_already_waiting_for_qt(self):
        self.start("normal")
        self.wait(lambda: "check" in self.commands(), pump=False)
        self.mute.release()
        self.wait(lambda: not self.mute.busy)
        self.assertEqual(self.events, [("restored", "ok")])

    def test_destroyed_owner_still_restores_without_qt(self):
        parent = QObject()
        owned_mute = CallMute(parent)
        helper = [sys.executable, "-u", "-c", HELPER, str(self.folder), "delayed"]
        with patch("translatephone.call_mute.HELPER_COMMAND", helper):
            self.assertTrue(owned_mute.begin())
        self.wait(lambda: "acquire" in self.commands())
        parent.deleteLater()
        QCoreApplication.sendPostedEvents(parent, QEvent.Type.DeferredDelete)
        (self.folder / "continue").touch()
        self.wait(lambda: (self.folder / "eof").exists(), pump=False)
        self.assertEqual(self.commands(), ["acquire", "release"])

    def test_missing_control_reports_reason_before_restore(self):
        self.start("missing")
        self.wait(lambda: not self.mute.busy)
        self.assertEqual([name for name, _ in self.events], ["failed", "restored"])
        self.assertIn("звон", self.events[0][1].lower())
        self.assertEqual(self.events[-1], ("restored", "ok"))

    def test_crash_during_hold_does_not_confirm_restoration(self):
        self.start("crash")
        self.wait(lambda: not self.mute.busy)
        self.assertEqual([name for name, _ in self.events], ["acquired", "failed", "restored"])
        self.assertEqual(self.events[-1], ("restored", "restore_failed"))

    def test_lost_sends_failure_then_requests_restore(self):
        self.start("lost")
        self.wait(lambda: not self.mute.busy)
        self.assertEqual([name for name, _ in self.events], ["acquired", "failed", "restored"])
        self.assertEqual(self.commands(), ["acquire", "check", "release"])

    def test_lost_check_at_release_still_warns(self):
        self.start("delayed_check_lost")
        self.wait(lambda: "check" in self.commands())
        self.mute.release()
        (self.folder / "continue").touch()
        self.wait(lambda: not self.mute.busy)
        self.assertEqual([name for name, _ in self.events], ["acquired", "failed", "restored"])

    def test_unconfirmed_restore_is_reported(self):
        self.start("restore_error")
        self.wait(lambda: ("acquired", "") in self.events)
        self.mute.release()
        self.wait(lambda: not self.mute.busy)
        self.assertEqual(self.events[-1], ("restored", "restore_failed"))

    def test_slow_helper_rejects_capture_and_late_overlap(self):
        self.enterContext(patch("translatephone.call_mute.ACQUIRE_TIMEOUT", .15))
        self.enterContext(patch("translatephone.call_mute.RESTORE_TIMEOUT", .2))
        self.start("delayed")
        self.wait(lambda: not self.mute.busy)
        self.assertEqual([name for name, _ in self.events], ["failed", "restored"])
        self.assertEqual(self.events[-1], ("restored", "restore_failed"))
        self.mute.begin()
        self.wait(lambda: not self.mute.busy)
        (self.folder / "continue").touch()
        self.wait(lambda: (self.folder / "eof").exists())
        self.assertEqual(self.commands(), ["acquire", "release"])

    def test_missing_binary_leaves_microphone_untouched(self):
        with patch("translatephone.call_mute.HELPER_COMMAND", [str(self.folder / "absent.exe")]):
            self.assertTrue(self.mute.begin())
            self.wait(lambda: not self.mute.busy)
        self.assertEqual([name for name, _ in self.events], ["failed", "restored"])
        self.assertIn("PhoneLinkMute", self.events[0][1])
        self.assertEqual(self.events[-1], ("restored", "ok"))
