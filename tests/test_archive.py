import sqlite3
import tempfile
import unittest
from pathlib import Path

from translatephone.storage import Archive, Turn


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = Archive(self.root)
        self.addCleanup(self.archive.close)

    def test_continuation_preserves_calls_and_context_without_leaking_across_chats(self):
        first = self.archive.new_chat("Jobcenter", "B2")
        one = self.archive.begin_call(first.id)
        self.archive.save_turn(one.id, Turn("r1", "remote", 2.5, "Guten Tag", "Добрый день", True))
        self.archive.save_turn(one.id, Turn("m1", "self", 0.4, "Hello", "", True))
        path = self.archive.finish_call(one.id)
        self.assertEqual(self.archive.finish_call(one.id), path)
        self.assertLess(path.read_text("utf-8").index("Hello"), path.read_text("utf-8").index("Guten Tag"))
        two = self.archive.begin_call(first.id)
        self.assertNotEqual(self.archive.finish_call(two.id), path)
        fresh = self.archive.new_chat()
        self.assertEqual([], self.archive.history(fresh.id))
        with Archive(self.root) as reopened:
            self.assertEqual(["Hello", "Guten Tag"], [t["original"] for t in reopened.history(first.id)])
            self.assertEqual("B2", reopened.chat(first.id).context)
            self.assertEqual(2, len(reopened.calls(first.id)))

    def test_partial_export_failure_keeps_confirmed_text_for_retry(self):
        chat = self.archive.new_chat()
        call = self.archive.begin_call(chat.id)
        self.archive.save_turn(call.id, Turn("r", "remote", 0, "Donnerstag", "", True))
        self.archive.save_turn(call.id, Turn("r", "remote", 0, "Donnerstag", "Четверг", True))
        with self.assertRaises(OSError):
            self.archive.finish_call(call.id, destination=self.root / "missing" / "nested" / "export.md")
        text = self.archive.finish_call(call.id).read_text("utf-8")
        self.assertEqual(text.count("Donnerstag"), 1)
        self.assertIn("Четверг", text)

    def test_preexisting_free_text_remains_intact_and_separate_after_edit_and_reopen(self):
        from translatephone.storage import ChatBackground

        old_folder = self.root / "old"
        old_folder.mkdir()
        notes = "  Хочу получить допуск.\nРешения пока нет.  "
        db = sqlite3.connect(old_folder / "history.sqlite3")
        with db:
            db.execute("CREATE TABLE chats(id TEXT PRIMARY KEY, title TEXT, context TEXT, updated TEXT)")
            db.execute("INSERT INTO chats VALUES('1', 'Курс', ?, '2026-01-01')", (notes,))
        db.close()
        with Archive(old_folder) as archive:
            self.assertEqual(archive.chat("1").background, ChatBackground(legacy=notes))
            updated = ChatBackground(facts="Экзамен впереди.", goal="Получить допуск.",
                                     questions="Какие документы нужны?", legacy=notes)
            archive.update_chat("1", "Курс B2", updated)
            archive.new_chat("Новая тема")
        with Archive(old_folder) as archive:
            self.assertEqual(archive.chat("1").background, updated)
            self.assertEqual(archive.chat("1").context, notes)
            self.assertEqual(archive.chats()[0].background, ChatBackground())

    def test_existing_three_field_archive_can_store_instructions_after_upgrade(self):
        from dataclasses import replace
        folder = self.root / "previous"
        folder.mkdir()
        db = sqlite3.connect(folder / "history.sqlite3")
        db.executescript("""
            CREATE TABLE chats(id TEXT PRIMARY KEY, title TEXT, context TEXT, updated TEXT);
            INSERT INTO chats VALUES ('1','Курс','','2026-11-28');
            CREATE TABLE chat_background(chat_id TEXT PRIMARY KEY, facts TEXT, goal TEXT, questions TEXT);
            INSERT INTO chat_background VALUES ('1','B1','B2','Когда?');
        """)
        db.close()
        with Archive(folder) as archive:
            old = archive.chat("1").background
            self.assertEqual((old.facts, old.goal, old.questions, old.instructions), ("B1", "B2", "Когда?", ""))
            saved = replace(old, instructions="Обращайся на Sie.")
            archive.update_chat("1", "Курс", saved)
        with Archive(folder) as archive:
            self.assertEqual(archive.chat("1").background, saved)

    def test_resume_reads_entire_chat_excluding_drafts_and_other_topics(self):
        chat = self.archive.new_chat("Worms")
        other = self.archive.begin_call(self.archive.new_chat("Mainz").id)
        self.archive.save_turn(other.id, Turn("one", "self", 0, "Unrelated", "", True))
        for name in ("first", "second"):
            call = self.archive.begin_call(chat.id)
            self.archive.save_turns(call.id, [
                Turn(str(n), "remote", n, f"{name} {n}", "", True) for n in range(12)])
            self.archive.save_turn(call.id, Turn("draft", "remote", 40, "Not yet", "", False))
            self.archive.finish_call(call.id)
        turns = self.archive.history(chat.id)
        self.assertEqual([t["original"] for t in turns],
                         [f"{name} {n}" for name in ("first", "second") for n in range(12)])

    def test_opening_an_unfinished_snapshot_preserves_call_state(self):
        chat = self.archive.new_chat()
        call = self.archive.begin_call(chat.id)
        self.archive.save_turn(call.id, Turn("r", "remote", 0.1, "Hallo", "Здравствуйте", True))
        with Archive(self.root) as reopened:
            snapshot = reopened.export_call(call.id)
            self.assertIn("Hallo", snapshot.read_text("utf-8"))
            self.assertIsNone(reopened.calls(chat.id)[0].ended)

    def test_delete_is_atomic_and_keeps_other_chats_and_standalone_exports(self):
        target = self.archive.new_chat("Учебная тема")
        other = self.archive.new_chat("Другая тема")
        first = self.archive.begin_call(target.id)
        second = self.archive.begin_call(target.id)
        unrelated = self.archive.begin_call(other.id)
        turn = Turn("1", "self", 0, "Guten Morgen", "", True)
        for call in (first, second, unrelated):
            self.archive.save_turn(call.id, turn)
        custom = self.archive.finish_call(first.id, self.root / "my-copy.md")
        self.archive.db.execute("""
            CREATE TEMP TRIGGER interrupted BEFORE DELETE ON chats
            BEGIN SELECT RAISE(ABORT, 'simulated failure'); END
        """)
        with self.assertRaises(sqlite3.IntegrityError):
            self.archive.delete_chat(target.id)
        self.assertEqual(len(self.archive.calls(target.id)), 2)
        self.assertEqual(self.archive.turns(first.id), [turn])
        self.assertEqual(self.archive.turns(second.id), [turn])
        self.archive.db.execute("DROP TRIGGER interrupted")
        self.archive.delete_chat(target.id)
        with Archive(self.root) as reopened:
            self.assertEqual(reopened.chats(), [reopened.chat(other.id)])
            self.assertEqual(reopened.calls(target.id), [])
            self.assertEqual(reopened.turns(first.id), [])
            self.assertEqual(reopened.turns(second.id), [])
            self.assertEqual(reopened.turns(unrelated.id), [turn])
        self.assertIn(turn.original, custom.read_text("utf-8"))
