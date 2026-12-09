"""Local chat archive and human-readable, per-call Markdown exports."""

import os
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def timestamp(seconds: float) -> str:
    minutes, seconds = divmod(int(max(0, seconds)), 60)
    return f"{minutes:02d}:{seconds:02d}"


def role_label(role: str) -> str:
    return {"remote": "Собеседник", "self": "Я", "local": "Я", "mic": "Я",
            "gap": "Пропуск", "system": "Система"}.get(role, role)


@dataclass(frozen=True)
class ChatBackground:
    facts: str = ""
    goal: str = ""
    questions: str = ""
    legacy: str = ""
    instructions: str = ""


@dataclass(frozen=True)
class Chat:
    id: str
    title: str
    context: str
    updated: str
    facts: str = ""
    goal: str = ""
    questions: str = ""
    instructions: str = ""

    @property
    def background(self):
        return ChatBackground(self.facts, self.goal, self.questions, self.context, self.instructions)


@dataclass(frozen=True)
class Call:
    id: str
    chat_id: str
    started: str
    ended: str | None
    export_path: str | None


@dataclass(frozen=True)
class Turn:
    key: str
    role: str
    start: float
    original: str
    ru: str
    final: bool


def write_transcript(path: Path, title: str, started: str, turns):
    """Atomically write a readable call file, including unfinished last phrases."""
    lines = [f"# {title}", "", datetime.fromisoformat(started).strftime("%d.%m.%Y %H:%M"), ""]
    for turn in sorted(turns, key=lambda entry: entry.start):
        draft = "" if turn.final else " · предварительно"
        lines.extend([f"**{timestamp(turn.start)} · {role_label(turn.role)}{draft}**", "",
                      turn.original, ""])
        if turn.ru:
            lines.extend([f"Перевод — {turn.ru}", ""])
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".tmp",
                                         dir=path.parent, delete=False)
    try:
        with handle:
            handle.write("\n".join(lines))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, path)
    finally:
        Path(handle.name).unlink(missing_ok=True)


class Archive:
    _select_chats = """
        SELECT c.id, c.title, c.context, c.updated, COALESCE(b.facts, ''),
               COALESCE(b.goal, ''), COALESCE(b.questions, ''), COALESCE(b.instructions, '')
        FROM chats c LEFT JOIN chat_background b ON b.chat_id=c.id
    """

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.folder / "history.sqlite3", timeout=3)
        try:
            self.db.execute("PRAGMA foreign_keys = ON")
            self.db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL,
                    context TEXT NOT NULL, updated TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_background (
                    chat_id TEXT PRIMARY KEY REFERENCES chats(id) ON DELETE CASCADE,
                    facts TEXT NOT NULL, goal TEXT NOT NULL, questions TEXT NOT NULL,
                    instructions TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS calls (
                    id TEXT PRIMARY KEY, chat_id TEXT NOT NULL REFERENCES chats(id),
                    started TEXT NOT NULL, ended TEXT, export_path TEXT
                );
                CREATE INDEX IF NOT EXISTS calls_by_chat ON calls(chat_id, started);
                CREATE TABLE IF NOT EXISTS turns (
                    call_id TEXT NOT NULL REFERENCES calls(id), key TEXT NOT NULL,
                    role TEXT NOT NULL, start REAL NOT NULL, original TEXT NOT NULL,
                    ru TEXT NOT NULL, final INTEGER NOT NULL,
                    PRIMARY KEY (call_id, key)
                );
            """)
            columns = {row[1] for row in self.db.execute("PRAGMA table_info(chat_background)")}
            if "instructions" not in columns:
                self.db.execute("ALTER TABLE chat_background ADD COLUMN instructions TEXT NOT NULL DEFAULT ''")
            self.db.commit()
        except Exception:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def new_chat(self, title="Новый диалог", context="") -> Chat:
        background = context if isinstance(context, ChatBackground) else ChatBackground(legacy=context)
        chat = Chat(uuid4().hex, title, background.legacy, _now(),
                    background.facts, background.goal, background.questions, background.instructions)
        with self.db:
            self.db.execute("INSERT INTO chats (id, title, context, updated) VALUES (?, ?, ?, ?)",
                            (chat.id, chat.title, chat.context, chat.updated))
            if isinstance(context, ChatBackground):
                self._save_background(chat.id, context)
        return chat

    def _save_background(self, chat_id, background):
        self.db.execute("""
            INSERT INTO chat_background(chat_id, facts, goal, questions, instructions) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(chat_id) DO UPDATE SET
                facts=excluded.facts, goal=excluded.goal, questions=excluded.questions,
                instructions=excluded.instructions
        """, (chat_id, background.facts, background.goal, background.questions, background.instructions))

    def update_chat(self, chat_id, title, context):
        with self.db:
            if isinstance(context, ChatBackground):
                self._save_background(chat_id, context)
                text = context.legacy
            else:
                text = context.strip()
            self.db.execute("UPDATE chats SET title=?, context=? WHERE id=?",
                            (title.strip() or "Новый диалог", text, chat_id))

    def rename_chat(self, chat_id, title):
        with self.db:
            self.db.execute("UPDATE chats SET title=? WHERE id=?", (title, chat_id))

    def delete_chat(self, chat_id):
        """Delete only database history. Standalone Markdown snapshots belong to the user."""
        with self.db:
            self.db.execute("DELETE FROM turns WHERE call_id IN (SELECT id FROM calls WHERE chat_id=?)",
                            (chat_id,))
            self.db.execute("DELETE FROM calls WHERE chat_id=?", (chat_id,))
            self.db.execute("DELETE FROM chats WHERE id=?", (chat_id,))

    def chat(self, chat_id) -> Chat:
        row = self.db.execute(self._select_chats + " WHERE c.id=?", (chat_id,)).fetchone()
        if row is None:
            raise KeyError(chat_id)
        return Chat(*row)

    def chats(self) -> list[Chat]:
        return [Chat(*row) for row in self.db.execute(self._select_chats + " ORDER BY c.updated DESC")]

    def begin_call(self, chat_id) -> Call:
        call = Call(uuid4().hex, chat_id, _now(), None, None)
        with self.db:
            self.db.execute("INSERT INTO calls (id, chat_id, started) VALUES (?, ?, ?)",
                            (call.id, chat_id, call.started))
            self.db.execute("UPDATE chats SET updated=? WHERE id=?", (call.started, chat_id))
        return call

    def calls(self, chat_id) -> list[Call]:
        query = "SELECT * FROM calls WHERE chat_id=? ORDER BY started"
        return [Call(*row) for row in self.db.execute(query, (chat_id,))]

    def turns(self, call_id) -> list[Turn]:
        query = "SELECT key, role, start, original, ru, final FROM turns WHERE call_id=? ORDER BY start, rowid"
        return [Turn(*row) for row in self.db.execute(query, (call_id,))]

    def save_turn(self, call_id, turn: Turn):
        self.save_turns(call_id, (turn,))

    def save_turns(self, call_id, turns):
        rows = ((call_id, t.key, t.role, t.start, t.original, t.ru, t.final) for t in turns)
        with self.db:
            self.db.executemany("""
                INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(call_id, key) DO UPDATE SET
                    role=excluded.role, start=excluded.start, original=excluded.original,
                    ru=excluded.ru, final=excluded.final
            """, rows)

    def history(self, chat_id, limit=None) -> list[dict]:
        """Resume with every confirmed spoken turn belonging to this chat."""
        rows = self.db.execute("""
            SELECT role, original, ru FROM turns JOIN calls ON calls.id=turns.call_id
            WHERE calls.chat_id=? AND final=1 AND role NOT IN ('gap', 'system', 'Система', 'Пропуск')
            ORDER BY calls.started DESC, turns.start DESC, turns.rowid DESC LIMIT ?
        """, (chat_id, -1 if limit is None else limit)).fetchall()
        return [dict(role=role, original=original, ru=ru, translation=ru)
                for role, original, ru in reversed(rows)]

    def export_call(self, call_id, destination: Path | None = None) -> Path:
        """Write a snapshot without changing the state of a recovered or active call."""
        row = self.db.execute("SELECT * FROM calls WHERE id=?", (call_id,)).fetchone()
        if row is None:
            raise KeyError(call_id)
        call = Call(*row)
        started = datetime.fromisoformat(call.started)
        default_name = f"{started:%Y-%m-%d_%H-%M-%S}_{call.id[:12]}.md"
        path = Path(destination or call.export_path or (self.folder / default_name))
        chat = self.chat(call.chat_id)
        write_transcript(path, chat.title, call.started, self.turns(call_id))
        return path

    def finish_call(self, call_id, destination: Path | None = None) -> Path:
        """Publish the export before marking it complete. A failed export can be retried."""
        path = self.export_call(call_id, destination)
        with self.db:
            self.db.execute("UPDATE calls SET ended=COALESCE(ended,?), export_path=? WHERE id=?",
                            (_now(), str(path), call_id))
        return path
