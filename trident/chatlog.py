"""Persistent chat history, grouped by the documents that were active when each exchange happened.

A "scope" is the sorted set of active document names. When a new document is indexed the active scope
changes, the previous conversation stays stored under the old document name(s) and a fresh one starts.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_log(
  id INTEGER PRIMARY KEY, ts REAL, scope TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL, meta TEXT DEFAULT '{}');
CREATE INDEX IF NOT EXISTS chat_scope ON chat_log(scope, id);
"""
SEP = "\x1f"


def scope_of(names: list[str]) -> str:
    return SEP.join(sorted(names))


def label_of(scope: str) -> str:
    return ", ".join(scope.split(SEP)) if scope else "No document (web / general)"


@dataclass
class ChatGroup:
    scope: str
    label: str
    count: int
    last_ts: float
    questions: list[str]


class ChatLog:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("PRAGMA journal_mode=WAL;" + SCHEMA)

    def add(self, scope: str, question: str, answer: str, meta: dict | None = None) -> None:
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO chat_log(ts,scope,question,answer,meta) VALUES(?,?,?,?,?)",
                (time.time(), scope, question, answer, json.dumps(meta or {}, ensure_ascii=False, default=str)),
            )

    def load(self, scope: str) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT question, answer, meta FROM chat_log WHERE scope=? ORDER BY id", (scope,)).fetchall()
        return [{"question": r["question"], "answer": r["answer"], "meta": json.loads(r["meta"] or "{}")} for r in rows]

    def groups(self, exclude: str | None = None) -> list[ChatGroup]:
        """Conversations grouped by document set, most recently used first."""
        with self.lock:
            rows = self.db.execute("SELECT scope, COUNT(*) n, MAX(ts) last FROM chat_log GROUP BY scope ORDER BY last DESC").fetchall()
            out = []
            for r in rows:
                if exclude is not None and r["scope"] == exclude:
                    continue
                qs = [x[0] for x in self.db.execute("SELECT question FROM chat_log WHERE scope=? ORDER BY id DESC LIMIT 5", (r["scope"],))]
                out.append(ChatGroup(r["scope"], label_of(r["scope"]), r["n"], r["last"], qs))
        return out

    def delete(self, scope: str) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM chat_log WHERE scope=?", (scope,))

    def clear(self) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM chat_log")
