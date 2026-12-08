"""Fingerprint-aware answer cache + query metrics (same SQLite file, separate tables).

Key = sha256(normalised question | corpus fingerprint | scope | LLM | embedder | prompt version).
Because the fingerprint is derived from document *content hashes*, adding, removing or editing
any document in scope changes the key: stale answers become unreachable on their own, with no
manual clearing. Web answers are cached with a short TTL; docs/general answers have none.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

from .guardrails import redact_pii

SCHEMA = """
CREATE TABLE IF NOT EXISTS qa_cache(
  key TEXT PRIMARY KEY, payload TEXT NOT NULL, route TEXT, created REAL, expires REAL, hits INTEGER DEFAULT 0, last_used REAL);
CREATE TABLE IF NOT EXISTS queries(
  id INTEGER PRIMARY KEY, ts REAL, route TEXT, latency_ms INTEGER, from_cache INTEGER,
  n_sources INTEGER, support REAL, flagged INTEGER, question TEXT);
"""


def make_key(question: str, fingerprint: str, scope: str, llm: str, embedder: str, prompt_version: str) -> str:
    raw = "\x1f".join([" ".join(question.lower().split()), fingerprint, scope, llm, embedder, prompt_version])
    return hashlib.sha256(raw.encode()).hexdigest()


class AnswerCache:
    def __init__(self, path: Path | str, max_entries: int = 2000):
        self.max_entries = max_entries
        self.lock = threading.RLock()
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("PRAGMA journal_mode=WAL;" + SCHEMA)

    def get(self, key: str) -> dict | None:
        now = time.time()
        with self.lock, self.db:
            r = self.db.execute("SELECT payload, expires FROM qa_cache WHERE key=?", (key,)).fetchone()
            if not r:
                return None
            if r["expires"] and r["expires"] < now:
                self.db.execute("DELETE FROM qa_cache WHERE key=?", (key,))
                return None
            self.db.execute("UPDATE qa_cache SET hits=hits+1, last_used=? WHERE key=?", (now, key))
        return json.loads(r["payload"])

    def put(self, key: str, payload: dict, route: str, ttl: int = 0) -> None:
        now = time.time()
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO qa_cache(key,payload,route,created,expires,hits,last_used) VALUES(?,?,?,?,?,0,?)",
                (key, json.dumps(payload, ensure_ascii=False), route, now, now + ttl if ttl else 0, now),
            )
            over = self.db.execute("SELECT COUNT(*) FROM qa_cache").fetchone()[0] - self.max_entries
            if over > 0:  # LRU eviction
                self.db.execute("DELETE FROM qa_cache WHERE key IN (SELECT key FROM qa_cache ORDER BY last_used ASC LIMIT ?)", (over,))

    def clear(self) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM qa_cache")

    def log_query(self, question: str, route: str, latency_ms: int, from_cache: bool, n_sources: int, support: float, flagged: bool) -> None:
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO queries(ts,route,latency_ms,from_cache,n_sources,support,flagged,question) VALUES(?,?,?,?,?,?,?,?)",
                (time.time(), route, latency_ms, int(from_cache), n_sources, support, int(flagged), redact_pii(question)[:300]),
            )

    def summary(self) -> dict:
        with self.lock:
            q = self.db.execute("SELECT COUNT(*) n, AVG(latency_ms) lat, SUM(from_cache) hits FROM queries").fetchone()
            routes = {r["route"]: r["n"] for r in self.db.execute("SELECT route, COUNT(*) n FROM queries GROUP BY route")}
            entries = self.db.execute("SELECT COUNT(*) FROM qa_cache").fetchone()[0]
        n = q["n"] or 0
        return {
            "queries": n,
            "avg_latency_ms": round(q["lat"] or 0),
            "cache_hit_rate": round((q["hits"] or 0) / n, 3) if n else 0.0,
            "routes": routes,
            "cache_entries": entries,
        }
