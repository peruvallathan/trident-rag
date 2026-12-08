"""SQLite storage: documents, chunks, FTS5 (BM25) index and float32 embeddings.

Why SQLite + numpy instead of a vector database: zero native build steps (pip-installable
anywhere), single-file backup, ACID, and exact (not approximate) cosine search, which is
fast and perfectly accurate up to roughly 100k chunks. Past that, swap `dense_search`
for an ANN index; the rest of the system does not change.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .chunking import Chunk
from .textutil import STOPWORDS, est_tokens, lex_tokens

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS docs(
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, kind TEXT, sha256 TEXT NOT NULL UNIQUE,
  source TEXT DEFAULT '', n_chunks INTEGER, created REAL, meta TEXT DEFAULT '{}');
CREATE INDEX IF NOT EXISTS docs_name ON docs(name);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
  ord INTEGER NOT NULL, text TEXT NOT NULL, ctx TEXT DEFAULT '', meta TEXT DEFAULT '{}',
  ntok INTEGER, h TEXT, emb BLOB);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id, ord);
CREATE INDEX IF NOT EXISTS chunks_h ON chunks(h);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(body, tokenize='unicode61 remove_diacritics 2');
"""


@dataclass
class DocInfo:
    id: int
    name: str
    kind: str
    sha256: str
    source: str
    n_chunks: int
    created: float
    meta: dict


@dataclass
class ChunkRow:
    id: int
    doc_id: int
    doc_name: str
    ord: int
    text: str
    ctx: str
    meta: dict
    ntok: int


def content_hash(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def chunk_hash(model: str, index_text: str) -> str:
    return hashlib.sha256(f"{model}\x00{index_text}".encode()).hexdigest()


def fts_query(question: str) -> str | None:
    toks = [t for t in lex_tokens(question)]
    kept = [t for t in toks if t not in STOPWORDS] or toks
    kept = list(dict.fromkeys(kept))[:24]
    if not kept:
        return None
    return " OR ".join('"' + t.replace('"', "") + '"' for t in kept)


class Store:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._version = 0
        self._mat: tuple[tuple[int, int], np.ndarray, np.ndarray, np.ndarray] | None = None

    # ---- meta ----------------------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        with self.lock:
            r = self.db.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        return r["v"] if r else None

    def set_meta(self, key: str, value: str) -> None:
        with self.lock, self.db:
            self.db.execute("INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (key, value))

    # ---- documents -----------------------------------------------------------------
    def _doc(self, r: sqlite3.Row) -> DocInfo:
        return DocInfo(r["id"], r["name"], r["kind"], r["sha256"], r["source"], r["n_chunks"], r["created"], json.loads(r["meta"] or "{}"))

    def list_documents(self) -> list[DocInfo]:
        with self.lock:
            return [self._doc(r) for r in self.db.execute("SELECT * FROM docs ORDER BY created DESC, id DESC")]

    def find_by_sha(self, sha: str) -> DocInfo | None:
        with self.lock:
            r = self.db.execute("SELECT * FROM docs WHERE sha256=?", (sha,)).fetchone()
        return self._doc(r) if r else None

    def find_by_name(self, name: str) -> list[DocInfo]:
        with self.lock:
            return [self._doc(r) for r in self.db.execute("SELECT * FROM docs WHERE name=?", (name,))]

    def reusable_embeddings(self, hashes: Iterable[str]) -> dict[str, np.ndarray]:
        hs = list(set(hashes))
        out: dict[str, np.ndarray] = {}
        with self.lock:
            for i in range(0, len(hs), 500):
                part = hs[i : i + 500]
                q = f"SELECT h, emb FROM chunks WHERE h IN ({','.join('?' * len(part))}) AND emb IS NOT NULL"
                for r in self.db.execute(q, part):
                    out.setdefault(r["h"], np.frombuffer(r["emb"], dtype=np.float32))
        return out

    def add_document(self, name: str, kind: str, sha: str, source: str, chunks: Sequence[Chunk], hashes: Sequence[str], embs: np.ndarray, meta: dict | None = None) -> int:
        assert len(chunks) == len(hashes) == len(embs)
        with self.lock, self.db:
            cur = self.db.execute(
                "INSERT INTO docs(name,kind,sha256,source,n_chunks,created,meta) VALUES(?,?,?,?,?,?,?)",
                (name, kind, sha, source, len(chunks), time.time(), json.dumps(meta or {}, ensure_ascii=False)),
            )
            doc_id = int(cur.lastrowid)
            for i, (c, h, e) in enumerate(zip(chunks, hashes, embs)):
                cc = self.db.execute(
                    "INSERT INTO chunks(doc_id,ord,text,ctx,meta,ntok,h,emb) VALUES(?,?,?,?,?,?,?,?)",
                    (doc_id, i, c.text, c.ctx, json.dumps(c.meta, ensure_ascii=False), est_tokens(c.text), h, np.asarray(e, np.float32).tobytes()),
                )
                self.db.execute(
                    "INSERT INTO chunks_fts(rowid, body) VALUES(?,?)",
                    (cc.lastrowid, " ".join(lex_tokens(c.index_text))),
                )
        self._version += 1
        return doc_id

    def delete_document(self, doc_id: int) -> bool:
        with self.lock, self.db:
            ids = [r[0] for r in self.db.execute("SELECT id FROM chunks WHERE doc_id=?", (doc_id,))]
            self.db.executemany("DELETE FROM chunks_fts WHERE rowid=?", [(i,) for i in ids])
            n = self.db.execute("DELETE FROM docs WHERE id=?", (doc_id,)).rowcount
        self._version += 1
        return n > 0

    def clear(self) -> None:
        for d in self.list_documents():
            self.delete_document(d.id)

    # ---- fingerprints --------------------------------------------------------------
    def fingerprint(self, doc_ids: Sequence[int] | None = None) -> str:
        """Hash of the *content* of the searched corpus; changes whenever any document does."""
        with self.lock:
            if doc_ids is None:
                rows = self.db.execute("SELECT sha256 FROM docs ORDER BY sha256").fetchall()
            else:
                q = f"SELECT sha256 FROM docs WHERE id IN ({','.join('?' * len(doc_ids))}) ORDER BY sha256" if doc_ids else "SELECT sha256 FROM docs WHERE 0"
                rows = self.db.execute(q, list(doc_ids)).fetchall()
        return hashlib.sha256("|".join(r[0] for r in rows).encode()).hexdigest()[:16]

    # ---- chunk access --------------------------------------------------------------
    def _row(self, r: sqlite3.Row) -> ChunkRow:
        return ChunkRow(r["id"], r["doc_id"], r["doc_name"], r["ord"], r["text"], r["ctx"], json.loads(r["meta"] or "{}"), r["ntok"])

    _SEL = "SELECT c.id,c.doc_id,d.name AS doc_name,c.ord,c.text,c.ctx,c.meta,c.ntok FROM chunks c JOIN docs d ON d.id=c.doc_id"

    def get_chunks(self, ids: Sequence[int]) -> dict[int, ChunkRow]:
        if not ids:
            return {}
        with self.lock:
            rows = self.db.execute(f"{self._SEL} WHERE c.id IN ({','.join('?' * len(ids))})", list(ids)).fetchall()
        return {r["id"]: self._row(r) for r in rows}

    def neighbor(self, doc_id: int, ord_: int) -> ChunkRow | None:
        with self.lock:
            r = self.db.execute(f"{self._SEL} WHERE c.doc_id=? AND c.ord=?", (doc_id, ord_)).fetchone()
        return self._row(r) if r else None

    def spread_sample(self, doc_ids: Sequence[int] | None, n: int) -> list[ChunkRow]:
        """Evenly spaced chunks per document, in reading order (used for summaries)."""
        docs = [d for d in self.list_documents() if doc_ids is None or d.id in set(doc_ids)]
        if not docs:
            return []
        per = max(2, n // len(docs))
        out: list[ChunkRow] = []
        for d in docs:
            ords = sorted({round(i * (d.n_chunks - 1) / max(per - 1, 1)) for i in range(min(per, d.n_chunks))})
            for o in ords:
                row = self.neighbor(d.id, o)
                if row:
                    out.append(row)
        return out

    # ---- search --------------------------------------------------------------------
    def fts_search(self, question: str, limit: int, doc_ids: Sequence[int] | None = None) -> list[tuple[int, float]]:
        q = fts_query(question)
        if not q:
            return []
        sql = "SELECT chunks_fts.rowid AS id, bm25(chunks_fts) AS s FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.rowid WHERE chunks_fts MATCH ?"
        args: list = [q]
        if doc_ids is not None:
            if not doc_ids:
                return []
            sql += f" AND c.doc_id IN ({','.join('?' * len(doc_ids))})"
            args += list(doc_ids)
        sql += " ORDER BY s LIMIT ?"
        args.append(limit)
        with self.lock:
            rows = self.db.execute(sql, args).fetchall()
        return [(r["id"], -float(r["s"])) for r in rows]  # higher = better

    def doc_freq(self, token: str) -> int:
        """Number of chunks containing the token (FTS5)."""
        with self.lock:
            r = self.db.execute("SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?", ('"' + token.replace('"', "") + '"',)).fetchone()
        return int(r[0])

    def _matrix(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with self.lock:
            # data_version changes when ANOTHER connection (e.g. the API container) commits
            stamp = (self._version, self.db.execute("PRAGMA data_version").fetchone()[0])
            if self._mat and self._mat[0] == stamp:
                return self._mat[1:]
            rows = self.db.execute("SELECT id, doc_id, emb FROM chunks WHERE emb IS NOT NULL ORDER BY id").fetchall()
            if rows:
                ids = np.fromiter((r["id"] for r in rows), np.int64, len(rows))
                docs = np.fromiter((r["doc_id"] for r in rows), np.int64, len(rows))
                mat = np.vstack([np.frombuffer(r["emb"], np.float32) for r in rows])
            else:
                ids = docs = np.zeros(0, np.int64)
                mat = np.zeros((0, 0), np.float32)
            self._mat = (stamp, ids, docs, mat)
            return ids, docs, mat

    def dense_search(self, qvec: np.ndarray, limit: int, doc_ids: Sequence[int] | None = None) -> list[tuple[int, float]]:
        ids, docs, mat = self._matrix()
        if len(ids) == 0:
            return []
        if mat.shape[1] != qvec.shape[0]:
            raise ValueError(f"Embedding dimension mismatch (index={mat.shape[1]}, query={qvec.shape[0]}). Re-index after changing the embedding model.")
        sims = mat @ qvec.astype(np.float32)
        if doc_ids is not None:
            sims = np.where(np.isin(docs, list(doc_ids)), sims, -np.inf)
        k = min(limit, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(int(ids[i]), float(sims[i])) for i in top if np.isfinite(sims[i])]

    def vectors(self, chunk_ids: Sequence[int]) -> np.ndarray:
        ids, _, mat = self._matrix()
        pos = {int(i): n for n, i in enumerate(ids)}
        return mat[[pos[i] for i in chunk_ids]] if chunk_ids else np.zeros((0, mat.shape[1] if mat.size else 0), np.float32)

    def all_chunk_texts(self) -> list[tuple[int, str, str]]:
        with self.lock:
            return [(r["id"], r["ctx"], r["text"]) for r in self.db.execute("SELECT id, ctx, text FROM chunks ORDER BY id")]

    def replace_embeddings(self, ids: Sequence[int], hashes: Sequence[str], embs: np.ndarray) -> None:
        with self.lock, self.db:
            self.db.executemany("UPDATE chunks SET emb=?, h=? WHERE id=?", [(np.asarray(e, np.float32).tobytes(), h, i) for i, h, e in zip(ids, hashes, embs)])
        self._version += 1

    def stats(self) -> dict:
        with self.lock:
            d = self.db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
            c = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"documents": d, "chunks": c}

    def close(self) -> None:
        with self.lock:
            self.db.close()
