"""Orchestrator: ingestion and question answering behind one small, stable interface.

ask() is a generator of plain-dict events, the single contract shared by the UI and the API:

  {"type": "route", "route": "docs|web|general", "reason": str, "cached": bool}
  {"type": "token", "text": str}                      (zero or more)
  {"type": "done",  "answer": str, "route": str, "sources": [...], "from_cache": bool,
                    "latency_ms": int, "support": float, "standalone_question": str, ...}
  {"type": "error", "message": str}                   (terminal)
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass
from typing import Callable, Iterator, Sequence

import numpy as np

from . import __version__
from . import web as webmod
from .cache import AnswerCache, make_key
from .chatlog import ChatLog
from .config import Settings
from .guardrails import GuardrailViolation, check_input, sanitize_context, verify_answer
from .llm import LLM, Embedder, ModelUnavailable, OllamaClient, OllamaEmbedder, OllamaLLM
from .parsers import IngestError, ParsedDoc, chunk_document, parse_bytes, parse_url
from .prompts import DOCS_SYSTEM, GENERAL_SYSTEM, NOT_FOUND, PROMPT_VERSION, WEB_SYSTEM, format_sources, user_message
from .retrieval import Hit, Retrieval, Retriever
from .router import DOCS, GENERAL, WEB, classify, condense, media_scope
from .store import ChunkRow, Store, chunk_hash, content_hash
from .textutil import fmt_ts

log = logging.getLogger("trident.engine")
Progress = Callable[[str, float], None]


@dataclass
class IngestResult:
    doc_id: int
    name: str
    kind: str
    chunks: int
    status: str  # added | replaced | duplicate
    seconds: float


def _label(row: ChunkRow) -> str:
    m, parts = row.meta, [row.doc_name]
    if "page_start" in m:
        parts.append(f"p.{m['page_start']}" if m["page_start"] == m.get("page_end") else f"pp.{m['page_start']}-{m['page_end']}")
    if "ts_start" in m:
        parts.append(f"{fmt_ts(m['ts_start'])}-{fmt_ts(m['ts_end'])}")
    elif "line_start" in m and row.meta.get("section"):
        parts.append(f"{m['section']} L{m['line_start']}-{m['line_end']}")
    elif m.get("section"):
        parts.append(str(m["section"])[:60])
    return " · ".join(parts)


class Engine:
    def __init__(
        self,
        cfg: Settings | None = None,
        *,
        llm: LLM | None = None,
        embedder: Embedder | None = None,
        store: Store | None = None,
        cache: AnswerCache | None = None,
        reranker=None,
        web_fn: Callable[[str, Settings], list] | None = None,
    ):
        self.cfg = cfg or Settings.from_env()
        self.client = OllamaClient(self.cfg)
        self.llm = llm or OllamaLLM(self.client, self.cfg.llm_model, self.cfg.temperature)
        self.embedder = embedder or OllamaEmbedder(self.client, self.cfg.embed_model)
        self.store = store or Store(self.cfg.db_path)
        self.cache = cache or AnswerCache(self.cfg.db_path, self.cfg.cache_max_entries)
        if reranker is None and self.cfg.reranker:
            from .retrieval import CrossEncoderReranker

            reranker = CrossEncoderReranker(self.cfg.reranker)
        self.chats = ChatLog(self.cfg.db_path)
        self.retriever = Retriever(self.store, self.embedder, self.cfg, reranker)
        self.web_fn = web_fn or webmod.gather
        self._ingest_lock = threading.Lock()
        recorded = self.store.get_meta("embed_model")
        self.needs_reindex = bool(recorded and recorded != self.embedder.name and self.store.stats()["chunks"])
        if not recorded and not self.store.stats()["chunks"]:
            self.store.set_meta("embed_model", self.embedder.name)

    # ------------------------------------------------------------------ ingestion
    def ingest_bytes(self, name: str, data: bytes, progress: Progress | None = None) -> IngestResult:
        t0 = time.time()
        sha = content_hash(data)
        if (dup := self.store.find_by_sha(sha)) is not None:
            return IngestResult(dup.id, dup.name, dup.kind, dup.n_chunks, "duplicate", 0.0)
        if progress:
            from .parsers import kind_of

            progress("Transcribing (first run downloads the speech model, can take minutes)" if kind_of(name) in {"audio", "video"} else "Reading file", 0.05)
        parsed = parse_bytes(name, data, self.cfg)
        return self._index(parsed, sha, progress, t0)

    def ingest_url(self, url: str, progress: Progress | None = None) -> IngestResult:
        t0 = time.time()
        if progress:
            progress("Fetching", 0.05)
        parsed = parse_url(url.strip(), self.cfg)
        body = "\n".join(t for _, t in parsed.pages) or " ".join(s["text"] for s in parsed.segments)
        sha = content_hash(body)
        if (dup := self.store.find_by_sha(sha)) is not None:
            return IngestResult(dup.id, dup.name, dup.kind, dup.n_chunks, "duplicate", 0.0)
        return self._index(parsed, sha, progress, t0)

    def _index(self, parsed: ParsedDoc, sha: str, progress: Progress | None, t0: float) -> IngestResult:
        if self.needs_reindex:
            raise IngestError("The embedding model changed since this index was built. Run reindex() (or `make reindex`) first.")
        with self._ingest_lock:
            if progress:
                progress("Chunking", 0.2)
            chunks = chunk_document(parsed, self.cfg)
            name = self.embedder.name
            hashes = [chunk_hash(name, c.index_text) for c in chunks]
            reuse = self.store.reusable_embeddings(hashes)
            todo = [i for i, h in enumerate(hashes) if h not in reuse]
            embs: list[np.ndarray | None] = [reuse.get(h) for h in hashes]
            B = 16
            for s in range(0, len(todo), B):
                part = todo[s : s + B]
                vecs = self.embedder.embed_documents([chunks[i].index_text for i in part])
                for i, v in zip(part, vecs):
                    embs[i] = v
                if progress:
                    progress(f"Embedding {min(s + B, len(todo))}/{len(todo)}", 0.25 + 0.7 * min(s + B, len(todo)) / max(len(todo), 1))
            previous = self.store.find_by_name(parsed.name)
            doc_id = self.store.add_document(
                parsed.name, parsed.kind, sha, parsed.source, chunks, hashes, np.vstack(embs).astype(np.float32),
                {**parsed.meta, "title": parsed.title},
            )
            for old in previous:  # same name, new content => replace; old content must not linger
                self.store.delete_document(old.id)
            self.store.set_meta("embed_model", name)
        if progress:
            progress("Done", 1.0)
        return IngestResult(doc_id, parsed.name, parsed.kind, len(chunks), "replaced" if previous else "added", round(time.time() - t0, 2))

    def remove(self, doc_id: int) -> bool:
        return self.store.delete_document(doc_id)

    def clear(self) -> None:
        self.store.clear()
        self.cache.clear()

    def documents(self):
        return self.store.list_documents()

    def reindex(self, progress: Progress | None = None) -> int:
        """Re-embed every chunk with the current embedding model."""
        rows = self.store.all_chunk_texts()
        with self._ingest_lock:
            for s in range(0, len(rows), 16):
                part = rows[s : s + 16]
                texts = [(c + "\n" + t) if c else t for _, c, t in part]
                vecs = self.embedder.embed_documents(texts)
                self.store.replace_embeddings([r[0] for r in part], [chunk_hash(self.embedder.name, t) for t in texts], vecs)
                if progress:
                    progress("Re-embedding", min(1.0, (s + 16) / max(len(rows), 1)))
            self.store.set_meta("embed_model", self.embedder.name)
            self.cache.clear()
        self.needs_reindex = False
        return len(rows)

    # ------------------------------------------------------------------ health
    def health(self) -> dict:
        models = self.client.tags()
        have = lambda m: any(x == m or x.split(":")[0] == m.split(":")[0] for x in models)  # noqa: E731
        return {
            "version": __version__,
            "ollama": bool(models),
            "llm_ready": have(self.llm.name),
            "embedder_ready": have(self.embedder.name),
            "needs_reindex": self.needs_reindex,
            **self.store.stats(),
            **self.cache.summary(),
        }

    # ------------------------------------------------------------------ question answering
    def answer(self, question: str, **kw) -> dict:
        """Blocking convenience wrapper: returns the final 'done' event (or raises)."""
        final: dict | None = None
        for ev in self.ask(question, **kw):
            if ev["type"] == "error":
                raise RuntimeError(ev["message"])
            if ev["type"] == "done":
                final = ev
        assert final is not None
        return final

    def ask(self, question: str, history: list[dict] | None = None, doc_ids: Sequence[int] | None = None, web: bool | None = None) -> Iterator[dict]:
        t0 = time.time()
        try:
            chk = check_input(question)
        except GuardrailViolation as e:
            yield {"type": "error", "message": str(e)}
            return
        if self.needs_reindex:
            yield {"type": "error", "message": "Embedding model changed; run reindex before querying."}
            return
        try:
            yield from self._ask(chk.question, chk.flagged, history or [], list(doc_ids) if doc_ids is not None else None, self.cfg.web_enabled if web is None else web, t0)
        except (ModelUnavailable, ValueError) as e:
            yield {"type": "error", "message": str(e)}
        except Exception as e:  # last-resort guard: the stream must always terminate cleanly
            log.exception("ask failed")
            yield {"type": "error", "message": f"Internal error: {type(e).__name__}: {e}"}

    def _ask(self, question: str, flagged: bool, history: list[dict], doc_ids: list[int] | None, web_ok: bool, t0: float) -> Iterator[dict]:
        cfg = self.cfg
        all_docs = self.store.list_documents()
        scope_docs = [d for d in all_docs if doc_ids is None or d.id in set(doc_ids)]
        scope_ids = [d.id for d in scope_docs] if doc_ids is not None else None
        history = [{"role": m["role"], "content": str(m["content"])} for m in history if m.get("role") in {"user", "assistant"}][-cfg.history_turns * 2 :]

        standalone = condense(question, history, self.llm, cfg.history_turns)
        narrowed = media_scope(standalone, scope_docs)
        if narrowed is not None:  # "what does the picture show?" must look at the picture, not at every file
            scope_ids = narrowed
            scope_docs = [d for d in scope_docs if d.id in set(narrowed)]
        decision = classify(standalone, bool(scope_docs), web_ok)
        if narrowed is not None and decision.route == DOCS:
            decision.explicit_doc = True  # naming a media type means "my files", never "the web"

        key = make_key(standalone, self.store.fingerprint(scope_ids), ",".join(map(str, sorted(scope_ids))) if scope_ids is not None else "*", self.llm.name, self.embedder.name, PROMPT_VERSION + ("w" if web_ok else "n"))
        if cfg.cache_enabled:
            hit = self.cache.get(key)
            if hit:
                latency = int((time.time() - t0) * 1000)
                yield {"type": "route", "route": hit["route"], "reason": "answered from cache", "cached": True}
                yield {"type": "token", "text": hit["answer"]}
                self.cache.log_query(question, hit["route"], latency, True, len(hit["sources"]), hit.get("support", 0.0), flagged)
                yield {**hit, "type": "done", "from_cache": True, "latency_ms": latency}
                return

        route, reason = decision.route, decision.reason
        blocks: list[tuple[str, str]] = []
        sources: list[dict] = []
        retrieval: Retrieval | None = None
        trace: dict = {"decision": asdict(decision), "media_scope": [d.name for d in scope_docs] if narrowed is not None else None}

        # ---- gather evidence -------------------------------------------------------
        if route == DOCS:
            if decision.summary:
                rows = self.store.spread_sample(scope_ids, cfg.summary_chunks)
                hits = [Hit(r) for r in rows]
                relevant, retrieval = bool(hits), None
            else:
                retrieval = self.retriever.search(standalone, scope_ids)
                hits, relevant = retrieval.hits, retrieval.relevant
                trace.update(retrieval.trace)
                if retrieval.focused_doc:
                    reason = f"focused on '{retrieval.focused_doc}'"
            if relevant or (decision.explicit_doc and hits):
                # explicit "this video/document" questions always get the best available passages;
                # the prompt tells the model to say so if they do not contain the answer
                injected = 0
                for h in hits:
                    text, n = sanitize_context(h.chunk.text)
                    injected += n
                    blocks.append((_label(h.chunk), text))
                    sources.append(self._source_dict(len(blocks), h))
                trace["neutralised_injections"] = injected
            elif decision.wants_web and web_ok:
                route, reason = WEB, "not in your documents; searching the web"
            else:
                route, reason = GENERAL, "not found in your documents; answering from general knowledge"

        if route == WEB:
            passages = self.web_fn(standalone, cfg)
            if passages:
                for p in passages:
                    text, _ = sanitize_context(p.text)
                    blocks.append((f"{p.title} · {p.url}", text))
                    sources.append({"n": len(blocks), "doc": p.title, "label": p.title, "url": p.url, "text": p.text[:700], "score": None, "expanded": False})
            else:
                route, reason = GENERAL, "web search returned nothing; answering from general knowledge"

        yield {"type": "route", "route": route, "reason": reason, "cached": False}

        # ---- build prompt ------------------------------------------------------------
        if route == DOCS:
            body = format_sources(blocks) if blocks else "SOURCES:\n\n(no relevant passages were found)"
            messages = [{"role": "system", "content": DOCS_SYSTEM}, {"role": "user", "content": user_message(standalone, body)}]
        elif route == WEB:
            messages = [{"role": "system", "content": WEB_SYSTEM}, {"role": "user", "content": user_message(standalone, format_sources(blocks, "WEB RESULTS"))}]
        else:
            messages = [{"role": "system", "content": GENERAL_SYSTEM}, *history[-cfg.history_turns * 2 :], {"role": "user", "content": question}]

        # ---- generate ----------------------------------------------------------------
        parts: list[str] = []
        for tok in self.llm.stream(messages):
            parts.append(tok)
            yield {"type": "token", "text": tok}
        raw = "".join(parts).strip()
        if not raw:
            yield {"type": "error", "message": "The model returned an empty answer."}
            return

        src_text = "\n".join(t for _, t in blocks)
        if route == GENERAL:
            ver_answer, cited, support = raw, [], 0.0
        else:
            v = verify_answer(raw, len(blocks), src_text)
            ver_answer, cited, support = v.answer, v.cited, v.support
            trace["invalid_citations"] = v.invalid
        for s in sources:
            s["cited"] = s["n"] in cited
        if NOT_FOUND.lower()[:30] in ver_answer.lower() and route == DOCS:
            sources = [{**s, "cited": False} for s in sources]

        latency = int((time.time() - t0) * 1000)
        payload = {
            "answer": ver_answer,
            "route": route,
            "reason": reason,
            "sources": sources,
            "support": support,
            "standalone_question": standalone,
            "flagged": flagged,
            "trace": trace,
        }
        if cfg.cache_enabled:
            self.cache.put(key, payload, route, ttl=cfg.web_cache_ttl if route == WEB else (3600 if route == GENERAL else 0))
        self.cache.log_query(question, route, latency, False, len(sources), support, flagged)
        yield {**payload, "type": "done", "from_cache": False, "latency_ms": latency}

    @staticmethod
    def _source_dict(n: int, h: Hit) -> dict:
        m = h.chunk.meta
        return {
            "n": n,
            "doc": h.chunk.doc_name,
            "doc_id": h.chunk.doc_id,
            "label": _label(h.chunk),
            "text": h.chunk.text[:1500],
            "score": round(h.score, 5),
            "dense": None if h.dense is None else round(h.dense, 4),
            "lexical": None if h.lexical is None else round(h.lexical, 3),
            "expanded": h.expanded,
            "page": m.get("page_start"),
            "ts": m.get("ts_start"),
            "url": None,
        }
