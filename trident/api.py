"""FastAPI service.  Run:  uvicorn trident.api:app --host 0.0.0.0 --port 8000

  GET    /healthz                liveness (always cheap)
  GET    /readyz                 readiness (Ollama reachable, models pulled, index consistent)
  GET    /v1/documents           list indexed documents
  POST   /v1/documents           multipart upload, field name "files" (repeatable)
  POST   /v1/documents/url       {"url": "..."}
  DELETE /v1/documents/{id}
  POST   /v1/query               {"question", "history", "doc_ids", "web", "stream"}  -> JSON or SSE
  GET    /v1/stats

Auth: set TRIDENT_API_KEY and send it as the `X-API-Key` header (health probes stay open).
Rate limiting and TLS belong in the reverse proxy (see README).
"""
from __future__ import annotations

import hmac
import json
import logging
from contextlib import asynccontextmanager
from typing import Iterator

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .engine import Engine
from .parsers import IngestError

log = logging.getLogger("trident.api")


class HistoryMsg(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[HistoryMsg] = []
    doc_ids: list[int] | None = None
    web: bool | None = None
    stream: bool = False


class UrlRequest(BaseModel):
    url: str


def create_app(engine: Engine | None = None) -> FastAPI:
    cfg = engine.cfg if engine else Settings.from_env()
    logging.basicConfig(level=cfg.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine or Engine(cfg)
        yield

    app = FastAPI(title="Trident RAG", version=__version__, lifespan=lifespan)

    def eng() -> Engine:
        return app.state.engine

    def auth(x_api_key: str | None = Header(default=None)) -> None:
        if cfg.api_key and not hmac.compare_digest(x_api_key or "", cfg.api_key):
            raise HTTPException(401, "Invalid or missing API key")

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def readyz():
        h = eng().health()
        ok = h["ollama"] and h["llm_ready"] and h["embedder_ready"] and not h["needs_reindex"]
        return JSONResponse(h, status_code=200 if ok else 503)

    @app.get("/v1/documents", dependencies=[Depends(auth)])
    def documents():
        return [
            {"id": d.id, "name": d.name, "kind": d.kind, "chunks": d.n_chunks, "source": d.source, "created": d.created}
            for d in eng().documents()
        ]

    @app.post("/v1/documents", dependencies=[Depends(auth)])
    async def upload(files: list[UploadFile] = File(...)):
        results, errors = [], []
        limit = cfg.max_upload_mb * 1024 * 1024
        for f in files:
            data = await f.read(limit + 1)
            if len(data) > limit:
                errors.append({"name": f.filename, "error": f"larger than {cfg.max_upload_mb} MB"})
                continue
            try:
                r = eng().ingest_bytes(f.filename or "upload", data)
                results.append(r.__dict__)
            except IngestError as e:
                errors.append({"name": f.filename, "error": str(e)})
        return JSONResponse({"indexed": results, "errors": errors}, status_code=200 if results or not errors else 422)

    @app.post("/v1/documents/url", dependencies=[Depends(auth)])
    def add_url(body: UrlRequest):
        try:
            return eng().ingest_url(body.url).__dict__
        except IngestError as e:
            raise HTTPException(422, str(e)) from e

    @app.delete("/v1/documents/{doc_id}", dependencies=[Depends(auth)])
    def delete(doc_id: int):
        if not eng().remove(doc_id):
            raise HTTPException(404, "No such document")
        return {"deleted": doc_id}

    @app.post("/v1/query", dependencies=[Depends(auth)])
    def query(body: QueryRequest):
        kwargs = dict(history=[m.model_dump() for m in body.history], doc_ids=body.doc_ids, web=body.web)
        if body.stream:
            def sse() -> Iterator[str]:
                for ev in eng().ask(body.question, **kwargs):
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        try:
            return eng().answer(body.question, **kwargs)
        except RuntimeError as e:
            raise HTTPException(422 if "empty" in str(e).lower() else 503, str(e)) from e

    @app.get("/v1/stats", dependencies=[Depends(auth)])
    def stats():
        return eng().health()

    return app


app = create_app()  # the Engine itself is built lazily in the lifespan hook
