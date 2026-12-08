import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

from trident.api import create_app  # noqa: E402
from trident.config import Settings  # noqa: E402
from trident.engine import Engine  # noqa: E402
from trident.llm import HashEmbedder, StubLLM  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    cfg = Settings(data_dir=tmp_path, web_enabled=False, api_key="secret")
    eng = Engine(cfg, llm=StubLLM(), embedder=HashEmbedder(), web_fn=lambda q, c: [])
    with TestClient(create_app(eng)) as c:
        yield c


H = {"X-API-Key": "secret"}


def test_health_is_open_but_data_requires_key(client):
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/v1/documents").status_code == 401
    assert client.get("/v1/documents", headers={"X-API-Key": "nope"}).status_code == 401
    assert client.get("/v1/documents", headers=H).status_code == 200


def test_upload_query_stream_delete(client):
    files = [("files", ("leave.md", b"# Leave\n\nEmployees receive 24 days of paid annual leave.", "text/markdown")), ("files", ("empty.txt", b"", "text/plain"))]
    r = client.post("/v1/documents", files=files, headers=H)
    body = r.json()
    assert len(body["indexed"]) == 1 and len(body["errors"]) == 1
    doc_id = body["indexed"][0]["doc_id"]

    ans = client.post("/v1/query", json={"question": "How many days of annual leave?"}, headers=H).json()
    assert ans["route"] == "docs" and ans["sources"][0]["doc"] == "leave.md"

    with client.stream("POST", "/v1/query", json={"question": "How many days of annual leave?", "stream": True}, headers=H) as s:
        events = [json.loads(line[6:]) for line in s.iter_lines() if line.startswith("data: ")]
    assert events[0]["type"] == "route" and events[-1]["type"] == "done"

    assert client.delete(f"/v1/documents/{doc_id}", headers=H).status_code == 200
    assert client.delete(f"/v1/documents/{doc_id}", headers=H).status_code == 404


def test_validation_and_ssrf(client):
    assert client.post("/v1/query", json={"question": ""}, headers=H).status_code == 422
    r = client.post("/v1/documents/url", json={"url": "http://127.0.0.1:9/x"}, headers=H)
    assert r.status_code == 422 and "private" in r.json()["detail"]


def test_readyz_reports_503_without_ollama(client):
    assert client.get("/readyz").status_code == 503
