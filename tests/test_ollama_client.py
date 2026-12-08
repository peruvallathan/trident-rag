"""Exercises the real Ollama HTTP code paths against a tiny fake Ollama server."""
import json
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from trident import parsers
from trident.config import Settings
from trident.engine import Engine
from trident.llm import HashEmbedder, ModelUnavailable, OllamaClient

_EMB = HashEmbedder(64)


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._json({"models": [{"name": "llama3.2:latest"}, {"name": "nomic-embed-text:latest"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            if req["model"] == "missing":
                return self._json({"error": "model 'missing' not found"}, 404)
            return self._json({"embeddings": _EMB.embed_documents([t.split(": ", 1)[-1] for t in req["input"]]).tolist()})
        if self.path == "/api/chat":
            self.send_response(200)
            self.end_headers()
            for piece in ["The answer ", "is 24 days ", "[1]."]:
                self.wfile.write((json.dumps({"message": {"content": piece}, "done": False}) + "\n").encode())
            self.wfile.write((json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode())
            return
        self._json({}, 404)


@pytest.fixture()
def server():
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_client_embed_stream_and_missing_model(server, tmp_path):
    cfg = Settings(ollama_url=server, data_dir=tmp_path, web_enabled=False)
    c = OllamaClient(cfg)
    assert c.has_model("llama3.2") and not c.has_model("mistral")
    assert c.embed("nomic-embed-text", ["a", "b"]).shape == (2, 64)
    assert "".join(c.chat_stream("llama3.2", [{"role": "user", "content": "x"}], 0.1)) == "The answer is 24 days [1]."
    with pytest.raises(ModelUnavailable, match="ollama pull missing"):
        c.embed("missing", ["a"])


def test_full_engine_over_http(server, tmp_path):
    cfg = Settings(ollama_url=server, data_dir=tmp_path, web_enabled=False)
    eng = Engine(cfg)  # real OllamaEmbedder + OllamaLLM
    eng.ingest_bytes("leave.md", b"# Leave\n\nEmployees receive 24 days of paid annual leave per year.")
    done = eng.answer("How many days of annual leave?")
    assert done["route"] == "docs" and done["answer"].startswith("The answer is 24 days") and done["sources"][0]["cited"]
    assert eng.health()["llm_ready"] and eng.health()["embedder_ready"]


def test_unreachable_ollama_is_a_clean_error(tmp_path):
    eng = Engine(Settings(ollama_url="http://127.0.0.1:9", data_dir=tmp_path, web_enabled=False, request_timeout=1))
    with pytest.raises(Exception, match="Cannot reach Ollama"):
        eng.ingest_bytes("a.txt", b"some text to embed " * 10)
    ev = list(eng.ask("hello"))
    assert ev[-1]["type"] == "error"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_audio_pipeline_with_stubbed_asr(tmp_path, monkeypatch):
    wav = tmp_path / "t.wav"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", str(wav), "-loglevel", "error"], check=True)
    segs = [{"start": 0.0, "end": 2.0, "text": "The launch window opens on Tuesday."}, {"start": 2.0, "end": 3.0, "text": "Fuel loading begins at dawn."}]
    monkeypatch.setattr(parsers, "_transcribe", lambda path, cfg: (segs, "en"))
    cfg = Settings(data_dir=tmp_path / "d", web_enabled=False)
    eng = Engine(cfg, llm=__import__("trident.llm", fromlist=["StubLLM"]).StubLLM(), embedder=HashEmbedder())
    r = eng.ingest_bytes("briefing.wav", wav.read_bytes())
    assert r.kind == "audio" and r.chunks == 1
    done = eng.answer("When does the launch window open?")
    assert "00:00-00:03" in done["sources"][0]["label"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_silent_video_falls_back_to_visual_captions(tmp_path, monkeypatch):
    mp4 = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=3:size=160x120:rate=5", "-pix_fmt", "yuv420p", str(mp4), "-loglevel", "error"], check=True)
    caps = [{"start": 1.0, "end": 2.0, "text": "[Visual at 00:01: The Earth and the Moon in one frame.]"}]
    monkeypatch.setattr(parsers, "_keyframes", lambda path, cfg, n=None: caps)
    from trident.llm import StubLLM

    eng = Engine(Settings(data_dir=tmp_path / "d", web_enabled=False), llm=StubLLM(), embedder=HashEmbedder())
    r = eng.ingest_bytes("earth_and_moon.mp4", mp4.read_bytes())
    assert r.kind == "video" and r.chunks == 1
    assert "Earth and the Moon" in eng.answer("What is shown in the video?")["sources"][0]["text"]
