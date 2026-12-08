"""Every supported data type, ingested through the REAL parsers/ffmpeg/HTTP code and then queried.

Only the external model services are replaced: embeddings (HashEmbedder), the LLM (StubLLM), speech
recognition (a fake ASR that receives the real decoded audio) and Ollama's vision endpoint (a fake
HTTP server that receives the real extracted frames).
"""
import io
import json
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from trident import parsers
from trident.config import Settings
from trident.engine import Engine
from trident.llm import HashEmbedder, StubLLM
from trident.parsers import IngestError

HAS_FFMPEG = bool(shutil.which("ffmpeg"))
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")

# --------------------------------------------------------------------------------------
# fake Ollama (vision) + fake website
# --------------------------------------------------------------------------------------
SEEN_IMAGES: list[int] = []


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/generate":
            imgs = req.get("images", [])
            SEEN_IMAGES.append(len(imgs[0]) if imgs else 0)
            text = "A diagram of the solar system with the Sun in the centre and eight planets." if "Transcribe" in req["prompt"] else "A blue planet next to a grey moon."
            body = json.dumps({"response": text}).encode()
        else:
            body = b"{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Site(BaseHTTPRequestHandler):
    pdf_bytes = b""

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/article":
            body = b"<html><head><title>Coral Reef Study</title></head><body><nav>menu menu</nav><article><h1>Coral Reef Study</h1><p>Bleaching events in the Great Barrier Reef increased sharply after 2016 because of marine heatwaves.</p></article><footer>copyright</footer></body></html>"
            ctype = "text/html"
        elif self.path == "/paper.pdf":
            body, ctype = Site.pdf_bytes, "application/pdf"
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _serve(handler):
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture(scope="module")
def ollama():
    srv = _serve(FakeOllama)
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.fixture()
def eng(tmp_path, ollama):
    cfg = Settings(data_dir=tmp_path, ollama_url=ollama, web_enabled=False, allow_private_urls=True)
    return Engine(cfg, llm=StubLLM(), embedder=HashEmbedder(), web_fn=lambda q, c: [])


# --------------------------------------------------------------------------------------
# sample data for every type
# --------------------------------------------------------------------------------------
def make_pdf() -> bytes:
    from fpdf import FPDF

    pdf = FPDF()
    for i in range(1, 4):
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(0, 8, f"Chapter {i}\n\n" + ("The submarine Nautilus carries a crew of sixty and dives to depths of four thousand metres. " * 6 if i == 2 else "Filler text about administration and paperwork procedures. " * 12))
    return bytes(pdf.output())


def make_docx() -> bytes:
    import docx

    d = docx.Document()
    d.add_heading("Warranty Terms", level=1)
    d.add_paragraph("The warranty covers manufacturing defects for a period of thirty-six months from purchase.")
    d.add_heading("Exclusions", level=2)
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Item", "Covered"
    t.cell(1, 0).text, t.cell(1, 1).text = "Battery swelling", "No"
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def make_png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (20, 60, 200)).save(buf, "PNG")
    return buf.getvalue()


TEXT_CASES = {
    "pdf": ("report.pdf", make_pdf, "How deep does the submarine Nautilus dive?", "Nautilus"),
    "docx": ("warranty.docx", make_docx, "How long is the warranty period?", "thirty-six months"),
    "html": ("tides.html", lambda: b"<html><head><title>Tides</title></head><body><h1>Tides</h1><p>Spring tides occur when the Sun, Moon and Earth align.</p></body></html>", "When do spring tides occur?", "align"),
    "md": ("setup.md", lambda: b"# Setup\n\n## Database\n\nRun the migration script named migrate_v2 before starting the server.", "Which migration script must run first?", "migrate_v2"),
    "txt": ("poem_notes.txt", lambda: b"The lighthouse keeper recorded forty-two ships passing during the storm of March." * 3, "How many ships passed during the storm?", "forty-two"),
    "csv": ("sales.csv", lambda: b"region,units\nNorth,120\nSouth,340\nEast,95\n", "How many units did South sell?", "South"),
    "json": ("config.json", lambda: json.dumps({"service": "billing", "retry_limit": 7, "region": "eu-west"}).encode(), "What is the retry limit of the billing service?", "retry_limit"),
    "yaml": ("deploy.yaml", lambda: b"replicas: 5\nimage: registry.local/api:3.1\nstrategy: rolling\n", "How many replicas are deployed?", "replicas"),
    "py": ("calc.py", lambda: b"import math\n\n\ndef hypotenuse(a, b):\n    return math.sqrt(a * a + b * b)\n\n\nclass Ledger:\n    def total(self):\n        return 0\n", "What does the hypotenuse function compute?", "hypotenuse"),
    "js": ("app.js", lambda: b"function formatCurrency(amount) {\n  return '$' + amount.toFixed(2);\n}\n", "How is formatCurrency implemented?", "formatCurrency"),
    "log": ("server.log", lambda: b"2026-01-01 10:00:00 INFO boot\n2026-01-01 10:00:05 ERROR DiskFullError on volume /dev/sdb\nTraceback (most recent call last):\n  File x\nOSError: no space\n", "Which error happened on the volume?", "DiskFullError"),
    "hindi": ("hindi.txt", lambda: "भारत की राजधानी नई दिल्ली है। यहाँ संसद भवन और राष्ट्रपति भवन स्थित हैं।".encode(), "भारत की राजधानी क्या है?", "राजधानी"),
    "chinese": ("zh.txt", lambda: "长城是中国古代的军事防御工程，全长超过两万一千公里。".encode(), "长城有多长？", "长城"),
}


@pytest.mark.parametrize("key", list(TEXT_CASES))
def test_document_types_ingest_and_answer_from_the_right_file(eng, key):
    name, make, question, needle = TEXT_CASES[key]
    # distractor documents so "right file" is a real test
    eng.ingest_bytes("distractor_a.txt", b"Quarterly budget planning and unrelated office furniture procurement notes. " * 10)
    eng.ingest_bytes("distractor_b.txt", b"Gardening tips about tomatoes, soil acidity and watering schedules. " * 10)
    r = eng.ingest_bytes(name, make())
    assert r.status == "added" and r.chunks >= 1
    done = eng.answer(question)
    assert done["route"] == "docs", done["reason"]
    assert done["sources"][0]["doc"] == name
    assert any(needle in s["text"] for s in done["sources"] if s["doc"] == name)


def test_pdf_pages_are_cited(eng):
    eng.ingest_bytes("report.pdf", make_pdf())
    done = eng.answer("How deep does the submarine Nautilus dive?")
    assert any(t in done["sources"][0]["label"] for t in ("p.2", "pp.1-2", "pp.2-3"))


def test_image_uses_vision_model_over_http(eng):
    SEEN_IMAGES.clear()
    r = eng.ingest_bytes("solar.png", make_png())
    assert r.kind == "image" and SEEN_IMAGES and SEEN_IMAGES[0] > 50  # a real base64 image was sent
    done = eng.answer("What does the solar system diagram show?")
    assert done["sources"][0]["doc"] == "solar.png" and "Sun" in done["sources"][0]["text"]


# --------------------------------------------------------------------------------------
# audio / video: real ffmpeg + real WAV decoding; fake ASR model
# --------------------------------------------------------------------------------------
@pytest.fixture()
def fake_asr(monkeypatch):
    """Replace only the Whisper model; _load_wav and the real faster-whisper call signature are exercised."""
    received = {}

    class FakeModel:
        def transcribe(self, audio, vad_filter=True):
            received["dtype"], received["ndim"], received["seconds"] = str(audio.dtype), audio.ndim, len(audio) / 16000
            assert isinstance(audio, np.ndarray), "ASR must receive samples, not a path (PyAV bug)"
            seg = type("S", (), {"start": 0.0, "end": 2.5, "text": " The reactor shutdown sequence begins at midnight."})
            return [seg], type("I", (), {"language": "en"})

    monkeypatch.setattr(parsers, "_faster_whisper_model", lambda cfg: FakeModel())
    return received


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


@needs_ffmpeg
@pytest.mark.parametrize("ext,codec", [(".wav", []), (".mp3", ["-c:a", "libmp3lame"]), (".ogg", ["-c:a", "libvorbis"]), (".m4a", ["-c:a", "aac"])])
def test_audio_formats_decode_and_transcribe(eng, fake_asr, tmp_path, ext, codec):
    f = tmp_path / f"talk{ext}"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=330:duration=3", *codec, str(f))
    r = eng.ingest_bytes(f"talk{ext}", f.read_bytes())
    assert r.kind == "audio" and r.chunks == 1
    assert fake_asr["dtype"] == "float32" and fake_asr["ndim"] == 1 and 2.5 < fake_asr["seconds"] < 3.5
    done = eng.answer("When does the reactor shutdown sequence begin?")
    assert "00:00-00:02" in done["sources"][0]["label"] and "midnight" in done["sources"][0]["text"]


@needs_ffmpeg
@pytest.mark.parametrize("ext", [".mp4", ".mkv", ".webm", ".mov"])
def test_video_with_audio_transcribes(eng, fake_asr, tmp_path, ext):
    f = tmp_path / f"clip{ext}"
    vcodec = ["-c:v", "libvpx", "-c:a", "libvorbis"] if ext == ".webm" else ["-pix_fmt", "yuv420p"]
    _ffmpeg("-f", "lavfi", "-i", "testsrc=duration=3:size=160x120:rate=5", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", *vcodec, "-shortest", str(f))
    r = eng.ingest_bytes(f"clip{ext}", f.read_bytes())
    assert r.kind == "video" and r.chunks >= 1
    assert "reactor" in eng.answer("What happens at midnight in the video?")["sources"][0]["text"]


@needs_ffmpeg
def test_silent_video_uses_real_frame_extraction_and_vision_http(eng, tmp_path):
    SEEN_IMAGES.clear()
    f = tmp_path / "earth_and_moon.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=duration=6:size=320x240:rate=10", "-pix_fmt", "yuv420p", str(f))
    r = eng.ingest_bytes("earth_and_moon.mp4", f.read_bytes())
    assert r.kind == "video" and r.chunks >= 1
    assert len(SEEN_IMAGES) == 8 and all(n > 500 for n in SEEN_IMAGES), "8 real JPEG frames should reach the vision model"
    done = eng.answer("What is shown in the video?")
    assert "blue planet" in done["sources"][0]["text"] and "Visual at" in done["sources"][0]["text"]


@needs_ffmpeg
def test_silent_audio_gives_clear_error_not_crash(eng, tmp_path, monkeypatch):
    class Empty:
        def transcribe(self, audio, vad_filter=True):
            return [], type("I", (), {"language": "en"})

    monkeypatch.setattr(parsers, "_faster_whisper_model", lambda cfg: Empty())
    f = tmp_path / "silence.wav"
    _ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "2", str(f))
    with pytest.raises(IngestError, match="No speech"):
        eng.ingest_bytes("silence.wav", f.read_bytes())


@needs_ffmpeg
def test_corrupt_media_and_asr_failures_are_ingest_errors(eng, monkeypatch):
    with pytest.raises(IngestError):
        eng.ingest_bytes("broken.mp3", b"this is not audio at all" * 50)

    class Boom:
        def transcribe(self, audio, vad_filter=True):
            raise ConnectionError("Max retries exceeded with url huggingface.co")

    monkeypatch.setattr(parsers, "_faster_whisper_model", lambda cfg: Boom())
    wav = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=duration=1", "-f", "wav", "-"], capture_output=True, check=True).stdout
    with pytest.raises(IngestError, match="Hugging Face"):
        eng.ingest_bytes("a.wav", wav)


@needs_ffmpeg
def test_real_faster_whisper_call_path_never_touches_pyav(tmp_path, monkeypatch):
    """Regression for: TypeError open() got an unexpected keyword argument 'metadata_errors'."""
    faster_whisper = pytest.importorskip("faster_whisper")
    import faster_whisper.audio as fa

    monkeypatch.setattr(fa, "decode_audio", lambda *a, **k: (_ for _ in ()).throw(AssertionError("PyAV decode_audio must not be used")))
    wav = tmp_path / "x.wav"
    _ffmpeg("-f", "lavfi", "-i", "sine=duration=1", "-ac", "1", "-ar", "16000", str(wav))
    samples = parsers._load_wav(str(wav))
    assert samples.dtype == np.float32 and len(samples) == 16000 and faster_whisper


# --------------------------------------------------------------------------------------
# web pages, PDFs by URL, web search
# --------------------------------------------------------------------------------------
@pytest.fixture()
def site():
    Site.pdf_bytes = make_pdf()
    srv = _serve(Site)
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_url_html_boilerplate_is_removed(eng, site):
    r = eng.ingest_url(site + "/article")
    assert r.kind == "web" and r.name == "Coral Reef Study"
    text = eng.store.get_chunks([i for i, _ in eng.store.fts_search("bleaching", 3)])
    body = " ".join(c.text for c in text.values())
    assert "marine heatwaves" in body and "menu menu" not in body and "copyright" not in body


def test_url_pdf_and_dedup_and_errors(eng, site):
    assert eng.ingest_url(site + "/paper.pdf").kind == "pdf"
    assert eng.ingest_url(site + "/paper.pdf").status == "duplicate"
    with pytest.raises(IngestError, match="404|Could not fetch"):
        eng.ingest_url(site + "/missing")
    with pytest.raises(IngestError):
        eng.ingest_url("ftp://example.com/x")


def test_private_urls_blocked_by_default(tmp_path, site):
    e = Engine(Settings(data_dir=tmp_path, web_enabled=False), llm=StubLLM(), embedder=HashEmbedder())
    with pytest.raises(IngestError, match="private"):
        e.ingest_url(site + "/article")


def test_web_route_real_fetch_and_passage_selection(tmp_path, site, monkeypatch):
    from trident import web

    monkeypatch.setattr(web, "search", lambda q, cfg: [{"title": "Reef", "url": site + "/article", "snippet": "reef news"}])
    cfg = Settings(data_dir=tmp_path, web_enabled=True, allow_private_urls=True)
    e = Engine(cfg, llm=StubLLM("Bleaching rose after 2016 [1]"), embedder=HashEmbedder())  # default web_fn = web.gather
    done = e.answer("latest news on coral bleaching in the Great Barrier Reef")
    assert done["route"] == "web" and done["sources"][0]["url"].endswith("/article")
    assert any("marine heatwaves" in s["text"] for s in done["sources"])


# --------------------------------------------------------------------------------------
# system behaviour
# --------------------------------------------------------------------------------------
def test_restart_persistence_and_cache_survives(tmp_path):
    cfg = Settings(data_dir=tmp_path, web_enabled=False)
    e1 = Engine(cfg, llm=StubLLM(), embedder=HashEmbedder())
    e1.ingest_bytes("a.txt", b"The vault combination is seventeen left, four right. " * 5)
    first = e1.answer("What is the vault combination?")
    e1.store.close()
    e2 = Engine(cfg, llm=StubLLM(), embedder=HashEmbedder())
    assert [d.name for d in e2.documents()] == ["a.txt"] and not e2.needs_reindex
    again = e2.answer("What is the vault combination?")
    assert again["from_cache"] and again["answer"] == first["answer"]


def test_large_pdf_indexes_and_searches_quickly(eng):
    from fpdf import FPDF

    pdf = FPDF()
    for i in range(120):
        pdf.add_page()
        pdf.set_font("Helvetica", size=10)
        pdf.multi_cell(0, 6, f"Page {i} discusses topic number {i} in detail. " * 25 + ("The secret passphrase is PELICAN-ORCHID. " if i == 87 else ""))
    t0 = time.time()
    eng.ingest_bytes("big.pdf", bytes(pdf.output()))
    ingest_s = time.time() - t0
    t1 = time.time()
    done = eng.answer("What is the secret passphrase?")
    assert any("PELICAN-ORCHID" in s["text"] for s in done["sources"])
    assert ingest_s < 60 and time.time() - t1 < 5


def test_concurrent_ingest_and_queries_do_not_corrupt(eng):
    eng.ingest_bytes("seed.txt", b"The launch code word is aurora borealis. " * 5)
    errors: list[Exception] = []

    def writer(n):
        try:
            for i in range(5):
                eng.ingest_bytes(f"w{n}_{i}.txt", f"worker {n} note {i} about kestrels and falcons {n * 100 + i}. ".encode() * 5)
        except Exception as e:  # pragma: no cover
            errors.append(e)

    def reader():
        try:
            for _ in range(15):
                assert eng.answer("What is the launch code word?")["route"] in {"docs", "general"}
        except Exception as e:  # pragma: no cover
            errors.append(e)

    ts = [threading.Thread(target=writer, args=(n,)) for n in range(3)] + [threading.Thread(target=reader) for _ in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors, errors
    assert eng.store.stats()["documents"] == 16


def test_unsupported_empty_and_huge_inputs(eng, tmp_path):
    with pytest.raises(IngestError):
        eng.ingest_bytes("zero.txt", b"")
    with pytest.raises(IngestError):
        eng.ingest_bytes("spaces.txt", b"   \n\n  ")
    small = Engine(Settings(data_dir=tmp_path / "s", max_upload_mb=1, web_enabled=False), llm=StubLLM(), embedder=HashEmbedder())
    with pytest.raises(IngestError, match="limit"):
        small.ingest_bytes("big.txt", b"x" * (2 * 1024 * 1024))
    # binary junk with a text extension must not crash the process
    try:
        eng.ingest_bytes("junk.txt", bytes(range(256)) * 20)
    except IngestError:
        pass


def test_api_accepts_every_type_in_one_upload(tmp_path, ollama):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from trident.api import create_app

    e = Engine(Settings(data_dir=tmp_path, ollama_url=ollama, web_enabled=False), llm=StubLLM(), embedder=HashEmbedder())
    files = [("files", (name, make(), "application/octet-stream")) for name, make, _, _ in TEXT_CASES.values()] + [("files", ("solar.png", make_png(), "image/png"))]
    with TestClient(create_app(e)) as c:
        body = c.post("/v1/documents", files=files).json()
        assert not body["errors"], body["errors"]
        assert len(body["indexed"]) == len(files)
        ans = c.post("/v1/query", json={"question": "How long is the warranty period?"}).json()
        assert ans["sources"][0]["doc"] == "warranty.docx"


def test_questions_about_the_picture_look_at_the_picture(eng):
    """Regression: 'what does the picture show?' used to search every file and answer 'not found'."""
    eng.ingest_bytes("notes.txt", b"Meeting notes about quarterly budgets and travel plans. " * 20)
    eng.ingest_bytes("report.pdf", make_pdf())
    eng.ingest_bytes("solar.png", make_png())
    for q in ("what does the picture show?", "explain about the picture", "what is seen in the image"):
        done = eng.answer(q)
        assert done["route"] == "docs" and {s["doc"] for s in done["sources"]} == {"solar.png"}, q
        assert done["trace"]["media_scope"] == ["solar.png"]


def test_singular_picks_latest_image_plural_picks_all(eng):
    from PIL import Image

    def png(color):
        b = io.BytesIO()
        Image.new("RGB", (32, 32), color).save(b, "PNG")
        return b.getvalue()

    eng.ingest_bytes("first.png", png((255, 0, 0)))
    time.sleep(0.01)
    eng.ingest_bytes("second.png", png((0, 255, 0)))
    assert {s["doc"] for s in eng.answer("what is in the image?")["sources"]} == {"second.png"}
    assert {s["doc"] for s in eng.answer("compare the images")["sources"]} == {"first.png", "second.png"}
    # no document of that type: no narrowing, normal behaviour
    assert eng.answer("what does this video show?")["trace"]["media_scope"] is None
