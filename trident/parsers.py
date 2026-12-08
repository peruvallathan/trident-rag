"""Format parsers: bytes/URL -> ParsedDoc, then ParsedDoc -> chunks via chunk_document().

Heavy or optional dependencies (python-docx, whisper, yt-dlp, ffmpeg) are imported lazily and
raise IngestError with an actionable message, never a bare traceback.
"""
from __future__ import annotations

import base64
import ipaddress
import logging
import os
import re
import shutil
import socket
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from . import chunking as ck
from .config import Settings
from .textutil import fmt_ts

log = logging.getLogger("trident.parsers")

CODE_EXT = {".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs", ".cpp", ".c", ".h", ".cs", ".rb", ".php", ".sh", ".sql", ".kt", ".swift"}
LOG_EXT = {".log", ".out", ".err"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".opus"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}
VIDEO_URL_HINTS = ("youtube.com/", "youtu.be/", "vimeo.com/", "dailymotion.com/", "twitch.tv/", "tiktok.com/", "rumble.com/")


class IngestError(Exception):
    """A user-facing ingestion problem (bad file, missing optional dependency, blocked URL)."""


class NoSpeechError(IngestError):
    """The media has no audio track or no recognisable speech."""


@dataclass
class ParsedDoc:
    name: str
    kind: str
    title: str
    pages: list[tuple[int | None, str]] = field(default_factory=list)  # prose-like content
    segments: list[dict] = field(default_factory=list)  # ASR transcript segments
    source: str = ""
    meta: dict = field(default_factory=dict)
    raw: str = ""  # text for code / log / csv / json


def kind_of(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return "pdf"
    if ext == ".docx":
        return "docx"
    if ext in {".html", ".htm"}:
        return "html"
    if ext in {".md", ".markdown", ".rst"}:
        return "markdown"
    if ext in CODE_EXT:
        return "code"
    if ext in LOG_EXT:
        return "log"
    if ext in {".csv", ".tsv"}:
        return "csv"
    if ext in {".json", ".yaml", ".yml"}:
        return "json" if ext == ".json" else "text"
    if ext in IMAGE_EXT:
        return "image"
    if ext in AUDIO_EXT:
        return "audio"
    if ext in VIDEO_EXT:
        return "video"
    return "text"


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeError:
            continue
    return data.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------------------
# documents
# --------------------------------------------------------------------------------------
def _pdf(data: bytes, name: str) -> ParsedDoc:
    from io import BytesIO

    from pypdf import PdfReader

    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            reader.decrypt("")
        pages = [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    except Exception as e:  # pypdf raises many exception types
        raise IngestError(f"'{name}' could not be read as a PDF: {e}") from e
    pages = [(n, t) for n, t in pages if t.strip()]
    if not pages:
        raise IngestError(f"'{name}' has no extractable text (scanned PDF?). OCR it first, e.g. with ocrmypdf.")
    return ParsedDoc(name, "pdf", Path(name).stem, pages=pages)


def _docx(data: bytes, name: str) -> ParsedDoc:
    try:
        import docx
    except ImportError as e:
        raise IngestError("DOCX support needs python-docx: pip install python-docx") from e
    from io import BytesIO

    try:
        d = docx.Document(BytesIO(data))
    except Exception as e:
        raise IngestError(f"'{name}' could not be read as DOCX: {e}") from e
    out: list[str] = []
    for p in d.paragraphs:
        t = p.text.strip()
        if not t:
            continue
        style = (p.style.name or "") if p.style is not None else ""
        m = re.match(r"Heading (\d)", style)
        out.append(f"{'#' * int(m.group(1))} {t}" if m else t)
    for table in d.tables:
        out.append("\n".join(" | ".join(c.text.strip() for c in row.cells) for row in table.rows))
    return ParsedDoc(name, "docx", Path(name).stem, pages=[(None, "\n\n".join(out))])


def _html_to_text(html: str) -> tuple[str, str]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    title = (soup.title.string or "").strip() if soup.title and soup.title.string else ""
    for t in soup(["script", "style", "nav", "footer", "header", "aside", "iframe", "noscript", "form", "svg"]):
        t.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    parts: list[str] = []
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "td", "th", "blockquote"]):
        txt = el.get_text(" ", strip=True)
        if not txt:
            continue
        if el.name and el.name[0] == "h" and el.name[1:].isdigit():
            parts.append(f"{'#' * int(el.name[1])} {txt}")
        elif el.name == "li":
            parts.append(f"- {txt}")
        else:
            parts.append(txt)
    return title, "\n\n".join(parts)


def _html(data: bytes, name: str) -> ParsedDoc:
    title, text = _html_to_text(_decode(data))
    if not text.strip():
        raise IngestError(f"'{name}' contains no readable text.")
    return ParsedDoc(name, "html", title or Path(name).stem, pages=[(None, text)])


# --------------------------------------------------------------------------------------
# multimodal
# --------------------------------------------------------------------------------------
def _image(data: bytes, name: str, cfg: Settings) -> ParsedDoc:
    import requests

    try:
        r = requests.post(
            f"{cfg.ollama_url}/api/generate",
            json={
                "model": cfg.vision_model,
                "prompt": "Describe this image in detail. Transcribe all visible text exactly. "
                "Describe charts, tables, diagrams, objects and layout.",
                "images": [base64.b64encode(data).decode()],
                "stream": False,
                "keep_alive": cfg.keep_alive,
            },
            timeout=cfg.request_timeout,
        )
        r.raise_for_status()
        desc = (r.json().get("response") or "").strip()
    except Exception as e:
        if "404" in str(e):
            raise IngestError(
                f"The vision model '{cfg.vision_model}' is not installed in Ollama. Run: ollama pull {cfg.vision_model}  "
                "(or a lighter one: ollama pull moondream, then set TRIDENT_VISION=moondream)."
            ) from e
        raise IngestError(f"Vision model '{cfg.vision_model}' failed for '{name}': {e}") from e
    if not desc:
        raise IngestError(f"Vision model returned nothing for '{name}'.")
    return ParsedDoc(name, "image", Path(name).stem, pages=[(None, f"# Image: {name}\n\n{desc}")])


def _need_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise IngestError("ffmpeg is required for audio/video. Install it (apt install ffmpeg / brew install ffmpeg).")
    return exe


_ASR_MODELS: dict = {}


def _faster_whisper_model(cfg: Settings):
    """Load once per process. Tries the best device, falls back to CPU if GPU libraries are broken."""
    key = ("fw", cfg.whisper_model)
    if key not in _ASR_MODELS:
        from faster_whisper import WhisperModel

        try:
            _ASR_MODELS[key] = WhisperModel(cfg.whisper_model, device="auto", compute_type="int8")
        except Exception as e:  # e.g. CUDA/cuBLAS missing
            log.warning("ASR on auto device failed (%s); retrying on CPU", e)
            _ASR_MODELS[key] = WhisperModel(cfg.whisper_model, device="cpu", compute_type="int8")
    return _ASR_MODELS[key]


def _load_wav(path: str):
    """Read our own 16 kHz mono PCM wav into float32 samples (so ASR never needs PyAV/ffmpeg bindings)."""
    import wave

    import numpy as np

    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise IngestError("Internal error: expected 16-bit PCM audio.")
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _transcribe(path: str, cfg: Settings) -> tuple[list[dict], str]:
    """ASR with faster-whisper if present (CPU int8, no torch), else openai-whisper."""
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        faster_whisper = None
    if faster_whisper is not None:
        try:
            model = _faster_whisper_model(cfg)
            # pass samples, not a path: faster-whisper's own decoder uses PyAV, whose newer releases break it
            segs, info = model.transcribe(_load_wav(path), vad_filter=True)
            return [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segs], info.language
        except Exception as e:
            msg = str(e)
            hint = ""
            if any(k in msg.lower() for k in ("connection", "resolve", "huggingface", "offline", "timed out", "max retries", "snapshot")):
                hint = (" The speech model must be downloaded once from Hugging Face; check your internet connection, "
                        "or download it first with: python -c \"from faster_whisper import WhisperModel; WhisperModel('" + cfg.whisper_model + "')\"")
            raise IngestError(f"Transcription failed: {type(e).__name__}: {msg[:300]}.{hint}") from e
    try:
        import whisper
    except ImportError as e:
        raise IngestError("Transcription needs faster-whisper: pip install faster-whisper") from e
    try:
        res = whisper.load_model(cfg.whisper_model).transcribe(path, fp16=False, verbose=False)
    except Exception as e:
        raise IngestError(f"Transcription failed: {type(e).__name__}: {str(e)[:300]}") from e
    segs = [{"start": s["start"], "end": s["end"], "text": s["text"].strip()} for s in res.get("segments", [])]
    return segs, res.get("language", "unknown")


def _audio_from(path: str, name: str, kind: str, cfg: Settings, frames_text: list[dict] | None = None) -> ParsedDoc:
    ffmpeg = _need_ffmpeg()
    wav = path + ".16k.wav"
    r = subprocess.run([ffmpeg, "-y", "-i", path, "-vn", "-ac", "1", "-ar", "16000", wav, "-loglevel", "error"], capture_output=True, timeout=1800)
    if r.returncode != 0 or not os.path.exists(wav):
        raise NoSpeechError(f"'{name}' has no readable audio track ({r.stderr.decode(errors='ignore')[:160].strip()}).")
    try:
        segs, lang = _transcribe(wav, cfg)
    finally:
        try:
            os.unlink(wav)
        except OSError:
            pass
    if frames_text:
        segs = sorted(segs + frames_text, key=lambda s: s["start"])
    if not any(s["text"] for s in segs):
        raise NoSpeechError(f"No speech detected in '{name}'.")
    return ParsedDoc(name, kind, Path(name).stem, segments=segs, meta={"language": lang})


def _keyframes(path: str, cfg: Settings, n: int | None = None) -> list[dict]:
    """Optional: caption N evenly spaced frames with the vision model (TRIDENT_VIDEO_FRAMES)."""
    import requests

    n = n or cfg.video_frames
    ffmpeg = _need_ffmpeg()
    probe = subprocess.run([ffmpeg, "-i", path], capture_output=True, text=True)
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", probe.stderr)
    dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0
    if dur <= 0:
        return []
    out: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(n):
            t = dur * (i + 0.5) / n
            fp = os.path.join(tmp, f"f{i}.jpg")
            subprocess.run([ffmpeg, "-y", "-ss", str(t), "-i", path, "-frames:v", "1", "-vf", "scale=768:-1", fp, "-loglevel", "error"], capture_output=True)
            if not os.path.exists(fp):
                continue
            try:
                with open(fp, "rb") as fh:
                    img = base64.b64encode(fh.read()).decode()
                r = requests.post(
                    f"{cfg.ollama_url}/api/generate",
                    json={"model": cfg.vision_model, "prompt": "Describe this video frame briefly, including any visible text.", "images": [img], "stream": False},
                    timeout=cfg.request_timeout,
                )
                desc = (r.json().get("response") or "").strip()
                if desc:
                    out.append({"start": t, "end": t + 1, "text": f"[Visual at {fmt_ts(t)}: {desc}]"})
            except Exception as e:  # frames are best-effort
                log.warning("frame caption failed: %s", e)
    return out


def _av_file(data: bytes, name: str, kind: str, cfg: Settings) -> ParsedDoc:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "in" + Path(name).suffix.lower())
        with open(path, "wb") as fh:
            fh.write(data)
        frames = _keyframes(path, cfg) if kind == "video" and cfg.video_frames > 0 else None
        try:
            return _audio_from(path, name, kind, cfg, frames)
        except NoSpeechError as e:
            if kind != "video":
                raise
            # silent video (nature footage, space clips, screen recordings): describe it visually instead
            caps = frames or _keyframes(path, cfg, n=8)
            if not caps:
                raise IngestError(f"{e} No visual captions could be made either; make sure the vision model is installed: ollama pull {cfg.vision_model}") from e
            return ParsedDoc(name, kind, Path(name).stem, segments=caps, meta={"language": "none", "visual_only": True})


def is_video_url(url: str) -> bool:
    return any(h in url.lower() for h in VIDEO_URL_HINTS)


def video_url(url: str, cfg: Settings) -> ParsedDoc:
    """Experimental: yt-dlp + ASR. Quality depends on the site and on yt-dlp keeping up with it."""
    try:
        import yt_dlp
    except ImportError as e:
        raise IngestError("Online video needs yt-dlp: pip install yt-dlp") from e
    with tempfile.TemporaryDirectory() as tmp:
        opts = {"format": "bestaudio/best", "outtmpl": os.path.join(tmp, "a.%(ext)s"), "quiet": True, "no_warnings": True, "noplaylist": True}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
        except Exception as e:
            raise IngestError(f"Could not download audio from {url}: {e}") from e
        files = [f for f in os.listdir(tmp) if f.startswith("a.")]
        if not files:
            raise IngestError("Audio download produced no file.")
        title = (info.get("title") or "video").strip()
        doc = _audio_from(os.path.join(tmp, files[0]), title, "video", cfg)
        doc.name, doc.title, doc.source = title, title, url
        doc.meta.update({"channel": info.get("uploader", ""), "duration": info.get("duration", 0)})
        return doc


# --------------------------------------------------------------------------------------
# web
# --------------------------------------------------------------------------------------
def assert_public_url(url: str, cfg: Settings) -> None:
    """SSRF guard: only http(s), and the host must not resolve to a private/loopback address."""
    u = urlparse(url)
    if u.scheme not in {"http", "https"} or not u.hostname:
        raise IngestError("Only http(s) URLs are supported.")
    if cfg.allow_private_urls:
        return
    try:
        infos = socket.getaddrinfo(u.hostname, u.port or (443 if u.scheme == "https" else 80))
    except socket.gaierror as e:
        raise IngestError(f"Cannot resolve host '{u.hostname}'.") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise IngestError("URL resolves to a private address. Set TRIDENT_ALLOW_PRIVATE_URLS=true to allow it.")


def fetch_url(url: str, cfg: Settings, max_bytes: int = 8_000_000) -> tuple[bytes, str]:
    import requests

    assert_public_url(url, cfg)
    try:
        with requests.get(url, timeout=20, stream=True, headers={"User-Agent": "Mozilla/5.0 (compatible; TridentRAG/1.0)"}) as r:
            r.raise_for_status()
            ctype = r.headers.get("content-type", "")
            body = b""
            for part in r.iter_content(65536):
                body += part
                if len(body) > max_bytes:
                    raise IngestError("Page is larger than 8 MB.")
    except IngestError:
        raise
    except Exception as e:
        raise IngestError(f"Could not fetch {url}: {e}") from e
    return body, ctype


def parse_url(url: str, cfg: Settings) -> ParsedDoc:
    if is_video_url(url):
        return video_url(url, cfg)
    body, ctype = fetch_url(url, cfg)
    host = urlparse(url).netloc
    if "pdf" in ctype or url.lower().split("?")[0].endswith(".pdf"):
        doc = _pdf(body, Path(urlparse(url).path).name or host)
    else:
        title, text = _html_to_text(_decode(body))
        if not text.strip():
            raise IngestError("The page has no readable text (it may need JavaScript).")
        doc = ParsedDoc(title or host, "web", title or host, pages=[(None, text)])
    doc.source = url
    if doc.kind != "pdf":
        doc.name = doc.title[:120] or host
    return doc


# --------------------------------------------------------------------------------------
# dispatch
# --------------------------------------------------------------------------------------
def parse_bytes(name: str, data: bytes, cfg: Settings) -> ParsedDoc:
    if not data:
        raise IngestError(f"'{name}' is empty.")
    if len(data) > cfg.max_upload_mb * 1024 * 1024:
        raise IngestError(f"'{name}' exceeds the {cfg.max_upload_mb} MB limit.")
    kind = kind_of(name)
    if kind == "pdf":
        return _pdf(data, name)
    if kind == "docx":
        return _docx(data, name)
    if kind == "html":
        return _html(data, name)
    if kind == "image":
        return _image(data, name, cfg)
    if kind in {"audio", "video"}:
        return _av_file(data, name, kind, cfg)
    text = _decode(data)
    if not text.strip():
        raise IngestError(f"'{name}' has no text.")
    if kind == "markdown" or kind == "text":
        return ParsedDoc(name, kind, Path(name).stem, pages=[(None, text)])
    return ParsedDoc(name, kind, Path(name).stem, raw=text)


def chunk_document(doc: ParsedDoc, cfg: Settings) -> list[ck.Chunk]:
    mx, ov, mn = cfg.chunk_tokens, cfg.chunk_overlap, cfg.min_chunk_tokens
    if doc.segments:
        chunks = ck.chunk_transcript(doc.segments, doc.title, mx)
    elif doc.kind == "code":
        chunks = ck.chunk_code(doc.raw, doc.name, mx)
    elif doc.kind == "log":
        chunks = ck.chunk_log(doc.raw, doc.title, mx)
    elif doc.kind == "csv":
        chunks = ck.chunk_csv(doc.raw, doc.title, mx)
    elif doc.kind == "json":
        chunks = ck.chunk_json(doc.raw, doc.title, mx)
    else:
        chunks = ck.chunk_prose(doc.pages, doc.title, mx, ov, mn)
    if not chunks:
        raise IngestError(f"'{doc.name}' produced no indexable text.")
    return chunks
