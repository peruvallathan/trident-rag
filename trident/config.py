"""Central configuration. Every knob is an environment variable (12-factor)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except ImportError:  # python-dotenv is optional
        pass


def _s(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _i(key: str, default: int) -> int:
    return int(os.environ.get(key, default))


def _f(key: str, default: float) -> float:
    return float(os.environ.get(key, default))


def _b(key: str, default: bool) -> bool:
    return os.environ.get(key, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- models (all served by a local Ollama) ---
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "llama3.2"
    embed_model: str = "nomic-embed-text"
    vision_model: str = "llava"
    num_ctx: int = 4096
    keep_alive: str = "30m"
    request_timeout: int = 180

    # --- storage ---
    data_dir: Path = Path("./data")

    # --- chunking (tokens are estimated, see textutil.est_tokens) ---
    chunk_tokens: int = 320
    chunk_overlap: int = 48
    min_chunk_tokens: int = 60

    # --- retrieval ---
    candidates: int = 30  # per retriever, before fusion
    top_k: int = 6  # chunks handed to the LLM (before neighbour expansion)
    context_tokens: int = 2200  # hard budget for the context block
    rrf_k: int = 60
    dense_weight: float = 1.0
    lexical_weight: float = 1.0
    mmr_lambda: float = 0.75  # 1.0 = pure relevance, lower = more diversity
    neighbor_window: int = 1  # adjacent chunks pulled in for the best hits
    focus_ratio: float = 1.5  # auto-scope to one document when it dominates
    min_dense: float = 0.35  # semantic-only relevance floor (model dependent, tune with eval)
    reranker: str = ""  # e.g. "BAAI/bge-reranker-base" (needs sentence-transformers)

    # --- generation ---
    temperature: float = 0.1
    history_turns: int = 4
    summary_chunks: int = 12

    # --- web / ingestion ---
    web_enabled: bool = True
    web_results: int = 4
    allow_private_urls: bool = False
    max_upload_mb: int = 100
    whisper_model: str = "base"
    video_frames: int = 0  # >0 captions N keyframes of a video with the vision model

    # --- cache / ops ---
    cache_enabled: bool = True
    cache_max_entries: int = 2000
    web_cache_ttl: int = 600
    api_key: str = ""
    log_level: str = "INFO"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "trident.db"

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        d = cls()
        return cls(
            ollama_url=_s("OLLAMA_URL", d.ollama_url).rstrip("/"),
            llm_model=_s("TRIDENT_LLM", d.llm_model),
            embed_model=_s("TRIDENT_EMBED", d.embed_model),
            vision_model=_s("TRIDENT_VISION", d.vision_model),
            num_ctx=_i("TRIDENT_NUM_CTX", d.num_ctx),
            keep_alive=_s("TRIDENT_KEEP_ALIVE", d.keep_alive),
            request_timeout=_i("TRIDENT_TIMEOUT", d.request_timeout),
            data_dir=Path(_s("TRIDENT_DATA_DIR", str(d.data_dir))),
            chunk_tokens=_i("TRIDENT_CHUNK_TOKENS", d.chunk_tokens),
            chunk_overlap=_i("TRIDENT_CHUNK_OVERLAP", d.chunk_overlap),
            min_chunk_tokens=_i("TRIDENT_MIN_CHUNK_TOKENS", d.min_chunk_tokens),
            candidates=_i("TRIDENT_CANDIDATES", d.candidates),
            top_k=_i("TRIDENT_TOP_K", d.top_k),
            context_tokens=_i("TRIDENT_CONTEXT_TOKENS", d.context_tokens),
            rrf_k=_i("TRIDENT_RRF_K", d.rrf_k),
            dense_weight=_f("TRIDENT_DENSE_WEIGHT", d.dense_weight),
            lexical_weight=_f("TRIDENT_LEXICAL_WEIGHT", d.lexical_weight),
            mmr_lambda=_f("TRIDENT_MMR_LAMBDA", d.mmr_lambda),
            neighbor_window=_i("TRIDENT_NEIGHBOR_WINDOW", d.neighbor_window),
            focus_ratio=_f("TRIDENT_FOCUS_RATIO", d.focus_ratio),
            min_dense=_f("TRIDENT_MIN_DENSE", d.min_dense),
            reranker=_s("TRIDENT_RERANKER", d.reranker),
            temperature=_f("TRIDENT_TEMPERATURE", d.temperature),
            history_turns=_i("TRIDENT_HISTORY_TURNS", d.history_turns),
            summary_chunks=_i("TRIDENT_SUMMARY_CHUNKS", d.summary_chunks),
            web_enabled=_b("TRIDENT_WEB", d.web_enabled),
            web_results=_i("TRIDENT_WEB_RESULTS", d.web_results),
            allow_private_urls=_b("TRIDENT_ALLOW_PRIVATE_URLS", d.allow_private_urls),
            max_upload_mb=_i("TRIDENT_MAX_UPLOAD_MB", d.max_upload_mb),
            whisper_model=_s("TRIDENT_WHISPER", d.whisper_model),
            video_frames=_i("TRIDENT_VIDEO_FRAMES", d.video_frames),
            cache_enabled=_b("TRIDENT_CACHE", d.cache_enabled),
            cache_max_entries=_i("TRIDENT_CACHE_MAX", d.cache_max_entries),
            web_cache_ttl=_i("TRIDENT_WEB_CACHE_TTL", d.web_cache_ttl),
            api_key=_s("TRIDENT_API_KEY", d.api_key),
            log_level=_s("TRIDENT_LOG_LEVEL", d.log_level),
        )
