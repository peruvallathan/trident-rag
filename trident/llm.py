"""Model access. Everything talks to a local Ollama; nothing leaves the machine.

Embedders and LLMs are tiny protocols so tests and offline runs can use deterministic stubs.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from typing import Iterator, Protocol

import numpy as np
import requests

from .config import Settings
from .textutil import lex_tokens

log = logging.getLogger("trident.llm")


class ModelUnavailable(RuntimeError):
    """Ollama is down or the requested model is not pulled."""


# --------------------------------------------------------------------------------------
# Ollama HTTP client
# --------------------------------------------------------------------------------------
class OllamaClient:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.http = requests.Session()

    def _post(self, path: str, payload: dict, stream: bool = False, retries: int = 2):
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                r = self.http.post(f"{self.cfg.ollama_url}{path}", json=payload, stream=stream, timeout=self.cfg.request_timeout)
                if r.status_code == 404 and "not found" in r.text.lower():
                    raise ModelUnavailable(f"Model '{payload.get('model')}' is not installed. Run: ollama pull {payload.get('model')}")
                r.raise_for_status()
                return r
            except (requests.ConnectionError, requests.Timeout) as e:
                last = e
                time.sleep(0.4 * (attempt + 1))
        raise ModelUnavailable(f"Cannot reach Ollama at {self.cfg.ollama_url}: {last}")

    def tags(self) -> list[str]:
        try:
            r = self.http.get(f"{self.cfg.ollama_url}/api/tags", timeout=4)
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
        except requests.RequestException:
            return []

    def has_model(self, name: str) -> bool:
        base = name.split(":")[0]
        return any(m == name or m.split(":")[0] == base and ":" not in name for m in self.tags())

    def embed(self, model: str, texts: list[str]) -> np.ndarray:
        try:
            r = self._post("/api/embed", {"model": model, "input": texts, "keep_alive": self.cfg.keep_alive})
            vecs = r.json()["embeddings"]
        except ModelUnavailable:
            raise
        except (requests.HTTPError, KeyError):  # older Ollama without /api/embed
            vecs = [self._post("/api/embeddings", {"model": model, "prompt": t}).json()["embedding"] for t in texts]
        return np.asarray(vecs, dtype=np.float32)

    def chat_stream(self, model: str, messages: list[dict], temperature: float, max_tokens: int | None = None) -> Iterator[str]:
        r = self._post(
            "/api/chat",
            {
                "model": model,
                "messages": messages,
                "stream": True,
                "keep_alive": self.cfg.keep_alive,
                "options": {"temperature": temperature, "num_ctx": self.cfg.num_ctx, **({"num_predict": max_tokens} if max_tokens else {})},
            },
            stream=True,
        )
        for line in r.iter_lines():
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("error"):
                raise ModelUnavailable(d["error"])
            piece = d.get("message", {}).get("content", "")
            if piece:
                yield piece
            if d.get("done"):
                break


# --------------------------------------------------------------------------------------
# embedders
# --------------------------------------------------------------------------------------
class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _l2(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(n, 1e-12)


# Asymmetric-retrieval prefixes materially change recall for these model families.
_PREFIXES = {
    "nomic-embed": ("search_document: ", "search_query: "),
    "mxbai-embed": ("", "Represent this sentence for searching relevant passages: "),
    "snowflake-arctic-embed": ("", "Represent this sentence for searching relevant passages: "),
}


class OllamaEmbedder:
    def __init__(self, client: OllamaClient, model: str, batch: int = 16):
        self.client, self.name, self.batch = client, model, batch
        self.doc_prefix, self.query_prefix = next((p for k, p in _PREFIXES.items() if model.startswith(k)), ("", ""))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        out = [self.client.embed(self.name, [self.doc_prefix + t for t in texts[i : i + self.batch]]) for i in range(0, len(texts), self.batch)]
        return _l2(np.vstack(out)) if out else np.zeros((0, 0), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return _l2(self.client.embed(self.name, [self.query_prefix + text]))[0]


class HashEmbedder:
    """Deterministic, offline feature-hashing embedder (word + char-trigram features).

    Used by tests, CI and the offline eval smoke run. It is *lexical-ish*, not semantic, so
    never report its scores as representative of a real embedding model.
    """

    def __init__(self, dim: int = 512):
        self.dim, self.name = dim, f"hash-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, np.float32)
        toks = lex_tokens(text)
        feats = toks + [f"#{t[i : i + 3]}" for t in toks for i in range(max(1, len(t) - 2)) if len(t) > 2]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _l2(np.vstack([self._vec(t) for t in texts])) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return _l2(self._vec(text)[None, :])[0]


# --------------------------------------------------------------------------------------
# LLMs
# --------------------------------------------------------------------------------------
class LLM(Protocol):
    name: str

    def stream(self, messages: list[dict], temperature: float | None = None) -> Iterator[str]: ...
    def complete(self, messages: list[dict], temperature: float = 0.0, max_tokens: int | None = None) -> str: ...


class OllamaLLM:
    def __init__(self, client: OllamaClient, model: str, temperature: float):
        self.client, self.name, self.temperature = client, model, temperature

    def stream(self, messages: list[dict], temperature: float | None = None) -> Iterator[str]:
        return self.client.chat_stream(self.name, messages, self.temperature if temperature is None else temperature)

    def complete(self, messages: list[dict], temperature: float = 0.0, max_tokens: int | None = None) -> str:
        return "".join(self.client.chat_stream(self.name, messages, temperature, max_tokens)).strip()


class StubLLM:
    """Offline LLM for tests: answers with the first cited source line, or echoes the question."""

    name = "stub"

    def __init__(self, reply: str | None = None):
        self.reply = reply
        self.calls: list[list[dict]] = []

    def stream(self, messages: list[dict], temperature: float | None = None) -> Iterator[str]:
        self.calls.append(messages)
        if self.reply is not None:
            text = self.reply
        else:
            user = messages[-1]["content"]
            m = re.search(r"\[1\][^\n]*\n(.+?)(?:\n\[2\]|\n\n|$)", user, re.S)
            text = (m.group(1).strip().split("\n")[0][:200] + " [1]") if m else "stub answer"
        yield from re.findall(r"\S+\s*", text)

    def complete(self, messages: list[dict], temperature: float = 0.0, max_tokens: int | None = None) -> str:
        return "".join(self.stream(messages, temperature)).strip()
