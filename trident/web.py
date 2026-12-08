"""Live web search + page reading for questions that need current information."""
from __future__ import annotations

import logging
from dataclasses import dataclass

from . import chunking as ck
from .config import Settings
from .parsers import IngestError, _decode, _html_to_text, fetch_url
from .retrieval import lexical_overlap

log = logging.getLogger("trident.web")


@dataclass
class WebPassage:
    title: str
    url: str
    text: str


def search(query: str, cfg: Settings) -> list[dict]:
    """DuckDuckGo via the `ddgs` package (falls back to the older `duckduckgo_search`)."""
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS  # type: ignore
    except ImportError:
        log.warning("web search disabled: pip install ddgs")
        return []
    try:
        with DDGS() as d:
            res = list(d.text(query, max_results=cfg.web_results + 2)) or []
    except Exception as e:
        log.warning("web search failed: %s", e)
        return []
    return [{"title": r.get("title", ""), "url": r.get("href") or r.get("url", ""), "snippet": r.get("body", "")} for r in res if r.get("href") or r.get("url")]


def gather(query: str, cfg: Settings, max_passages: int = 5) -> list[WebPassage]:
    """Search, fetch the top pages, and keep the passages that best overlap the question."""
    results = search(query, cfg)
    passages: list[WebPassage] = []
    for r in results[: cfg.web_results]:
        passages.append(WebPassage(r["title"], r["url"], r["snippet"]))  # snippet is always usable
        try:
            body, ctype = fetch_url(r["url"], cfg, max_bytes=2_000_000)
            if "html" not in ctype and "text" not in ctype:
                continue
            _, text = _html_to_text(_decode(body))
            chunks = ck.chunk_prose([(None, text)], r["title"], 220, 0, 40)
            ranked = sorted(chunks, key=lambda c: lexical_overlap(query, c.text), reverse=True)[:2]
            for c in ranked:
                if lexical_overlap(query, c.text) > 0:
                    passages.append(WebPassage(r["title"], r["url"], c.text))
        except (IngestError, Exception) as e:  # one bad site must not fail the answer
            log.debug("skip %s: %s", r["url"], e)
    passages.sort(key=lambda p: lexical_overlap(query, p.text), reverse=True)
    seen, out = set(), []
    for p in passages:
        key = (p.url, p.text[:80])
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
        if len(out) >= max_passages:
            break
    return out
