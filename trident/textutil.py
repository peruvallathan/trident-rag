"""Small, dependency-free text helpers shared by chunking, indexing and guardrails."""
from __future__ import annotations

import re
import unicodedata

# CJK / Thai etc. have no spaces between words; index them per character so that
# lexical search still works without a language-specific tokenizer.
_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯฀-๿]")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)

STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being
    do does did have has had this that these those it its i you he she we they me my your our their his her him hers them
    what which who whom whose when where why how can could should would will shall may might must
    about into over under than then so such not no yes tell me please give show""".split()
)


def est_tokens(text: str) -> int:
    """Cheap token estimate that is stable across languages (no tokenizer dependency)."""
    if not text:
        return 0
    cjk = len(_CJK.findall(text))
    words = len(_WORD.findall(_CJK.sub(" ", text)))
    return int(words * 1.3 + cjk * 1.1) + 1


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def lex_tokens(text: str) -> list[str]:
    """Lower-cased word tokens; CJK characters become single-character tokens."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _CJK.sub(lambda m: f" {m.group(0)} ", text)
    return _WORD.findall(text)


def content_tokens(text: str) -> list[str]:
    toks = lex_tokens(text)
    kept = [t for t in toks if t not in STOPWORDS and len(t) > 1 or _CJK.fullmatch(t)]
    return kept or toks


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?।。！？])\s+|\n(?=\s*[-*•\d]+[.)]?\s)", text)
    return [p.strip() for p in parts if p and p.strip()]


def fmt_ts(seconds: float) -> str:
    s = int(max(0, seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"
