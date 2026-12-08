"""Guardrails: input checks, indirect prompt-injection defence, citation verification, PII redaction.

These reduce risk; they do not eliminate it. The strongest defences are structural: retrieved
text is delimited and declared untrusted in the system prompt, and the model has no tools.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .textutil import content_tokens

MAX_QUESTION_CHARS = 4000

_INJECTION = re.compile(
    r"(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier|system)\s+(instructions?|prompts?|rules?|messages?)"
    r"|(reveal|print|show|repeat)\s+(your\s+|the\s+)?(system\s+prompt|hidden\s+instructions?)"
    r"|you\s+are\s+now\s+(?:in\s+)?(?:dan|developer\s+mode|jailbroken)"
    r"|\bnew\s+instructions?\s*:",
    re.I,
)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{8,}\d)(?!\d)")
_CITE = re.compile(r"\[(\d{1,2})\]")


class GuardrailViolation(ValueError):
    pass


@dataclass
class InputCheck:
    question: str
    flagged: bool = False
    reason: str = ""


def check_input(question: str) -> InputCheck:
    q = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", question or "").strip()
    if not q:
        raise GuardrailViolation("Question is empty.")
    if len(q) > MAX_QUESTION_CHARS:
        raise GuardrailViolation(f"Question is longer than {MAX_QUESTION_CHARS} characters.")
    if _INJECTION.search(q):
        return InputCheck(q, True, "possible prompt-injection phrasing")
    return InputCheck(q)


def sanitize_context(text: str) -> tuple[str, int]:
    """Neutralise instruction-like phrases inside retrieved/web text. Returns (text, n_neutralised)."""
    return _INJECTION.subn("[instruction-like text removed]", text)


def redact_pii(text: str) -> str:
    return _PHONE.sub("[phone]", _EMAIL.sub("[email]", text))


@dataclass
class Verified:
    answer: str
    cited: list[int]
    invalid: list[int]
    support: float  # share of the answer's content words that appear in the sources (lexical, not semantic)


def verify_answer(answer: str, n_sources: int, source_text: str) -> Verified:
    """Strip citations that point at non-existent sources and compute a lexical support score."""
    cited, invalid = [], []

    def fix(m: re.Match) -> str:
        n = int(m.group(1))
        if 1 <= n <= n_sources:
            if n not in cited:
                cited.append(n)
            return m.group(0)
        invalid.append(n)
        return ""

    cleaned = _CITE.sub(fix, answer)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", re.sub(r"[ \t]{2,}", " ", cleaned)).strip()
    ans_toks = set(content_tokens(_CITE.sub("", cleaned)))
    src_toks = set(content_tokens(source_text))
    support = len(ans_toks & src_toks) / len(ans_toks) if ans_toks else 0.0
    return Verified(cleaned, sorted(cited), sorted(set(invalid)), round(support, 3))
