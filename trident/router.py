"""Intent routing and follow-up resolution (the "agentic" prong).

A transparent rule-based router decides *where an answer should come from*; it is cheap,
deterministic, unit-tested and never spends an LLM call on routing. The single LLM call this
module may make is rewriting a follow-up ("what about its price?") into a standalone query.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .llm import LLM
from .prompts import CONDENSE_SYSTEM
from .textutil import content_tokens

DOCS, WEB, GENERAL = "docs", "web", "general"

_SUMMARY = re.compile(
    r"\b(summari[sz]e|summary|overview|tl;?dr|gist|main points?|key points?|key takeaways?|what(?:'s| is) (?:this|it|the (?:document|doc|file|video|audio|paper|article|pdf)) (?:about)?|what is this about|about this)\b", re.I
)
_DOC_REF = re.compile(
    r"\b(this|the|my|that|uploaded|attached)\s+(document|doc|file|pdf|paper|article|video|audio|recording|transcript|podcast|talk|speech|code|log|report|page|image|picture|sheet|spreadsheet|csv|book|chapter|author|speaker|narrator|characters?)\b|\bin (the|this) (doc|document|file|video|audio)\b|\bthe (author|speaker)\b", re.I
)
_WEB = re.compile(
    r"\b(latest|current(?:ly)?|today|tonight|yesterday|right now|breaking|news|headlines?|recent(?:ly)?|this (?:week|month|year)|stock price|share price|exchange rate|weather|forecast|score|scores|results?\b.*\b(?:election|match|game)|who won|price of|release date|search (?:the )?(?:web|online|internet)|google|look up|trending|live)\b", re.I
)
_YEAR = re.compile(r"\b(20[2-9]\d)\b")
_SMALLTALK = re.compile(r"^\s*(hi|hello|hey|thanks?|thank you|ok(?:ay)?|good (?:morning|evening|afternoon)|how are you|who are you|what can you do)\b[\s!.?]*$", re.I)
_ENTITY = re.compile(r"^\s*(who\s+(is|was|are|were)|tell me about|what do you know about)\b", re.I)
_CONTINUER = re.compile(r"^\s*(and|also|then|so|but|what about|how about|why|how so|really|more)\b", re.I)
_FOLLOWUP = re.compile(r"\b(it|its|they|them|their|this|that|those|these|he|she|his|her|the same|former|latter|above|previous|earlier|more|elaborate|continue)\b", re.I)


_MEDIA = [
    (re.compile(r"\b(images?|pictures?|photos?|photographs?|screenshots?|pics?)\b", re.I), "image", re.compile(r"\b(images|pictures|photos|photographs|screenshots|pics)\b", re.I)),
    (re.compile(r"\b(videos?|clips?|footage|reels?)\b", re.I), "video", re.compile(r"\b(videos|clips|reels)\b", re.I)),
    (re.compile(r"\b(audios?|recordings?|podcasts?|voice notes?)\b", re.I), "audio", re.compile(r"\b(audios|recordings|podcasts)\b", re.I)),
    (re.compile(r"\b(pdfs?)\b", re.I), "pdf", re.compile(r"\bpdfs\b", re.I)),
    (re.compile(r"\b(csv|spreadsheets?)\b", re.I), "csv", re.compile(r"\b(spreadsheets)\b", re.I)),
]


def media_scope(question: str, docs: list) -> list[int] | None:
    """If the question names a media type ("the picture", "this video", "the pdf") and documents of that
    type exist, restrict the search to them. Singular wording picks the most recently added one."""
    for rx, kind, plural in _MEDIA:
        if rx.search(question):
            of_kind = sorted((d for d in docs if d.kind == kind), key=lambda d: (d.created, d.id), reverse=True)
            if of_kind:
                return [d.id for d in of_kind] if plural.search(question) else [of_kind[0].id]
    return None


@dataclass
class Decision:
    route: str
    reason: str
    summary: bool = False
    explicit_doc: bool = False  # the user pointed at their documents; never downgrade to web/general
    wants_web: bool = False


def classify(question: str, has_docs: bool, web_enabled: bool = True) -> Decision:
    """Pre-retrieval decision. 'docs' may still be downgraded by the engine if retrieval finds nothing."""
    q = question.strip()
    if _SMALLTALK.match(q):
        return Decision(GENERAL, "small talk")
    hard_web = web_enabled and (bool(_WEB.search(q)) or any(int(y) >= 2025 for y in _YEAR.findall(q)))
    soft_web = web_enabled and bool(_ENTITY.match(q))  # "who is X": a 3B model's memory is unreliable, prefer the web
    refers_doc = bool(_DOC_REF.search(q))
    is_summary = bool(_SUMMARY.search(q))
    if has_docs and (refers_doc or is_summary):
        return Decision(DOCS, "refers to your documents", summary=is_summary, explicit_doc=True, wants_web=hard_web or soft_web)
    if hard_web or (soft_web and not has_docs):
        return Decision(WEB, "needs current information" if hard_web else "looking this up on the web", wants_web=True)
    if has_docs:
        return Decision(DOCS, "documents available", wants_web=soft_web)
    return Decision(GENERAL, "no documents indexed")


def needs_condense(question: str, history: list[dict]) -> bool:
    """Only rewrite genuine follow-ups; a self-contained question must never be touched."""
    if not history:
        return False
    return len(question.split()) <= 2 or bool(_FOLLOWUP.search(question)) or bool(_CONTINUER.match(question))


def condense(question: str, history: list[dict], llm: LLM, turns: int = 4) -> str:
    """Rewrite a follow-up into a standalone question. Falls back to the original on any failure."""
    if not needs_condense(question, history):
        return question
    recent = history[-turns * 2 :]
    convo = "\n".join(f"{m['role'].upper()}: {m['content'][:500]}" for m in recent)
    try:
        out = llm.complete(
            [
                {"role": "system", "content": CONDENSE_SYSTEM},
                {"role": "user", "content": f"Conversation:\n{convo}\n\nFollow-up question: {question}\n\nStandalone question:"},
            ],
            temperature=0.0,
        )
    except Exception:
        return question
    out = out.strip().strip('"').split("\n")[0].strip()
    if not 3 <= len(out) <= 400:
        return question
    # a faithful rewrite only ADDS context: it must keep every meaningful word the user typed
    return out if set(content_tokens(question)) <= set(content_tokens(out)) else question
