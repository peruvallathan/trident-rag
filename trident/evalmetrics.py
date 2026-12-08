"""RAGAS-style RAG metrics computed with a *local* LLM judge (no OpenAI, no ragas dependency).

Definitions follow the RAGAS paper/library, adapted to run on small local models:

  faithfulness       answer claims supported by the retrieved context / all answer claims
  answer_relevancy   mean cosine(question, questions regenerated from the answer)
  context_precision  average precision of relevant contexts in rank order (judged against the reference answer)
  context_recall     share of reference-answer sentences attributable to the retrieved context
  answer_correctness 0.75 * token-F1(answer, reference) + 0.25 * cosine(answer, reference)

Judge quality bounds metric quality: small judges are noisy, so prefer a larger judge model than the
generator and compare runs, not single scores. Every metric returns None when it cannot be computed.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .llm import LLM, Embedder
from .prompts import NOT_FOUND
from .textutil import lex_tokens, split_sentences

_CITE = re.compile(r"\[\d{1,2}\]")


_VERDICT = re.compile(r"(\d+)\s*[:.)\-]\s*(yes|no)\b", re.I)
_BARE = re.compile(r"\b(yes|no)\b", re.I)


def _single_yes_no(llm: LLM, instruction: str, preamble: str, item: str) -> bool | None:
    out = llm.complete(
        [
            {"role": "system", "content": instruction + "\nAnswer with exactly one word: yes or no."},
            {"role": "user", "content": f"{preamble}\n\nITEM: {item}"},
        ],
        temperature=0.0,
        max_tokens=4,
    ).strip().lower()
    m = _BARE.search(out)
    return None if not m else m.group(1) == "yes"


def _batch_yes_no(llm: LLM, instruction: str, preamble: str, items: list[str]) -> list[bool | None]:
    """Judge many items. Tries ONE call (`N: yes|no` lines); small models often ignore the format,
    so unparsed items fall back to one tiny yes/no call each (slower, but always works)."""
    if not items:
        return []
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(items, 1))
    out = llm.complete(
        [
            {"role": "system", "content": instruction + "\nFor EACH numbered item reply on its own line as `N: yes` or `N: no`. No explanations."},
            {"role": "user", "content": f"{preamble}\n\nITEMS:\n{numbered}"},
        ],
        temperature=0.0,
        max_tokens=8 * len(items) + 16,
    )
    found = {int(n): v.lower() == "yes" for n, v in _VERDICT.findall(out)}
    if not found:  # e.g. "yes, no, yes": accept only if the count matches exactly
        bare = [m.lower() == "yes" for m in _BARE.findall(out)]
        if len(bare) == len(items):
            found = {i: v for i, v in enumerate(bare, 1)}
    return [found[i] if i in found else _single_yes_no(llm, instruction, preamble, items[i - 1]) for i in range(1, len(items) + 1)]


def _lines(text: str, limit: int) -> list[str]:
    out = []
    for ln in text.splitlines():
        ln = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln).strip()
        if len(ln) > 3 and not ln.endswith(":"):
            out.append(ln)
    return out[:limit]


def _ctx(contexts: list[str]) -> str:
    return "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1))


def faithfulness(llm: LLM, answer: str, contexts: list[str], llm_claims: bool = False) -> float | None:
    clean = _CITE.sub("", answer).strip()
    if not clean:
        return None
    if NOT_FOUND.lower()[:30] in clean.lower():
        return 1.0  # an honest refusal makes no unsupported claim
    claims = split_sentences(clean)[:10] or [clean]
    if llm_claims:  # slower, finer-grained: ask the judge to decompose the answer
        claims = _lines(
            llm.complete(
                [
                    {"role": "system", "content": "Break the answer into short, self-contained factual claims. One claim per line, no numbering, no commentary."},
                    {"role": "user", "content": clean},
                ],
                temperature=0.0,
                max_tokens=200,
            ),
            10,
        ) or claims
    verdicts = _batch_yes_no(llm, "Is each claim fully supported by the context? Do not use outside knowledge.", f"CONTEXT:\n{_ctx(contexts)}", claims)
    scored = [v for v in verdicts if v is not None]
    return sum(scored) / len(scored) if scored else None


def context_precision(llm: LLM, question: str, reference: str, contexts: list[str]) -> float | None:
    if not contexts:
        return 0.0
    rel = _batch_yes_no(
        llm,
        "Is each context useful for producing the reference answer to the question?",
        f"QUESTION: {question}\nREFERENCE ANSWER: {reference}",
        [c[:600] for c in contexts],
    )
    if all(r is None for r in rel):
        return None
    hits, total = 0, 0.0
    for k, r in enumerate(rel, 1):
        if r:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


def context_recall(llm: LLM, reference: str, contexts: list[str]) -> float | None:
    sents = split_sentences(reference) or [reference]
    v = _batch_yes_no(llm, "Can each statement be attributed to the context?", f"CONTEXT:\n{_ctx([c[:600] for c in contexts])}", sents)
    scored = [x for x in v if x is not None]
    return sum(scored) / len(scored) if scored else None


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / d if d else 0.0


def answer_relevancy(llm: LLM, emb: Embedder, question: str, answer: str, n: int = 3) -> float | None:
    clean = _CITE.sub("", answer).strip()
    if not clean or NOT_FOUND.lower()[:30] in clean.lower():
        return 0.0 if clean else None
    gen = _lines(
        llm.complete(
            [
                {"role": "system", "content": f"Write {n} different questions that the given answer would be a direct reply to. One per line, no numbering."},
                {"role": "user", "content": clean},
            ],
            temperature=0.0,
            max_tokens=24 * n,
        ),
        n,
    )
    if not gen:
        return None
    q = emb.embed_query(question)
    return max(0.0, float(np.mean([_cos(q, emb.embed_query(g)) for g in gen])))


def token_f1(a: str, b: str) -> float:
    ta, tb = Counter(lex_tokens(_CITE.sub("", a))), Counter(lex_tokens(b))
    common = sum((ta & tb).values())
    if not common:
        return 0.0
    p, r = common / sum(ta.values()), common / sum(tb.values())
    return 2 * p * r / (p + r)


def answer_correctness(emb: Embedder, answer: str, reference: str) -> float:
    sim = max(0.0, _cos(emb.embed_query(_CITE.sub("", answer)), emb.embed_query(reference)))
    return 0.75 * token_f1(answer, reference) + 0.25 * sim


@dataclass
class Scores:
    faithfulness: float | None
    answer_relevancy: float | None
    context_precision: float | None
    context_recall: float | None
    answer_correctness: float | None


def score_sample(judge: LLM, emb: Embedder, question: str, answer: str, contexts: list[str], reference: str) -> Scores:
    return Scores(
        faithfulness(judge, answer, contexts),
        answer_relevancy(judge, emb, question, answer),
        context_precision(judge, question, reference, contexts),
        context_recall(judge, reference, contexts),
        answer_correctness(emb, answer, reference),
    )
