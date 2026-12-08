"""Hybrid retrieval pipeline.

  query -> dense top-N  \
                         > weighted Reciprocal Rank Fusion -> (optional cross-encoder rerank)
  query -> BM25  top-N  /        -> auto document focus -> MMR diversification
                                  -> neighbour expansion -> token-budgeted context

Every stage is observable through `Retrieval.trace`, which the UI shows in the inspector.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np

from .config import Settings
from .llm import Embedder
from .store import ChunkRow, Store
from .textutil import content_tokens, est_tokens

_COMPARE = re.compile(r"\b(compare|comparison|versus|vs\.?|difference|differences|both|contrast|between)\b", re.I)


@dataclass
class Hit:
    chunk: ChunkRow
    score: float = 0.0
    dense: float | None = None
    lexical: float | None = None
    dense_rank: int | None = None
    lexical_rank: int | None = None
    expanded: bool = False  # pulled in as a neighbour, not matched directly


@dataclass
class Retrieval:
    hits: list[Hit] = field(default_factory=list)
    relevant: bool = False
    top_dense: float = 0.0
    lexical_hits: int = 0
    focused_doc: str | None = None
    trace: dict = field(default_factory=dict)


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Optional. Requires `pip install sentence-transformers` and a local model download."""

    def __init__(self, model: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, p) for p in passages])]


def rrf(rankings: Sequence[tuple[Sequence[int], float]], k: int) -> dict[int, float]:
    """Weighted Reciprocal Rank Fusion: score(d) = sum_i w_i / (k + rank_i(d))."""
    scores: dict[int, float] = {}
    for ids, weight in rankings:
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
    return scores


def mmr(ids: list[int], rel: dict[int, float], vecs: np.ndarray, k: int, lam: float) -> list[int]:
    """Maximal Marginal Relevance: trade relevance against redundancy with already chosen chunks."""
    if len(ids) <= k:
        return ids
    lo, hi = min(rel.values()), max(rel.values())
    norm = {i: (rel[i] - lo) / (hi - lo) if hi > lo else 1.0 for i in ids}
    idx = {cid: n for n, cid in enumerate(ids)}
    chosen: list[int] = [max(ids, key=lambda i: norm[i])]
    while len(chosen) < k:
        best, best_val = None, -1e9
        for cid in ids:
            if cid in chosen:
                continue
            red = max(float(vecs[idx[cid]] @ vecs[idx[c]]) for c in chosen)
            val = lam * norm[cid] - (1 - lam) * red
            if val > best_val:
                best, best_val = cid, val
        chosen.append(best)  # type: ignore[arg-type]
    return chosen


class Retriever:
    def __init__(self, store: Store, embedder: Embedder, cfg: Settings, reranker: Reranker | None = None):
        self.store, self.embedder, self.cfg, self.reranker = store, embedder, cfg, reranker

    # ------------------------------------------------------------------
    def search(self, query: str, doc_ids: Sequence[int] | None = None, k: int | None = None) -> Retrieval:
        cfg, k = self.cfg, k or self.cfg.top_k
        out = Retrieval()
        if self.store.stats()["chunks"] == 0 or (doc_ids is not None and not doc_ids):
            return out

        qvec = self.embedder.embed_query(query)
        dense = self.store.dense_search(qvec, cfg.candidates, doc_ids)
        lex = self.store.fts_search(query, cfg.candidates, doc_ids)
        out.top_dense = dense[0][1] if dense else 0.0
        out.lexical_hits = len(lex)
        out.trace["dense_candidates"], out.trace["lexical_candidates"] = len(dense), len(lex)

        fused = rrf([([i for i, _ in dense], cfg.dense_weight), ([i for i, _ in lex], cfg.lexical_weight)], cfg.rrf_k)
        if not fused:
            return out
        d_score, l_score = dict(dense), dict(lex)
        d_rank = {i: n for n, (i, _) in enumerate(dense, 1)}
        l_rank = {i: n for n, (i, _) in enumerate(lex, 1)}
        pool = sorted(fused, key=fused.get, reverse=True)[: cfg.candidates]  # type: ignore[arg-type]
        rows = self.store.get_chunks(pool)
        pool = [i for i in pool if i in rows]

        # optional cross-encoder rerank of the fused pool
        score = dict(fused)
        if self.reranker and len(pool) > 1:
            rr = self.reranker.score(query, [rows[i].ctx + "\n" + rows[i].text for i in pool])
            score = {i: s for i, s in zip(pool, rr)}
            pool = sorted(pool, key=score.get, reverse=True)  # type: ignore[arg-type]
            out.trace["reranked"] = True

        # automatic single-document focus (prevents cross-document answer mixing)
        if doc_ids is None or len(doc_ids) > 1:
            pool, out.focused_doc = self._focus(query, pool, rows, score)

        # relevance gate: lexical evidence in the (focused) pool, or a confident semantic match
        overlap = max((lexical_overlap(query, rows[i].ctx + " " + rows[i].text) for i in pool[:5]), default=0.0)
        dense_in_pool = max((d_score.get(i, -1.0) for i in pool), default=0.0)
        out.top_dense = dense_in_pool
        out.trace["lexical_overlap"] = round(overlap, 3)
        # a distinctive (rare) query term found in the top chunks is strong evidence even when other words are generic
        n_chunks = self.store.stats()["chunks"]
        rare_cut = max(2, int(0.1 * n_chunks))
        top_text = " ".join((rows[i].ctx + " " + rows[i].text) for i in pool[:5])
        top_toks = set(content_tokens(top_text))
        rare_hit = any(t in top_toks and self.store.doc_freq(t) <= rare_cut for t in set(content_tokens(query)))
        out.trace["rare_term_hit"] = rare_hit
        out.relevant = bool(pool) and (overlap >= 0.5 or dense_in_pool >= cfg.min_dense or (rare_hit and overlap >= 0.3))

        # diversify
        vecs = self.store.vectors(pool)
        chosen = mmr(pool, {i: score[i] for i in pool}, vecs, k, cfg.mmr_lambda)
        hits = [
            Hit(rows[i], score[i], d_score.get(i), l_score.get(i), d_rank.get(i), l_rank.get(i))
            for i in chosen
        ]

        hits = self._expand_and_budget(hits)
        out.hits = hits
        out.trace["selected"] = len(hits)
        return out

    # ------------------------------------------------------------------
    def _focus(self, query: str, pool: list[int], rows: dict[int, ChunkRow], score: dict[int, float]) -> tuple[list[int], str | None]:
        if _COMPARE.search(query) or not pool:
            return pool, None
        per_doc: dict[int, list[float]] = {}
        for i in pool:
            per_doc.setdefault(rows[i].doc_id, []).append(score[i])
        if len(per_doc) < 2:
            return pool, None
        agg = {d: sum(sorted(v, reverse=True)[:3]) for d, v in per_doc.items()}
        ranked = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)
        (best, s1), (_, s2) = ranked[0], ranked[1]
        if s2 <= 0 or s1 / s2 >= self.cfg.focus_ratio:
            kept = [i for i in pool if rows[i].doc_id == best]
            return kept, next(r.doc_name for r in rows.values() if r.doc_id == best)
        return pool, None

    def _expand_and_budget(self, hits: list[Hit]) -> list[Hit]:
        cfg = self.cfg
        have = {h.chunk.id for h in hits}
        budget = cfg.context_tokens
        used = 0
        kept: list[Hit] = []
        for h in hits:  # relevance order; drop what does not fit
            if used + h.chunk.ntok > budget and kept:
                continue
            kept.append(h)
            used += h.chunk.ntok
        # neighbours of the strongest hits give the model the surrounding sentences
        for h in kept[:2]:
            for off in range(1, cfg.neighbor_window + 1):
                for o in (h.chunk.ord - off, h.chunk.ord + off):
                    nb = self.store.neighbor(h.chunk.doc_id, o) if o >= 0 else None
                    if nb and nb.id not in have and used + nb.ntok <= budget:
                        kept.append(Hit(nb, h.score * 0.5, expanded=True))
                        have.add(nb.id)
                        used += nb.ntok
        # reading order: by document (best document first), then position
        best_doc_order: dict[int, int] = {}
        for h in kept:
            best_doc_order.setdefault(h.chunk.doc_id, len(best_doc_order))
        kept.sort(key=lambda h: (best_doc_order[h.chunk.doc_id], h.chunk.ord))
        return kept


def lexical_overlap(query: str, text: str) -> float:
    q = set(content_tokens(query))
    if not q:
        return 0.0
    return len(q & set(content_tokens(text))) / len(q)


def context_tokens(hits: Sequence[Hit]) -> int:
    return sum(est_tokens(h.chunk.text) for h in hits)
