"""Retrieval evaluation: does the right chunk come back, and how high?

Metrics (per question, gold = a substring that must appear in a retrieved chunk of the right doc):
  hit@k  : gold chunk is within the top-k retrieved chunks
  MRR    : mean reciprocal rank of the first gold chunk
  doc@1  : the top chunk comes from the right document (cross-document mixing check)

Compares dense-only, BM25-only and the full hybrid pipeline so the fusion gain is measured, not assumed.

  python eval/run_eval.py                       # offline hash embedder (CI smoke test, NOT representative)
  python eval/run_eval.py --embedder ollama     # real numbers with your local embedding model
  python eval/run_eval.py --min-hit 0.8         # exit non-zero below the threshold (CI gate)
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from trident.config import Settings  # noqa: E402
from trident.engine import Engine  # noqa: E402
from trident.llm import HashEmbedder, StubLLM  # noqa: E402
from trident.retrieval import rrf  # noqa: E402


def build(embedder_kind: str, corpus: Path, tmp: str) -> Engine:
    cfg = Settings.from_env()
    cfg = Settings(**{**cfg.__dict__, "data_dir": Path(tmp), "cache_enabled": False, "web_enabled": False})
    kw = {"llm": StubLLM(), "embedder": HashEmbedder()} if embedder_kind == "hash" else {}
    eng = Engine(cfg, **kw)
    for f in sorted(corpus.iterdir()):
        eng.ingest_bytes(f.name, f.read_bytes())
    return eng


def rank_lists(eng: Engine, q: str) -> dict[str, list[int]]:
    cfg, st = eng.cfg, eng.store
    dense = [i for i, _ in st.dense_search(eng.embedder.embed_query(q), cfg.top_k * 3)]
    lex = [i for i, _ in st.fts_search(q, cfg.top_k * 3)]
    fused = rrf([(dense, cfg.dense_weight), (lex, cfg.lexical_weight)], cfg.rrf_k)
    hybrid_raw = sorted(fused, key=fused.get, reverse=True)  # type: ignore[arg-type]
    # the engine returns reading order; rank by fused score (direct matches first) for evaluation
    hits = sorted(eng.retriever.search(q).hits, key=lambda h: (h.expanded, -h.score))
    full = [h.chunk.id for h in hits]
    return {"dense": dense, "bm25": lex, "rrf": hybrid_raw, "full": full}


def evaluate(eng: Engine, questions: list[dict], k: int) -> dict:
    systems = ["dense", "bm25", "rrf", "full"]
    agg = {s: {"h1": 0, "h3": 0, "hk": 0, "mrr": 0.0, "doc1": 0} for s in systems}
    misses: list[str] = []
    for item in questions:
        lists = rank_lists(eng, item["q"])
        for s in systems:
            ids = lists[s][:k]
            rows = eng.store.get_chunks(ids)
            first = None
            for rank, cid in enumerate(ids, 1):
                r = rows[cid]
                if r.doc_name == item["doc"] and item["gold"].lower() in r.text.lower():
                    first = rank
                    break
            if first:
                agg[s]["hk"] += 1
                agg[s]["h1"] += first == 1
                agg[s]["h3"] += first <= 3
                agg[s]["mrr"] += 1 / first
            if ids and rows[ids[0]].doc_name == item["doc"]:
                agg[s]["doc1"] += 1
            if s == "full" and not first:
                misses.append(item["q"])
    n = len(questions)
    out: dict = {
        s: {"hit@1": round(v["h1"] / n, 3), "hit@3": round(v["h3"] / n, 3), "hit@k": round(v["hk"] / n, 3), "mrr": round(v["mrr"] / n, 3), "doc@1": round(v["doc1"] / n, 3)}
        for s, v in agg.items()
    }
    return out | {"n": n, "k": k, "misses": misses}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", choices=["hash", "ollama"], default="hash")
    ap.add_argument("--corpus", type=Path, default=ROOT / "corpus")
    ap.add_argument("--questions", type=Path, default=ROOT / "questions.jsonl")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--min-hit", type=float, default=0.0, help="fail if full-pipeline hit@k is below this")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    questions = [json.loads(line) for line in a.questions.read_text().splitlines() if line.strip()]
    corpus = a.corpus
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "docs"
        stage.mkdir()
        for f in corpus.iterdir():
            if f.is_file():
                (stage / f.name).write_bytes(f.read_bytes())
        eng = build(a.embedder, stage, tmp)
        res = evaluate(eng, questions, a.k)
        res["embedder"] = eng.embedder.name
        res["chunks"] = eng.store.stats()["chunks"]

    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"embedder={res['embedder']}  docs=7  chunks={res['chunks']}  questions={res['n']}  k={res['k']}")
        print(f"{'system':<8} {'hit@1':>7} {'hit@3':>7} {'hit@k':>7} {'MRR':>7} {'doc@1':>7}")
        for s in ("dense", "bm25", "rrf", "full"):
            r = res[s]
            print(f"{s:<8} {r['hit@1']:>7.3f} {r['hit@3']:>7.3f} {r['hit@k']:>7.3f} {r['mrr']:>7.3f} {r['doc@1']:>7.3f}")
        if res["misses"]:
            print("\nfull-pipeline misses:")
            for m in res["misses"]:
                print("  -", m)
        if a.embedder == "hash":
            print("\nNOTE: hash embedder is a lexical stand-in. Re-run with --embedder ollama for meaningful numbers.")
    return 0 if res["full"]["hit@k"] >= a.min_hit else 1


if __name__ == "__main__":
    raise SystemExit(main())
