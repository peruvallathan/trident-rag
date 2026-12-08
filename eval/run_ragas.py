"""End-to-end RAGAS-style evaluation with local models.

  python eval/run_ragas.py                          # generator + judge = TRIDENT_LLM
  python eval/run_ragas.py --judge mistral          # use a stronger/different judge (recommended)
  python eval/run_ragas.py --limit 10 --out eval/reports/run1.json

Needs Ollama running with the generator, judge and embedding models pulled. Typical cost: ~10 judge
calls per question, so budget a few minutes for 26 questions on CPU. Compare runs before and after a
change (chunk size, top-k, model); do not read single scores as absolutes.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from trident.config import Settings  # noqa: E402
from trident.engine import Engine  # noqa: E402
from trident.evalmetrics import score_sample  # noqa: E402
from trident.llm import OllamaLLM  # noqa: E402

METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=ROOT / "corpus")
    ap.add_argument("--questions", type=Path, default=ROOT / "questions.jsonl")
    ap.add_argument("--judge", default=None, help="Ollama model used as judge (default: generator model)")
    ap.add_argument("--limit", type=int, default=10, help="questions to run (0 = all)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--resume", action="store_true", help="continue from eval/reports/partial.jsonl")
    a = ap.parse_args()

    items = [json.loads(line) for line in a.questions.read_text().splitlines() if line.strip()]
    items = [i for i in items if i.get("answer")]
    if a.limit:
        items = items[: a.limit]

    with tempfile.TemporaryDirectory() as tmp:
        cfg = Settings.from_env()
        cfg = Settings(**{**cfg.__dict__, "data_dir": Path(tmp), "cache_enabled": False, "web_enabled": False})
        eng = Engine(cfg)
        judge = OllamaLLM(eng.client, a.judge or cfg.llm_model, 0.0)
        for f in sorted(a.corpus.iterdir()):
            if f.is_file():
                eng.ingest_bytes(f.name, f.read_bytes())

        partial = ROOT / "reports" / "partial.jsonl"
        partial.parent.mkdir(parents=True, exist_ok=True)
        rows = [json.loads(line) for line in partial.read_text().splitlines()] if a.resume and partial.exists() else []
        if not a.resume:
            partial.write_text("")
        done_q = {r["q"] for r in rows}
        for n, it in enumerate(items, 1):
            if it["q"] in done_q:
                continue
            t0 = time.time()
            done = eng.answer(it["q"])
            ctx = [s["text"] for s in sorted(done["sources"], key=lambda s: (s.get("expanded", False), -(s.get("score") or 0))) if not s.get("expanded")]
            sc = score_sample(judge, eng.embedder, it["q"], done["answer"], ctx, it["answer"])
            rows.append({"q": it["q"], "answer": done["answer"], "route": done["route"], **sc.__dict__})
            with partial.open("a") as fh:
                fh.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            if any(rows[-1][m] is None for m in METRICS):
                print(f"      answer was: {done['answer'][:120]!r}")
            print(f"[{n}/{len(items)}] {time.time() - t0:5.1f}s " + " ".join(f"{m[:6]}={'-' if rows[-1][m] is None else format(rows[-1][m], '.2f')}" for m in METRICS), flush=True)

    summary = {m: round(st.mean(v), 3) for m in METRICS if (v := [r[m] for r in rows if r[m] is not None])}
    report = {"generator": cfg.llm_model, "judge": a.judge or cfg.llm_model, "embedder": cfg.embed_model, "n": len(rows), "summary": summary, "rows": rows}
    print("\n" + "\n".join(f"{m:<20} {summary.get(m, float('nan')):.3f}" for m in METRICS))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"\nreport written to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
