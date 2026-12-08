# 🔱 Trident RAG

**Ask questions about your own files and get cited answers, running entirely on your machine.**

Trident RAG is a local retrieval-augmented generation (RAG) system. You upload documents, and it answers questions from them with numbered citations. The language model, embeddings, image understanding and speech-to-text all run locally through [Ollama](https://ollama.com), so there are no API keys and your documents never leave your computer.

## What it can do

- **Read many file types:** PDF, Word, HTML, Markdown, text, code, logs, CSV, JSON, images, audio and video.
- **Answer with citations:** every answer points to the exact passage, page, timestamp or line it came from.
- **Search smartly:** it combines meaning-based (vector) search with keyword (BM25) search, so it finds both concepts and exact terms like error codes.
- **Choose the right source:** it answers from your documents, from the web for current events, or from the model's general knowledge, and shows which one it used.
- **Keep things organised:** the newest document is active, older ones move to history, and chats are saved under the document they were about.
- **Stay trustworthy:** it checks citations, defends against prompt injection, and never serves a stale cached answer after a document changes.
- **Be measured:** built-in evaluation scripts report retrieval and RAGAS-style answer metrics on your own data.

It has a web UI (Streamlit) and a REST API (FastAPI).

## How to use it

**1. Install the models (one time)**

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
ollama pull llava              # optional, for images
```

**2. Install and start**

```bash
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip install -r requirements-media.txt   # optional, for audio/video (needs ffmpeg)

python3 -m streamlit run app.py                    # UI at http://localhost:8501
python3 -m uvicorn trident.api:app --port 8000     # optional REST API at http://localhost:8000
```

If `pip` fails with `failed to map segment from shared object`, your `/tmp` is mounted `noexec`. Run `mkdir -p ~/tmp && TMPDIR=~/tmp python3 -m pip install -r requirements.txt`.

**3. Use it**

Drop files into the sidebar (or paste a URL) and click **Index**. Then ask questions in the chat box. Click **Sources** under an answer to see the passages it used.

## How to test it

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pytest                                  # automated tests
python3 -m ruff check .                            # lint

python3 eval/run_eval.py --embedder ollama         # retrieval quality (hit@k, MRR)
python3 eval/run_ragas.py --judge llama3.2 --limit 10   # answer quality (RAGAS-style)
```

The tests run real files of every supported type through the real parsers and database. Only the model services are replaced by stand-ins, so passing tests prove the plumbing, and the eval scripts measure answer quality with your real models.

## How to deploy it

```bash
export TRIDENT_API_KEY=$(python3 -c "import secrets; print(secrets.token_hex(24))")
docker compose up -d --build       # Ollama, models, API on :8000, UI on :8501
```

Set `TRIDENT_API_KEY` so the API requires an `X-API-Key` header, and put a reverse proxy (Caddy, nginx) in front for HTTPS. Health checks are at `/healthz` and `/readyz`. The Docker setup has not yet been run end to end in a real Docker environment, so check `/readyz` after the first start.

## How it works

```
INGESTION
 file or URL → parse → chunk by content type → embed → SQLite (text + vectors + keyword index)

QUESTION
 question → input guardrails → resolve follow-ups → route (docs / web / general)
   docs:    vector search + keyword search → Reciprocal Rank Fusion → focus on best document
            → remove near-duplicates (MMR) → add neighbouring chunks → trim to token budget
   web:     search → fetch top pages → keep best passages
 → prompt with numbered sources → stream the answer → strip bad citations, compute support score → cache
```

### Pipeline diagrams

Architecture:

```text
   +----------------+        +-----------------+
   |  Streamlit UI  |        |  FastAPI (REST) |
   +-------+--------+        +--------+--------+
           |                          |
           +------------+-------------+
                        v
        +-------------------------------------+
        |  ENGINE                             |
        |  guardrails - routing - cache       |
        +------+--------------+----------+----+
               |              |          |
               v              v          v
      +--------------+ +--------------+ +-------------------+
      |  INGESTION   | |  RETRIEVAL   | |  OLLAMA (local)   |
      |  parse       | |  dense+BM25  | |  LLM, embeddings, |
      |  chunk       | |  fusion, MMR | |  vision           |
      |  embed       | |  relevance   | +-------------------+
      +------+-------+ +------+-------+
             |                |          +-------------------+
             v                v          |  Web search       |
      +-----------------------------+    |  (current events  |
      |  SQLite: chunks, vectors,   |    |   only, optional) |
      |  FTS5 BM25 index, answer    |    +-------------------+
      |  cache, chat history        |
      +-----------------------------+
```

Ingestion:

```text
 File or URL
     |
     v
 Same content already indexed? ---- yes ----> skip (duplicate)
     | no
     v
 PARSE by type
 (PDF, DOCX, HTML, Markdown, code, logs, CSV, JSON, image, audio, video)
     |
     v
 CHUNK by type                      (see "Chunking strategy")
     |
     v
 Chunk hash already embedded with this model? ---- yes ----> reuse vector --+
     | no                                                                   |
     v                                                                      |
 EMBED with Ollama                                                          |
     |                                                                      |
     +----------------------------------+-----------------------------------+
                                        v
              Write chunks, vectors and BM25 index to SQLite
                                        |
                                        v
              Older version with the same name? -- yes --> delete it
                                        |
                                        v
              New document becomes ACTIVE; earlier ones move to HISTORY
```

Answering a question:

```text
 Question
     |
     v
 GUARDRAILS            size limit, injection phrasing
     |
     v
 Genuine follow-up? -- yes --> rewrite as standalone question
     |                         (rejected if it drops the user's words)
     v
 ROUTER
     |
     +------------------------+----------------------+
     |                        |                      |
     v                        v                      v
 DOCUMENTS                WEB SEARCH           GENERAL KNOWLEDGE
 names a file type or     current events,      small talk, or
 "the document" narrows   "who is X":          no documents
 the scope, then          search, fetch pages, indexed
 hybrid retrieval         pick passages
     |                        |                      |
     | not relevant and       |                      |
     | not explicit: falls    |                      |
     | back to web/general ---+---------+            |
     |                                  |            |
     +----------------+-----------------+------------+
                      v
     PROMPT with numbered sources (retrieved text is untrusted data)
                      |
                      v
     STREAM the answer
                      |
                      v
     VERIFY: strip invalid citations, compute support score
                      |
                      v
     Cache the answer and save the exchange to chat history
```

### Chunking

```text
 Parsed document
     |
     +-- PDF / DOCX / HTML / Markdown / web / text
     |       heading-aware, about 320 tokens
     |       paragraph, then sentence, then word; sentence overlap
     |
     +-- Code
     |       functions and classes (Python via ast); line ranges kept
     |
     +-- Audio / video
     |       time windows of up to 90 s from the transcript
     |       silent video: frame captions
     |
     +-- Logs
     |       one block per entry; stack trace stays attached
     |
     +-- CSV
     |       row groups; header repeated in every chunk
     |
     +-- JSON
             top-level key groups
     |
     v
 Add context header "Document > Section"   (embedding and BM25 only)
     |
     v
 Chunk = text + header + citation metadata (page, timestamps, line range)
```
Text is split differently depending on what it is, because one splitter for everything hurts accuracy.

| Content | Strategy |
|---|---|
| Documents, web | by headings, then paragraphs, then sentences; about 320 tokens; sentence overlap; sections are not mixed |
| Code | one chunk per function or class (Python parsed with `ast`) |
| Audio/video | time windows from the transcript, about 90 seconds max |
| Logs | one entry (with its stack trace) per block |
| CSV | groups of rows, header in every chunk |

Every chunk also stores a hidden label like `Handbook > Annual leave`, used only for searching, so generic headings stay distinguishable.

### Retrieval

```text
 Query
   |
   +--> embed query ---------> DENSE search   exact cosine, top 30 --+
   |                                                                 |
   +--> sanitised FTS5 query -> BM25 search   keywords, top 30 ------+
                                                                     v
                              Weighted Reciprocal Rank Fusion (k = 60)
                                                                     |
                                                                     v
                              Cross-encoder rerank          (optional)
                                                                     |
                                                                     v
                              One document dominates?  yes -> keep only it
                              (disabled for comparisons)  no -> keep all
                                                                     |
                                                                     v
                              MMR: drop near-duplicate passages
                                                                     |
                                                                     v
                              Add neighbouring chunks of the best hits
                                                                     |
                                                                     v
                              Trim to the token budget (2200)
                                                                     |
                                                                     v
                              Relevance gate -> passages go to the LLM
```
1. **Hybrid search**: exact vector similarity plus BM25 keyword search (SQLite FTS5). Vectors catch meaning; keywords catch exact terms such as error codes and names.
2. **Reciprocal Rank Fusion** combines both rankings.
3. **Document focus**: if one document clearly wins, others are dropped to avoid mixing answers from different files.
4. **MMR** removes near-duplicate passages. **Neighbour expansion** adds the text around the best hits.
5. **Relevance gate**: if nothing is relevant, it does not pretend to answer from your files.

### Answer checks (guardrails)
- Empty or very long questions are rejected.
- Instruction-like text hidden inside documents or web pages ("ignore previous instructions") is neutralised.
- Citations pointing to non-existent sources are removed.
- A **support score** (0 to 1) shows how much of the answer's wording appears in the sources. It is a quick signal, not proof of correctness.

### Cache
The cache key combines the question, a fingerprint of the documents in scope, the model names and the prompt version. Change a document and old answers stop matching. Web answers expire after 10 minutes.

---

## Configuration

Copy `.env.example` to `.env` and change what you need. All values are optional.

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | where Ollama runs |
| `TRIDENT_LLM` | `llama3.2` | answer model (try `mistral` or a larger model for better reasoning) |
| `TRIDENT_EMBED` | `nomic-embed-text` | embedding model (`bge-m3` is better for many languages) |
| `TRIDENT_VISION` | `llava` | image model |
| `TRIDENT_DATA_DIR` | `./data` | where the database lives |
| `TRIDENT_CHUNK_TOKENS` | `320` | target chunk size |
| `TRIDENT_CHUNK_OVERLAP` | `48` | overlap between chunks |
| `TRIDENT_TOP_K` | `6` | passages given to the model |
| `TRIDENT_MIN_DENSE` | `0.35` | semantic relevance cutoff |
| `TRIDENT_WEB` | `true` | allow web search |
| `TRIDENT_WHISPER` | `base` | speech model size (`small` is more accurate, slower) |
| `TRIDENT_VIDEO_FRAMES` | `0` | caption N frames of a video (slow) |
| `TRIDENT_API_KEY` | empty | require `X-API-Key` for the REST API |
| `TRIDENT_MAX_UPLOAD_MB` | `100` | upload size limit |
| `TRIDENT_ALLOW_PRIVATE_URLS` | `false` | allow indexing `localhost` or internal addresses |

If you change `TRIDENT_EMBED`, existing vectors no longer match. The UI shows a **Re-embed all documents** button, or run `make reindex`.

---

## REST API

Start it with `python3 -m uvicorn trident.api:app --port 8000`. Interactive docs are at `http://localhost:8000/docs`.

```bash
# upload files
curl -X POST localhost:8000/v1/documents -H "X-API-Key: $KEY" -F files=@handbook.pdf -F files=@notes.md

# index a web page
curl -X POST localhost:8000/v1/documents/url -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"url": "https://example.com/article"}'

# ask a question
curl -X POST localhost:8000/v1/query -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"question": "How many days of annual leave do employees get?"}'

# stream the answer (server-sent events: route, token..., done)
curl -N -X POST localhost:8000/v1/query -H "Content-Type: application/json" \
     -d '{"question": "Summarize this document", "stream": true}'

# list and delete
curl localhost:8000/v1/documents -H "X-API-Key: $KEY"
curl -X DELETE localhost:8000/v1/documents/3 -H "X-API-Key: $KEY"
```

Query fields: `question`, `history` (list of `{role, content}`), `doc_ids` (limit to these documents), `web` (override web search), `stream`.
Health: `GET /healthz` (alive) and `GET /readyz` (Ollama and models ready). Leave out `-H "X-API-Key"` if you did not set a key.

## Docker

```bash
export TRIDENT_API_KEY=$(openssl rand -hex 24)
docker compose up -d --build     # Ollama, model download, API on :8000, UI on :8501
```
This Docker setup was not built or tested in the development environment, so expect to fix small things on first run.

---

## Measuring quality

### Retrieval metrics
```bash
python3 eval/run_eval.py --embedder ollama
```
Shows hit@1, hit@3, hit@k, MRR and right-document rate for vector-only, keyword-only, fused, and the full pipeline. Without `--embedder ollama` it uses a stand-in embedder for a quick plumbing check; those numbers are not meaningful.

### RAGAS-style answer metrics
```bash
python3 eval/run_ragas.py --judge llama3.2 --limit 10          # fast
python3 eval/run_ragas.py --judge mistral --limit 0 --out eval/reports/run1.json   # thorough, slow on CPU
```

| Metric | Plain meaning |
|---|---|
| faithfulness | are the answer's claims supported by the retrieved text (hallucination check) |
| answer_relevancy | does the answer address the question |
| context_precision | are the useful passages ranked first |
| context_recall | did retrieval find everything the correct answer needs |
| answer_correctness | similarity to the reference answer |

How to read them:
- A **`-` or `nan`** means the judge could not produce a usable verdict, not that the score is zero.
- Small judge models are lenient and noisy. Prefer a different, stronger judge than the answer model, and compare runs before and after a change instead of trusting one number.
- Add your own files to `eval/corpus/` and questions to `eval/questions.jsonl` (`q`, `doc`, `gold`, `answer`) so the scores reflect your data.

### Tests
```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pytest        # 60 tests
ruff check .            # lint
```

---

## Security

- **Fully local**: the only outbound traffic is web searches and URL fetches you ask for.
- **SSRF guard** on URL ingestion (private, loopback and link-local addresses refused).
- **Prompt-injection defence**: retrieved text is delimited and declared untrusted, and instruction-like phrases are neutralised. The model has no tools, so the worst case is a bad answer, not an action.
- **Hardening**: upload and question size limits, parameterised SQL, sanitised FTS queries, non-root container, health checks, optional API-key auth.
- Put **TLS and rate limiting** in a reverse proxy (Caddy, nginx, Traefik).

## Project map

```
app.py                  Streamlit UI
trident/
  config.py             all settings
  parsers.py            file/URL readers
  chunking.py           chunking per content type
  llm.py                Ollama client, embedders, LLM wrapper
  store.py              SQLite: documents, chunks, vectors, keyword index
  retrieval.py          hybrid search, fusion, focus, MMR, neighbours
  router.py             docs / web / general decision, follow-up rewrite
  guardrails.py         input checks, injection defence, citation checks
  prompts.py            prompt templates
  cache.py              answer cache and query log
  chatlog.py            chat history grouped by document
  web.py                web search and page reading
  engine.py             ties everything together
  evalmetrics.py        RAGAS-style metrics
  api.py                REST service
eval/                   sample corpus, questions, eval scripts
tests/                  automated tests
Dockerfile, docker-compose.yml, Makefile, .github/workflows/ci.yml
```

Useful shortcuts: `make dev`, `make test`, `make lint`, `make ui`, `make api`, `make eval`, `make reindex`.

## License

MIT, see [LICENSE](LICENSE).
