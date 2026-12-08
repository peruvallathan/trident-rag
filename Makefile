.PHONY: eval-ragas install dev test lint eval eval-real ui api docker up down models reindex

install:
	python3 -m pip install -r requirements.txt
dev:
	python3 -m pip install -r requirements-dev.txt
test:
	python3 -m pytest
lint:
	ruff check .
eval:
	python3 eval/run_eval.py --min-hit 0.9
eval-ragas:
	python3 eval/run_ragas.py --out eval/reports/latest.json
eval-real:
	python3 eval/run_eval.py --embedder ollama
ui:
	python3 -m streamlit run app.py
api:
	python3 -m uvicorn trident.api:app --reload --port 8000
models:
	ollama pull llama3.2 && ollama pull nomic-embed-text
reindex:
	python3 -c "from trident.engine import Engine; print(Engine().reindex(), 'chunks re-embedded')"
docker:
	docker build -t trident-rag .
up:
	docker compose up -d --build
down:
	docker compose down
