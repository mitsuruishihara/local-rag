PYTHON := python3
CHAT_MODEL ?= llama3.2:3b
EMBED_MODEL ?= nomic-embed-text

.PHONY: up pull-models ingest-sample chat reset

up:
	docker compose up -d

pull-models:
	docker compose exec ollama ollama pull $(CHAT_MODEL)
	docker compose exec ollama ollama pull $(EMBED_MODEL)

ingest-sample:
	$(PYTHON) app/rag_cli.py ingest sample_docs

chat:
	$(PYTHON) app/rag_cli.py chat

reset:
	$(PYTHON) app/rag_cli.py reset
