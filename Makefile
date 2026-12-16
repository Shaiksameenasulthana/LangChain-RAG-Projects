.PHONY: install test lint demo-db index eval app

install:
	pip install -r requirements-dev.txt && pip install -e .

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

demo-db:
	rag init-db

index:
	rag ingest data/sample_docs

eval:
	rag eval

app:
	streamlit run app.py
