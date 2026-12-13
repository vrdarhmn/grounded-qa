.PHONY: install lint test ingest eval eval-answer serve up

install:
	pip install -e ".[dev,pg]"

lint:
	ruff check src tests
	ruff format --check src tests
	mypy

test:
	pytest -q --cov=grounded_qa

ingest:
	gqa ingest

eval: ingest
	gqa eval --suite retrieval --gate

eval-answer: ingest  # calls the model; needs ANTHROPIC_API_KEY
	gqa eval --suite answer --gate --out eval-results/answer.json

serve: ingest
	gqa serve

up:
	docker compose up --build
