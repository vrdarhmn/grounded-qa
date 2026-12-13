FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[pg,voyage]"

COPY data ./data
COPY evals ./evals

RUN useradd --create-home app && chown -R app /app
USER app

# Bake a lexical index into the image so it answers without any other service.
# With GQA_STORE=postgres the compose file re-ingests into the database instead.
RUN gqa ingest

EXPOSE 8000
CMD ["uvicorn", "grounded_qa.api:app", "--host", "0.0.0.0", "--port", "8000"]
