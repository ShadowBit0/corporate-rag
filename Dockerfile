FROM python:3.12-slim-bookworm AS dependencies
WORKDIR /srv
ENV UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

FROM dependencies AS models
ENV RAG_MODEL_DIR=/opt/rag-models
COPY app/__init__.py app/config.py app/embedding.py app/prepare_models.py ./app/
RUN .venv/bin/python -m app.prepare_models e5
ARG RAG_OCR_ENABLED=false
RUN .venv/bin/python -c "from app.config import get_settings; from app.prepare_models import prepare; prepare(['ocr'] if get_settings().ocr_enabled else [])"

FROM python:3.12-slim-bookworm
ARG RAG_OCR_ENABLED=false
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PATH="/srv/.venv/bin:$PATH" \
    RAG_MODEL_DIR=/opt/rag-models RAG_OCR_ENABLED=$RAG_OCR_ENABLED
WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home rag \
    && install -d -o rag -g rag /data
COPY --from=dependencies /srv/.venv .venv
COPY --from=models /opt/rag-models /opt/rag-models
COPY app app
COPY migrations migrations
COPY alembic.ini .
USER rag
