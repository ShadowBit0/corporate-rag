FROM python:3.12-slim-bookworm AS dependencies
WORKDIR /srv
ENV UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PATH="/srv/.venv/bin:$PATH"
WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home rag \
    && install -d -o rag -g rag /data
COPY --from=dependencies /srv/.venv .venv
COPY app app
COPY migrations migrations
COPY alembic.ini .
USER rag
