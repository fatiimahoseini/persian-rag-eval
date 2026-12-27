FROM python:3.12-slim

ARG INSTALL_RERANKER=false

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN if [ "$INSTALL_RERANKER" = "true" ]; then \
      uv sync --frozen --no-dev --extra rerank; \
    else \
      uv sync --frozen --no-dev; \
    fi

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "uvicorn", "persian_rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
