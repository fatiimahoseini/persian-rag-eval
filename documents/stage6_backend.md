# Stage 6 — Production Backend Hardening & Containerization

## Implemented Capabilities

1. **Bounded Thread-Safe TTL/LRU Caching (`src/persian_rag/api/cache.py`):**
   - Caches normalized query embeddings (`max_size=512`, `ttl=600s`) and `/ask` responses (`max_size=256`, `ttl=300s`).
   - Exposes `cached: bool` on responses plus `cache_entries` and `cache_hit_rate` on `GET /health`.
2. **SSE Token Streaming (`POST /ask/stream`):**
   - Streams retrieval hits first (`event: retrieval`), incremental Persian tokens from `GeminiGenerator` or `OllamaGenerator` (`event: token`), and final citations + abstention status (`event: done`).
3. **Structured JSON Logging & Request Tracing (`src/persian_rag/api/logging_utils.py`):**
   - HTTP middleware assigns/propagates `X-Request-ID`, measures `latency_ms`, logs single-line JSON records, and catches unhandled exceptions with safe JSON 500 responses.
4. **Docker & Compose (`Dockerfile`, `docker-compose.yml`):**
   - Reproducible `python:3.12-slim` + `uv sync --frozen --no-dev` image, mounting `./data` read-only and wiring `host.docker.internal:11434` for host Ollama access plus a `/health` check.

## Verification

- `uv run ruff check .` clean
- `uv run pytest` (`37 passed`)
