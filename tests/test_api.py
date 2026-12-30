"""Unit tests for FastAPI retrieval (/search) and grounded QA (/ask) endpoints."""

import io
import json
import logging
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from persian_rag.api import app as app_module
from persian_rag.api.app import RetrievalState, create_app
from persian_rag.config import Settings
from persian_rag.rag.bm25 import BM25Retriever
from persian_rag.rag.collections import DEFAULT_COLLECTION, CollectionStore
from persian_rag.rag.generate import GenerationResult, OpenAIGenerator
from persian_rag.rag.vector_store import VectorIndex


class _FakeEmbedder:
    name = "fake/embedder"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 2), dtype=np.float32)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 2), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)


class _FakeReranker:
    name = "fake/reranker"

    def rerank(
        self, query: str, docs: list[tuple[str, str]], top_k: int = 5
    ) -> list[tuple[str, float]]:
        return [(doc_id, 0.99 - i * 0.1) for i, (doc_id, _) in enumerate(docs[:top_k])]


class _FakeGenerator:
    name = "fake/llm"

    def generate(self, question: str, contexts: list[tuple[str, str]]) -> GenerationResult:
        return GenerationResult(
            answer="تهران",
            citations=[contexts[0][0]] if contexts else [],
            abstained=False,
            model=self.name,
        )

    def generate_stream(self, question: str, contexts: list[tuple[str, str]]):
        yield "تهران "
        yield "است."


def _make_client() -> TestClient:
    docs = [
        ("d1", "تهران پایتخت ایران است."),
        ("d2", "لندن پایتخت بریتانیا است."),
    ]
    state = RetrievalState(
        doc_texts=dict(docs),
        bm25=BM25Retriever(docs),
        vector_index=VectorIndex(
            doc_ids=["d1", "d2"],
            texts=[docs[0][1], docs[1][1]],
            matrix=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        ),
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        generator=_FakeGenerator(),
    )
    return TestClient(create_app(state))


def test_health_endpoint() -> None:
    with _make_client() as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["bm25_docs"] == 2
    assert data["dense_docs"] == 2
    assert data["dense_provider"] == "fake/embedder"
    assert data["reranker_provider"] == "fake/reranker"
    assert data["generator_provider"] == "fake/llm"


def test_search_bm25_dense_and_hybrid_with_rerank() -> None:
    with _make_client() as client:
        bm25_resp = client.post(
            "/search", json={"query": "پایتخت ایران", "top_k": 1, "mode": "bm25"}
        )
        dense_resp = client.post(
            "/search", json={"query": "پایتخت ایران", "top_k": 1, "mode": "dense"}
        )
        hybrid_resp = client.post(
            "/search",
            json={"query": "پایتخت ایران", "top_k": 1, "mode": "hybrid", "rerank": True},
        )

    assert bm25_resp.status_code == 200
    assert bm25_resp.json()["hits"][0]["doc_id"] == "d1"

    assert dense_resp.status_code == 200
    assert dense_resp.json()["hits"][0]["doc_id"] == "d1"

    assert hybrid_resp.status_code == 200
    assert hybrid_resp.json()["reranked"] is True
    assert hybrid_resp.json()["hits"][0]["doc_id"] == "d1"


def test_ask_endpoint_returns_grounded_answer_and_citations() -> None:
    with _make_client() as client:
        resp1 = client.post("/ask", json={"query": "پایتخت ایران کجاست؟", "top_k": 2})
        resp2 = client.post("/ask", json={"query": "پایتخت ایران کجاست؟", "top_k": 2})

    assert resp1.status_code == 200
    assert "X-Request-ID" in resp1.headers
    data = resp1.json()
    assert data["answer"] == "تهران"
    assert data["citations"] == ["d1"]
    assert data["abstained"] is False
    assert data["cached"] is False
    assert data["model"] == "fake/llm"

    assert resp2.status_code == 200
    assert resp2.json()["cached"] is True


def test_ask_stream_emits_sse_events() -> None:
    with _make_client() as client:
        resp = client.post("/ask/stream", json={"query": "پایتخت ایران کجاست؟", "top_k": 1})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    assert "event: retrieval" in body
    assert "event: token" in body
    assert "event: done" in body
    assert "تهران" in body


def test_search_dense_returns_502_when_embedder_fails() -> None:
    class _FailingEmbedder(_FakeEmbedder):
        def embed_query(self, text: str) -> np.ndarray:
            raise httpx.ConnectError("Ollama unreachable")

    docs = [("d1", "تهران پایتخت ایران است.")]
    state = RetrievalState(
        doc_texts=dict(docs),
        bm25=BM25Retriever(docs),
        vector_index=VectorIndex(
            doc_ids=["d1"],
            texts=[docs[0][1]],
            matrix=np.array([[1.0, 0.0]], dtype=np.float32),
        ),
        embedder=_FailingEmbedder(),
    )
    with TestClient(create_app(state)) as client:
        resp = client.post("/search", json={"query": "تهران", "mode": "dense"})
    assert resp.status_code == 502
    assert "Embedding backend error" in resp.json()["detail"]


def test_ollama_models_endpoint_returns_models_and_handles_unreachable() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "gemma3:12b",
                        "size": 8100000000,
                        "details": {"parameter_size": "12B", "family": "gemma3"},
                    }
                ]
            },
        )

    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    ok_client = httpx.Client(transport=httpx.MockTransport(ok_handler))
    ok_state = RetrievalState(doc_texts={}, ollama_http_client=ok_client)
    with TestClient(create_app(ok_state)) as client:
        resp = client.get("/providers/ollama/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["available"] is True
    assert [m["name"] for m in data["models"]] == ["gemma3:12b"]

    fail_client = httpx.Client(transport=httpx.MockTransport(fail_handler))
    fail_state = RetrievalState(doc_texts={}, ollama_http_client=fail_client)
    with TestClient(create_app(fail_state)) as client:
        resp = client.get("/providers/ollama/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["available"] is False
    assert data["models"] == []
    assert "Ollama unavailable" in data["error"]


def test_ask_dynamic_openai_provider_uses_transient_key_without_logging_or_caching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_key = "sk-super-secret-test"
    seen_auth: list[str] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization", ""))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps({"answer": "تهران", "citations": ["d1"]})}}
                ]
            },
        )

    def fake_openai_ctor(
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 45.0,
    ) -> OpenAIGenerator:
        gen = OpenAIGenerator(api_key=api_key, model=model, base_url=base_url, timeout=timeout)
        gen._client = httpx.Client(
            transport=httpx.MockTransport(mock_handler),
            headers={"Authorization": f"Bearer {api_key}"},
        )
        return gen

    monkeypatch.setattr(app_module, "OpenAIGenerator", fake_openai_ctor)

    log_buf = io.StringIO()
    log_handler = logging.StreamHandler(log_buf)
    logger = logging.getLogger("persian_rag")
    logger.addHandler(log_handler)
    try:
        payload = {
            "query": "پایتخت ایران کجاست؟",
            "top_k": 1,
            "provider": "openai",
            "model": "gpt-4o-mini",
            "api_key": secret_key,
            "base_url": "https://api.example.com/v1",
        }
        with _make_client() as client:
            resp1 = client.post("/ask", json=payload)
            resp2 = client.post("/ask", json=payload)
    finally:
        logger.removeHandler(log_handler)

    assert resp1.status_code == 200
    assert resp2.status_code == 200
    assert resp1.json()["model"] == "openai/gpt-4o-mini"
    assert resp1.json()["cached"] is False
    assert resp2.json()["cached"] is False
    assert seen_auth == [f"Bearer {secret_key}", f"Bearer {secret_key}"]
    assert secret_key not in log_buf.getvalue()


def test_ask_stream_dynamic_provider_override(monkeypatch: pytest.MonkeyPatch) -> None:
    sse_body = (
        'data: {"choices":[{"delta":{"content":"تهران "}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"است."}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body.encode())

    def fake_openai_ctor(
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 45.0,
    ) -> OpenAIGenerator:
        gen = OpenAIGenerator(api_key=api_key, model=model, base_url=base_url, timeout=timeout)
        gen._client = httpx.Client(transport=httpx.MockTransport(mock_handler))
        return gen

    monkeypatch.setattr(app_module, "OpenAIGenerator", fake_openai_ctor)

    with _make_client() as client:
        resp = client.post(
            "/ask/stream",
            json={
                "query": "پایتخت ایران کجاست؟",
                "top_k": 1,
                "provider": "openai",
                "model": "gpt-4o-mini",
                "api_key": "sk-stream-secret",
            },
        )

    assert resp.status_code == 200
    assert "event: token" in resp.text
    assert '"model": "openai/gpt-4o-mini"' in resp.text
    assert "تهران" in resp.text


def test_ask_dynamic_provider_validation_errors() -> None:
    empty_settings = Settings(_env_file=None, gemini_api_key="", openai_api_key="")
    docs = [("d1", "تهران پایتخت ایران است.")]
    state = RetrievalState(
        doc_texts=dict(docs),
        bm25=BM25Retriever(docs),
        vector_index=VectorIndex(
            doc_ids=["d1"],
            texts=[docs[0][1]],
            matrix=np.array([[1.0, 0.0]], dtype=np.float32),
        ),
        embedder=_FakeEmbedder(),
        generator=_FakeGenerator(),
        settings=empty_settings,
    )
    with TestClient(create_app(state)) as client:
        missing_openai = client.post("/ask", json={"query": "تهران؟", "provider": "openai"})
        missing_gemini = client.post("/ask", json={"query": "تهران؟", "provider": "gemini"})
        bad_url = client.post(
            "/ask",
            json={"query": "تهران؟", "provider": "openai", "api_key": "k", "base_url": "ftp://bad"},
        )

    assert missing_openai.status_code == 400
    assert "OpenAI API key" in missing_openai.json()["detail"]
    assert missing_gemini.status_code == 400
    assert "Gemini API key" in missing_gemini.json()["detail"]
    assert bad_url.status_code == 400
    assert "base_url" in bad_url.json()["detail"]


def _make_collection_client(tmp_path: Path) -> TestClient:
    demo_cache = tmp_path / "demo_cache"
    VectorIndex(
        doc_ids=["demo1"],
        texts=["پاراگراف دموی تهران در مجموعه پیش‌فرض"],
        matrix=np.array([[1.0, 0.0]], dtype=np.float32),
    ).save(demo_cache)

    store = CollectionStore(
        base_dir=tmp_path / "collections",
        demo_cache_dir=demo_cache,
        demo_embed_model="fake/embedder",
    )
    demo = store.get(DEFAULT_COLLECTION)
    state = RetrievalState(
        doc_texts=demo.doc_texts,
        bm25=demo.bm25,
        vector_index=demo.vector_index,
        embedder=_FakeEmbedder(),
        generator=_FakeGenerator(),
        collections=store,
    )
    return TestClient(create_app(state))


def test_collections_ingest_search_ask_and_delete_flow(tmp_path: Path) -> None:
    with _make_collection_client(tmp_path) as client:
        listed = client.get("/collections")
        assert listed.status_code == 200
        assert [c["name"] for c in listed.json()["collections"]] == [DEFAULT_COLLECTION]

        ingest_resp = client.post(
            "/ingest",
            data={"collection": "my-docs", "max_words": "50", "overlap_words": "10"},
            files=[
                ("files", ("city.txt", "تهران پایتخت ایران است.".encode(), "text/plain")),
                ("files", ("history.md", "# تاریخ\nشهر ری نزدیک تهران است.".encode(), "text/md")),
            ],
        )
        assert ingest_resp.status_code == 200
        ingest_data = ingest_resp.json()
        assert ingest_data["collection"] == "my-docs"
        assert ingest_data["total_chunks_added"] == 2
        assert ingest_data["collection_doc_count"] == 2

        listed_after = client.get("/collections").json()["collections"]
        assert [c["name"] for c in listed_after] == [DEFAULT_COLLECTION, "my-docs"]
        assert set(listed_after[1]["sources"]) == {"city.txt", "history.md"}

        search_resp = client.post(
            "/search",
            json={"query": "تهران", "top_k": 2, "mode": "bm25", "collection": "my-docs"},
        )
        assert search_resp.status_code == 200
        hits = search_resp.json()["hits"]
        assert search_resp.json()["collection"] == "my-docs"
        assert hits
        assert all(h["doc_id"] != "demo1" for h in hits)
        assert hits[0]["metadata"]["filename"] in {"city.txt", "history.md"}

        ask_resp = client.post(
            "/ask",
            json={"query": "پایتخت ایران؟", "top_k": 1, "mode": "bm25", "collection": "my-docs"},
        )
        assert ask_resp.status_code == 200
        assert ask_resp.json()["collection"] == "my-docs"

        del_resp = client.delete("/collections/my-docs")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] == "my-docs"

        missing = client.post("/search", json={"query": "تهران", "collection": "my-docs"})
        assert missing.status_code == 404


def test_ingest_and_collection_error_cases(tmp_path: Path) -> None:
    with _make_collection_client(tmp_path) as client:
        bad_ext = client.post(
            "/ingest",
            data={"collection": "notes"},
            files=[("files", ("doc.docx", b"binary", "application/octet-stream"))],
        )
        assert bad_ext.status_code == 400

        demo_ingest = client.post(
            "/ingest",
            data={"collection": DEFAULT_COLLECTION},
            files=[("files", ("a.txt", b"hello", "text/plain"))],
        )
        assert demo_ingest.status_code == 400

        demo_del = client.delete(f"/collections/{DEFAULT_COLLECTION}")
        assert demo_del.status_code == 400

        missing_del = client.delete("/collections/does-not-exist")
        assert missing_del.status_code == 404

        missing_search = client.post("/search", json={"query": "تهران", "collection": "ghost"})
        assert missing_search.status_code == 404

        missing_ask = client.post("/ask", json={"query": "تهران؟", "collection": "ghost"})
        assert missing_ask.status_code == 404

        empty_upload = client.post(
            "/ingest",
            data={"collection": "empty-col"},
            files=[("files", ("blank.txt", b"   \n\t  ", "text/plain"))],
        )
        assert empty_upload.status_code == 400
        assert "No extractable text" in empty_upload.json()["detail"]
        assert not (tmp_path / "collections" / "empty-col").exists()


def _parse_sse_events(raw_body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_text = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data_text = line.removeprefix("data:").strip()
        if data_text:
            events.append((event_name, json.loads(data_text)))
    return events


def test_root_serves_rtl_web_ui(tmp_path: Path) -> None:
    with _make_collection_client(tmp_path) as client:
        resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    html = resp.text
    assert 'lang="fa"' in html
    assert 'dir="rtl"' in html
    assert "/collections" in html
    assert "/ingest" in html
    assert "/ask/stream" in html
    assert "/providers/ollama/models" in html


def test_e2e_upload_stream_grounded_answer_and_abstention(tmp_path: Path) -> None:
    class _SmartGenerator:
        name = "fake/smart-llm"

        def generate(self, question: str, contexts: list[tuple[str, str]]) -> GenerationResult:
            if "تهران" in question:
                return GenerationResult(
                    answer="تهران",
                    citations=[contexts[0][0]] if contexts else [],
                    abstained=False,
                    model=self.name,
                )
            return GenerationResult(
                answer="نمی‌دانم",
                citations=[],
                abstained=True,
                model=self.name,
            )

        def generate_stream(self, question: str, contexts: list[tuple[str, str]]):
            if "تهران" in question:
                yield "تهران "
                yield "پایتخت است."
            else:
                yield "نمی‌دانم"

    demo_cache = tmp_path / "demo_cache"
    VectorIndex(
        doc_ids=["demo1"],
        texts=["متن دموی پیش‌فرض"],
        matrix=np.array([[0.0, 1.0]], dtype=np.float32),
    ).save(demo_cache)
    store = CollectionStore(base_dir=tmp_path / "collections", demo_cache_dir=demo_cache)
    state = RetrievalState(
        doc_texts={},
        embedder=_FakeEmbedder(),
        generator=_SmartGenerator(),
        collections=store,
    )

    with TestClient(create_app(state)) as client:
        ingest_resp = client.post(
            "/ingest",
            data={"collection": "persian-e2e", "max_words": "80", "overlap_words": "10"},
            files=[
                (
                    "files",
                    ("iran.txt", "تهران پایتخت و بزرگ‌ترین شهر ایران است.".encode(), "text/plain"),
                )
            ],
        )
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["total_chunks_added"] >= 1

        grounded = client.post(
            "/ask/stream",
            json={
                "query": "پایتخت تهران کجاست؟",
                "collection": "persian-e2e",
                "mode": "hybrid",
                "top_k": 1,
            },
        )
        assert grounded.status_code == 200
        g_events = _parse_sse_events(grounded.text)
        g_by_name = {name: payload for name, payload in g_events}
        assert g_by_name["retrieval"]["collection"] == "persian-e2e"
        assert isinstance(g_by_name["retrieval"]["cached"], bool)
        assert g_by_name["retrieval"]["hits"][0]["metadata"]["filename"] == "iran.txt"
        tokens = "".join(payload["text"] for name, payload in g_events if name == "token")
        assert tokens == "تهران پایتخت است."
        assert g_by_name["done"]["abstained"] is False
        assert g_by_name["done"]["citations"]

        unans = client.post(
            "/ask/stream",
            json={
                "query": "جمعیت سیاره مریخ چقدر است؟",
                "collection": "persian-e2e",
                "mode": "bm25",
                "top_k": 1,
            },
        )
        assert unans.status_code == 200
        u_by_name = {name: payload for name, payload in _parse_sse_events(unans.text)}
        assert u_by_name["done"]["abstained"] is True
        assert u_by_name["done"]["answer"] == "نمی‌دانم"
        assert u_by_name["done"]["citations"] == []


def test_ingest_scanned_pdf_with_ocr_succeeds(tmp_path: Path) -> None:
    import pymupdf

    class _FakeOCR:
        name = "fake/vision-ocr"

        def extract_page_text(self, image_bytes: bytes, mime_type: str = "image/png") -> str:
            return "تهران پایتخت ایران و مرکز طراحی وب است."

    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    page.draw_rect(pymupdf.Rect(10, 10, 190, 190), color=(0, 0, 0), width=1)
    scanned_bytes = doc.tobytes()
    doc.close()

    store = CollectionStore(base_dir=tmp_path / "collections")
    state = RetrievalState(
        doc_texts={},
        embedder=_FakeEmbedder(),
        generator=_FakeGenerator(),
        collections=store,
        ocr_provider=_FakeOCR(),
    )

    with TestClient(create_app(state)) as client:
        resp = client.post(
            "/ingest",
            data={"collection": "scanned-docs", "ocr": "true", "ocr_max_pages": "5"},
            files=[("files", ("scan.pdf", scanned_bytes, "application/pdf"))],
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_chunks_added"] >= 1
        assert body["files"][0]["ocr_used"] is True

        search_resp = client.post(
            "/search",
            json={"query": "طراحی وب", "collection": "scanned-docs", "mode": "bm25", "top_k": 1},
        )
        assert search_resp.status_code == 200
        assert "طراحی وب" in search_resp.json()["hits"][0]["text"]
