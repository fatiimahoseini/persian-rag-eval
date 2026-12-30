"""Unit tests for Vision-LLM OCR rendering, Gemini/Ollama providers, and ingest integration."""

from __future__ import annotations

import json

import httpx
import pymupdf

from persian_rag.rag.ingest import ingest_bytes
from persian_rag.rag.ocr import GeminiOCR, OllamaOCR, render_pdf_pages_to_png


def _build_blank_pdf(pages: int = 1) -> bytes:
    """Create a valid PDF with no text layer to simulate a scanned/image-only document."""
    doc = pymupdf.open()
    for _ in range(pages):
        page = doc.new_page(width=200, height=200)
        page.draw_rect(pymupdf.Rect(20, 20, 180, 180), color=(0, 0, 0), width=1)
    data = doc.tobytes()
    doc.close()
    return data


def _build_text_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.insert_text((36, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_render_pdf_pages_to_png_and_max_pages() -> None:
    pdf_bytes = _build_blank_pdf(pages=2)
    images = render_pdf_pages_to_png(pdf_bytes, max_pages=1, dpi=72)
    assert len(images) == 1
    assert images[0].startswith(b"\x89PNG")


def test_gemini_ocr_batches_pages_and_sends_header() -> None:
    seen_headers: list[str] = []
    seen_image_counts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("x-goog-api-key", ""))
        body = json.loads(request.content.decode())
        parts = body["contents"][0]["parts"]
        seen_image_counts.append(sum(1 for p in parts if "inline_data" in p))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": f"صفحه دسته {len(seen_image_counts)}"}]}}
                ]
            },
        )

    ocr = GeminiOCR(api_key="test-gemini-key", batch_size=4)
    ocr._client = httpx.Client(
        transport=httpx.MockTransport(handler),
        headers={"x-goog-api-key": "test-gemini-key"},
    )
    try:
        out = ocr.extract_pages_text([b"p1", b"p2", b"p3", b"p4", b"p5"])
    finally:
        ocr.close()

    assert seen_image_counts == [4, 1]
    assert seen_headers == ["test-gemini-key", "test-gemini-key"]
    assert "صفحه دسته 1" in out
    assert "صفحه دسته 2" in out


def test_ollama_ocr_sends_base64_images() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        captured.update(json.loads(request.content.decode()))
        return httpx.Response(
            200,
            json={"message": {"content": "متن استخراج‌شده از اسکن"}},
        )

    ocr = OllamaOCR(model="gemma3:12b")
    ocr._client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        out = ocr.extract_page_text(b"\x89PNGtest")
    finally:
        ocr.close()

    assert out == "متن استخراج‌شده از اسکن"
    messages = captured["messages"]
    assert isinstance(messages, list)
    assert len(messages[0]["images"]) == 1


def test_ingest_bytes_runs_ocr_only_on_scanned_pdf() -> None:
    calls = 0

    class FakeOCR:
        name = "fake/ocr"

        def extract_page_text(self, image_bytes: bytes, mime_type: str = "image/png") -> str:
            nonlocal calls
            calls += 1
            return "تهران پایتخت ایران است."

    scanned_pdf = _build_blank_pdf(pages=1)
    assert ingest_bytes(scanned_pdf, "scan.pdf") == []

    ocr_chunks = ingest_bytes(scanned_pdf, "scan.pdf", ocr_provider=FakeOCR())
    assert calls == 1
    assert len(ocr_chunks) == 1
    assert "تهران پایتخت ایران" in ocr_chunks[0].text

    # Text-based PDF must never call OCR.
    text_pdf = _build_text_pdf("Hello existing text layer")
    calls_before = calls
    text_chunks = ingest_bytes(text_pdf, "digital.pdf", ocr_provider=FakeOCR())
    assert calls == calls_before
    assert "Hello existing text layer" in text_chunks[0].text
