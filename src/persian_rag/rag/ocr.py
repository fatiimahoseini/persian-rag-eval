"""Lightweight Vision-LLM OCR for scanned/image-only Persian PDFs."""

from __future__ import annotations

import base64
from typing import Protocol

import httpx
import pymupdf

from persian_rag.rag.embedders import _is_local_url
from persian_rag.rag.http_utils import post_json_with_retry

_OCR_PROMPT = (
    "تمام متن خوانای فارسی و انگلیسی موجود در این تصویر(های) PDF را عیناً و بدون خلاصه‌سازی، "
    "توضیح اضافه یا حدس‌زدن استخراج کن. ساختار تیترها، پاراگراف‌ها و جدول‌ها را تا حد ممکن "
    "حفظ کن. اگر متن خوانایی وجود ندارد خروجی را خالی بگذار."
)


class OCRProvider(Protocol):
    """Common interface for multimodal page OCR backends."""

    name: str

    def extract_page_text(self, image_bytes: bytes, mime_type: str = "image/png") -> str: ...


def render_pdf_pages_to_png(
    data: bytes,
    *,
    max_pages: int = 30,
    dpi: int = 150,
) -> list[bytes]:
    """Render up to max_pages PDF pages to RGB PNG bytes using PyMuPDF."""
    if max_pages < 1:
        raise ValueError(f"max_pages must be >= 1, got {max_pages}")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                doc.authenticate("")
            page_count = min(len(doc), max_pages)
            return [
                doc[i].get_pixmap(dpi=dpi, alpha=False).tobytes("png") for i in range(page_count)
            ]
    except Exception as exc:
        raise ValueError(f"Failed to render PDF pages for OCR: {exc}") from exc


class GeminiOCR:
    """Multimodal OCR backed by Google Gemini generateContent REST API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        batch_size: int = 4,
        timeout: float = 90.0,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiOCR")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.model = model
        self.name = f"gemini/{model}"
        self.batch_size = batch_size
        self._endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        )
        # Keep the API key strictly in the client header, never as a plain attribute.
        self._client = httpx.Client(
            timeout=timeout,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        )

    def extract_page_text(self, image_bytes: bytes, mime_type: str = "image/png") -> str:
        return self.extract_pages_text([image_bytes], mime_type=mime_type)

    def extract_pages_text(self, images: list[bytes], mime_type: str = "image/png") -> str:
        """Batch multiple page images per request to stay friendly with free-tier RPM limits."""
        if not images:
            return ""
        chunks: list[str] = []
        for start in range(0, len(images), self.batch_size):
            batch = images[start : start + self.batch_size]
            parts: list[dict[str, object]] = [{"text": _OCR_PROMPT}]
            for img in batch:
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": base64.b64encode(img).decode("ascii"),
                        }
                    }
                )
            payload = {
                "contents": [{"parts": parts}],
                "generationConfig": {"temperature": 0.0},
            }
            body = post_json_with_retry(self._client, self._endpoint, payload)
            candidates = body.get("candidates") or []
            if not candidates:
                continue
            out_parts = (candidates[0].get("content") or {}).get("parts") or []
            text = "\n".join(str(p.get("text") or "") for p in out_parts).strip()
            if text:
                chunks.append(text)
        return "\n\n".join(chunks)

    def close(self) -> None:
        self._client.close()


class OllamaOCR:
    """Offline multimodal OCR backed by a local Ollama vision model (/api/chat)."""

    def __init__(
        self,
        model: str = "gemma3:12b",
        base_url: str = "http://localhost:11434",
        timeout: float = 180.0,
    ) -> None:
        self.model = model
        self.name = f"ollama/{model}"
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout, trust_env=not _is_local_url(self.base_url))

    def extract_page_text(self, image_bytes: bytes, mime_type: str = "image/png") -> str:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0.0},
            "messages": [
                {
                    "role": "user",
                    "content": _OCR_PROMPT,
                    "images": [b64],
                }
            ],
        }
        resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        body = resp.json()
        return str((body.get("message") or {}).get("content") or "").strip()

    def close(self) -> None:
        self._client.close()


def ocr_pdf_bytes(
    data: bytes,
    ocr_provider: OCRProvider,
    *,
    max_pages: int = 30,
    dpi: int = 150,
) -> str:
    """Render scanned PDF pages to PNG and extract text via a Vision-LLM OCR provider."""
    pages = render_pdf_pages_to_png(data, max_pages=max_pages, dpi=dpi)
    if not pages:
        return ""
    if hasattr(ocr_provider, "extract_pages_text"):
        return str(ocr_provider.extract_pages_text(pages))
    extracted = [ocr_provider.extract_page_text(page) for page in pages]
    return "\n\n".join(text for text in extracted if text.strip())
