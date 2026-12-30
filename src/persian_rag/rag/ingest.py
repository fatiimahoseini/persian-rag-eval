"""Lightweight document parsing and chunking for PDF, TXT, and Markdown files."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import pymupdf
import pypdf
from pypdf.errors import PyPdfError

from persian_rag.rag.chunker import chunk_text
from persian_rag.rag.ocr import OCRProvider, ocr_pdf_bytes

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".md"})


@dataclass(frozen=True)
class DocumentChunk:
    """A normalized text chunk with provenance metadata for citations."""

    doc_id: str
    text: str
    filename: str
    chunk_idx: int
    source: str

    def to_metadata(self) -> dict[str, object]:
        """Serialize chunk provenance as a JSON-friendly dictionary."""
        return {
            "filename": self.filename,
            "chunk_idx": self.chunk_idx,
            "source": self.source,
        }


def _sanitize_filename(filename: str) -> str:
    """Strip any directory components across POSIX and Windows path styles."""
    clean_name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not clean_name:
        raise ValueError("filename must not be empty")
    return clean_name


def _extract_pdf_text(data: bytes, clean_name: str) -> str:
    """Extract PDF text with pypdf first, falling back to PyMuPDF for tricky/Persian PDFs."""
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        if getattr(reader, "is_encrypted", False):
            reader.decrypt("")
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(t for t in pages if t.strip())
        if text:
            return text
        layout_pages: list[str] = []
        for page in reader.pages:
            try:
                layout_pages.append(page.extract_text(extraction_mode="layout") or "")
            except TypeError:
                layout_pages.append(page.extract_text() or "")
        layout_text = "\n\n".join(t for t in layout_pages if t.strip())
        if layout_text:
            return layout_text
    except (PyPdfError, ValueError, OSError):
        pass

    # PyMuPDF handles complex CMap/ToUnicode tables and Word/Canva Persian PDFs far better.
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                doc.authenticate("")
            pages = [page.get_text("text") or "" for page in doc]
    except Exception as exc:
        raise ValueError(f"Failed to parse PDF '{clean_name}': {exc}") from exc

    return "\n\n".join(t for t in pages if t.strip())


def extract_text_from_bytes(
    data: bytes,
    filename: str,
    *,
    ocr_provider: OCRProvider | None = None,
    ocr_max_pages: int = 30,
) -> str:
    """Extract raw text from supported document bytes (.pdf, .txt, .md)."""
    clean_name = _sanitize_filename(filename)
    ext = Path(clean_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file extension '{ext or '<none>'}'. Supported: {supported}")

    if ext in {".txt", ".md"}:
        # Try UTF-8 (with optional BOM) first, then Windows-1256 for legacy Persian text files.
        for encoding in ("utf-8-sig", "cp1256"):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"Could not decode text file '{clean_name}' as UTF-8 or CP1256")

    text = _extract_pdf_text(data, clean_name)
    if not text.strip() and ocr_provider is not None:
        return ocr_pdf_bytes(data, ocr_provider, max_pages=ocr_max_pages)
    return text


def extract_text_from_file(
    path: Path,
    *,
    ocr_provider: OCRProvider | None = None,
    ocr_max_pages: int = 30,
) -> str:
    """Read a supported document from disk and extract its raw text."""
    return extract_text_from_bytes(
        path.read_bytes(),
        path.name,
        ocr_provider=ocr_provider,
        ocr_max_pages=ocr_max_pages,
    )


def ingest_bytes(
    data: bytes,
    filename: str,
    *,
    source: str | None = None,
    max_words: int = 150,
    overlap_words: int = 30,
    ocr_provider: OCRProvider | None = None,
    ocr_max_pages: int = 30,
) -> list[DocumentChunk]:
    """Parse, normalize, and chunk document bytes into metadata-tagged chunks."""
    clean_name = _sanitize_filename(filename)
    raw_text = extract_text_from_bytes(
        data,
        clean_name,
        ocr_provider=ocr_provider,
        ocr_max_pages=ocr_max_pages,
    )
    pieces = chunk_text(raw_text, max_words=max_words, overlap_words=overlap_words)
    if not pieces:
        return []

    # Content-based hash keeps chunk IDs deterministic across repeated uploads.
    digest = hashlib.sha1((clean_name + "\0" + "\n".join(pieces)).encode("utf-8")).hexdigest()[:10]
    resolved_source = source if source is not None else clean_name
    return [
        DocumentChunk(
            doc_id=f"{digest}#{idx}",
            text=piece,
            filename=clean_name,
            chunk_idx=idx,
            source=resolved_source,
        )
        for idx, piece in enumerate(pieces)
    ]


def ingest_file(
    path: Path,
    *,
    source: str | None = None,
    max_words: int = 150,
    overlap_words: int = 30,
    ocr_provider: OCRProvider | None = None,
    ocr_max_pages: int = 30,
) -> list[DocumentChunk]:
    """Parse, normalize, and chunk a document file from disk."""
    return ingest_bytes(
        path.read_bytes(),
        path.name,
        source=source if source is not None else str(path),
        max_words=max_words,
        overlap_words=overlap_words,
        ocr_provider=ocr_provider,
        ocr_max_pages=ocr_max_pages,
    )
