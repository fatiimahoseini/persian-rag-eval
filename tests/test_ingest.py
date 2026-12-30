"""Unit tests for lightweight document ingestion (PDF, TXT, MD)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pypdf
import pytest

from persian_rag.rag.ingest import (
    extract_text_from_bytes,
    extract_text_from_file,
    ingest_bytes,
    ingest_file,
)


def _build_minimal_pdf(text: str) -> bytes:
    """Construct a valid single-page PDF 1.4 with Helvetica text for parser testing."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
        + stream
        + b"\nendstream\nendobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(buf)


def test_ingest_txt_normalizes_persian_and_chunks_with_overlap() -> None:
    raw = "يک كتاب   فارسي ۱۴۰۳ " + " ".join(f"كلمه{i}" for i in range(8))
    chunks = ingest_bytes(
        raw.encode("utf-8"),
        "notes.txt",
        max_words=5,
        overlap_words=2,
    )
    assert len(chunks) == 4
    assert chunks[0].text == "یک کتاب فارسی 1403 کلمه0"
    assert chunks[1].text.startswith("1403 کلمه0 کلمه1")
    assert all(c.filename == "notes.txt" for c in chunks)
    assert all(c.source == "notes.txt" for c in chunks)
    assert [c.chunk_idx for c in chunks] == [0, 1, 2, 3]
    assert chunks[0].to_metadata() == {
        "filename": "notes.txt",
        "chunk_idx": 0,
        "source": "notes.txt",
    }


def test_ingest_md_and_cp1256_fallback() -> None:
    md_bytes = "# عنوان\nاین متن تست فارسی است.".encode()
    md_chunks = ingest_bytes(md_bytes, "guide.md")
    assert len(md_chunks) == 1
    assert md_chunks[0].filename == "guide.md"
    assert "متن تست فارسی" in md_chunks[0].text

    # CP1256 uses Arabic Yeh (ي) rather than Persian Yeh (ی).
    cp1256_bytes = "سلام دنياي فارسي".encode("cp1256")
    extracted = extract_text_from_bytes(cp1256_bytes, "legacy.txt")
    assert extracted == "سلام دنياي فارسي"


def test_extract_and_ingest_minimal_pdf() -> None:
    pdf_bytes = _build_minimal_pdf("Hello Persian RAG v2")
    extracted = extract_text_from_bytes(pdf_bytes, "sample.pdf")
    assert "Hello Persian RAG v2" in extracted

    chunks = ingest_bytes(pdf_bytes, "sample.pdf", source="upload://sample.pdf")
    assert len(chunks) == 1
    assert chunks[0].filename == "sample.pdf"
    assert chunks[0].source == "upload://sample.pdf"
    assert "Hello Persian RAG v2" in chunks[0].text


def test_ingest_multipage_persian_pdf(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakePdfReader:
        def __init__(self, _stream: object) -> None:
            self.pages = [
                SimpleNamespace(extract_text=lambda: "صفحه اول: تهران پايتخت ايران است."),
                SimpleNamespace(extract_text=lambda: "   "),
                SimpleNamespace(extract_text=lambda: "صفحه سوم: كوه دماوند."),
            ]

    monkeypatch.setattr(pypdf, "PdfReader", FakePdfReader)
    chunks = ingest_bytes(b"%PDF-mock", "book.pdf", max_words=50, overlap_words=0)
    assert len(chunks) == 1
    assert "تهران پایتخت ایران است." in chunks[0].text
    assert "کوه دماوند." in chunks[0].text


def test_ingest_error_and_edge_cases() -> None:
    with pytest.raises(ValueError, match="Unsupported file extension"):
        extract_text_from_bytes(b"data", "report.docx")

    with pytest.raises(ValueError, match="Failed to parse PDF"):
        extract_text_from_bytes(b"not a real pdf", "broken.pdf")

    assert ingest_bytes(b"   \n\t  ", "empty.txt") == []

    posix_chunks = ingest_bytes(b"hello world", "../../dir/notes.txt")
    assert posix_chunks[0].filename == "notes.txt"
    assert posix_chunks[0].source == "notes.txt"

    win_chunks = ingest_bytes(b"hello world", r"C:\tmp\sub\notes.txt")
    assert win_chunks[0].filename == "notes.txt"
    assert win_chunks[0].source == "notes.txt"


def test_ingest_and_extract_from_file(tmp_path: Path) -> None:
    path = tmp_path / "sample.md"
    path.write_text("مستند شماره ۱ برای آزمون فارسی", encoding="utf-8")

    assert "مستند شماره ۱" in extract_text_from_file(path)
    chunks = ingest_file(path)
    assert len(chunks) == 1
    assert chunks[0].filename == "sample.md"
    assert chunks[0].source == str(path)
    assert "مستند شماره 1" in chunks[0].text


def test_pdf_falls_back_to_pymupdf_when_pypdf_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class EmptyPdfReader:
        is_encrypted = False

        def __init__(self, _stream: object) -> None:
            self.pages = [SimpleNamespace(extract_text=lambda: "")]

    pdf_bytes = _build_minimal_pdf("Recovered by PyMuPDF")
    monkeypatch.setattr(pypdf, "PdfReader", EmptyPdfReader)
    extracted = extract_text_from_bytes(pdf_bytes, "tricky.pdf")
    assert "Recovered by PyMuPDF" in extracted
