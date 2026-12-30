"""Unit tests for CollectionStore persistence, isolation, and validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from persian_rag.rag.collections import (
    DEFAULT_COLLECTION,
    CollectionData,
    CollectionStore,
    validate_collection_name,
)
from persian_rag.rag.ingest import DocumentChunk, ingest_bytes
from persian_rag.rag.vector_store import VectorIndex


class FakeEmbedder:
    """Deterministic keyword-based L2-normalized embedder for offline tests."""

    def __init__(self, name: str = "fake/test-embed", dim: int = 4) -> None:
        self.name = name
        self.dim = dim
        self._keywords = ("تهران", "پایتخت", "پزشکی", "دارو")

    def _encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for idx, kw in enumerate(self._keywords[: self.dim]):
            if kw in text:
                vec[idx] = 1.0
        if float(np.linalg.norm(vec)) == 0.0:
            vec[0] = 0.1
        vec /= float(np.linalg.norm(vec))
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._encode(t) for t in texts])

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self.embed_documents(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode(text)


def test_validate_collection_name() -> None:
    assert validate_collection_name("my-docs") == "my-docs"
    assert validate_collection_name(" col_1 ") == "col_1"

    for invalid in ("", "../etc", "a/b", "bad name", "-leading-dash"):
        with pytest.raises(ValueError, match="Invalid collection name"):
            validate_collection_name(invalid)


def test_create_list_get_and_delete_collection(tmp_path: Path) -> None:
    base_dir = tmp_path / "collections"
    store = CollectionStore(base_dir)

    col = store.create("alpha")
    assert col.doc_count == 0
    assert (base_dir / "alpha" / "meta.json").exists()
    assert store.has_collection("alpha")
    assert store.get("alpha").name == "alpha"
    assert [c.name for c in store.list_collections()] == ["alpha"]

    with pytest.raises(ValueError, match="already exists"):
        store.create("alpha")

    store.delete("alpha")
    assert not store.has_collection("alpha")
    assert not (base_dir / "alpha").exists()

    with pytest.raises(KeyError):
        store.get("alpha")
    with pytest.raises(KeyError):
        store.delete("alpha")


def test_add_chunks_persists_reloads_and_deduplicates(tmp_path: Path) -> None:
    base_dir = tmp_path / "collections"
    embedder = FakeEmbedder()
    store = CollectionStore(base_dir)

    chunks = ingest_bytes(
        "تهران پایتخت ایران است.".encode(),
        "geo.txt",
        max_words=50,
        overlap_words=0,
    )
    added_first = store.add_chunks("geo", chunks, embedder)
    assert added_first == 1
    assert store.add_chunks("geo", chunks, embedder) == 0

    reloaded = CollectionStore(base_dir)
    info = reloaded.get("geo").info()
    assert info.doc_count == 1
    assert info.sources == ["geo.txt"]
    assert info.embed_model == "fake/test-embed"
    assert reloaded.get("geo").bm25 is not None
    assert reloaded.get("geo").vector_index is not None

    q_vec = embedder.embed_query("پایتخت")
    assert reloaded.get("geo").vector_index.search(q_vec, top_k=1)[0][0] == chunks[0].doc_id
    assert reloaded.get("geo").bm25.retrieve("تهران", top_k=1)[0][0] == chunks[0].doc_id


def test_collections_are_isolated_for_bm25_and_dense_search(tmp_path: Path) -> None:
    base_dir = tmp_path / "collections"
    embedder = FakeEmbedder()
    store = CollectionStore(base_dir)

    chunks_a = ingest_bytes("تهران پایتخت ایران است.".encode(), "city.txt")
    chunks_b = ingest_bytes("دارو و پزشکی مدرن برای درمان.".encode(), "med.txt")
    store.add_chunks("col-a", chunks_a, embedder)
    store.add_chunks("col-b", chunks_b, embedder)

    col_a = store.get("col-a")
    col_b = store.get("col-b")
    ids_a = set(col_a.doc_texts)
    ids_b = set(col_b.doc_texts)
    assert ids_a.isdisjoint(ids_b)

    assert col_a.bm25 is not None and col_a.vector_index is not None
    bm25_hits = col_a.bm25.retrieve("دارو پزشکی", top_k=5)
    dense_hits = col_a.vector_index.search(embedder.embed_query("دارو پزشکی"), top_k=5)
    assert all(doc_id in ids_a and doc_id not in ids_b for doc_id, _ in bm25_hits)
    assert all(doc_id in ids_a and doc_id not in ids_b for doc_id, _ in dense_hits)


def test_add_chunks_rejects_mismatched_embedder(tmp_path: Path) -> None:
    store = CollectionStore(tmp_path / "collections")
    chunk_1 = DocumentChunk(
        doc_id="c1#0",
        text="متن اول",
        filename="a.txt",
        chunk_idx=0,
        source="a.txt",
    )
    chunk_2 = DocumentChunk(
        doc_id="c2#0",
        text="متن دوم",
        filename="b.txt",
        chunk_idx=0,
        source="b.txt",
    )
    store.add_chunks("docs", [chunk_1], FakeEmbedder(name="model-a"))

    with pytest.raises(ValueError, match="cannot add chunks embedded with"):
        store.add_chunks("docs", [chunk_2], FakeEmbedder(name="model-b"))


def test_demo_collection_loads_v1_cache_and_is_read_only(tmp_path: Path) -> None:
    demo_cache = tmp_path / "demo_cache"
    demo_cache.mkdir()
    np.save(demo_cache / "vectors.npy", np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    # Deliberately omit per-doc "metadata" to verify v1.0.0 cache compatibility.
    (demo_cache / "docs.json").write_text(
        json.dumps([{"doc_id": "p1", "text": "پاراگراف دموی تهران"}], ensure_ascii=False),
        encoding="utf-8",
    )

    store = CollectionStore(
        tmp_path / "collections",
        demo_cache_dir=demo_cache,
        demo_embed_model="ollama/bge-m3",
    )
    store.create("user-notes")

    listed = store.list_collections()
    assert [c.name for c in listed] == [DEFAULT_COLLECTION, "user-notes"]
    assert listed[0].is_demo is True
    assert listed[0].doc_count == 1
    assert listed[0].embed_model == "ollama/bge-m3"

    sample_chunk = DocumentChunk(
        doc_id="x#0",
        text="متن جدید",
        filename="x.txt",
        chunk_idx=0,
        source="x.txt",
    )
    with pytest.raises(ValueError, match="read-only"):
        store.add_chunks(DEFAULT_COLLECTION, [sample_chunk], FakeEmbedder())
    with pytest.raises(ValueError, match="cannot be deleted"):
        store.delete(DEFAULT_COLLECTION)


def test_empty_vector_index_search_and_register_in_memory(tmp_path: Path) -> None:
    empty = VectorIndex([], [], np.empty((0, 0), dtype=np.float32))
    assert empty.search(np.array([1.0, 0.0], dtype=np.float32), top_k=3) == []

    store = CollectionStore(tmp_path / "collections")
    in_mem = CollectionData(
        name="mem-col",
        doc_texts={},
        doc_metadata={},
        bm25=None,
        vector_index=empty,
    )
    store.register_in_memory(in_mem)
    assert store.has_collection("mem-col")


def test_add_empty_chunks_does_not_create_collection(tmp_path: Path) -> None:
    store = CollectionStore(tmp_path / "collections")
    assert store.add_chunks("never-created", [], FakeEmbedder()) == 0
    assert not store.has_collection("never-created")
    assert not (tmp_path / "collections" / "never-created").exists()
