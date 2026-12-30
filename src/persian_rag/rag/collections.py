"""Multi-collection management with isolated BM25/dense indexes and disk persistence."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from persian_rag.rag.bm25 import BM25Retriever
from persian_rag.rag.embedders import Embedder
from persian_rag.rag.ingest import DocumentChunk
from persian_rag.rag.qdrant_store import QdrantVectorIndex, QdrantVectorStore
from persian_rag.rag.vector_store import VectorIndex

DEFAULT_COLLECTION = "pquad-demo"

# Restrict names to safe single path segments to prevent path traversal on disk.
_COLLECTION_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


def validate_collection_name(name: str) -> str:
    """Validate and return a safe collection name."""
    cleaned = name.strip()
    if not _COLLECTION_NAME_RE.match(cleaned):
        raise ValueError(
            "Invalid collection name: use 1-64 ASCII letters, digits, '-' or '_', "
            "starting with a letter or digit"
        )
    return cleaned


@dataclass(frozen=True)
class CollectionInfo:
    """Public summary metadata for a collection."""

    name: str
    doc_count: int
    sources: list[str]
    embed_model: str | None = None
    is_demo: bool = False


@dataclass
class CollectionData:
    """In-memory retrieval indexes and document metadata for a single collection."""

    name: str
    doc_texts: dict[str, str]
    doc_metadata: dict[str, dict[str, object]]
    bm25: BM25Retriever | None
    vector_index: VectorIndex | None
    embed_model: str | None = None
    is_demo: bool = False
    qdrant_index: QdrantVectorIndex | None = None

    def get_dense_index(self) -> VectorIndex | QdrantVectorIndex | None:
        """Prefer Qdrant search adapter when configured; fall back to local VectorIndex."""
        return self.qdrant_index if self.qdrant_index is not None else self.vector_index

    @property
    def doc_count(self) -> int:
        return len(self.doc_texts)

    @property
    def sources(self) -> list[str]:
        seen: dict[str, None] = {}
        for meta in self.doc_metadata.values():
            label = meta.get("filename") or meta.get("source")
            if isinstance(label, str) and label:
                seen[label] = None
        return list(seen.keys())

    def info(self) -> CollectionInfo:
        return CollectionInfo(
            name=self.name,
            doc_count=self.doc_count,
            sources=self.sources,
            embed_model=self.embed_model,
            is_demo=self.is_demo,
        )


def _load_collection_from_dir(
    name: str,
    directory: Path,
    *,
    embed_model: str | None = None,
    is_demo: bool = False,
) -> CollectionData:
    vector_index = VectorIndex.load(directory)
    doc_texts = dict(zip(vector_index.doc_ids, vector_index.texts, strict=True))
    doc_metadata = dict(zip(vector_index.doc_ids, vector_index.metadatas, strict=True))
    bm25 = BM25Retriever(list(doc_texts.items())) if doc_texts else None

    resolved_model = embed_model
    meta_path = directory / "meta.json"
    if resolved_model is None and meta_path.exists():
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        val = raw_meta.get("embed_model")
        if isinstance(val, str) and val:
            resolved_model = val

    return CollectionData(
        name=name,
        doc_texts=doc_texts,
        doc_metadata=doc_metadata,
        bm25=bm25,
        vector_index=vector_index,
        embed_model=resolved_model,
        is_demo=is_demo,
    )


class CollectionStore:
    """Manages isolated document collections persisted under base_dir/<name>/."""

    def __init__(
        self,
        base_dir: Path,
        demo_cache_dir: Path | None = None,
        demo_embed_model: str | None = None,
        qdrant: QdrantVectorStore | None = None,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.qdrant = qdrant
        self._collections: dict[str, CollectionData] = {}

        if (
            demo_cache_dir is not None
            and (demo_cache_dir / "vectors.npy").exists()
            and (demo_cache_dir / "docs.json").exists()
        ):
            self._collections[DEFAULT_COLLECTION] = _load_collection_from_dir(
                DEFAULT_COLLECTION,
                demo_cache_dir,
                embed_model=demo_embed_model,
                is_demo=True,
            )

        if self.base_dir.exists():
            for entry in sorted(self.base_dir.iterdir()):
                if not entry.is_dir():
                    continue
                if not (entry / "vectors.npy").exists() or not (entry / "docs.json").exists():
                    continue
                try:
                    col_name = validate_collection_name(entry.name)
                except ValueError:
                    continue
                if col_name in self._collections:
                    continue
                col = _load_collection_from_dir(col_name, entry)
                if self.qdrant is not None:
                    col.qdrant_index = QdrantVectorIndex(
                        self.qdrant, col.name, list(col.doc_texts)
                    )
                self._collections[col_name] = col

    def _save_collection(self, col: CollectionData) -> None:
        col_dir = self.base_dir / col.name
        index = col.vector_index or VectorIndex([], [], np.empty((0, 0), dtype=np.float32))
        index.save(col_dir)
        meta = {"name": col.name, "embed_model": col.embed_model}
        (col_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def list_collections(self) -> list[CollectionInfo]:
        """List all collections with the demo collection first when present."""
        ordered: list[CollectionInfo] = []
        if DEFAULT_COLLECTION in self._collections:
            ordered.append(self._collections[DEFAULT_COLLECTION].info())
        for name in sorted(self._collections):
            if name != DEFAULT_COLLECTION:
                ordered.append(self._collections[name].info())
        return ordered

    def has_collection(self, name: str) -> bool:
        return name in self._collections

    def get(self, name: str) -> CollectionData:
        if name not in self._collections:
            raise KeyError(f"Collection '{name}' not found")
        return self._collections[name]

    def create(self, name: str, embed_model: str | None = None) -> CollectionData:
        col_name = validate_collection_name(name)
        if col_name in self._collections:
            raise ValueError(f"Collection '{col_name}' already exists")
        col = CollectionData(
            name=col_name,
            doc_texts={},
            doc_metadata={},
            bm25=None,
            vector_index=VectorIndex([], [], np.empty((0, 0), dtype=np.float32)),
            embed_model=embed_model,
            is_demo=False,
        )
        self._save_collection(col)
        self._collections[col_name] = col
        return col

    def add_chunks(self, name: str, chunks: list[DocumentChunk], embedder: Embedder) -> int:
        """Embed and persist new chunks into a collection, skipping duplicates."""
        col_name = validate_collection_name(name)
        existing = self._collections.get(col_name)
        if existing is not None and existing.is_demo:
            raise ValueError(f"Demo collection '{col_name}' is read-only")
        if not chunks:
            return 0

        col = (
            existing
            if existing is not None
            else self.create(col_name, embed_model=embedder.name)
        )

        # Prevent mixing vectors produced by incompatible embedding models/spaces.
        if col.doc_count > 0 and col.embed_model is not None and col.embed_model != embedder.name:
            raise ValueError(
                f"Collection '{col_name}' uses embedder '{col.embed_model}', "
                f"cannot add chunks embedded with '{embedder.name}'"
            )

        seen_ids = set(col.doc_texts)
        new_chunks: list[DocumentChunk] = []
        for chunk in chunks:
            if chunk.doc_id in seen_ids:
                continue
            seen_ids.add(chunk.doc_id)
            new_chunks.append(chunk)

        if not new_chunks:
            return 0

        new_vecs = embedder.embed_documents([c.text for c in new_chunks]).astype(
            np.float32, copy=False
        )
        new_ids = [c.doc_id for c in new_chunks]
        new_texts = [c.text for c in new_chunks]
        new_metas = [c.to_metadata() for c in new_chunks]

        if col.vector_index is not None and col.vector_index.matrix.shape[0] > 0:
            if col.vector_index.matrix.shape[1] != new_vecs.shape[1]:
                raise ValueError(
                    f"Vector dimension mismatch for '{col_name}': "
                    f"existing={col.vector_index.matrix.shape[1]}, new={new_vecs.shape[1]}"
                )
            merged_matrix = np.vstack([col.vector_index.matrix, new_vecs])
            merged_ids = col.vector_index.doc_ids + new_ids
            merged_texts = col.vector_index.texts + new_texts
            merged_metas = col.vector_index.metadatas + new_metas
        else:
            merged_matrix = new_vecs
            merged_ids = new_ids
            merged_texts = new_texts
            merged_metas = new_metas

        # Upsert into Qdrant before mutating memory/disk so failures stay consistent.
        if self.qdrant is not None:
            self.qdrant.upsert(col_name, new_ids, new_texts, new_vecs, new_metas)

        col.vector_index = VectorIndex(
            doc_ids=merged_ids,
            texts=merged_texts,
            matrix=merged_matrix,
            metadatas=merged_metas,
        )
        for chunk in new_chunks:
            col.doc_texts[chunk.doc_id] = chunk.text
            col.doc_metadata[chunk.doc_id] = chunk.to_metadata()
        col.bm25 = BM25Retriever(list(col.doc_texts.items()))
        col.embed_model = embedder.name
        if self.qdrant is not None:
            col.qdrant_index = QdrantVectorIndex(self.qdrant, col_name, list(col.doc_texts))
        self._save_collection(col)
        return len(new_chunks)

    def delete(self, name: str) -> None:
        """Delete a user collection from memory and disk."""
        col_name = validate_collection_name(name)
        if col_name not in self._collections:
            raise KeyError(f"Collection '{col_name}' not found")
        if self._collections[col_name].is_demo:
            raise ValueError(f"Demo collection '{col_name}' cannot be deleted")
        if self.qdrant is not None:
            self.qdrant.delete_collection(col_name)
        self._collections.pop(col_name)
        col_dir = self.base_dir / col_name
        shutil.rmtree(col_dir, ignore_errors=True)

    def register_in_memory(self, collection: CollectionData) -> None:
        """Register an in-memory collection without writing it to disk."""
        col_name = validate_collection_name(collection.name)
        if collection.name != col_name:
            raise ValueError(f"Collection name '{collection.name}' is not normalized")
        self._collections[col_name] = collection
