from __future__ import annotations

import json
from pathlib import Path
from threading import RLock
import uuid

import faiss
import numpy as np

from app.cache.cache_service import CacheService, cache_service as default_cache_service
from app.config import settings
from app.retrieval.embeddings import EmbeddingService, get_embedding_service


class VectorStore:
    """FAISS-backed vector store with JSON metadata persistence."""

    def __init__(
        self,
        index_dir: str | Path = "data/indexes",
        embedding_service: EmbeddingService | None = None,
        cache_service: CacheService | None = None,
    ):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "faiss.index"
        self.meta_path = self.index_dir / "chunks.json"

        self.embedding_service = embedding_service or get_embedding_service()
        self.cache_service = cache_service or default_cache_service
        self._lock = RLock()
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[dict] = []

        self.load()

    @property
    def count(self) -> int:
        return len(self.chunks)

    def load(self) -> None:
        with self._lock:
            if self.meta_path.is_file():
                try:
                    self.chunks = json.loads(self.meta_path.read_text(encoding="utf-8"))
                except Exception:
                    self.chunks = []
            else:
                self.chunks = []

            if self.index_path.is_file() and self.chunks:
                try:
                    self.index = faiss.read_index(str(self.index_path))
                    if self.index.ntotal != len(self.chunks):
                        self._rebuild_index_locked()
                except Exception:
                    self._rebuild_index_locked()
            elif self.chunks:
                self._rebuild_index_locked()
            else:
                self.index = None

    def save(self) -> None:
        with self._lock:
            self.meta_path.write_text(
                json.dumps(self.chunks, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            if self.index is not None:
                faiss.write_index(self.index, str(self.index_path))
            elif self.index_path.is_file():
                self.index_path.unlink(missing_ok=True)

    def _rebuild_index_locked(self) -> None:
        if not self.chunks:
            self.index = None
            return
        texts = [c["text"] for c in self.chunks]
        embeddings = self.embedding_service.embed_texts(texts)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        self.index = index

    def add_chunks(self, chunks: list[dict], document_id: int | None = None) -> int:
        if not chunks:
            return 0

        prepared: list[dict] = []
        for idx, chunk in enumerate(chunks):
            metadata = dict(chunk.get("metadata") or {})
            if document_id is not None:
                metadata["document_id"] = document_id
            chunk_id = chunk.get("chunk_id") or str(uuid.uuid4())
            prepared.append({
                "chunk_id": chunk_id,
                "text": chunk["text"],
                "metadata": metadata,
            })

        texts = [c["text"] for c in prepared]
        embeddings = self.embedding_service.embed_texts(texts)

        with self._lock:
            if self.index is None:
                dim = embeddings.shape[1]
                self.index = faiss.IndexFlatIP(dim)
            self.index.add(embeddings)
            self.chunks.extend(prepared)
            self.save()
        self.cache_service.bump_corpus_version()

        return len(prepared)

    def delete_by_document_id(self, document_id: int) -> int:
        with self._lock:
            before = len(self.chunks)
            remaining = [
                c for c in self.chunks
                if c.get("metadata", {}).get("document_id") != document_id
            ]
            removed = before - len(remaining)
            if removed == 0:
                return 0
            self.chunks = remaining
            self._rebuild_index_locked()
            self.save()
        self.cache_service.bump_corpus_version()
        return removed

    def clear(self) -> None:
        with self._lock:
            self.chunks = []
            self.index = None
            self.save()
        self.cache_service.bump_corpus_version()

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[int] | None = None,
        access_scope: str = "default",
    ) -> list[dict]:
        if not query.strip() or top_k <= 0:
            return []

        corpus_version = self.cache_service.get_corpus_version()
        embedding_model = getattr(self.embedding_service, "model_name", settings.embedding_model)
        key_payload = {
            "query": self.cache_service.normalize_text(query),
            "embedding_model": embedding_model,
            "search_type": "vector",
            "top_k": top_k,
            "document_ids": sorted(document_ids) if document_ids else None,
            "corpus_version": corpus_version,
            "chunk_count": self.count,
            "access_scope": access_scope,
        }
        cache_key = f"eka:ret:{corpus_version}:{self.cache_service.hash_payload(key_payload)}"
        cached = self.cache_service.get_json(cache_key, cache_layer="retrieval")
        if isinstance(cached, list):
            return cached

        with self._lock:
            if self.index is None or not self.chunks:
                return []

            query_vec = self.embedding_service.embed_query(query)
            fetch_k = min(len(self.chunks), top_k * 5 if document_ids else top_k)
            scores, indices = self.index.search(query_vec, fetch_k)

            results: list[dict] = []
            allowed_ids = set(document_ids) if document_ids else None

            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.chunks):
                    continue
                chunk = self.chunks[idx]
                doc_id = chunk.get("metadata", {}).get("document_id")
                if allowed_ids is not None and doc_id not in allowed_ids:
                    continue
                results.append({
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "metadata": chunk.get("metadata", {}),
                    "score": float(score),
                })
                if len(results) >= top_k:
                    break

        if results:
            self.cache_service.set_json(
                cache_key,
                results,
                ttl=settings.retrieval_cache_ttl,
                cache_layer="retrieval",
            )
        return results
