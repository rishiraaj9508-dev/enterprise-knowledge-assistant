from __future__ import annotations

from app.cache.cache_service import CacheService, cache_service as default_cache_service
from app.config import settings
from app.retrieval.bm25 import BM25Index
from app.retrieval.vector_store import VectorStore


class HybridSearcher:
    """Combines dense vector search and BM25 lexical search using Reciprocal Rank Fusion."""

    def __init__(
        self,
        vector_store: VectorStore,
        rrf_k: int = 60,
        cache_service: CacheService | None = None,
    ):
        self.vector_store = vector_store
        self.rrf_k = rrf_k
        self.cache_service = cache_service or getattr(vector_store, "cache_service", default_cache_service)

    def search(
        self,
        query: str,
        top_k: int = 5,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
        document_ids: list[int] | None = None,
        access_scope: str = "default",
    ) -> list[dict]:
        if not query.strip() or top_k <= 0:
            return []

        corpus_version = self.cache_service.get_corpus_version()
        embedding_model = getattr(self.vector_store.embedding_service, "model_name", settings.embedding_model)
        key_payload = {
            "query": self.cache_service.normalize_text(query),
            "embedding_model": embedding_model,
            "search_type": "hybrid",
            "top_k": top_k,
            "vector_weight": vector_weight,
            "bm25_weight": bm25_weight,
            "rrf_k": self.rrf_k,
            "document_ids": sorted(document_ids) if document_ids else None,
            "corpus_version": corpus_version,
            "chunk_count": self.vector_store.count,
            "access_scope": access_scope,
        }
        cache_key = f"eka:ret:{corpus_version}:{self.cache_service.hash_payload(key_payload)}"
        cached = self.cache_service.get_json(cache_key, cache_layer="retrieval")
        if isinstance(cached, list):
            return cached

        candidate_k = max(top_k * 3, 10)
        vector_results = self.vector_store.search(
            query=query,
            top_k=candidate_k,
            document_ids=document_ids,
            access_scope=access_scope,
        )

        bm25_index = BM25Index(self.vector_store.chunks)
        bm25_results = bm25_index.search(
            query=query,
            top_k=candidate_k,
            document_ids=document_ids,
        )

        fused: dict[str, dict] = {}

        for rank, item in enumerate(vector_results, start=1):
            cid = item["chunk_id"]
            entry = fused.setdefault(
                cid,
                {
                    "chunk_id": cid,
                    "text": item["text"],
                    "metadata": item["metadata"],
                    "vector_score": 0.0,
                    "bm25_score": 0.0,
                    "score": 0.0,
                },
            )
            entry["vector_score"] = item["score"]
            entry["score"] += vector_weight * (1.0 / (self.rrf_k + rank))

        for rank, item in enumerate(bm25_results, start=1):
            cid = item["chunk_id"]
            entry = fused.setdefault(
                cid,
                {
                    "chunk_id": cid,
                    "text": item["text"],
                    "metadata": item["metadata"],
                    "vector_score": 0.0,
                    "bm25_score": 0.0,
                    "score": 0.0,
                },
            )
            entry["bm25_score"] = item["score"]
            entry["score"] += bm25_weight * (1.0 / (self.rrf_k + rank))

        ranked = sorted(fused.values(), key=lambda x: x["score"], reverse=True)[:top_k]
        if ranked:
            self.cache_service.set_json(
                cache_key,
                ranked,
                ttl=settings.retrieval_cache_ttl,
                cache_layer="retrieval",
            )
        return ranked
