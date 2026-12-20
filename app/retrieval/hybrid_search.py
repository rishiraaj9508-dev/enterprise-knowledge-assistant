from app.retrieval.bm25 import BM25Index
from app.retrieval.vector_store import VectorStore


class HybridSearcher:
    """Combines dense vector search and BM25 lexical search using Reciprocal Rank Fusion."""

    def __init__(self, vector_store: VectorStore, rrf_k: int = 60):
        self.vector_store = vector_store
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        top_k: int = 5,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
        document_ids: list[int] | None = None,
    ) -> list[dict]:
        if not query.strip() or top_k <= 0:
            return []

        candidate_k = max(top_k * 3, 10)
        vector_results = self.vector_store.search(
            query=query,
            top_k=candidate_k,
            document_ids=document_ids,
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

        ranked = sorted(fused.values(), key=lambda x: x["score"], reverse=True)
        return ranked[:top_k]
