from pathlib import Path
import numpy as np

from app.retrieval.bm25 import BM25Index
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore


class FakeEmbeddingService:
    """Deterministic bag-of-words style embedding service for fast unit tests."""

    VOCAB = ["security", "mfa", "password", "vacation", "leave", "pto", "onboarding", "laptop"]

    def _encode_one(self, text: str) -> np.ndarray:
        lower = text.lower()
        vec = np.array([float(lower.count(tok)) for tok in self.VOCAB], dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1e-6
        return vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, len(self.VOCAB)), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query).reshape(1, -1)


def test_vector_store_bm25_hybrid_and_rerank(tmp_path: Path):
    store = VectorStore(index_dir=tmp_path / "idx", embedding_service=FakeEmbeddingService())
    chunks = [
        {"text": "All employees must enable MFA for security.", "metadata": {"source": "sec.pdf", "page": 1}},
        {"text": "Employees receive 20 days of PTO and vacation leave.", "metadata": {"source": "hr.pdf", "page": 2}},
        {"text": "New hire onboarding includes laptop setup.", "metadata": {"source": "it.pdf", "page": 1}},
    ]
    added = store.add_chunks(chunks, document_id=1)
    assert added == 3
    assert store.count == 3

    vec_results = store.search("security MFA", top_k=2)
    assert len(vec_results) == 2
    assert "MFA" in vec_results[0]["text"]

    bm25 = BM25Index(store.chunks)
    bm25_results = bm25.search("vacation leave", top_k=2)
    assert len(bm25_results) >= 1
    assert "vacation" in bm25_results[0]["text"]

    hybrid = HybridSearcher(store)
    hybrid_results = hybrid.search("onboarding laptop", top_k=2)
    assert len(hybrid_results) >= 1
    assert "laptop" in hybrid_results[0]["text"]

    reranker = Reranker(use_cross_encoder=False)
    reranked = reranker.rerank("vacation leave", vec_results + bm25_results, top_k=2)
    assert len(reranked) == 2
    assert "rerank_score" in reranked[0]

    removed = store.delete_by_document_id(1)
    assert removed == 3
    assert store.count == 0
