from pathlib import Path
import numpy as np

from app.cache.cache_service import CacheService
from app.cache.redis_client import RedisConnection
from app.generation.answer import AnswerGenerator
from app.retrieval.embeddings import EmbeddingService
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore
from tests.test_redis_infra import InMemoryRedis
from tests.test_retrieval import FakeEmbeddingService


class CountingFakeModel:
    def __init__(self, dim: int = 4):
        self.dim = dim
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], **_kwargs) -> np.ndarray:
        self.calls.append(list(texts))
        rows = []
        for t in texts:
            val = float(len(t) % 7 + 1)
            vec = np.full((self.dim,), val, dtype=np.float32)
            vec /= np.linalg.norm(vec)
            rows.append(vec)
        return np.vstack(rows)


def _make_cache(fail: bool = False) -> CacheService:
    conn = RedisConnection(enabled=True)
    conn._client = InMemoryRedis(fail=fail)
    return CacheService(connection=conn, enabled=True)


def test_embedding_cache_hit_miss_and_model_version():
    cache = _make_cache()
    svc_v1 = EmbeddingService(model_name="model-v1", cache_service=cache)
    model_v1 = CountingFakeModel()
    svc_v1._model = model_v1

    # First call: cache miss for both
    arr1 = svc_v1.embed_texts(["hello", "world"])
    assert len(model_v1.calls) == 1
    assert model_v1.calls[0] == ["hello", "world"]
    assert arr1.shape == (2, 4)

    # Second call: partial hit ("hello") + miss ("new")
    arr2 = svc_v1.embed_texts(["hello", "new"])
    assert len(model_v1.calls) == 2
    assert model_v1.calls[1] == ["new"]
    assert np.allclose(arr1[0], arr2[0])

    # Query cache hit
    q_arr = svc_v1.embed_query("hello")
    assert len(model_v1.calls) == 2
    assert np.allclose(q_arr[0], arr1[0])

    # Different model version must not reuse v1 embedding
    svc_v2 = EmbeddingService(model_name="model-v2", cache_service=cache)
    model_v2 = CountingFakeModel()
    svc_v2._model = model_v2
    svc_v2.embed_query("hello")
    assert len(model_v2.calls) == 1


def test_embedding_cache_graceful_on_redis_failure():
    cache = _make_cache(fail=True)
    svc = EmbeddingService(model_name="model-v1", cache_service=cache)
    model = CountingFakeModel()
    svc._model = model

    arr = svc.embed_texts(["hello"])
    assert arr.shape == (1, 4)
    assert len(model.calls) == 1


def test_retrieval_cache_hit_scope_and_invalidation(tmp_path: Path):
    cache = _make_cache()
    emb = FakeEmbeddingService()
    store = VectorStore(index_dir=tmp_path / "idx", embedding_service=emb, cache_service=cache)
    store.add_chunks(
        [{"chunk_id": "c1", "text": "All employees must enable MFA for security.", "metadata": {"source": "s.pdf"}}],
        document_id=1,
    )
    searcher = HybridSearcher(store, cache_service=cache)

    r1 = searcher.search("security MFA", top_k=2, access_scope="tenant-a")
    assert len(r1) == 1

    # Different access scope must not hit tenant-a's cached entry
    # (Each scope caches both hybrid and underlying vector search entries = 4 keys total)
    r_other_scope = searcher.search("security MFA", top_k=2, access_scope="tenant-b")
    assert len(r_other_scope) == 1
    ret_keys = [k for k in cache.connection._client.store if k.startswith("eka:ret:")]
    assert len(ret_keys) == 4

    # Repeating tenant-a search hits the cache without adding new keys
    r1_again = searcher.search("security MFA", top_k=2, access_scope="tenant-a")
    assert r1_again == r1
    assert len([k for k in cache.connection._client.store if k.startswith("eka:ret:")]) == 4

    # Mutating corpus bumps corpus version and invalidates old retrieval keys
    v_before = cache.get_corpus_version()
    store.add_chunks(
        [{"chunk_id": "c2", "text": "Security password rotation is 90 days.", "metadata": {"source": "s2.pdf"}}],
        document_id=2,
    )
    assert cache.get_corpus_version() != v_before
    r2 = searcher.search("security MFA", top_k=2, access_scope="tenant-a")
    assert len(r2) == 2


class CountingLLM:
    def __init__(self, fail: bool = False):
        self.model = "llama-3.1-8b-instant"
        self.is_configured = True
        self.fail = fail
        self.call_count = 0

    def generate_with_usage(self, messages: list[dict], temperature: float = 0.2, max_tokens: int = 1024) -> dict:
        self.call_count += 1
        if self.fail:
            raise RuntimeError("LLM failure")
        return {
            "text": f"Answer #{self.call_count}",
            "model": self.model,
            "usage": {"input": 10, "output": 5, "total": 15},
        }


def test_answer_cache_hit_history_invalidation_and_empty_not_cached(tmp_path: Path):
    cache = _make_cache()
    store = VectorStore(index_dir=tmp_path / "idx", embedding_service=FakeEmbeddingService(), cache_service=cache)
    llm = CountingLLM()
    gen = AnswerGenerator(vector_store=store, llm_client=llm, reranker=Reranker(use_cross_encoder=False), cache_service=cache)

    # Empty retrieval should not be cached
    empty_res = gen.generate_answer("What is MFA?")
    assert "No relevant documents" in empty_res["answer"]
    assert not any(k.startswith("eka:ans:") for k in cache.connection._client.store)

    store.add_chunks(
        [{"chunk_id": "c1", "text": "All employees must enable MFA for security.", "metadata": {"source": "s.pdf"}}],
        document_id=1,
    )

    res1 = gen.generate_answer("What is MFA?", history=[])
    res2 = gen.generate_answer("  what   is mfa? ", history=[])
    assert res1["answer"] == res2["answer"]
    assert llm.call_count == 1

    # Different history must bypass prior answer cache
    res_hist = gen.generate_answer("What is MFA?", history=[{"role": "user", "content": "Prior question"}])
    assert llm.call_count == 2
    assert res_hist["answer"] != res1["answer"]

    # Document deletion invalidates answer cache via corpus version bump
    store.delete_by_document_id(1)
    res_after_del = gen.generate_answer("What is MFA?", history=[])
    assert "No relevant documents" in res_after_del["answer"]

