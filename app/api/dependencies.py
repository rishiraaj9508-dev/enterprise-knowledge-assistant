from functools import lru_cache

from app.config import settings
from app.generation.answer import AnswerGenerator
from app.generation.llm import LLMClient
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    return VectorStore(index_dir=settings.index_dir)


@lru_cache(maxsize=1)
def get_hybrid_searcher() -> HybridSearcher:
    return HybridSearcher(vector_store=get_vector_store())


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker(use_cross_encoder=False)


@lru_cache(maxsize=1)
def get_llm_client() -> LLMClient:
    return LLMClient()


@lru_cache(maxsize=1)
def get_answer_generator() -> AnswerGenerator:
    return AnswerGenerator(
        vector_store=get_vector_store(),
        llm_client=get_llm_client(),
        reranker=get_reranker(),
    )
