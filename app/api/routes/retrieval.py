from fastapi import APIRouter, Depends, Request

from app.api.dependencies import (
    get_hybrid_searcher,
    get_reranker,
    get_vector_store,
)
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore
from app.schemas.chat import (
    HybridSearchRequest,
    RerankRequest,
    SearchRequest,
    SearchResponse,
)
from app.security import authenticate_request

router = APIRouter(prefix="/retrieval", tags=["Retrieval"])


@router.post("/search", response_model=SearchResponse)
def vector_search(
    payload: SearchRequest,
    request: Request,
    vector_store: VectorStore = Depends(get_vector_store),
):
    access_scope = authenticate_request(request)
    results = vector_store.search(
        query=payload.query,
        top_k=payload.top_k,
        document_ids=payload.document_ids,
        access_scope=access_scope,
    )
    return SearchResponse(
        query=payload.query,
        total=len(results),
        results=results,
    )


@router.post("/hybrid-search", response_model=SearchResponse)
def hybrid_search(
    payload: HybridSearchRequest,
    request: Request,
    searcher: HybridSearcher = Depends(get_hybrid_searcher),
):
    access_scope = authenticate_request(request)
    results = searcher.search(
        query=payload.query,
        top_k=payload.top_k,
        vector_weight=payload.vector_weight,
        bm25_weight=payload.bm25_weight,
        document_ids=payload.document_ids,
        access_scope=access_scope,
    )
    return SearchResponse(
        query=payload.query,
        total=len(results),
        results=results,
    )


@router.post("/rerank", response_model=SearchResponse)
def rerank_results(
    payload: RerankRequest,
    reranker: Reranker = Depends(get_reranker),
):
    docs = [doc.model_dump() for doc in payload.documents]
    results = reranker.rerank(
        query=payload.query,
        documents=docs,
        top_k=payload.top_k,
    )
    return SearchResponse(
        query=payload.query,
        total=len(results),
        results=results,
    )
