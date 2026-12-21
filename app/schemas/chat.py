from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    conversation_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=20)
    use_hybrid: bool = True
    use_reranker: bool = True
    document_ids: Optional[list[int]] = None
    temperature: float = Field(default=0.2, ge=0.0, le=1.5)


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: int
    question: str
    answer: str
    model: str
    sources: list[SourceCitation] = Field(default_factory=list)


class MessageItem(BaseModel):
    id: int
    role: str
    content: str
    sources: Optional[list[dict[str, Any]]] = None
    created_at: Optional[datetime] = None


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class ConversationDetailResponse(BaseModel):
    id: str
    title: str
    messages: list[MessageItem]


class FeedbackRequest(BaseModel):
    conversation_id: str
    message_id: Optional[int] = None
    rating: int = Field(..., ge=1, le=5)
    comment: Optional[str] = None


class FeedbackResponse(BaseModel):
    id: int
    conversation_id: str
    message_id: Optional[int] = None
    rating: int
    comment: Optional[str] = None
    created_at: Optional[datetime] = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    document_ids: Optional[list[int]] = None


class HybridSearchRequest(SearchRequest):
    vector_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0)


class RerankDocumentInput(BaseModel):
    chunk_id: Optional[str] = None
    text: str = Field(..., min_length=1)
    score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RerankRequest(BaseModel):
    query: str = Field(..., min_length=1)
    documents: list[RerankDocumentInput]
    top_k: Optional[int] = Field(default=None, ge=1, le=50)


class SearchResultItem(BaseModel):
    chunk_id: Optional[str] = None
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rerank_score: Optional[float] = None


class SearchResponse(BaseModel):
    query: str
    total: int
    results: list[SearchResultItem]
