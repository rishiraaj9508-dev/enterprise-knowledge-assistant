from datetime import datetime
from typing import Optional
from pydantic import BaseModel


class DocumentResponse(BaseModel):
    id: int
    filename: str
    status: str
    chunk_count: int = 0
    created_at: Optional[datetime] = None


class DocumentDetailResponse(DocumentResponse):
    file_path: str
    error_message: Optional[str] = None
    updated_at: Optional[datetime] = None


class DocumentListResponse(BaseModel):
    total: int
    documents: list[DocumentResponse]


class DocumentStatusResponse(BaseModel):
    document_id: int
    filename: str
    status: str
    chunk_count: int = 0
    error_message: Optional[str] = None
