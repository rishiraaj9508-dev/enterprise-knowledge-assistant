from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.dependencies import get_vector_store
from app.config import settings
from app.database.session import get_db
from app.retrieval.vector_store import VectorStore

router = APIRouter(tags=["Health"])


@router.get("/health")
def health():
    return {"status": "healthy"}


@router.get("/ready")
def ready(
    db: Session = Depends(get_db),
    vector_store: VectorStore = Depends(get_vector_store),
):
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database not ready: {exc}")

    return {
        "status": "ready",
        "database": "connected",
        "indexed_chunks": vector_store.count,
    }


@router.get("/version")
def version():
    return {
        "app_name": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
    }
