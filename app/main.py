 
from fastapi import FastAPI

from app.api.routes import health, documents
from app.database.session import engine, Base
from app.database import models

app = FastAPI(
    title="Enterprise Knowledge Assistant",
    description="RAG with observability and evaluation",
    version="0.1.0"
)

@app.on_event("startup")
def startup():
    Base.metadata.create_all(bind=engine)

app.include_router(health.router, prefix="/api/v1")
app.include_router(documents.router, prefix="/api/v1")

@app.get("/")
def root():
    return {"message": "Enterprise Knowledge Assistant"}
