# Enterprise Knowledge Assistant

Production-oriented RAG application with observability.

## Features
- Document ingestion
- Hybrid retrieval
- Reranking
- LLM answer generation
- RAG evaluation
- Performance monitoring

## Setup

1. Create virtual environment.
2. Install requirements.
3. Copy `.env.example` to `.env`.
4. Run:

```bash
uvicorn app.main:app --reload
```

API documentation: http://localhost:8000/docs
