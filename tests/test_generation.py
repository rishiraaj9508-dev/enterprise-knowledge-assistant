from pathlib import Path
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.dependencies import (
    get_answer_generator,
    get_hybrid_searcher,
    get_reranker,
    get_vector_store,
)
from app.database.session import Base, get_db
from app.generation.answer import AnswerGenerator
from app.generation.llm import LLMClient
from app.main import app
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore
from tests.test_retrieval import FakeEmbeddingService


def _build_test_client(tmp_path: Path) -> TestClient:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    store = VectorStore(index_dir=tmp_path / "indexes", embedding_service=FakeEmbeddingService())
    searcher = HybridSearcher(store)
    reranker = Reranker(use_cross_encoder=False)
    llm_client = LLMClient(api_key="", model="test-model")
    generator = AnswerGenerator(vector_store=store, llm_client=llm_client, reranker=reranker)

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_hybrid_searcher] = lambda: searcher
    app.dependency_overrides[get_reranker] = lambda: reranker
    app.dependency_overrides[get_answer_generator] = lambda: generator

    return TestClient(app)


def test_system_documents_retrieval_and_chat_flow(tmp_path: Path):
    client = _build_test_client(tmp_path)
    try:
        # 1. System & health
        assert client.get("/").status_code == 200
        assert client.get("/api/v1/health").json() == {"status": "healthy"}
        ready_resp = client.get("/api/v1/ready")
        assert ready_resp.status_code == 200
        assert ready_resp.json()["status"] == "ready"
        assert client.get("/api/v1/version").status_code == 200

        # 2. Document management
        upload_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("policy.txt", b"All employees must enable MFA for security.", "text/plain")},
        )
        assert upload_resp.status_code == 200
        doc_data = upload_resp.json()
        doc_id = doc_data["id"]
        assert doc_data["status"] == "processed"
        assert doc_data["chunk_count"] >= 1

        assert client.get("/api/v1/documents").json()["total"] == 1
        assert client.get(f"/api/v1/documents/{doc_id}").status_code == 200
        assert client.get(f"/api/v1/documents/{doc_id}/status").json()["status"] == "processed"
        assert client.get(f"/api/v1/documents/{doc_id}/download").status_code == 200
        zip_resp = client.get("/api/v1/documents/download_all")
        assert zip_resp.status_code == 200
        assert zip_resp.headers["content-type"] == "application/zip"

        reproc_resp = client.post(f"/api/v1/documents/{doc_id}/reprocess")
        assert reproc_resp.status_code == 200
        assert reproc_resp.json()["status"] == "processed"

        # 3. Retrieval
        vec_resp = client.post("/api/v1/retrieval/search", json={"query": "security MFA", "top_k": 3})
        assert vec_resp.status_code == 200
        assert vec_resp.json()["total"] >= 1

        hyb_resp = client.post("/api/v1/retrieval/hybrid-search", json={"query": "security MFA", "top_k": 3})
        assert hyb_resp.status_code == 200
        assert hyb_resp.json()["total"] >= 1

        rerank_resp = client.post(
            "/api/v1/retrieval/rerank",
            json={
                "query": "security MFA",
                "documents": [{"text": "Enable MFA for security", "score": 0.5}],
                "top_k": 1,
            },
        )
        assert rerank_resp.status_code == 200
        assert rerank_resp.json()["total"] == 1

        # 4. Chat & RAG
        chat_resp = client.post("/api/v1/chat", json={"question": "What is required for security?"})
        assert chat_resp.status_code == 200, chat_resp.text
        chat_data = chat_resp.json()
        conv_id = chat_data["conversation_id"]
        msg_id = chat_data["message_id"]
        assert len(chat_data["sources"]) >= 1

        history_resp = client.get("/api/v1/chat/history")
        assert history_resp.status_code == 200
        assert len(history_resp.json()) == 1

        conv_resp = client.get(f"/api/v1/chat/{conv_id}")
        assert conv_resp.status_code == 200
        assert len(conv_resp.json()["messages"]) == 2

        fb_resp = client.post(
            "/api/v1/chat/feedback",
            json={"conversation_id": conv_id, "message_id": msg_id, "rating": 5, "comment": "Helpful"},
        )
        assert fb_resp.status_code == 200
        assert fb_resp.json()["rating"] == 5

        del_conv = client.delete(f"/api/v1/chat/{conv_id}")
        assert del_conv.status_code == 200

        del_doc = client.delete(f"/api/v1/documents/{doc_id}")
        assert del_doc.status_code == 200
    finally:
        app.dependency_overrides.clear()
