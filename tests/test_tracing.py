from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest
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
from app.main import app
from app.observability import tracing
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore
from tests.test_retrieval import FakeEmbeddingService


class FakeObservation:
    def __init__(self, name: str, as_type: str, kwargs: dict[str, Any]):
        self.name = name
        self.as_type = as_type
        self.init_kwargs = kwargs
        self.updates: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> "FakeObservation":
        self.updates.append(kwargs)
        return self


class FakeLangfuse:
    def __init__(self, fail_on_start: bool = False, fail_on_update: bool = False):
        self.fail_on_start = fail_on_start
        self.fail_on_update = fail_on_update
        self.observations: list[FakeObservation] = []

    @contextmanager
    def start_as_current_observation(self, *, name: str, as_type: str = "span", **kwargs: Any):
        if self.fail_on_start:
            raise RuntimeError("Langfuse start failure")
        obs = FakeObservation(name=name, as_type=as_type, kwargs=kwargs)
        if self.fail_on_update:
            def _boom(**_kw):
                raise RuntimeError("Langfuse update failure")
            obs.update = _boom  # type: ignore[method-assign]
        self.observations.append(obs)
        yield obs


class FakeLLMClient:
    def __init__(self, fail: bool = False):
        self.model = "llama-3.1-8b-instant"
        self.is_configured = True
        self.fail = fail

    def generate_with_usage(self, messages: list[dict], temperature: float = 0.2, max_tokens: int = 1024) -> dict:
        if self.fail:
            raise RuntimeError("Groq upstream timeout")
        return {
            "text": "Employees must enable MFA [1].",
            "model": "llama-3.1-8b-instant",
            "usage": {"input": 120, "output": 18, "total": 138},
        }


def _setup_test_app(tmp_path: Path, llm_client: Any) -> tuple[TestClient, VectorStore]:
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
    store.add_chunks(
        [
            {
                "chunk_id": "chunk-secret-1",
                "text": "SENSITIVE_DOC_CONTENT: All employees must enable MFA for security.",
                "metadata": {"source": "policy.txt", "page": 1},
            }
        ],
        document_id=1,
    )
    searcher = HybridSearcher(store)
    reranker = Reranker(use_cross_encoder=False)
    generator = AnswerGenerator(vector_store=store, llm_client=llm_client, reranker=reranker)

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_hybrid_searcher] = lambda: searcher
    app.dependency_overrides[get_reranker] = lambda: reranker
    app.dependency_overrides[get_answer_generator] = lambda: generator
    return TestClient(app), store


def test_langfuse_trace_hierarchy_and_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_lf = FakeLangfuse()
    monkeypatch.setattr(tracing, "langfuse", fake_lf)

    @contextmanager
    def _noop_propagate(**_kwargs):
        yield

    monkeypatch.setattr(tracing, "propagate_attributes", _noop_propagate)

    client, _ = _setup_test_app(tmp_path, FakeLLMClient())
    try:
        resp = client.post(
            "/api/v1/chat",
            headers={"X-Request-ID": "req-123"},
            json={"question": "What is required for security?", "top_k": 3},
        )
        assert resp.status_code == 200, resp.text

        names = [(o.name, o.as_type) for o in fake_lf.observations]
        assert names == [
            ("rag-chat", "span"),
            ("query-processing", "span"),
            ("retrieval", "span"),
            ("reranking", "span"),
            ("answer-generation", "span"),
            ("llm-call", "generation"),
        ]

        by_name = {o.name: o for o in fake_lf.observations}

        # Request ID & search config
        assert by_name["rag-chat"].init_kwargs["metadata"]["request_id"] == "req-123"
        assert by_name["rag-chat"].updates[-1]["output"]["selected_chunk_ids"] == ["chunk-secret-1"]

        # Sensitive document text must not be sent to Langfuse
        serialized = repr([(o.init_kwargs, o.updates) for o in fake_lf.observations])
        assert "SENSITIVE_DOC_CONTENT" not in serialized

        # Reranking duration & chunk IDs
        rerank_update = by_name["reranking"].updates[-1]
        assert rerank_update["output"]["selected_count"] == 1
        assert rerank_update["output"]["selected_chunk_ids"] == ["chunk-secret-1"]
        assert isinstance(rerank_update["metadata"]["reranking_duration_ms"], float)

        # LLM usage & duration
        llm_update = by_name["llm-call"].updates[-1]
        assert llm_update["model"] == "llama-3.1-8b-instant"
        assert llm_update["usage_details"] == {"input": 120, "output": 18, "total": 138}
        assert isinstance(llm_update["metadata"]["llm_duration_ms"], float)
    finally:
        app.dependency_overrides.clear()


def test_langfuse_records_error_level_on_llm_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_lf = FakeLangfuse()
    monkeypatch.setattr(tracing, "langfuse", fake_lf)

    @contextmanager
    def _noop_propagate(**_kwargs):
        yield

    monkeypatch.setattr(tracing, "propagate_attributes", _noop_propagate)

    client, _ = _setup_test_app(tmp_path, FakeLLMClient(fail=True))
    try:
        resp = client.post(
            "/api/v1/chat",
            json={"question": "What is required for security?"},
        )
        assert resp.status_code == 502

        by_name = {o.name: o for o in fake_lf.observations}
        for span_name in ("llm-call", "answer-generation", "rag-chat"):
            error_updates = [u for u in by_name[span_name].updates if u.get("level") == "ERROR"]
            assert error_updates, f"Expected ERROR update on {span_name}"
            assert "Groq upstream timeout" in error_updates[-1]["status_message"]
    finally:
        app.dependency_overrides.clear()


def test_tracing_failures_do_not_break_rag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_lf = FakeLangfuse(fail_on_start=True)
    monkeypatch.setattr(tracing, "langfuse", fake_lf)

    def _failing_propagate(**_kwargs):
        raise RuntimeError("Propagate failure")

    monkeypatch.setattr(tracing, "propagate_attributes", _failing_propagate)

    client, _ = _setup_test_app(tmp_path, FakeLLMClient())
    try:
        resp = client.post(
            "/api/v1/chat",
            json={"question": "What is required for security?"},
        )
        assert resp.status_code == 200, resp.text
        assert "MFA" in resp.json()["answer"]
    finally:
        app.dependency_overrides.clear()
