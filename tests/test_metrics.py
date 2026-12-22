from fastapi.testclient import TestClient

from app.main import app
from app.observability.cost_tracker import estimate_cost_usd
from app.observability.metrics import (
    record_cache_operation,
    record_llm_failure,
    record_llm_usage,
    record_rag_stage_metrics,
)


def test_metrics_endpoint_exposes_http_rag_llm_and_cache_metrics():
    record_cache_operation("embedding", "hit", 0.002)
    record_cache_operation("retrieval", "miss", 0.004)
    record_cache_operation("answer", "error", 0.001)
    record_rag_stage_metrics(
        search_type="hybrid",
        retrieval_duration=0.05,
        reranker_enabled=True,
        reranking_duration=0.02,
        retrieved_count=6,
        selected_count=3,
        total_duration=0.25,
    )
    record_llm_usage(
        model="llama-3.1-8b-instant",
        duration=0.18,
        input_tokens=100,
        output_tokens=25,
        total_tokens=125,
    )
    record_llm_failure(model="llama-3.1-8b-instant", error_type="TimeoutError")

    client = TestClient(app)
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    body = metrics_resp.text

    assert "eka_http_requests_total" in body
    assert "eka_http_request_duration_seconds" in body
    assert "eka_rag_retrieval_duration_seconds" in body
    assert "eka_rag_reranking_duration_seconds" in body
    assert "eka_rag_llm_duration_seconds" in body
    assert "eka_rag_total_duration_seconds" in body
    assert "eka_llm_tokens_total" in body
    assert "eka_llm_failures_total" in body
    assert "eka_cache_hits_total" in body
    assert "eka_cache_misses_total" in body
    assert "eka_cache_errors_total" in body
    assert "eka_cache_operation_duration_seconds" in body


def test_cost_tracker_only_estimates_verified_models():
    known = estimate_cost_usd("llama-3.1-8b-instant", input_tokens=1_000_000, output_tokens=500_000)
    assert known is not None and known > 0
    assert estimate_cost_usd("unknown-unverified-model", input_tokens=100, output_tokens=50) is None
