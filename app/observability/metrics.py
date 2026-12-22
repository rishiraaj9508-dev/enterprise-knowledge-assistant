from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

# --- HTTP Metrics ---
HTTP_REQUESTS_TOTAL = Counter(
    "eka_http_requests_total",
    "Total HTTP requests processed",
    ["method", "path", "status_code"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "eka_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

HTTP_REQUEST_FAILURES_TOTAL = Counter(
    "eka_http_request_failures_total",
    "Total failed HTTP requests (4xx/5xx)",
    ["method", "path", "status_code"],
)

# --- RAG Pipeline Metrics ---
RAG_RETRIEVAL_DURATION_SECONDS = Histogram(
    "eka_rag_retrieval_duration_seconds",
    "Retrieval stage duration in seconds",
    ["search_type"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

RAG_RERANKING_DURATION_SECONDS = Histogram(
    "eka_rag_reranking_duration_seconds",
    "Reranking stage duration in seconds",
    ["enabled"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

RAG_LLM_DURATION_SECONDS = Histogram(
    "eka_rag_llm_duration_seconds",
    "LLM generation duration in seconds",
    ["model"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0),
)

RAG_TOTAL_DURATION_SECONDS = Histogram(
    "eka_rag_total_duration_seconds",
    "Total end-to-end RAG pipeline duration in seconds",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0),
)

RAG_RETRIEVED_CHUNKS = Histogram(
    "eka_rag_retrieved_chunks",
    "Number of chunks retrieved per query",
    buckets=(0, 1, 2, 3, 5, 10, 15, 20, 30, 50),
)

RAG_SELECTED_CONTEXTS = Histogram(
    "eka_rag_selected_contexts",
    "Number of context chunks selected after reranking",
    buckets=(0, 1, 2, 3, 5, 10, 15, 20),
)

INDEXED_CHUNKS_GAUGE = Gauge(
    "eka_indexed_chunks_total",
    "Current number of indexed chunks in vector store",
)

# --- LLM Metrics ---
LLM_TOKENS_TOTAL = Counter(
    "eka_llm_tokens_total",
    "Total LLM tokens consumed",
    ["model", "token_type"],
)

LLM_REQUESTS_TOTAL = Counter(
    "eka_llm_requests_total",
    "Total LLM generation calls by model and status",
    ["model", "status"],
)

LLM_FAILURES_TOTAL = Counter(
    "eka_llm_failures_total",
    "Total LLM generation failures",
    ["model", "error_type"],
)

# --- Cache Metrics ---
CACHE_HITS_TOTAL = Counter(
    "eka_cache_hits_total",
    "Total cache hits by cache layer",
    ["cache_layer"],
)

CACHE_MISSES_TOTAL = Counter(
    "eka_cache_misses_total",
    "Total cache misses by cache layer",
    ["cache_layer"],
)

CACHE_ERRORS_TOTAL = Counter(
    "eka_cache_errors_total",
    "Total cache errors by cache layer",
    ["cache_layer"],
)

CACHE_BYPASSES_TOTAL = Counter(
    "eka_cache_bypasses_total",
    "Total cache bypasses by cache layer",
    ["cache_layer"],
)

CACHE_OPERATION_DURATION_SECONDS = Histogram(
    "eka_cache_operation_duration_seconds",
    "Cache operation latency in seconds",
    ["cache_layer", "outcome"],
    buckets=(0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)


def record_http_request(method: str, path: str, status_code: int, duration: float) -> None:
    status_str = str(status_code)
    HTTP_REQUESTS_TOTAL.labels(method=method, path=path, status_code=status_str).inc()
    HTTP_REQUEST_DURATION_SECONDS.labels(method=method, path=path).observe(duration)
    if status_code >= 400:
        HTTP_REQUEST_FAILURES_TOTAL.labels(method=method, path=path, status_code=status_str).inc()


def record_cache_operation(cache_layer: str, outcome: str, duration: float) -> None:
    CACHE_OPERATION_DURATION_SECONDS.labels(cache_layer=cache_layer, outcome=outcome).observe(duration)
    if outcome == "hit":
        CACHE_HITS_TOTAL.labels(cache_layer=cache_layer).inc()
    elif outcome == "miss":
        CACHE_MISSES_TOTAL.labels(cache_layer=cache_layer).inc()
    elif outcome == "error":
        CACHE_ERRORS_TOTAL.labels(cache_layer=cache_layer).inc()
    elif outcome == "bypass":
        CACHE_BYPASSES_TOTAL.labels(cache_layer=cache_layer).inc()


def record_rag_stage_metrics(
    *,
    search_type: str,
    retrieval_duration: float,
    reranker_enabled: bool,
    reranking_duration: float,
    retrieved_count: int,
    selected_count: int,
    total_duration: float,
) -> None:
    RAG_RETRIEVAL_DURATION_SECONDS.labels(search_type=search_type).observe(retrieval_duration)
    RAG_RERANKING_DURATION_SECONDS.labels(enabled=str(reranker_enabled).lower()).observe(reranking_duration)
    RAG_RETRIEVED_CHUNKS.observe(retrieved_count)
    RAG_SELECTED_CONTEXTS.observe(selected_count)
    RAG_TOTAL_DURATION_SECONDS.observe(total_duration)


def record_llm_usage(
    *,
    model: str,
    duration: float,
    input_tokens: int,
    output_tokens: int,
    total_tokens: int,
) -> None:
    RAG_LLM_DURATION_SECONDS.labels(model=model).observe(duration)
    LLM_REQUESTS_TOTAL.labels(model=model, status="success").inc()
    LLM_TOKENS_TOTAL.labels(model=model, token_type="input").inc(max(0, input_tokens))
    LLM_TOKENS_TOTAL.labels(model=model, token_type="output").inc(max(0, output_tokens))
    LLM_TOKENS_TOTAL.labels(model=model, token_type="total").inc(max(0, total_tokens))


def record_llm_failure(*, model: str, error_type: str) -> None:
    LLM_REQUESTS_TOTAL.labels(model=model, status="error").inc()
    LLM_FAILURES_TOTAL.labels(model=model, error_type=error_type).inc()


def metrics_payload() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
