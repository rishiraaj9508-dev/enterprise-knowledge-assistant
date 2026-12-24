from pathlib import Path

from app.cache.cache_service import CacheService
from app.cache.redis_client import RedisConnection
from app.evaluation.dataset import load_evaluation_dataset
from app.evaluation.evaluator import compare_configurations
from app.evaluation.regression import check_regression_thresholds, evaluate_report_regression
from app.generation.answer import AnswerGenerator
from app.generation.llm import LLMClient
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore
from tests.test_retrieval import FakeEmbeddingService


def test_evaluation_pipeline_and_regression_gate(tmp_path: Path):
    dataset = load_evaluation_dataset()
    assert len(dataset.items) >= 3

    cache = CacheService(connection=RedisConnection(enabled=False), enabled=False)
    store = VectorStore(
        index_dir=tmp_path / "indexes",
        embedding_service=FakeEmbeddingService(),
        cache_service=cache,
    )
    store.add_chunks(
        [
            {
                "chunk_id": "c-sec",
                "text": "All employees must enable MFA for security.",
                "metadata": {"source": "security_policy.txt", "page": 1},
            },
            {
                "chunk_id": "c-hr",
                "text": "Employees receive 20 days of PTO and vacation leave.",
                "metadata": {"source": "hr_handbook.txt", "page": 2},
            },
            {
                "chunk_id": "c-it",
                "text": "New hire onboarding includes laptop setup and security training.",
                "metadata": {"source": "it_onboarding.txt", "page": 1},
            },
        ],
        document_id=1,
    )

    gen = AnswerGenerator(
        vector_store=store,
        llm_client=LLMClient(api_key="", model="test-model"),
        reranker=Reranker(use_cross_encoder=False),
        cache_service=cache,
    )

    report = compare_configurations(gen, dataset, output_dir=tmp_path / "eval_results")
    assert len(report["runs"]) == 3
    assert (tmp_path / "eval_results" / "latest_report.json").is_file()

    reg_pass = evaluate_report_regression(report, target_config="hybrid_rerank")
    assert reg_pass.passed is True, reg_pass.failures

    # Verify strict threshold failure triggers CI gate failure
    reg_fail = check_regression_thresholds(
        {"faithfulness": 0.1, "context_recall": 0.2},
        thresholds={"faithfulness": 0.5, "context_recall": 0.7},
    )
    assert reg_fail.passed is False
    assert len(reg_fail.failures) == 2
