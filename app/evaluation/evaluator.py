from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from app.evaluation.dataset import EvaluationDataset, EvaluationItem
from app.generation.answer import AnswerGenerator

_WORD_RE = re.compile(r"\w+")


def _tokenize(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _token_f1(prediction: str, reference: str) -> float:
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    overlap = len(pred_tokens & ref_tokens)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return (2 * precision * recall) / (precision + recall)


def compute_deterministic_metrics(
    item: EvaluationItem,
    answer: str,
    sources: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute deterministic RAG quality and citation metrics without an LLM judge."""
    retrieved_texts = [s.get("text", "") for s in sources]
    retrieved_combined = " ".join(retrieved_texts)

    # Context recall: fraction of reference contexts matched in retrieved chunks
    matched_ref = 0
    for ref_ctx in item.relevant_contexts:
        ref_tokens = _tokenize(ref_ctx)
        if not ref_tokens:
            continue
        if any(len(ref_tokens & _tokenize(rt)) / len(ref_tokens) >= 0.5 for rt in retrieved_texts):
            matched_ref += 1
    context_recall = matched_ref / len(item.relevant_contexts) if item.relevant_contexts else 1.0

    # Context precision: fraction of retrieved chunks relevant to reference contexts
    if retrieved_texts and item.relevant_contexts:
        relevant_retrieved = 0
        all_ref_tokens = _tokenize(" ".join(item.relevant_contexts))
        for rt in retrieved_texts:
            rt_tokens = _tokenize(rt)
            if rt_tokens and len(rt_tokens & all_ref_tokens) / min(len(rt_tokens), len(all_ref_tokens)) >= 0.35:
                relevant_retrieved += 1
        context_precision = relevant_retrieved / len(retrieved_texts)
    else:
        context_precision = 0.0

    # Faithfulness proxy: fraction of answer tokens grounded in retrieved context
    ans_tokens = _tokenize(answer)
    ctx_tokens = _tokenize(retrieved_combined)
    faithfulness = (len(ans_tokens & ctx_tokens) / len(ans_tokens)) if ans_tokens and ctx_tokens else 0.0

    # Answer relevancy: token F1 against reference + keyword coverage
    base_f1 = _token_f1(answer, item.reference_answer)
    if item.required_keywords:
        lower_ans = answer.lower()
        kw_hits = sum(1 for kw in item.required_keywords if kw.lower() in lower_ans)
        kw_score = kw_hits / len(item.required_keywords)
        answer_relevancy = 0.5 * base_f1 + 0.5 * kw_score
    else:
        answer_relevancy = base_f1

    # Citation correctness: expected source filenames appear in retrieved sources
    if item.expected_sources:
        retrieved_sources = {
            str(s.get("metadata", {}).get("source", ""))
            for s in sources
        }
        matched_sources = sum(1 for exp in item.expected_sources if exp in retrieved_sources)
        citation_accuracy = matched_sources / len(item.expected_sources)
    else:
        citation_accuracy = 1.0 if sources else 0.0

    return {
        "faithfulness": round(faithfulness, 4),
        "answer_relevancy": round(answer_relevancy, 4),
        "context_precision": round(context_precision, 4),
        "context_recall": round(context_recall, 4),
        "citation_accuracy": round(citation_accuracy, 4),
    }


def evaluate_configuration(
    generator: AnswerGenerator,
    dataset: EvaluationDataset,
    *,
    config_name: str,
    top_k: int = 3,
    use_hybrid: bool = True,
    use_reranker: bool = True,
    use_ragas: bool = False,
) -> dict[str, Any]:
    """Run evaluation over a dataset for a single retrieval/generation configuration."""
    per_item: list[dict[str, Any]] = []

    for item in dataset.items:
        result = generator.generate_answer(
            question=item.question,
            top_k=top_k,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
        )
        scores = compute_deterministic_metrics(
            item=item,
            answer=result["answer"],
            sources=result["sources"],
        )
        per_item.append({
            "id": item.id,
            "question": item.question,
            "answer": result["answer"],
            "model": result["model"],
            "source_count": len(result["sources"]),
            "scores": scores,
        })

    metric_names = (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "citation_accuracy",
    )
    summary = {
        m: round(sum(row["scores"][m] for row in per_item) / len(per_item), 4)
        for m in metric_names
    }

    ragas_status = "disabled"
    if use_ragas:
        try:
            import ragas  # noqa: F401
            ragas_status = "available_deterministic_supplemented"
        except Exception:
            ragas_status = "unavailable"

    return {
        "config_name": config_name,
        "parameters": {
            "top_k": top_k,
            "use_hybrid": use_hybrid,
            "use_reranker": use_reranker,
        },
        "dataset_version": dataset.version,
        "ragas_status": ragas_status,
        "summary": summary,
        "items": per_item,
    }


def compare_configurations(
    generator: AnswerGenerator,
    dataset: EvaluationDataset,
    configs: list[dict[str, Any]] | None = None,
    output_dir: str | Path = "data/evaluation/results",
) -> dict[str, Any]:
    """Evaluate and compare multiple RAG configurations and persist the report."""
    configs = configs or [
        {"config_name": "hybrid_rerank", "top_k": 3, "use_hybrid": True, "use_reranker": True},
        {"config_name": "hybrid_no_rerank", "top_k": 3, "use_hybrid": True, "use_reranker": False},
        {"config_name": "vector_only", "top_k": 3, "use_hybrid": False, "use_reranker": False},
    ]

    runs = [
        evaluate_configuration(
            generator,
            dataset,
            config_name=cfg["config_name"],
            top_k=cfg.get("top_k", 3),
            use_hybrid=cfg.get("use_hybrid", True),
            use_reranker=cfg.get("use_reranker", True),
            use_ragas=cfg.get("use_ragas", False),
        )
        for cfg in configs
    ]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset.version,
        "runs": runs,
    }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    report_file = out_path / "latest_report.json"
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_file)
    return report
