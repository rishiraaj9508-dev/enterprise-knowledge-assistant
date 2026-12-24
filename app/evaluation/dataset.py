from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

DEFAULT_DATASET_PATH = Path("data/evaluation/dataset.json")


@dataclass(frozen=True)
class EvaluationItem:
    id: str
    question: str
    reference_answer: str
    relevant_contexts: list[str]
    expected_sources: list[str] = field(default_factory=list)
    required_keywords: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class EvaluationDataset:
    version: str
    items: list[EvaluationItem]


def load_evaluation_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> EvaluationDataset:
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found at {dataset_path}")

    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    version = str(raw.get("version", "1.0.0"))
    items = [
        EvaluationItem(
            id=str(item["id"]),
            question=str(item["question"]),
            reference_answer=str(item["reference_answer"]),
            relevant_contexts=[str(c) for c in item.get("relevant_contexts", [])],
            expected_sources=[str(s) for s in item.get("expected_sources", [])],
            required_keywords=[str(k) for k in item.get("required_keywords", [])],
        )
        for item in raw.get("items", [])
    ]
    if not items:
        raise ValueError("Evaluation dataset contains no items")
    return EvaluationDataset(version=version, items=items)
