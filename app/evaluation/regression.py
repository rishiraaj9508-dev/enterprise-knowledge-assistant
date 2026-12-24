from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_THRESHOLDS: dict[str, float] = {
    "faithfulness": 0.40,
    "answer_relevancy": 0.40,
    "context_precision": 0.30,
    "context_recall": 0.70,
    "citation_accuracy": 0.70,
}


@dataclass(frozen=True)
class RegressionResult:
    passed: bool
    failures: list[str]
    thresholds: dict[str, float]
    observed: dict[str, float]


def check_regression_thresholds(
    summary: dict[str, float],
    thresholds: dict[str, float] | None = None,
) -> RegressionResult:
    """Validate evaluation summary metrics against minimum quality thresholds."""
    active_thresholds = thresholds or DEFAULT_THRESHOLDS
    failures: list[str] = []

    for metric, minimum in active_thresholds.items():
        actual = float(summary.get(metric, 0.0))
        if actual < minimum:
            failures.append(f"{metric}: {actual:.4f} < threshold {minimum:.4f}")

    return RegressionResult(
        passed=len(failures) == 0,
        failures=failures,
        thresholds=dict(active_thresholds),
        observed={k: float(v) for k, v in summary.items()},
    )


def evaluate_report_regression(
    report: dict[str, Any],
    *,
    target_config: str = "hybrid_rerank",
    thresholds: dict[str, float] | None = None,
) -> RegressionResult:
    runs = report.get("runs", [])
    selected = next((r for r in runs if r.get("config_name") == target_config), None)
    if selected is None and runs:
        selected = runs[0]
    if selected is None:
        return RegressionResult(
            passed=False,
            failures=["No evaluation runs found in report"],
            thresholds=thresholds or DEFAULT_THRESHOLDS,
            observed={},
        )
    return check_regression_thresholds(selected["summary"], thresholds=thresholds)
