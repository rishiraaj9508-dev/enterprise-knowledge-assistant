from __future__ import annotations

import json
import sys

from app.api.dependencies import get_answer_generator
from app.evaluation.dataset import load_evaluation_dataset
from app.evaluation.evaluator import compare_configurations
from app.evaluation.regression import evaluate_report_regression


def main() -> int:
    dataset = load_evaluation_dataset()
    generator = get_answer_generator()
    report = compare_configurations(generator, dataset)
    reg = evaluate_report_regression(report)

    print(json.dumps({
        "dataset_version": report["dataset_version"],
        "report_path": report.get("report_path"),
        "summaries": {r["config_name"]: r["summary"] for r in report["runs"]},
        "regression_passed": reg.passed,
        "failures": reg.failures,
    }, indent=2))

    return 0 if reg.passed else 1


if __name__ == "__main__":
    sys.exit(main())
