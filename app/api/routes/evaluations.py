from pathlib import Path
import json

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/evaluations", tags=["Evaluations"])

LATEST_REPORT_PATH = Path("data/evaluation/results/latest_report.json")


@router.get("/latest")
def get_latest_evaluation_report():
    if not LATEST_REPORT_PATH.is_file():
        raise HTTPException(status_code=404, detail="No evaluation report has been generated yet")
    return json.loads(LATEST_REPORT_PATH.read_text(encoding="utf-8"))
