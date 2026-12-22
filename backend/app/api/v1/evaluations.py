"""Read-only access to stored evaluation report summaries."""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.config import PROJECT_ROOT
from app.schemas.evaluation_dashboard import EvaluationReportDetail, EvaluationRunsResponse
from app.services.evaluation_reports import (
    EvaluationReportError,
    EvaluationReportNotFoundError,
    get_evaluation_report,
    list_evaluation_reports,
)

router = APIRouter(prefix="/api/evaluations", tags=["evaluations"])


def get_evaluation_reports_directory() -> Path:
    return PROJECT_ROOT / "reports"


@router.get("", response_model=EvaluationRunsResponse)
def list_reports(
    reports_dir: Annotated[Path, Depends(get_evaluation_reports_directory)],
) -> EvaluationRunsResponse:
    try:
        return list_evaluation_reports(reports_dir=reports_dir)
    except EvaluationReportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Evaluation reports are currently unavailable.",
        ) from exc


@router.get("/{run_id}", response_model=EvaluationReportDetail)
def report_detail(
    run_id: str,
    reports_dir: Annotated[Path, Depends(get_evaluation_reports_directory)],
) -> EvaluationReportDetail:
    try:
        return get_evaluation_report(run_id, reports_dir=reports_dir)
    except EvaluationReportNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evaluation report was not found.",
        ) from exc
    except EvaluationReportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Evaluation report is malformed or unavailable.",
        ) from exc
