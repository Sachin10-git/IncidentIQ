"""Incident submission, execution, and history endpoints."""

import asyncio
import json
import threading
from datetime import datetime, timezone
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse

from app.core.config import Settings, get_settings
from app.graph.workflow import build_investigation_workflow
from app.schemas.incident import (
    IncidentListResponse,
    IncidentSeverity,
    IncidentStatus,
    IncidentSubmissionRequest,
    IncidentSubmissionResponse,
    IncidentSummary,
)
from app.schemas.incident_history import IncidentHistoryResponse
from app.schemas.incident_investigation import IncidentInvestigationResponse
from app.services.incident_history import build_incident_history_response
from app.services.incident_investigation import (
    ProgressStreamDisconnected,
    execute_incident_investigation,
)
from app.services.incidents import (
    IncidentAlreadyInvestigatingError,
    IncidentNotFoundError,
    IncidentPersistenceError,
    IncidentRepository,
)
from app.services.investigation_runs import (
    InvestigationPersistenceError,
    InvestigationRunRepository,
)

router = APIRouter(prefix="/api/incidents", tags=["incidents"])
_ACTIVE_EXECUTIONS: set[str] = set()
_ACTIVE_EXECUTIONS_LOCK = threading.Lock()


def _reserve_execution(incident_id: str) -> bool:
    """Prevent concurrent API requests in this worker from running one incident twice."""

    with _ACTIVE_EXECUTIONS_LOCK:
        if incident_id in _ACTIVE_EXECUTIONS:
            return False
        _ACTIVE_EXECUTIONS.add(incident_id)
        return True


def _release_execution(incident_id: str) -> None:
    with _ACTIVE_EXECUTIONS_LOCK:
        _ACTIVE_EXECUTIONS.discard(incident_id)


def _sse_message(event: dict[str, Any]) -> str:
    return f"event: {event['event_type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


def get_incident_repository() -> IncidentRepository:
    """Provide the incident repository backed by the configured SQLite database."""

    return IncidentRepository()


def get_investigation_run_repository() -> InvestigationRunRepository:
    """Provide the existing investigation-run persistence repository."""

    return InvestigationRunRepository()


def get_investigation_workflow() -> Any:
    """Build the existing Phase 4 compiled workflow for API execution."""

    return build_investigation_workflow(settings=get_settings())


@router.post(
    "",
    response_model=IncidentSubmissionResponse,
    status_code=status.HTTP_201_CREATED,
)
def submit_incident(
    submission: IncidentSubmissionRequest,
    repository: Annotated[IncidentRepository, Depends(get_incident_repository)],
) -> IncidentSubmissionResponse:
    """Validate and persist an incident submitted by an API client."""

    try:
        return repository.create(submission)
    except IncidentPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not persist submitted incident.",
        ) from exc


@router.get("", response_model=IncidentListResponse)
def list_incidents(
    repository: Annotated[IncidentRepository, Depends(get_incident_repository)],
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    status_filter: Annotated[IncidentStatus | None, Query(alias="status")] = None,
    severity: IncidentSeverity | None = None,
    service: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
) -> IncidentListResponse:
    """List persisted incident summaries with exact pagination and filters."""

    service_filter = service.strip() if service is not None else None
    if service is not None and not service_filter:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="service must not be blank.",
        )
    try:
        incidents, total_count = repository.list_incidents(
            page=page,
            page_size=page_size,
            status=status_filter,
            severity=severity,
            service=service_filter,
        )
    except IncidentPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not list incidents.",
        ) from exc

    return IncidentListResponse(
        items=[
            IncidentSummary(
                incident_id=incident.incident_id,
                title=incident.title,
                affected_service=incident.affected_service,
                environment=incident.environment,
                severity=incident.severity,
                status=incident.status,
                created_at=incident.created_at,
            )
            for incident in incidents
        ],
        page=page,
        page_size=page_size,
        total_count=total_count,
        total_pages=(total_count + page_size - 1) // page_size,
    )


@router.post(
    "/{incident_id}/investigate",
    response_model=IncidentInvestigationResponse,
)
def investigate_incident(
    incident_id: str,
    incident_repository: Annotated[IncidentRepository, Depends(get_incident_repository)],
    run_repository: Annotated[
        InvestigationRunRepository, Depends(get_investigation_run_repository)
    ],
    graph: Annotated[Any, Depends(get_investigation_workflow)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> IncidentInvestigationResponse:
    """Execute the Phase 4 workflow for an existing submitted incident."""

    try:
        incident = incident_repository.get(incident_id)
    except IncidentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Incident was not found.",
        ) from exc
    except IncidentPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not load incident.",
        ) from exc

    if incident.status == "investigating" or not _reserve_execution(incident_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An investigation is already in progress for this incident.",
        )
    try:
        return execute_incident_investigation(
            incident,
            graph=graph,
            incident_repository=incident_repository,
            run_repository=run_repository,
            settings=settings,
        )
    except IncidentAlreadyInvestigatingError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An investigation is already in progress for this incident.",
        ) from exc
    except Exception as exc:
        # Keep SDK details and stack traces out of client responses.
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not execute or persist the investigation.",
        ) from exc
    finally:
        _release_execution(incident_id)


@router.get("/{incident_id}/events")
def stream_incident_investigation_events(
    incident_id: str,
    incident_repository: Annotated[IncidentRepository, Depends(get_incident_repository)],
    run_repository: Annotated[
        InvestigationRunRepository, Depends(get_investigation_run_repository)
    ],
    graph: Annotated[Any, Depends(get_investigation_workflow)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> StreamingResponse:
    """Start one investigation and stream actual graph-node progress as SSE."""

    try:
        incident = incident_repository.get(incident_id)
    except IncidentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Incident was not found.",
        ) from exc
    except IncidentPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not load incident.",
        ) from exc

    if incident.status == "investigating" or not _reserve_execution(incident_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An investigation is already in progress for this incident.",
        )

    async def event_stream():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        disconnected = threading.Event()

        def emit(event: dict[str, Any]) -> None:
            if disconnected.is_set():
                raise ProgressStreamDisconnected("Progress stream client disconnected.")
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def execute() -> None:
            try:
                execute_incident_investigation(
                    incident,
                    graph=graph,
                    incident_repository=incident_repository,
                    run_repository=run_repository,
                    settings=settings,
                    progress_callback=emit,
                )
            except Exception:
                if not disconnected.is_set():
                    loop.call_soon_threadsafe(
                        queue.put_nowait,
                        {
                            "incident_id": incident_id,
                            "run_id": None,
                            "event_type": "investigation_failed",
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "progress": {
                                "status": "failed",
                                "message": "Investigation could not be completed.",
                            },
                        },
                    )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        worker = asyncio.create_task(asyncio.to_thread(execute))
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield _sse_message(event)
        finally:
            disconnected.set()
            # Wait for the current graph step to stop before releasing resources.
            await asyncio.gather(worker, return_exceptions=True)
            _release_execution(incident_id)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/{incident_id}", response_model=IncidentHistoryResponse)
def get_incident_history(
    incident_id: str,
    incident_repository: Annotated[IncidentRepository, Depends(get_incident_repository)],
    run_repository: Annotated[
        InvestigationRunRepository, Depends(get_investigation_run_repository)
    ],
) -> IncidentHistoryResponse:
    """Return incident details and associated executions, oldest first."""

    try:
        incident = incident_repository.get(incident_id)
    except IncidentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Incident was not found.",
        ) from exc
    except IncidentPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not load incident.",
        ) from exc
    try:
        runs = run_repository.list_runs_for_incident(incident_id)
    except InvestigationPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not load investigation history.",
        ) from exc
    return build_incident_history_response(incident, runs)
