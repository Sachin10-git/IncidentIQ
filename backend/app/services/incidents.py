"""SQLite repository for submitted incidents."""

import json
import sqlite3
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from app.db.sqlite import DatabaseError, SQLiteDatabase, get_database
from app.schemas.incident import (
    IncidentSeverity,
    IncidentStatus,
    IncidentSubmissionRequest,
    IncidentSubmissionResponse,
)


class IncidentPersistenceError(RuntimeError):
    """Raised when an incident cannot be stored or retrieved."""


class IncidentNotFoundError(IncidentPersistenceError):
    """Raised when a requested incident ID is not present."""


class IncidentAlreadyInvestigatingError(IncidentPersistenceError):
    """Raised when an investigation already owns the incident."""


class IncidentRepository:
    """Persist incident submissions using the shared SQLite infrastructure."""

    def __init__(self, database: SQLiteDatabase | None = None) -> None:
        self.database = database or get_database()
        self.database.initialize()

    def create(self, submission: IncidentSubmissionRequest) -> IncidentSubmissionResponse:
        """Create and persist a newly submitted incident."""

        if not isinstance(submission, IncidentSubmissionRequest):
            raise TypeError("submission must be an IncidentSubmissionRequest.")
        record = IncidentSubmissionResponse(
            incident_id=str(uuid4()),
            **submission.model_dump(),
        )
        serialized = json.dumps(
            record.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        try:
            with self.database.transaction() as connection:
                connection.execute(
                    """
                    INSERT INTO incidents (incident_id, created_at, status, record_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        record.incident_id,
                        record.created_at.isoformat(),
                        record.status,
                        serialized,
                    ),
                )
        except (sqlite3.Error, DatabaseError) as exc:
            raise IncidentPersistenceError("Could not persist submitted incident.") from exc
        return record

    def get(self, incident_id: str) -> IncidentSubmissionResponse:
        """Retrieve one persisted incident by its ID."""

        try:
            with self.database.transaction() as connection:
                row = connection.execute(
                    "SELECT record_json FROM incidents WHERE incident_id = ?",
                    (incident_id,),
                ).fetchone()
        except (sqlite3.Error, DatabaseError) as exc:
            raise IncidentPersistenceError("Could not retrieve submitted incident.") from exc
        if row is None:
            raise IncidentNotFoundError("Submitted incident was not found.")
        try:
            return IncidentSubmissionResponse.model_validate_json(row["record_json"])
        except (ValidationError, ValueError) as exc:
            raise IncidentPersistenceError("Stored incident record is invalid.") from exc

    def list_incidents(
        self,
        *,
        page: int = 1,
        page_size: int = 20,
        status: IncidentStatus | None = None,
        severity: IncidentSeverity | None = None,
        service: str | None = None,
    ) -> tuple[list[IncidentSubmissionResponse], int]:
        """Return a page of incidents and its exact filtered count."""

        if page < 1 or not 1 <= page_size <= 100:
            raise ValueError("page must be positive and page_size must be between 1 and 100.")

        conditions: list[str] = []
        parameters: list[str] = []
        if status is not None:
            conditions.append("status = ?")
            parameters.append(status)
        if severity is not None:
            conditions.append("json_extract(record_json, '$.severity') = ?")
            parameters.append(severity)
        if service is not None:
            conditions.append("json_extract(record_json, '$.affected_service') = ?")
            parameters.append(service)
        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        try:
            with self.database.transaction() as connection:
                total_count = int(
                    connection.execute(
                        f"SELECT COUNT(*) AS count FROM incidents {where_clause}",
                        parameters,
                    ).fetchone()["count"]
                )
                rows = connection.execute(
                    f"""
                    SELECT record_json FROM incidents
                    {where_clause}
                    ORDER BY created_at DESC, incident_id ASC
                    LIMIT ? OFFSET ?
                    """,
                    [*parameters, page_size, (page - 1) * page_size],
                ).fetchall()
                incidents = [
                    IncidentSubmissionResponse.model_validate_json(row["record_json"])
                    for row in rows
                ]
        except (sqlite3.Error, DatabaseError, ValidationError, ValueError) as exc:
            raise IncidentPersistenceError("Could not list submitted incidents.") from exc
        return incidents, total_count

    def update_status(
        self,
        incident_id: str,
        status: IncidentStatus,
    ) -> IncidentSubmissionResponse:
        """Update the persisted incident status and its serialized record atomically."""

        try:
            with self.database.transaction() as connection:
                row = connection.execute(
                    "SELECT record_json FROM incidents WHERE incident_id = ?",
                    (incident_id,),
                ).fetchone()
                if row is None:
                    raise IncidentNotFoundError("Submitted incident was not found.")
                current = IncidentSubmissionResponse.model_validate_json(row["record_json"])
                values = current.model_dump(mode="json")
                values["status"] = status
                updated = IncidentSubmissionResponse.model_validate(values)
                connection.execute(
                    """
                    UPDATE incidents SET status = ?, record_json = ?
                    WHERE incident_id = ?
                    """,
                    (
                        updated.status,
                        json.dumps(
                            updated.model_dump(mode="json"),
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                        incident_id,
                    ),
                )
        except IncidentNotFoundError:
            raise
        except (sqlite3.Error, DatabaseError, ValidationError) as exc:
            raise IncidentPersistenceError("Could not update submitted incident status.") from exc
        return updated

    def begin_investigation(self, incident_id: str) -> IncidentSubmissionResponse:
        """Atomically claim an incident so concurrent workers cannot start duplicates."""

        try:
            with self.database.transaction() as connection:
                row = connection.execute(
                    "SELECT status, record_json FROM incidents WHERE incident_id = ?",
                    (incident_id,),
                ).fetchone()
                if row is None:
                    raise IncidentNotFoundError("Submitted incident was not found.")
                if row["status"] == "investigating":
                    raise IncidentAlreadyInvestigatingError(
                        "An investigation is already in progress for this incident."
                    )
                current = IncidentSubmissionResponse.model_validate_json(row["record_json"])
                values = current.model_dump(mode="json")
                values["status"] = "investigating"
                updated = IncidentSubmissionResponse.model_validate(values)
                cursor = connection.execute(
                    """
                    UPDATE incidents SET status = ?, record_json = ?
                    WHERE incident_id = ? AND status != 'investigating'
                    """,
                    (
                        updated.status,
                        json.dumps(
                            updated.model_dump(mode="json"),
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                        incident_id,
                    ),
                )
                if cursor.rowcount != 1:
                    raise IncidentAlreadyInvestigatingError(
                        "An investigation is already in progress for this incident."
                    )
        except (IncidentNotFoundError, IncidentAlreadyInvestigatingError):
            raise
        except (sqlite3.Error, DatabaseError, ValidationError) as exc:
            raise IncidentPersistenceError("Could not start incident investigation.") from exc
        return updated

    def aggregate_metrics(self) -> dict[str, Any]:
        """Return persisted counts grouped by status, severity, and affected service."""

        try:
            with self.database.transaction() as connection:
                status_rows = connection.execute(
                    "SELECT status, COUNT(*) AS count FROM incidents GROUP BY status"
                ).fetchall()
                severity_rows = connection.execute(
                    """
                    SELECT json_extract(record_json, '$.severity') AS severity,
                           COUNT(*) AS count
                    FROM incidents
                    GROUP BY severity
                    """
                ).fetchall()
                service_rows = connection.execute(
                    """
                    SELECT json_extract(record_json, '$.affected_service') AS service,
                           COUNT(*) AS count
                    FROM incidents
                    GROUP BY service
                    ORDER BY count DESC, service IS NULL, service COLLATE NOCASE ASC
                    """
                ).fetchall()
        except (sqlite3.Error, DatabaseError) as exc:
            raise IncidentPersistenceError("Could not calculate incident metrics.") from exc
        return {
            "by_status": {str(row["status"]): int(row["count"]) for row in status_rows},
            "by_severity": {
                str(row["severity"]): int(row["count"])
                for row in severity_rows
                if row["severity"] is not None
            },
            "by_service": [
                {"service": row["service"], "count": int(row["count"])}
                for row in service_rows
            ],
        }
