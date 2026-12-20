"""Repository for incrementally persisted SQLite investigation runs."""

import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import ValidationError

from app.db.sqlite import DatabaseError, SQLiteDatabase, get_database
from app.schemas.investigation import ErrorCategory, InvestigationRunRecord, StageLatencies


class InvestigationPersistenceError(RuntimeError):
    """Raised when an investigation run cannot be stored or retrieved."""


class DuplicateInvestigationRunError(InvestigationPersistenceError):
    """Raised when a run ID already exists and would cause a duplicate record."""


class InvestigationRunNotFoundError(InvestigationPersistenceError):
    """Raised when an update or lookup references an unknown run ID."""


_SENSITIVE_PATTERNS = (
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"), "Bearer [REDACTED]"),
    (re.compile(r"\b(?:gsk_[A-Za-z0-9_-]+|sk-[A-Za-z0-9_-]+)\b"), "[REDACTED]"),
    (
        re.compile(r"(?i)\b(api[_-]?key|authorization|token|secret|password)\b\s*[:=]\s*[^\s,;]+"),
        r"\1=[REDACTED]",
    ),
    (re.compile(r"(?i)(https?://)[^/@\s:]+:[^/@\s]+@"), r"\1[REDACTED]@"),
)


def sanitize_error_message(
    message: str | None,
    *,
    failed_stage: str | None = None,
    error_category: str | None = None,
) -> str | None:
    """Bound error text and remove common credential formats before storage."""

    if message is None:
        return None
    if failed_stage == "llm_generation" or (error_category or "").startswith("llm_"):
        return "LLM generation failed. Provider exception details were omitted."
    sanitized = " ".join(str(message).split())
    for pattern, replacement in _SENSITIVE_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized[:500]


class InvestigationRunRepository:
    """Create, update, and retrieve typed run records using SQLite transactions."""

    _IMMUTABLE_FIELDS = {"run_id", "created_at", "updated_at"}

    def __init__(self, database: SQLiteDatabase | None = None) -> None:
        self.database = database or get_database()
        self.database.initialize()

    @staticmethod
    def _serialize(record: InvestigationRunRecord) -> str:
        return json.dumps(
            record.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    @staticmethod
    def _deserialize(payload: str) -> InvestigationRunRecord:
        try:
            return InvestigationRunRecord.model_validate_json(payload)
        except (ValidationError, ValueError) as exc:
            raise InvestigationPersistenceError("Stored investigation record is invalid.") from exc

    def create_run(self, record: InvestigationRunRecord) -> InvestigationRunRecord:
        """Insert a new run atomically; duplicate run IDs are rejected."""

        if not isinstance(record, InvestigationRunRecord):
            raise TypeError("record must be an InvestigationRunRecord.")
        if record.error_message is not None:
            values = record.model_dump(mode="json")
            values["error_message"] = sanitize_error_message(
                record.error_message,
                failed_stage=record.failed_stage,
                error_category=record.error_category,
            )
            record = InvestigationRunRecord.model_validate(values)
        serialized = self._serialize(record)
        try:
            with self.database.transaction() as connection:
                connection.execute(
                    """
                    INSERT INTO investigation_runs (
                        run_id, created_at, updated_at, status, record_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        record.run_id,
                        record.created_at.isoformat(),
                        record.updated_at.isoformat(),
                        record.status,
                        serialized,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            if "investigation_runs.run_id" in str(exc) or "UNIQUE constraint failed" in str(exc):
                raise DuplicateInvestigationRunError(
                    "An investigation run with this ID already exists."
                ) from exc
            raise InvestigationPersistenceError("Could not create investigation run.") from exc
        except (sqlite3.Error, DatabaseError) as exc:
            raise InvestigationPersistenceError("Could not create investigation run.") from exc
        return record

    def update_run(self, run_id: str, **updates: Any) -> InvestigationRunRecord:
        """Apply validated partial field updates in one database transaction."""

        if not updates:
            raise ValueError("At least one run field update is required.")
        forbidden = self._IMMUTABLE_FIELDS.intersection(updates)
        if forbidden:
            field_names = ", ".join(sorted(forbidden))
            raise ValueError(f"Run identity fields cannot be updated: {field_names}.")

        try:
            with self.database.transaction() as connection:
                row = connection.execute(
                    "SELECT record_json FROM investigation_runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                if row is None:
                    raise InvestigationRunNotFoundError("Investigation run was not found.")

                current = self._deserialize(row["record_json"])
                merged = current.model_dump(mode="json")
                merged.update(updates)
                updated_at = max(
                    datetime.now(timezone.utc),
                    current.updated_at + timedelta(microseconds=1),
                )
                merged["updated_at"] = updated_at.isoformat()
                if "error_message" in updates:
                    merged["error_message"] = sanitize_error_message(
                        updates["error_message"],
                        failed_stage=updates.get("failed_stage", current.failed_stage),
                        error_category=updates.get("error_category", current.error_category),
                    )
                updated = InvestigationRunRecord.model_validate(merged)
                connection.execute(
                    """
                    UPDATE investigation_runs
                    SET updated_at = ?, status = ?, record_json = ?
                    WHERE run_id = ?
                    """,
                    (
                        updated.updated_at.isoformat(),
                        updated.status,
                        self._serialize(updated),
                        run_id,
                    ),
                )
        except InvestigationRunNotFoundError:
            raise
        except (sqlite3.Error, DatabaseError) as exc:
            raise InvestigationPersistenceError("Could not update investigation run.") from exc
        return updated

    def fail_run(
        self,
        run_id: str,
        *,
        failed_stage: str,
        error_category: ErrorCategory,
        error_message: str | None = None,
        latency: StageLatencies | None = None,
    ) -> InvestigationRunRecord:
        """Mark a run failed and persist only a sanitized application-level error."""

        updates: dict[str, Any] = {
            "status": "failed",
            "failed_stage": failed_stage,
            "error_category": error_category,
            "error_message": sanitize_error_message(
                error_message,
                failed_stage=failed_stage,
                error_category=error_category,
            ),
        }
        if latency is not None:
            updates["latency"] = latency.model_dump(mode="json")
        return self.update_run(run_id, **updates)

    def get_run(self, run_id: str) -> InvestigationRunRecord:
        """Retrieve one historical run by its unique ID."""

        try:
            with self.database.transaction() as connection:
                row = connection.execute(
                    "SELECT record_json FROM investigation_runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
        except (sqlite3.Error, DatabaseError) as exc:
            raise InvestigationPersistenceError("Could not retrieve investigation run.") from exc
        if row is None:
            raise InvestigationRunNotFoundError("Investigation run was not found.")
        return self._deserialize(row["record_json"])

    def list_runs(self, *, limit: int = 100, offset: int = 0) -> list[InvestigationRunRecord]:
        """List historical runs from newest to oldest."""

        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer.")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer.")
        try:
            with self.database.transaction() as connection:
                rows = connection.execute(
                    """
                    SELECT record_json FROM investigation_runs
                    ORDER BY created_at DESC, run_id DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()
        except (sqlite3.Error, DatabaseError) as exc:
            raise InvestigationPersistenceError("Could not list investigation runs.") from exc
        return [self._deserialize(row["record_json"]) for row in rows]

    def list_runs_for_incident(self, incident_id: str) -> list[InvestigationRunRecord]:
        """Return all runs associated with an incident in chronological order."""

        if not isinstance(incident_id, str) or not incident_id.strip():
            raise ValueError("incident_id must not be empty.")
        try:
            with self.database.transaction() as connection:
                rows = connection.execute(
                    """
                    SELECT record_json FROM investigation_runs
                    WHERE json_extract(record_json, '$.incident_id') = ?
                    ORDER BY created_at ASC, run_id ASC
                    """,
                    (incident_id,),
                ).fetchall()
        except (sqlite3.Error, DatabaseError) as exc:
            raise InvestigationPersistenceError(
                "Could not retrieve incident investigation history."
            ) from exc
        return [self._deserialize(row["record_json"]) for row in rows]

    def aggregate_metrics(self) -> dict[str, Any]:
        """Aggregate run outcomes and recorded total duration in SQLite."""

        try:
            with self.database.transaction() as connection:
                rows = connection.execute(
                    """
                    SELECT
                        CASE
                            WHEN json_extract(record_json, '$.workflow_metadata.workflow_status')
                                 IN ('in_progress', 'completed', 'failed', 'insufficient_evidence')
                            THEN json_extract(record_json, '$.workflow_metadata.workflow_status')
                            ELSE status
                        END AS execution_status,
                        COUNT(*) AS count
                    FROM investigation_runs
                    GROUP BY execution_status
                    """
                ).fetchall()
                duration_row = connection.execute(
                    """
                    SELECT AVG(CAST(
                        json_extract(record_json, '$.latency.total_pipeline_latency_ms')
                        AS REAL
                    )) AS average_duration_ms
                    FROM investigation_runs
                    WHERE json_type(
                        record_json, '$.latency.total_pipeline_latency_ms'
                    ) IN ('integer', 'real')
                    """
                ).fetchone()
        except (sqlite3.Error, DatabaseError) as exc:
            raise InvestigationPersistenceError(
                "Could not calculate investigation metrics."
            ) from exc
        return {
            "by_status": {str(row["execution_status"]): int(row["count"]) for row in rows},
            "total_count": sum(int(row["count"]) for row in rows),
            "average_duration_ms": (
                float(duration_row["average_duration_ms"])
                if duration_row and duration_row["average_duration_ms"] is not None
                else None
            ),
        }
