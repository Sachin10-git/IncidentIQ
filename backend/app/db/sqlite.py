"""Small SQLite connection and schema initialization layer."""

import sqlite3
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Iterator
from urllib.parse import unquote

from app.core.config import PROJECT_ROOT, get_settings


class DatabaseConfigurationError(ValueError):
    """Raised when database configuration is not a supported SQLite URL."""


class DatabaseError(RuntimeError):
    """Raised when SQLite connection or schema operations fail."""


def sqlite_path_from_url(database_url: str) -> Path:
    """Resolve a SQLite URL to a local filesystem path."""

    prefix = "sqlite:///"
    if not isinstance(database_url, str) or not database_url.startswith(prefix):
        raise DatabaseConfigurationError("DATABASE_URL must use the sqlite:/// scheme.")

    raw_path = unquote(database_url[len(prefix) :])
    if not raw_path or raw_path == ":memory:":
        raise DatabaseConfigurationError("DATABASE_URL must name a SQLite database file.")

    path = Path(raw_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


class SQLiteDatabase:
    """SQLite connection manager using explicit transaction contexts."""

    def __init__(self, database_url: str) -> None:
        self.path = sqlite_path_from_url(database_url)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Open one connection and commit or roll back its transaction."""

        try:
            connection = sqlite3.connect(self.path, timeout=5.0)
        except sqlite3.Error as exc:
            raise DatabaseError("Could not open the configured SQLite database.") from exc

        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create the investigation table and history index idempotently."""

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.transaction() as connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS investigation_runs (
                        run_id TEXT PRIMARY KEY NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        status TEXT NOT NULL CHECK (
                            status IN ('in_progress', 'completed', 'failed')
                        ),
                        record_json TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS ix_investigation_runs_created_at
                    ON investigation_runs(created_at DESC, run_id)
                    """
                )
        except DatabaseError:
            raise
        except OSError as exc:
            raise DatabaseError("Could not create the configured SQLite database path.") from exc
        except sqlite3.Error as exc:
            raise DatabaseError("Could not initialize the SQLite schema.") from exc


@lru_cache
def get_database() -> SQLiteDatabase:
    """Return the cached SQLite database configured for the application."""

    return SQLiteDatabase(get_settings().DATABASE_URL)
