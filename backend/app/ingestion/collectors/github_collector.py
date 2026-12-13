"""GitHub Issues collector for reported engineering evidence."""

import hashlib
import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

GITHUB_API_ROOT = "https://api.github.com"
GITHUB_HOST = "api.github.com"
GITHUB_WEB_HOST = "github.com"
TARGET_REPOSITORIES = (
    "kubernetes/kubernetes",
    "prometheus/prometheus",
    "grafana/grafana",
)
RAW_GITHUB_ISSUES_DIR = Path(__file__).resolve().parents[4] / "data" / "raw" / "github_issues"
MANIFEST_FILENAME = "_manifest.jsonl"
FAILURE_FILENAME = "_failures.jsonl"
RELEVANT_KEYWORDS = (
    "outage",
    "incident",
    "failure",
    "unavailable",
    "down",
    "latency",
    "timeout",
    "crash",
    "degradation",
    "data loss",
    "regression",
    "memory leak",
    "monitor",
    "alert",
    "observability",
)
RELEVANT_LABELS = (
    "bug",
    "incident",
    "outage",
    "availability",
    "reliability",
    "performance",
    "operations",
)
REPOSITORY_PATTERN = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", re.ASCII)
_manifest_lock = Lock()


class GitHubCollectionError(RuntimeError):
    """Raised when GitHub collection cannot continue safely."""


@dataclass(frozen=True, slots=True)
class GitHubIssueCollectionResult:
    """Structured outcome for one GitHub issue."""

    repository: str
    issue_number: int | None
    status: Literal[
        "collected",
        "already_exists",
        "skipped_pull_request",
        "skipped_irrelevant",
        "invalid",
        "failed",
        "unavailable",
    ]
    source_url: str | None = None
    api_url: str | None = None
    file_path: Path | None = None
    checksum: str | None = None
    http_status: int | None = None
    retry_count: int = 0


def _utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()


def _is_finite_number(
    value: object,
    name: str,
    *,
    allow_zero: bool = True,
) -> float:
    """Validate a finite numeric setting."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")

    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise ValueError(f"{name} must be finite.")
    if numeric_value < 0:
        raise ValueError(f"{name} must not be negative.")
    if not allow_zero and numeric_value == 0:
        raise ValueError(f"{name} must be greater than zero.")
    return numeric_value


def _validate_http_timeout(
    timeout: httpx.Timeout | float | int,
) -> httpx.Timeout:
    """Validate and normalize an HTTP timeout."""

    if isinstance(timeout, httpx.Timeout):
        for name in ("connect", "read", "write", "pool"):
            value = getattr(timeout, name)
            if value is None:
                raise ValueError(f"timeout.{name} must be configured.")
            _is_finite_number(value, f"timeout.{name}", allow_zero=False)
        return timeout

    numeric_timeout = _is_finite_number(timeout, "timeout", allow_zero=False)
    return httpx.Timeout(numeric_timeout)


def _validate_repository(repository: str) -> str:
    """Validate an owner/repository identifier."""

    if not isinstance(repository, str):
        raise ValueError("repository must be a string.")
    repository = repository.strip()
    if REPOSITORY_PATTERN.fullmatch(repository) is None:
        raise ValueError("repository must use the owner/repository format.")
    return repository


def _github_headers(token: str | None) -> dict[str, str]:
    """Create GitHub REST API headers without exposing credentials."""

    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "IncidentIQ",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _validate_api_url(url: str) -> None:
    """Reject unexpected API hosts and URL credentials."""

    try:
        parts = urlsplit(url)
        hostname = parts.hostname
        port = parts.port
    except (UnicodeDecodeError, ValueError) as exc:
        raise GitHubCollectionError(f"Invalid GitHub API URL: {url}") from exc

    if parts.scheme != "https":
        raise GitHubCollectionError("GitHub API URL must use HTTPS.")
    if hostname != GITHUB_HOST:
        raise GitHubCollectionError("GitHub API URL has an unexpected host.")
    if parts.username is not None or parts.password is not None:
        raise GitHubCollectionError("GitHub API URL must not contain credentials.")
    if port not in (None, 443):
        raise GitHubCollectionError("GitHub API URL uses an unexpected port.")


def _parse_retry_delay(response: httpx.Response, maximum: float) -> float:
    """Calculate a bounded delay from GitHub rate-limit headers."""

    retry_after = response.headers.get("Retry-After")
    if retry_after:
        try:
            return min(max(float(retry_after), 0.0), maximum)
        except ValueError:
            pass

    reset = response.headers.get("X-RateLimit-Reset")
    if reset:
        try:
            reset_time = float(reset)
            return min(max(reset_time - time.time(), 0.0), maximum)
        except ValueError:
            pass

    return 0.0


def _is_rate_limited(response: httpx.Response) -> bool:
    """Identify GitHub primary or secondary rate-limit responses."""

    if response.status_code == 429:
        return True
    if response.status_code == 403:
        remaining = response.headers.get("X-RateLimit-Remaining")
        if remaining is not None:
            try:
                if int(remaining) == 0:
                    return True
            except ValueError:
                pass
        if response.headers.get("Retry-After") is not None:
            return True
    return False


def _next_page_url(response: httpx.Response) -> str | None:
    """Extract a validated next-page URL from the GitHub Link header."""

    link_header = response.headers.get("Link")
    if not link_header:
        return None

    for section in link_header.split(","):
        parts = section.split(";")
        if len(parts) < 2:
            continue
        if any(part.strip() == 'rel="next"' for part in parts[1:]):
            target = parts[0].strip()
            if target.startswith("<") and target.endswith(">"):
                next_url = target[1:-1]
                try:
                    _validate_api_url(next_url)
                except GitHubCollectionError:
                    return None
                return next_url
    return None


def is_potentially_incident_relevant(
    title: str,
    body: str,
    labels: list[str],
) -> bool:
    """Apply transparent keyword and label relevance filtering."""

    searchable = " ".join([title, body, *labels]).lower()
    return any(keyword in searchable for keyword in RELEVANT_KEYWORDS) or any(
        label.lower() in RELEVANT_LABELS for label in labels
    )


def _validate_issue_payload(
    payload: object,
    repository: str,
) -> dict[str, object]:
    """Validate and normalize a GitHub issue API payload."""

    if not isinstance(payload, dict):
        raise ValueError("Issue payload must be a JSON object.")

    required_string_fields = (
        "title",
        "state",
        "html_url",
        "url",
        "created_at",
        "updated_at",
    )
    for field in required_string_fields:
        if not isinstance(payload.get(field), str) or not payload[field]:
            raise ValueError(f"Missing or malformed field: {field}")

    issue_number = payload.get("number")
    if not isinstance(issue_number, int) or isinstance(issue_number, bool) or issue_number <= 0:
        raise ValueError("Missing or malformed field: number")

    for field in ("html_url", "url"):
        try:
            url_parts = urlsplit(payload[field])
            hostname = url_parts.hostname
            port = url_parts.port
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"Malformed field: {field}") from exc
        if url_parts.scheme != "https" or port not in (None, 443):
            raise ValueError(f"Malformed field: {field}")
        expected_host = GITHUB_WEB_HOST if field == "html_url" else GITHUB_HOST
        if hostname != expected_host:
            raise ValueError(f"Malformed field: {field}")

        if field == "html_url":
            expected_path = f"/{repository}/issues/{issue_number}"
        else:
            expected_path = f"/repos/{repository}/issues/{issue_number}"
        if url_parts.path != expected_path:
            raise ValueError(f"Malformed field: {field}")

    if "pull_request" in payload:
        raise ValueError("Pull request payload is not an issue.")

    body = payload.get("body")
    if body is not None and not isinstance(body, str):
        raise ValueError("Malformed field: body")

    labels_payload = payload.get("labels")
    if not isinstance(labels_payload, list):
        raise ValueError("Missing or malformed field: labels")

    labels: list[str] = []
    for label in labels_payload:
        if isinstance(label, dict):
            label_name = label.get("name")
        elif isinstance(label, str):
            label_name = label
        else:
            raise ValueError("Malformed label entry.")
        if not isinstance(label_name, str):
            raise ValueError("Malformed label name.")
        labels.append(label_name)

    title = payload["title"]
    issue_body = body or ""
    return {
        "repository": repository,
        "issue_number": issue_number,
        "title": title,
        "body": body,
        "labels": labels,
        "labels_original": labels_payload,
        "state": payload["state"],
        "created_at": payload["created_at"],
        "updated_at": payload["updated_at"],
        "source_url": payload["html_url"],
        "api_url": payload["url"],
        "_searchable_title": title,
        "_searchable_body": issue_body,
    }


def _issue_filename(repository: str, issue_number: int) -> str:
    """Create a predictable repository-and-issue raw filename."""

    repository_name = repository.replace("/", "_")
    return f"{repository_name}-{issue_number}.json"


def _sha256_bytes(raw_bytes: bytes) -> str:
    """Calculate SHA-256 for exact raw JSON bytes."""

    return hashlib.sha256(raw_bytes).hexdigest()


def _validate_existing_github_issue(
    destination: Path,
    repository: str,
    issue_number: int,
    normalized: dict[str, object],
) -> bool:
    """Verify that an existing raw file is a valid matching GitHub issue record."""

    if destination.is_symlink() or not destination.is_file():
        return False

    try:
        with destination.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False

    if not isinstance(record, dict):
        return False
    source = record.get("source")
    issue = record.get("issue")
    if not isinstance(source, dict) or not isinstance(issue, dict):
        return False
    if source.get("repository") != repository:
        return False
    if source.get("record_type") != "reported_issue":
        return False
    if source.get("confirmed_incident") is not False:
        return False
    if issue.get("number") != issue_number:
        return False
    if issue.get("title") is None or not isinstance(issue.get("title"), str):
        return False
    if issue.get("body") is not None and not isinstance(issue.get("body"), str):
        return False
    if source.get("source_url") != normalized["source_url"]:
        return False
    if source.get("api_url") != normalized["api_url"]:
        return False

    return True


def _atomic_write_new_file(destination: Path, raw_bytes: bytes) -> None:
    """Atomically create a destination without overwriting existing data."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(file_descriptor, "wb") as temporary_file:
            temporary_file.write(raw_bytes)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        try:
            os.link(temporary_path, destination)
        except FileExistsError as exc:
            raise FileExistsError(f"Destination was created concurrently: {destination}") from exc
    finally:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass


def _append_collection_log(
    raw_dir: Path,
    result: GitHubIssueCollectionResult,
    run_id: str | None = None,
) -> None:
    """Append manifest and failure entries with a process-local lock."""

    entry = {
        "repository": result.repository,
        "issue_number": result.issue_number,
        "source_url": result.source_url,
        "api_url": result.api_url,
        "local_path": str(result.file_path) if result.file_path is not None else None,
        "checksum": result.checksum,
        "status": result.status,
        "http_status": result.http_status,
        "timestamp": _utc_timestamp(),
        "retry_count": result.retry_count,
        "run_id": run_id,
    }
    line = json.dumps(entry, sort_keys=True) + "\n"

    with _manifest_lock:
        raw_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = raw_dir / MANIFEST_FILENAME
        with manifest_path.open("a", encoding="utf-8") as manifest_file:
            manifest_file.write(line)
            manifest_file.flush()
            os.fsync(manifest_file.fileno())

        if result.status in {"invalid", "failed", "unavailable"}:
            failure_path = raw_dir / FAILURE_FILENAME
            with failure_path.open("a", encoding="utf-8") as failure_file:
                failure_file.write(line)
                failure_file.flush()
                os.fsync(failure_file.fileno())


def _bounded_retry_delay(retry_count: int, base_seconds: float) -> float:
    """Calculate bounded exponential backoff before a retry."""

    return base_seconds * (2**retry_count)


def _request_page(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    timeout: httpx.Timeout,
    max_retries: int,
    backoff_base_seconds: float,
    retry_after_max_seconds: float,
) -> tuple[httpx.Response | None, int]:
    """Request one GitHub API page with bounded retries."""

    retry_count = 0
    while True:
        try:
            response = client.get(
                url,
                headers=headers,
                timeout=timeout,
                follow_redirects=False,
            )
        except httpx.HTTPError:
            if retry_count < max_retries:
                retry_count += 1
                time.sleep(_bounded_retry_delay(retry_count - 1, backoff_base_seconds))
                continue
            return None, retry_count

        if _is_rate_limited(response):
            if retry_count < max_retries:
                retry_count += 1
                delay = _parse_retry_delay(
                    response,
                    retry_after_max_seconds,
                )
                if delay <= 0:
                    delay = _bounded_retry_delay(
                        retry_count - 1,
                        backoff_base_seconds,
                    )
                time.sleep(delay)
                continue
            return response, retry_count

        if response.status_code in {408, 500, 502, 503, 504}:
            if retry_count < max_retries:
                retry_count += 1
                time.sleep(_bounded_retry_delay(retry_count - 1, backoff_base_seconds))
                continue
            return response, retry_count

        return response, retry_count


def collect_github_issues(
    repository: str,
    limit: int = 100,
    *,
    client: httpx.Client | None = None,
    token: str | None = None,
    raw_dir: Path | None = None,
    run_id: str | None = None,
    timeout: httpx.Timeout | float | int = 30.0,
    max_retries: int = 3,
    backoff_base_seconds: float = 0.5,
    retry_after_max_seconds: float = 300.0,
) -> list[GitHubIssueCollectionResult]:
    """Collect potentially incident-relevant open and closed GitHub issues."""

    try:
        repository = _validate_repository(repository)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer.")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int):
            raise ValueError("max_retries must be an integer.")
        if max_retries < 0 or max_retries > 10:
            raise ValueError("max_retries must be between 0 and 10.")
        validated_backoff = _is_finite_number(
            backoff_base_seconds,
            "backoff_base_seconds",
        )
        validated_retry_max = _is_finite_number(
            retry_after_max_seconds,
            "retry_after_max_seconds",
        )
        http_timeout = _validate_http_timeout(timeout)
    except (TypeError, ValueError, OverflowError):
        return [
            GitHubIssueCollectionResult(
                repository=repository,
                issue_number=None,
                status="invalid",
            )
        ]

    if token is None:
        token = os.getenv("GITHUB_TOKEN")
    if run_id is None:
        run_id = uuid4().hex

    destination_dir = raw_dir if raw_dir is not None else RAW_GITHUB_ISSUES_DIR
    destination_dir.mkdir(parents=True, exist_ok=True)
    headers = _github_headers(token)
    page_url = f"{GITHUB_API_ROOT}/repos/{repository}/issues?state=all&per_page=100&page=1"
    collected = 0
    results: list[GitHubIssueCollectionResult] = []

    def process_response(
        response: httpx.Response,
        retry_count: int,
    ) -> tuple[int, str | None]:
        nonlocal collected

        if response.status_code in {404, 410}:
            result = GitHubIssueCollectionResult(
                repository=repository,
                issue_number=None,
                status="unavailable",
                http_status=response.status_code,
                retry_count=retry_count,
            )
            _append_collection_log(destination_dir, result, run_id)
            results.append(result)
            return collected, "stop"

        if not 200 <= response.status_code < 300:
            result = GitHubIssueCollectionResult(
                repository=repository,
                issue_number=None,
                status="failed",
                http_status=response.status_code,
                retry_count=retry_count,
            )
            _append_collection_log(destination_dir, result, run_id)
            results.append(result)
            return collected, "stop"

        try:
            payload = response.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            result = GitHubIssueCollectionResult(
                repository=repository,
                issue_number=None,
                status="invalid",
                http_status=response.status_code,
                retry_count=retry_count,
            )
            _append_collection_log(destination_dir, result, run_id)
            results.append(result)
            return collected, "stop"

        if not isinstance(payload, list):
            result = GitHubIssueCollectionResult(
                repository=repository,
                issue_number=None,
                status="invalid",
                http_status=response.status_code,
                retry_count=retry_count,
            )
            _append_collection_log(destination_dir, result, run_id)
            results.append(result)
            return collected, "stop"

        for issue in payload:
            if isinstance(issue, dict) and "pull_request" in issue:
                issue_number = issue.get("number") if isinstance(issue.get("number"), int) else None
                result = GitHubIssueCollectionResult(
                    repository=repository,
                    issue_number=issue_number,
                    status="skipped_pull_request",
                    http_status=response.status_code,
                    retry_count=retry_count,
                )
                _append_collection_log(destination_dir, result, run_id)
                results.append(result)
                continue

            try:
                normalized = _validate_issue_payload(issue, repository)
            except (TypeError, ValueError):
                issue_number = (
                    issue.get("number")
                    if isinstance(issue, dict) and isinstance(issue.get("number"), int)
                    else None
                )
                result = GitHubIssueCollectionResult(
                    repository=repository,
                    issue_number=issue_number,
                    status="invalid",
                    http_status=response.status_code,
                    retry_count=retry_count,
                )
                _append_collection_log(destination_dir, result, run_id)
                results.append(result)
                continue

            if not is_potentially_incident_relevant(
                normalized["_searchable_title"],
                normalized["_searchable_body"],
                normalized["labels"],
            ):
                result = GitHubIssueCollectionResult(
                    repository=repository,
                    issue_number=normalized["issue_number"],
                    status="skipped_irrelevant",
                    source_url=normalized["source_url"],
                    api_url=normalized["api_url"],
                    http_status=response.status_code,
                    retry_count=retry_count,
                )
                _append_collection_log(destination_dir, result, run_id)
                results.append(result)
                continue

            issue_number = normalized["issue_number"]
            destination = destination_dir / _issue_filename(
                repository,
                issue_number,
            )

            if destination.exists() or destination.is_symlink():
                if _validate_existing_github_issue(
                    destination,
                    repository,
                    issue_number,
                    normalized,
                ):
                    checksum = None
                    try:
                        checksum = _sha256_bytes(destination.read_bytes())
                    except OSError:
                        checksum = None
                    result = GitHubIssueCollectionResult(
                        repository=repository,
                        issue_number=issue_number,
                        status="already_exists",
                        source_url=normalized["source_url"],
                        api_url=normalized["api_url"],
                        file_path=destination,
                        checksum=checksum,
                        http_status=response.status_code,
                        retry_count=retry_count,
                    )
                else:
                    result = GitHubIssueCollectionResult(
                        repository=repository,
                        issue_number=issue_number,
                        status="invalid",
                        source_url=normalized["source_url"],
                        api_url=normalized["api_url"],
                        file_path=destination,
                        http_status=response.status_code,
                        retry_count=retry_count,
                    )
                _append_collection_log(destination_dir, result, run_id)
                results.append(result)
                continue

            raw_record = {
                "source": {
                    "name": "GitHub Issues",
                    "provider": "GitHub",
                    "repository": repository,
                    "source_url": normalized["source_url"],
                    "api_url": normalized["api_url"],
                    "collected_at": _utc_timestamp(),
                    "record_type": "reported_issue",
                    "confirmed_incident": False,
                },
                "issue": {
                    "number": issue_number,
                    "title": normalized["title"],
                    "body": normalized["body"],
                    "labels": normalized["labels_original"],
                    "state": normalized["state"],
                    "created_at": normalized["created_at"],
                    "updated_at": normalized["updated_at"],
                    "html_url": normalized["source_url"],
                    "api_url": normalized["api_url"],
                },
            }
            raw_bytes = json.dumps(
                raw_record,
                ensure_ascii=False,
                indent=2,
            ).encode("utf-8")
            checksum = _sha256_bytes(raw_bytes)

            try:
                _atomic_write_new_file(destination, raw_bytes)
            except FileExistsError:
                result = GitHubIssueCollectionResult(
                    repository=repository,
                    issue_number=issue_number,
                    status="already_exists",
                    source_url=normalized["source_url"],
                    api_url=normalized["api_url"],
                    file_path=destination,
                    checksum=checksum,
                    http_status=response.status_code,
                    retry_count=retry_count,
                )
                _append_collection_log(destination_dir, result, run_id)
                results.append(result)
                continue
            except OSError:
                result = GitHubIssueCollectionResult(
                    repository=repository,
                    issue_number=issue_number,
                    status="failed",
                    source_url=normalized["source_url"],
                    api_url=normalized["api_url"],
                    file_path=destination,
                    checksum=checksum,
                    http_status=response.status_code,
                    retry_count=retry_count,
                )
                _append_collection_log(destination_dir, result, run_id)
                results.append(result)
                continue

            collected += 1
            result = GitHubIssueCollectionResult(
                repository=repository,
                issue_number=issue_number,
                status="collected",
                source_url=normalized["source_url"],
                api_url=normalized["api_url"],
                file_path=destination,
                checksum=checksum,
                http_status=response.status_code,
                retry_count=retry_count,
            )
            _append_collection_log(destination_dir, result, run_id)
            results.append(result)

            if collected >= limit:
                return collected, "stop"

        return collected, "continue"

    def run_with_client(
        selected_client: httpx.Client,
    ) -> list[GitHubIssueCollectionResult]:
        nonlocal page_url

        while page_url is not None:
            try:
                _validate_api_url(page_url)
                response, retry_count = _request_page(
                    selected_client,
                    page_url,
                    headers,
                    http_timeout,
                    max_retries,
                    validated_backoff,
                    validated_retry_max,
                )
            except GitHubCollectionError:
                result = GitHubIssueCollectionResult(
                    repository=repository,
                    issue_number=None,
                    status="failed",
                )
                _append_collection_log(destination_dir, result, run_id)
                results.append(result)
                break

            if response is None:
                result = GitHubIssueCollectionResult(
                    repository=repository,
                    issue_number=None,
                    status="failed",
                    retry_count=retry_count,
                )
                _append_collection_log(destination_dir, result, run_id)
                results.append(result)
                break

            try:
                _validate_api_url(str(response.url))
            except GitHubCollectionError:
                result = GitHubIssueCollectionResult(
                    repository=repository,
                    issue_number=None,
                    status="failed",
                    http_status=response.status_code,
                    retry_count=retry_count,
                )
                _append_collection_log(destination_dir, result, run_id)
                results.append(result)
                break

            _, action = process_response(response, retry_count)
            if action == "stop" or collected >= limit:
                break

            page_url = _next_page_url(response)

        return results

    if client is not None:
        return run_with_client(client)

    try:
        with httpx.Client(
            follow_redirects=False,
            timeout=http_timeout,
        ) as owned_client:
            return run_with_client(owned_client)
    except (GitHubCollectionError, httpx.HTTPError):
        result = GitHubIssueCollectionResult(
            repository=repository,
            issue_number=None,
            status="failed",
        )
        _append_collection_log(destination_dir, result, run_id)
        results.append(result)
        return results
