"""Discovery and validation for JSON records published by Postmortems.app."""

import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from threading import Lock
from typing import Literal
from urllib.parse import unquote, urljoin, urlsplit
from uuid import UUID

import httpx

POSTMORTEMS_OUTPUT_URL = "https://postmortems.app/output/"
POSTMORTEMS_HOST = "postmortems.app"
EXPECTED_OUTPUT_PATH = "/output/"
CANONICAL_UUID_FILENAME_PATTERN = re.compile(
    r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-"
    r"[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\.json",
    re.ASCII,
)
RAW_POSTMORTEMS_DIR = Path(__file__).resolve().parents[3] / "data" / "raw" / "postmortems"
MANIFEST_FILENAME = "_manifest.jsonl"
FAILURE_FILENAME = "_failures.jsonl"
MAX_REDIRECT_HOPS = 5
REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}
CANONICAL_UUID_PATTERN = re.compile(
    r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-"
    r"[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}",
    re.ASCII,
)

_manifest_lock = Lock()


class PostmortemsDiscoveryError(RuntimeError):
    """Raised when the Postmortems.app directory cannot be retrieved safely."""


class PostmortemsDownloadError(RuntimeError):
    """Raised when a Postmortem record cannot be safely downloaded."""


class InvalidPostmortemRecordError(ValueError):
    """Raised when downloaded JSON is malformed or UUID inconsistent."""


@dataclass(frozen=True, slots=True)
class PostmortemRecordLink:
    """A validated UUID and normalized JSON URL from the source directory."""

    uuid: str
    json_url: str


@dataclass(frozen=True, slots=True)
class PostmortemDownloadResult:
    """The outcome of downloading one Postmortems.app record."""

    uuid: str
    status: Literal["downloaded", "already_exists", "unavailable", "invalid", "failed"]
    json_url: str
    checksum: str | None = None
    file_path: Path | None = None
    http_status: int | None = None
    retry_count: int = 0


class _DirectoryLinkParser(HTMLParser):
    """Collect href attributes from an HTML directory listing."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hrefs: list[str] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        if tag.lower() != "a":
            return

        for name, value in attrs:
            if name.lower() == "href" and value:
                self.hrefs.append(value)


def _validate_directory_redirect(response: httpx.Response) -> None:
    """Validate the final URL of a Postmortems.app directory response."""

    final_url: httpx.URL | str = response.url
    try:
        final_url = response.url
        parts = urlsplit(str(final_url))
        hostname = parts.hostname
        port = parts.port
    except (UnicodeDecodeError, ValueError) as exc:
        raise PostmortemsDiscoveryError(
            f"Postmortems.app directory redirect destination is invalid: {final_url}"
        ) from exc

    if parts.scheme != "https":
        raise PostmortemsDiscoveryError(
            f"Postmortems.app directory redirect must use HTTPS: {final_url}"
        )
    if hostname != POSTMORTEMS_HOST:
        raise PostmortemsDiscoveryError(
            f"Postmortems.app directory redirected to external host: {final_url}"
        )
    if parts.username is not None or parts.password is not None:
        raise PostmortemsDiscoveryError(
            f"Postmortems.app directory redirect must not contain credentials: {final_url}"
        )
    if port not in (None, 443):
        raise PostmortemsDiscoveryError(
            f"Postmortems.app directory redirect uses unexpected port: {final_url}"
        )


def _validate_response_url(response: httpx.Response) -> None:
    """Validate the final HTTPS URL of an HTTP response."""

    final_url: httpx.URL | str = response.url
    try:
        final_url = response.url
        parts = urlsplit(str(final_url))
        hostname = parts.hostname
        port = parts.port
    except (UnicodeDecodeError, ValueError) as exc:
        raise PostmortemsDownloadError(
            f"Postmortems.app record response URL is invalid: {final_url}"
        ) from exc

    if parts.scheme != "https":
        raise PostmortemsDownloadError(
            f"Postmortems.app record response must use HTTPS: {final_url}"
        )
    if hostname != POSTMORTEMS_HOST:
        raise PostmortemsDownloadError(
            f"Postmortems.app record redirected to external host: {final_url}"
        )
    if parts.username is not None or parts.password is not None:
        raise PostmortemsDownloadError(
            f"Postmortems.app record response must not contain credentials: {final_url}"
        )
    if port not in (None, 443):
        raise PostmortemsDownloadError(
            f"Postmortems.app record response uses unexpected port: {final_url}"
        )


def _validate_postmortem_record_link(
    link: PostmortemRecordLink,
) -> PostmortemRecordLink:
    """Validate a manually constructed record link before network or file use."""

    if not CANONICAL_UUID_PATTERN.fullmatch(link.uuid):
        raise PostmortemsDownloadError("PostmortemRecordLink UUID must be canonical.")

    try:
        normalized_uuid = str(UUID(link.uuid)).lower()
    except (ValueError, AttributeError) as exc:
        raise PostmortemsDownloadError("PostmortemRecordLink UUID is invalid.") from exc

    try:
        parts = urlsplit(link.json_url)
        hostname = parts.hostname
        port = parts.port
    except (UnicodeDecodeError, ValueError) as exc:
        raise PostmortemsDownloadError(
            f"PostmortemRecordLink URL is invalid: {link.json_url}"
        ) from exc

    if parts.scheme != "https":
        raise PostmortemsDownloadError(f"PostmortemRecordLink URL must use HTTPS: {link.json_url}")
    if hostname != POSTMORTEMS_HOST:
        raise PostmortemsDownloadError(
            f"PostmortemRecordLink URL has an external host: {link.json_url}"
        )
    if parts.username is not None or parts.password is not None:
        raise PostmortemsDownloadError(
            f"PostmortemRecordLink URL must not contain credentials: {link.json_url}"
        )
    if port not in (None, 443):
        raise PostmortemsDownloadError(
            f"PostmortemRecordLink URL uses an unexpected port: {link.json_url}"
        )
    if parts.query:
        raise PostmortemsDownloadError(
            f"PostmortemRecordLink URL must not contain a query: {link.json_url}"
        )
    if parts.fragment:
        raise PostmortemsDownloadError(
            f"PostmortemRecordLink URL must not contain a fragment: {link.json_url}"
        )

    expected_prefix = EXPECTED_OUTPUT_PATH
    if not parts.path.startswith(expected_prefix):
        raise PostmortemsDownloadError(
            f"PostmortemRecordLink URL must use the /output/ path: {link.json_url}"
        )

    filename = parts.path[len(expected_prefix) :]
    if CANONICAL_UUID_FILENAME_PATTERN.fullmatch(filename) is None:
        raise PostmortemsDownloadError(
            f"PostmortemRecordLink filename must contain a canonical UUID: {link.json_url}"
        )

    filename_uuid = filename[:-5]
    try:
        normalized_filename_uuid = str(UUID(filename_uuid)).lower()
    except (ValueError, AttributeError) as exc:
        raise PostmortemsDownloadError(
            f"PostmortemRecordLink filename UUID is invalid: {link.json_url}"
        ) from exc

    if normalized_filename_uuid != normalized_uuid:
        raise PostmortemsDownloadError("PostmortemRecordLink UUID and filename UUID do not match.")

    normalized_url = urljoin(
        POSTMORTEMS_OUTPUT_URL,
        f"{normalized_uuid}.json",
    )
    return PostmortemRecordLink(
        uuid=normalized_uuid,
        json_url=normalized_url,
    )


def _validate_redirect_destination(
    current_url: str,
    location: str | None,
    error_type: type[PostmortemsDiscoveryError] | type[PostmortemsDownloadError],
) -> str:
    """Resolve and validate one redirect Location before the next request."""

    if location is None or not location.strip():
        raise error_type("Postmortems.app redirect response is missing a Location header.")

    location = location.strip()
    if any(character in location for character in ("\x00", "\r", "\n", "\\")):
        raise error_type(f"Postmortems.app redirect has an invalid Location header: {location}")

    try:
        resolved_url = urljoin(current_url, location)
        parts = urlsplit(resolved_url)
        hostname = parts.hostname
        port = parts.port
    except (UnicodeDecodeError, ValueError) as exc:
        raise error_type(f"Postmortems.app redirect destination is invalid: {location}") from exc

    if parts.scheme != "https":
        raise error_type(f"Postmortems.app redirect must use HTTPS: {resolved_url}")
    if hostname != POSTMORTEMS_HOST:
        raise error_type(f"Postmortems.app redirect destination is external host: {resolved_url}")
    if parts.username is not None or parts.password is not None:
        raise error_type(f"Postmortems.app redirect must not contain credentials: {resolved_url}")
    if port not in (None, 443):
        raise error_type(f"Postmortems.app redirect uses an unexpected port: {resolved_url}")

    return resolved_url


def _request_with_manual_redirects(
    client: httpx.Client,
    initial_url: str,
    timeout: httpx.Timeout,
    error_type: type[PostmortemsDiscoveryError] | type[PostmortemsDownloadError],
) -> httpx.Response:
    """Follow redirects manually after validating every destination."""

    current_url = initial_url
    visited_urls = {current_url}

    for redirect_hop in range(MAX_REDIRECT_HOPS + 1):
        response = client.get(
            current_url,
            follow_redirects=False,
            timeout=timeout,
        )

        if response.status_code not in REDIRECT_STATUS_CODES:
            return response

        if redirect_hop >= MAX_REDIRECT_HOPS:
            raise error_type(
                f"Postmortems.app redirect limit of {MAX_REDIRECT_HOPS} hops exceeded."
            )

        next_url = _validate_redirect_destination(
            current_url,
            response.headers.get("location"),
            error_type,
        )
        if next_url in visited_urls:
            raise error_type(f"Postmortems.app redirect loop detected at: {next_url}")

        visited_urls.add(next_url)
        current_url = next_url

    raise error_type(f"Postmortems.app redirect limit of {MAX_REDIRECT_HOPS} hops exceeded.")


def _is_safe_output_url(href: str) -> tuple[str, str] | None:
    """Resolve and validate a directory href as a direct /output/ JSON URL."""

    if not href or any(character in href for character in ("\x00", "\r", "\n", "\\")):
        return None

    try:
        resolved = urljoin(POSTMORTEMS_OUTPUT_URL, href)
        parts = urlsplit(resolved)
        hostname = parts.hostname
        port = parts.port
    except (UnicodeDecodeError, ValueError):
        return None

    if parts.scheme not in {"http", "https"}:
        return None
    if hostname != POSTMORTEMS_HOST:
        return None
    if parts.username is not None or parts.password is not None:
        return None
    if port not in (None, 80, 443):
        return None

    try:
        decoded_path = unquote(parts.path)
    except (UnicodeDecodeError, ValueError):
        return None

    if (
        "\\" in decoded_path
        or "//" in decoded_path
        or not decoded_path.startswith(EXPECTED_OUTPUT_PATH)
    ):
        return None

    relative_path = decoded_path[len(EXPECTED_OUTPUT_PATH) :]
    if not relative_path or "/" in relative_path or relative_path in {".", ".."}:
        return None
    if ".." in relative_path.split("."):
        return None

    if CANONICAL_UUID_FILENAME_PATTERN.fullmatch(relative_path) is None:
        return None

    uuid_text = relative_path[:-5]

    try:
        normalized_uuid = str(UUID(uuid_text)).lower()
    except (ValueError, AttributeError):
        return None

    normalized_url = urljoin(
        POSTMORTEMS_OUTPUT_URL,
        f"{normalized_uuid}.json",
    )

    return normalized_uuid, normalized_url


def _sha256_bytes(raw_bytes: bytes) -> str:
    """Calculate SHA-256 for the exact stored response bytes."""

    return hashlib.sha256(raw_bytes).hexdigest()


def _validate_postmortem_record(
    raw_bytes: bytes,
    expected_uuid: str,
) -> dict[str, object]:
    """Parse and validate a raw postmortem JSON record."""

    try:
        record = json.loads(raw_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InvalidPostmortemRecordError("Malformed JSON response.") from exc

    if not isinstance(record, dict):
        raise InvalidPostmortemRecordError("Postmortem JSON must be an object.")

    body_uuid = record.get("UUID")
    if not isinstance(body_uuid, str):
        raise InvalidPostmortemRecordError("Postmortem UUID field is missing.")
    if CANONICAL_UUID_PATTERN.fullmatch(body_uuid) is None:
        raise InvalidPostmortemRecordError("Postmortem UUID must use canonical hyphenated format.")

    try:
        normalized_body_uuid = str(UUID(body_uuid)).lower()
        normalized_expected_uuid = str(UUID(expected_uuid)).lower()
    except (ValueError, AttributeError) as exc:
        raise InvalidPostmortemRecordError("Postmortem UUID is invalid.") from exc

    if normalized_body_uuid != normalized_expected_uuid:
        raise InvalidPostmortemRecordError(
            "Postmortem body UUID does not match the discovered UUID."
        )

    return record


def _existing_record_status(
    destination: Path,
    expected_uuid: str,
) -> tuple[Literal["already_exists", "invalid", "missing"], str | None]:
    """Inspect a destination without modifying existing data."""

    if not destination.exists() and not destination.is_symlink():
        return "missing", None
    if destination.is_symlink() or not destination.is_file():
        return "invalid", None

    try:
        raw_bytes = destination.read_bytes()
    except OSError:
        return "invalid", None

    checksum = _sha256_bytes(raw_bytes)
    try:
        _validate_postmortem_record(raw_bytes, expected_uuid)
    except InvalidPostmortemRecordError:
        return "invalid", checksum

    return "already_exists", checksum


def _atomic_write_new_file(destination: Path, raw_bytes: bytes) -> None:
    """Atomically create a destination without overwriting an existing file."""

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
    result: PostmortemDownloadResult,
) -> None:
    """Append manifest and failure entries in a thread-safe process-local manner."""

    entry = {
        "uuid": result.uuid,
        "source_url": result.json_url,
        "local_path": str(result.file_path) if result.file_path is not None else None,
        "checksum": result.checksum,
        "status": result.status,
        "http_status": result.http_status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "retry_count": result.retry_count,
    }
    line = json.dumps(entry, sort_keys=True) + "\n"

    with _manifest_lock:
        manifest_path = raw_dir / MANIFEST_FILENAME
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("a", encoding="utf-8") as manifest_file:
            manifest_file.write(line)
            manifest_file.flush()
            os.fsync(manifest_file.fileno())

        if result.status in {"unavailable", "invalid", "failed"}:
            failure_path = raw_dir / FAILURE_FILENAME
            with failure_path.open("a", encoding="utf-8") as failure_file:
                failure_file.write(line)
                failure_file.flush()
                os.fsync(failure_file.fileno())


def parse_postmortems_directory(html: str) -> list[PostmortemRecordLink]:
    """Parse a Postmortems.app directory listing and return unique valid records.

    Args:
        html: Raw HTML returned by the Postmortems.app /output/ directory.

    Returns:
        Validated record links deduplicated by normalized UUID.
    """

    if not isinstance(html, str):
        return []

    parser = _DirectoryLinkParser()
    try:
        parser.feed(html)
        parser.close()
    except (AssertionError, UnicodeDecodeError, ValueError):
        return []

    records: dict[str, PostmortemRecordLink] = {}
    for href in parser.hrefs:
        validated = _is_safe_output_url(href)
        if validated is None:
            continue

        normalized_uuid, normalized_url = validated
        records.setdefault(
            normalized_uuid,
            PostmortemRecordLink(
                uuid=normalized_uuid,
                json_url=normalized_url,
            ),
        )

    return list(records.values())


def fetch_postmortems_directory(
    client: httpx.Client | None = None,
) -> list[PostmortemRecordLink]:
    """Fetch and parse the Postmortems.app output directory.

    Args:
        client: Optional HTTP client, primarily to allow transport-level testing.
            Caller-owned clients are not closed by this function.

    Returns:
        Validated record links deduplicated by normalized UUID.

    Raises:
        PostmortemsDiscoveryError: If the directory request fails or returns an
            unsuccessful HTTP response.
    """

    if client is not None:
        try:
            response = _request_with_manual_redirects(
                client,
                POSTMORTEMS_OUTPUT_URL,
                httpx.Timeout(30.0),
                PostmortemsDiscoveryError,
            )
            response.raise_for_status()
            return parse_postmortems_directory(response.text)
        except (httpx.HTTPError, PostmortemsDiscoveryError) as exc:
            if isinstance(exc, PostmortemsDiscoveryError):
                raise
            raise PostmortemsDiscoveryError(
                f"Could not retrieve Postmortems.app directory: {exc}"
            ) from exc

    try:
        with httpx.Client(
            follow_redirects=False,
            timeout=httpx.Timeout(30.0),
        ) as owned_client:
            response = _request_with_manual_redirects(
                owned_client,
                POSTMORTEMS_OUTPUT_URL,
                httpx.Timeout(30.0),
                PostmortemsDiscoveryError,
            )
            response.raise_for_status()
            return parse_postmortems_directory(response.text)
    except (httpx.HTTPError, PostmortemsDiscoveryError) as exc:
        if isinstance(exc, PostmortemsDiscoveryError):
            raise
        raise PostmortemsDiscoveryError(
            f"Could not retrieve Postmortems.app directory: {exc}"
        ) from exc


def _parse_retry_after_seconds(
    retry_after: str | None,
    maximum: float,
) -> float | None:
    """Parse Retry-After seconds or HTTP-date into a bounded delay."""

    if retry_after is None:
        return None

    retry_after = retry_after.strip()
    if retry_after.isdigit():
        return min(float(retry_after), maximum)

    try:
        retry_date = parsedate_to_datetime(retry_after)
    except (TypeError, ValueError, OverflowError):
        return None

    if retry_date.tzinfo is None:
        retry_date = retry_date.replace(tzinfo=timezone.utc)

    delay = (retry_date - datetime.now(timezone.utc)).total_seconds()
    return min(max(delay, 0.0), maximum)


def _bounded_backoff(retry_count: int, base_seconds: float) -> float:
    """Calculate exponential backoff for a completed retry attempt."""

    return base_seconds * (2**retry_count)


def _validate_finite_number(
    name: str,
    value: object,
    *,
    allow_zero: bool = True,
) -> float:
    """Validate a numeric retry or timeout setting."""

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


def _validate_http_timeout(timeout: httpx.Timeout | float | int) -> httpx.Timeout:
    """Validate and normalize an HTTP timeout."""

    if isinstance(timeout, httpx.Timeout):
        for name in ("connect", "read", "write", "pool"):
            value = getattr(timeout, name)
            if value is None:
                raise ValueError(f"timeout.{name} must be configured.")
            _validate_finite_number(f"timeout.{name}", value)
        return timeout

    numeric_timeout = _validate_finite_number("timeout", timeout)
    return httpx.Timeout(numeric_timeout)


def download_postmortem_record_with_client(
    link: PostmortemRecordLink,
    client: httpx.Client,
    destination_dir: Path,
    destination: Path,
    request_once: Callable[[httpx.Client], httpx.Response],
    max_retries: int,
    backoff_base_seconds: float,
    retry_after_max_seconds: float,
    retry_count: int,
) -> PostmortemDownloadResult:
    """Execute bounded HTTP retries using an already selected HTTP client."""

    while True:
        try:
            response = request_once(client)
        except PostmortemsDownloadError:
            result = PostmortemDownloadResult(
                uuid=link.uuid,
                status="failed",
                json_url=link.json_url,
                retry_count=retry_count,
            )
            _append_collection_log(destination_dir, result)
            return result
        except httpx.HTTPError:
            if retry_count < max_retries:
                delay = _bounded_backoff(retry_count, backoff_base_seconds)
                retry_count += 1
                time.sleep(delay)
                continue

            result = PostmortemDownloadResult(
                uuid=link.uuid,
                status="failed",
                json_url=link.json_url,
                retry_count=retry_count,
            )
            _append_collection_log(destination_dir, result)
            return result

        try:
            _validate_response_url(response)
        except PostmortemsDownloadError:
            result = PostmortemDownloadResult(
                uuid=link.uuid,
                status="failed",
                json_url=link.json_url,
                http_status=response.status_code,
                retry_count=retry_count,
            )
            _append_collection_log(destination_dir, result)
            return result

        status_code = response.status_code
        if status_code in {404, 410}:
            result = PostmortemDownloadResult(
                uuid=link.uuid,
                status="unavailable",
                json_url=link.json_url,
                http_status=status_code,
                retry_count=retry_count,
            )
            _append_collection_log(destination_dir, result)
            return result

        if status_code == 429:
            if retry_count < max_retries:
                retry_after = _parse_retry_after_seconds(
                    response.headers.get("Retry-After"),
                    retry_after_max_seconds,
                )
                delay = (
                    retry_after
                    if retry_after is not None
                    else _bounded_backoff(retry_count, backoff_base_seconds)
                )
                retry_count += 1
                time.sleep(delay)
                continue

            result = PostmortemDownloadResult(
                uuid=link.uuid,
                status="failed",
                json_url=link.json_url,
                http_status=status_code,
                retry_count=retry_count,
            )
            _append_collection_log(destination_dir, result)
            return result

        if status_code in {408, 425} or 500 <= status_code < 600:
            if retry_count < max_retries:
                retry_count += 1
                time.sleep(_bounded_backoff(retry_count - 1, backoff_base_seconds))
                continue

            result = PostmortemDownloadResult(
                uuid=link.uuid,
                status="failed",
                json_url=link.json_url,
                http_status=status_code,
                retry_count=retry_count,
            )
            _append_collection_log(destination_dir, result)
            return result

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError:
            result = PostmortemDownloadResult(
                uuid=link.uuid,
                status="failed",
                json_url=link.json_url,
                http_status=status_code,
                retry_count=retry_count,
            )
            _append_collection_log(destination_dir, result)
            return result

        raw_bytes = response.content
        try:
            _validate_postmortem_record(raw_bytes, link.uuid)
        except InvalidPostmortemRecordError:
            result = PostmortemDownloadResult(
                uuid=link.uuid,
                status="invalid",
                json_url=link.json_url,
                http_status=status_code,
                retry_count=retry_count,
            )
            _append_collection_log(destination_dir, result)
            return result

        checksum = _sha256_bytes(raw_bytes)
        try:
            _atomic_write_new_file(destination, raw_bytes)
        except FileExistsError:
            existing_status, existing_checksum = _existing_record_status(
                destination,
                link.uuid,
            )
            if existing_status == "already_exists":
                result = PostmortemDownloadResult(
                    uuid=link.uuid,
                    status="already_exists",
                    json_url=link.json_url,
                    checksum=existing_checksum,
                    file_path=destination,
                    http_status=status_code,
                    retry_count=retry_count,
                )
            else:
                result = PostmortemDownloadResult(
                    uuid=link.uuid,
                    status="invalid",
                    json_url=link.json_url,
                    checksum=existing_checksum,
                    file_path=destination,
                    http_status=status_code,
                    retry_count=retry_count,
                )
            _append_collection_log(destination_dir, result)
            return result
        except OSError:
            result = PostmortemDownloadResult(
                uuid=link.uuid,
                status="failed",
                json_url=link.json_url,
                checksum=checksum,
                http_status=status_code,
                retry_count=retry_count,
            )
            _append_collection_log(destination_dir, result)
            return result

        result = PostmortemDownloadResult(
            uuid=link.uuid,
            status="downloaded",
            json_url=link.json_url,
            checksum=checksum,
            file_path=destination,
            http_status=status_code,
            retry_count=retry_count,
        )
        _append_collection_log(destination_dir, result)
        return result


def download_postmortem_record(
    link: PostmortemRecordLink,
    client: httpx.Client | None = None,
    raw_dir: Path | None = None,
    timeout: httpx.Timeout | float = 30.0,
    max_retries: int = 3,
    backoff_base_seconds: float = 0.5,
    retry_after_max_seconds: float = 300.0,
) -> PostmortemDownloadResult:
    """Download and safely store one validated Postmortems.app JSON record.

    Args:
        link: A validated record discovered in the Postmortems.app directory.
        client: Optional caller-owned HTTP client.
        raw_dir: Optional raw storage directory. The default is the project data
            directory under ``data/raw/postmortems``.
        timeout: HTTP timeout, or a float used for all timeout categories.
        max_retries: Maximum number of retries after the initial request.
        backoff_base_seconds: Initial exponential backoff delay.
        retry_after_max_seconds: Maximum delay honored from Retry-After.

    Returns:
        A structured result describing the download or storage outcome.
    """

    try:
        link = _validate_postmortem_record_link(link)
    except PostmortemsDownloadError:
        result = PostmortemDownloadResult(
            uuid=link.uuid,
            status="invalid",
            json_url=link.json_url,
        )
        return result

    if not isinstance(max_retries, int) or isinstance(max_retries, bool):
        return PostmortemDownloadResult(
            uuid=link.uuid,
            status="failed",
            json_url=link.json_url,
        )
    if max_retries < 0 or max_retries > 10:
        return PostmortemDownloadResult(
            uuid=link.uuid,
            status="failed",
            json_url=link.json_url,
        )
    try:
        validated_backoff = _validate_finite_number(
            "backoff_base_seconds",
            backoff_base_seconds,
        )
        validated_retry_after_max = _validate_finite_number(
            "retry_after_max_seconds",
            retry_after_max_seconds,
        )
        http_timeout = _validate_http_timeout(timeout)
    except (TypeError, ValueError, OverflowError):
        return PostmortemDownloadResult(
            uuid=link.uuid,
            status="failed",
            json_url=link.json_url,
        )

    destination_dir = raw_dir if raw_dir is not None else RAW_POSTMORTEMS_DIR
    destination = destination_dir / f"{link.uuid}.json"

    existing_status, existing_checksum = _existing_record_status(
        destination,
        link.uuid,
    )
    if existing_status == "already_exists":
        result = PostmortemDownloadResult(
            uuid=link.uuid,
            status="already_exists",
            json_url=link.json_url,
            checksum=existing_checksum,
            file_path=destination,
        )
        _append_collection_log(destination_dir, result)
        return result
    if existing_status == "invalid":
        result = PostmortemDownloadResult(
            uuid=link.uuid,
            status="invalid",
            json_url=link.json_url,
            checksum=existing_checksum,
            file_path=destination,
        )
        _append_collection_log(destination_dir, result)
        return result

    retry_count = 0

    def request_once(owned_client: httpx.Client) -> httpx.Response:
        return _request_with_manual_redirects(
            owned_client,
            link.json_url,
            http_timeout,
            PostmortemsDownloadError,
        )

    if client is not None:
        return download_postmortem_record_with_client(
            link=link,
            client=client,
            destination_dir=destination_dir,
            destination=destination,
            request_once=request_once,
            max_retries=max_retries,
            backoff_base_seconds=validated_backoff,
            retry_after_max_seconds=validated_retry_after_max,
            retry_count=retry_count,
        )

    try:
        with httpx.Client(
            follow_redirects=False,
            timeout=http_timeout,
        ) as owned_client:
            return download_postmortem_record_with_client(
                link=link,
                client=owned_client,
                destination_dir=destination_dir,
                destination=destination,
                request_once=request_once,
                max_retries=max_retries,
                backoff_base_seconds=validated_backoff,
                retry_after_max_seconds=validated_retry_after_max,
                retry_count=retry_count,
            )
    except (httpx.HTTPError, PostmortemsDownloadError):
        result = PostmortemDownloadResult(
            uuid=link.uuid,
            status="failed",
            json_url=link.json_url,
            retry_count=retry_count,
        )
        _append_collection_log(destination_dir, result)
        return result
