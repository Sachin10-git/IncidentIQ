"""Tests for Postmortems.app directory discovery and UUID validation."""

import hashlib
import json
import math
import os

import httpx
import pytest
from app.ingestion.postmortems import (
    FAILURE_FILENAME,
    MANIFEST_FILENAME,
    POSTMORTEMS_OUTPUT_URL,
    PostmortemRecordLink,
    PostmortemsDiscoveryError,
    download_postmortem_record,
    fetch_postmortems_directory,
    parse_postmortems_directory,
)

VALID_UUID = "00b7f759-21f8-4767-8803-f09d863005cd"


def test_valid_uuid_json_link() -> None:
    html = f'<a href="{VALID_UUID}.json">record</a>'

    records = parse_postmortems_directory(html)

    assert len(records) == 1
    assert records[0].uuid == VALID_UUID
    assert records[0].json_url == f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json"


def test_multiple_valid_links() -> None:
    second_uuid = "01494547-7ee9-4169-a0c0-d921fa309d83"
    html = f'<a href="{VALID_UUID}.json">first</a><a href="{second_uuid}.json">second</a>'

    records = parse_postmortems_directory(html)

    assert [record.uuid for record in records] == [VALID_UUID, second_uuid]


def test_duplicate_uuid_links() -> None:
    html = (
        f'<a href="{VALID_UUID}.json">lowercase</a>'
        f'<a href="{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json">absolute</a>'
    )

    records = parse_postmortems_directory(html)

    assert len(records) == 1
    assert records[0].uuid == VALID_UUID


def test_uppercase_uuid_is_normalized() -> None:
    uppercase_uuid = VALID_UUID.upper()
    html = f'<a href="{uppercase_uuid}.json">record</a>'

    records = parse_postmortems_directory(html)

    assert len(records) == 1
    assert records[0].uuid == VALID_UUID
    assert records[0].json_url == f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json"


def test_external_url_is_rejected() -> None:
    html = f'<a href="https://example.com/output/{VALID_UUID}.json">record</a>'

    assert parse_postmortems_directory(html) == []


def test_invalid_uuid_is_rejected() -> None:
    html = '<a href="not-a-uuid.json">record</a>'

    assert parse_postmortems_directory(html) == []


@pytest.mark.parametrize(
    "link",
    [
        PostmortemRecordLink(
            "not-a-uuid",
            f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json",
        ),
        PostmortemRecordLink(
            VALID_UUID,
            f"http://postmortems.app/output/{VALID_UUID}.json",
        ),
        PostmortemRecordLink(
            VALID_UUID,
            f"https://example.com/output/{VALID_UUID}.json",
        ),
        PostmortemRecordLink(
            VALID_UUID,
            f"https://postmortems.app:8443/output/{VALID_UUID}.json",
        ),
        PostmortemRecordLink(
            VALID_UUID,
            f"https://user:pass@postmortems.app/output/{VALID_UUID}.json",
        ),
        PostmortemRecordLink(
            VALID_UUID,
            f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json?download=1",
        ),
        PostmortemRecordLink(
            VALID_UUID,
            f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json#fragment",
        ),
        PostmortemRecordLink(
            VALID_UUID,
            f"{POSTMORTEMS_OUTPUT_URL}not-a-uuid.json",
        ),
        PostmortemRecordLink(
            VALID_UUID,
            f"{POSTMORTEMS_OUTPUT_URL}01494547-7ee9-4169-a0c0-d921fa309d83.json",
        ),
    ],
)
def test_malicious_or_invalid_initial_download_links_are_rejected(
    tmp_path,
    link: PostmortemRecordLink,
) -> None:
    requested = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requested
        requested = True
        return httpx.Response(200, content=make_record_bytes())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    assert result.status in {"invalid", "failed"}
    assert not requested


def test_uuid_filename_with_braces_is_rejected() -> None:
    html = f'<a href="{{{VALID_UUID}}}.json">record</a>'

    assert parse_postmortems_directory(html) == []


def test_uuid_filename_with_urn_format_is_rejected() -> None:
    html = f'<a href="urn:uuid:{VALID_UUID}.json">record</a>'

    assert parse_postmortems_directory(html) == []


def test_uuid_filename_without_hyphens_is_rejected() -> None:
    compact_uuid = VALID_UUID.replace("-", "")
    html = f'<a href="{compact_uuid}.json">record</a>'

    assert parse_postmortems_directory(html) == []


def test_non_json_link_is_rejected() -> None:
    html = f'<a href="{VALID_UUID}.html">record</a>'

    assert parse_postmortems_directory(html) == []


@pytest.mark.parametrize(
    "href",
    [
        "../evil.json",
        "/output/../evil.json",
        "/output/%2e%2e/evil.json",
        "/output/subdirectory/00b7f759-21f8-4767-8803-f09d863005cd.json",
    ],
)
def test_path_traversal_is_rejected(href: str) -> None:
    html = f'<a href="{href}">record</a>'

    assert parse_postmortems_directory(html) == []


def test_empty_directory_listing() -> None:
    assert parse_postmortems_directory("<html><body></body></html>") == []


def test_fetch_directory_uses_mocked_httpx_response() -> None:
    html = f'<a href="{VALID_UUID}.json">record</a>'

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == POSTMORTEMS_OUTPUT_URL
        return httpx.Response(200, text=html)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        records = fetch_postmortems_directory(client)

    assert len(records) == 1
    assert records[0].uuid == VALID_UUID


def test_fetch_directory_turns_http_error_into_discovery_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(PostmortemsDiscoveryError, match="Could not retrieve"):
            fetch_postmortems_directory(client)


def test_fetch_directory_rejects_external_redirect() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == POSTMORTEMS_OUTPUT_URL:
            return httpx.Response(
                302,
                headers={"location": "https://example.com/output/"},
            )
        return httpx.Response(200, text="<html></html>")

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(
            PostmortemsDiscoveryError,
            match="external host",
        ):
            fetch_postmortems_directory(client)


def test_fetch_directory_rejects_http_redirect() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == POSTMORTEMS_OUTPUT_URL:
            return httpx.Response(
                302,
                headers={"location": "http://postmortems.app/output/"},
            )
        return httpx.Response(200, text="<html></html>")

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(
            PostmortemsDiscoveryError,
            match="must use HTTPS",
        ):
            fetch_postmortems_directory(client)


def test_fetch_directory_rejects_unexpected_redirect_port() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == POSTMORTEMS_OUTPUT_URL:
            return httpx.Response(
                302,
                headers={"location": "https://postmortems.app:8443/output/"},
            )
        return httpx.Response(200, text="<html></html>")

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(
            PostmortemsDiscoveryError,
            match="unexpected port",
        ):
            fetch_postmortems_directory(client)


def test_directory_external_redirect_is_not_requested() -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if str(request.url) == POSTMORTEMS_OUTPUT_URL:
            return httpx.Response(
                302,
                headers={"location": "https://example.com/output/"},
            )
        return httpx.Response(200, text="<html></html>")

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(PostmortemsDiscoveryError, match="external"):
            fetch_postmortems_directory(client)

    assert requested_urls == [POSTMORTEMS_OUTPUT_URL]


def test_directory_credentials_redirect_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"location": "https://user:pass@postmortems.app/output/"},
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(PostmortemsDiscoveryError, match="credentials"):
            fetch_postmortems_directory(client)


def test_directory_valid_https_redirect_works() -> None:
    html = f'<a href="{VALID_UUID}.json">record</a>'

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == POSTMORTEMS_OUTPUT_URL:
            return httpx.Response(
                302,
                headers={"location": "https://postmortems.app/output/index.html"},
            )
        return httpx.Response(200, text=html)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        records = fetch_postmortems_directory(client)

    assert len(records) == 1
    assert records[0].uuid == VALID_UUID


def test_directory_redirect_loop_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"location": POSTMORTEMS_OUTPUT_URL},
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(PostmortemsDiscoveryError, match="loop"):
            fetch_postmortems_directory(client)


def test_directory_redirect_limit_is_enforced() -> None:
    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            302,
            headers={"location": f"/output/{requests}.json"},
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(PostmortemsDiscoveryError, match="limit"):
            fetch_postmortems_directory(client)

    assert requests == 6


def test_directory_redirect_without_location_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(PostmortemsDiscoveryError, match="Location"):
            fetch_postmortems_directory(client)


def make_record_bytes(uuid: str = VALID_UUID) -> bytes:
    """Build exact JSON bytes for mocked individual record responses."""

    record = {
        "UUID": uuid,
        "URL": "https://example.com/postmortem",
        "Title": "Test postmortem",
    }
    return json.dumps(record, separators=(",", ":")).encode("utf-8")


def test_successful_download_preserves_bytes_and_checksum(tmp_path) -> None:
    raw_bytes = make_record_bytes()
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == link.json_url
        return httpx.Response(200, content=raw_bytes)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    destination = tmp_path / f"{VALID_UUID}.json"
    assert result.status == "downloaded"
    assert result.checksum == hashlib.sha256(raw_bytes).hexdigest()
    assert destination.read_bytes() == raw_bytes
    assert result.file_path == destination


@pytest.mark.parametrize(
    ("record_bytes", "message"),
    [
        (make_record_bytes("01494547-7ee9-4169-a0c0-d921fa309d83"), "does not match"),
        (json.dumps({"URL": "https://example.com"}).encode(), "missing"),
        (b"{bad-json", "Malformed"),
        (json.dumps(["not", "an", "object"]).encode(), "object"),
        (
            json.dumps({"UUID": "{00b7f759-21f8-4767-8803-f09d863005cd}"}).encode(),
            "canonical",
        ),
    ],
)
def test_invalid_download_responses_are_not_stored(
    tmp_path,
    record_bytes: bytes,
    message: str,
) -> None:
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=record_bytes)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    assert result.status == "invalid"
    assert not (tmp_path / f"{VALID_UUID}.json").exists()


def test_existing_valid_record_is_skipped(tmp_path) -> None:
    destination = tmp_path / f"{VALID_UUID}.json"
    raw_bytes = make_record_bytes()
    destination.write_bytes(raw_bytes)
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP request must not be made for a valid existing record")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    assert result.status == "already_exists"
    assert result.checksum == hashlib.sha256(raw_bytes).hexdigest()
    assert destination.read_bytes() == raw_bytes


def test_existing_invalid_record_is_protected(tmp_path) -> None:
    destination = tmp_path / f"{VALID_UUID}.json"
    original = b"{invalid-existing-file"
    destination.write_bytes(original)
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP request must not be made for an invalid existing record")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    assert result.status == "invalid"
    assert destination.read_bytes() == original


@pytest.mark.parametrize("status_code", [404, 410])
def test_not_found_statuses_are_unavailable_without_retry(
    tmp_path,
    monkeypatch,
    status_code: int,
) -> None:
    calls = 0
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code)

    monkeypatch.setattr("app.ingestion.postmortems.time.sleep", lambda delay: None)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    assert result.status == "unavailable"
    assert result.http_status == status_code
    assert result.retry_count == 0
    assert calls == 1


def test_429_honors_retry_after_and_retries(tmp_path, monkeypatch) -> None:
    calls = 0
    delays: list[float] = []
    raw_bytes = make_record_bytes()
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(200, content=raw_bytes)

    monkeypatch.setattr(
        "app.ingestion.postmortems.time.sleep",
        lambda delay: delays.append(delay),
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    assert result.status == "downloaded"
    assert result.retry_count == 1
    assert delays == [2.0]
    assert calls == 2


@pytest.mark.parametrize("status_code", [408, 425, 500, 503])
def test_transient_status_retries(tmp_path, monkeypatch, status_code: int) -> None:
    calls = 0
    delays: list[float] = []
    raw_bytes = make_record_bytes()
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(status_code)
        return httpx.Response(200, content=raw_bytes)

    monkeypatch.setattr(
        "app.ingestion.postmortems.time.sleep",
        lambda delay: delays.append(delay),
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(
            link,
            client=client,
            raw_dir=tmp_path,
            max_retries=2,
        )

    assert result.status == "downloaded"
    assert result.retry_count == 1
    assert delays == [0.5]


def test_network_failure_retries_then_exhausts(tmp_path, monkeypatch) -> None:
    calls = 0
    delays: list[float] = []
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("offline", request=request)

    monkeypatch.setattr(
        "app.ingestion.postmortems.time.sleep",
        lambda delay: delays.append(delay),
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(
            link,
            client=client,
            raw_dir=tmp_path,
            max_retries=2,
        )

    assert result.status == "failed"
    assert result.retry_count == 2
    assert calls == 3
    assert delays == [0.5, 1.0]


@pytest.mark.parametrize(
    ("redirect_url", "message"),
    [
        ("https://example.com/output/", "external host"),
        ("http://postmortems.app/output/", "must use HTTPS"),
        ("https://postmortems.app:8443/output/", "unexpected port"),
    ],
)
def test_individual_redirect_destinations_are_validated(
    tmp_path,
    redirect_url: str,
    message: str,
) -> None:
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == link.json_url:
            return httpx.Response(302, headers={"location": redirect_url})
        return httpx.Response(200, content=make_record_bytes())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    assert result.status == "failed"
    assert not (tmp_path / f"{VALID_UUID}.json").exists()


def test_individual_external_redirect_is_not_requested(tmp_path) -> None:
    requested_urls: list[str] = []
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if str(request.url) == link.json_url:
            return httpx.Response(
                302,
                headers={"location": "https://example.com/output/" + f"{VALID_UUID}.json"},
            )
        return httpx.Response(200, content=make_record_bytes())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    assert result.status == "failed"
    assert requested_urls == [link.json_url]


def test_individual_credentials_redirect_is_rejected(tmp_path) -> None:
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"location": f"https://user:pass@postmortems.app/output/{VALID_UUID}.json"},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    assert result.status == "failed"


def test_individual_valid_relative_https_redirect_works(tmp_path) -> None:
    raw_bytes = make_record_bytes()
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")
    redirected_url = f"/output/{VALID_UUID}.json?redirect=1"
    requests: list[str] = []
    resolved_redirect_url = f"https://postmortems.app/output/{VALID_UUID}.json?redirect=1"

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        if str(request.url) == link.json_url:
            return httpx.Response(
                302,
                headers={"location": redirected_url},
            )
        return httpx.Response(200, content=raw_bytes)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    assert result.status == "downloaded"
    assert requests == [link.json_url, resolved_redirect_url]


def test_individual_redirect_loop_is_rejected(tmp_path) -> None:
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"location": link.json_url},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    assert result.status == "failed"


def test_individual_redirect_limit_is_enforced(tmp_path) -> None:
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")
    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            302,
            headers={"location": f"/output/redirect-{requests}.json"},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    assert result.status == "failed"
    assert requests == 6


def test_individual_redirect_without_location_is_rejected(tmp_path) -> None:
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    assert result.status == "failed"


@pytest.mark.parametrize(
    "timeout",
    [True, -1.0, math.nan, math.inf, -math.inf, "30"],
)
def test_invalid_timeout_settings_are_rejected(tmp_path, timeout) -> None:
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    result = download_postmortem_record(link, raw_dir=tmp_path, timeout=timeout)

    assert result.status == "failed"


@pytest.mark.parametrize("max_retries", [True, -1, 11, math.nan, math.inf])
def test_invalid_retry_counts_are_rejected(tmp_path, max_retries) -> None:
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    result = download_postmortem_record(
        link,
        raw_dir=tmp_path,
        max_retries=max_retries,
    )

    assert result.status == "failed"


@pytest.mark.parametrize(
    "backoff",
    [True, -0.1, math.nan, math.inf, -math.inf],
)
def test_invalid_backoff_settings_are_rejected(tmp_path, backoff) -> None:
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    result = download_postmortem_record(
        link,
        raw_dir=tmp_path,
        backoff_base_seconds=backoff,
    )

    assert result.status == "failed"


@pytest.mark.parametrize(
    "retry_after_max",
    [True, -1.0, math.nan, math.inf, -math.inf],
)
def test_invalid_retry_after_limits_are_rejected(tmp_path, retry_after_max) -> None:
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    result = download_postmortem_record(
        link,
        raw_dir=tmp_path,
        retry_after_max_seconds=retry_after_max,
    )

    assert result.status == "failed"


def test_atomic_write_failure_returns_failed(tmp_path, monkeypatch) -> None:
    raw_bytes = make_record_bytes()
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=raw_bytes)

    def fail_atomic_link(source, destination) -> None:
        raise OSError("disk failure")

    monkeypatch.setattr(os, "link", fail_atomic_link)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    assert result.status == "failed"
    assert not (tmp_path / f"{VALID_UUID}.json").exists()


def test_manifest_and_failure_logs_are_written(tmp_path) -> None:
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def success_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=make_record_bytes())

    with httpx.Client(transport=httpx.MockTransport(success_handler)) as client:
        downloaded = download_postmortem_record(link, client=client, raw_dir=tmp_path)

    manifest_lines = (tmp_path / MANIFEST_FILENAME).read_text().splitlines()
    assert len(manifest_lines) == 1
    manifest_entry = json.loads(manifest_lines[0])
    assert manifest_entry["uuid"] == VALID_UUID
    assert manifest_entry["source_url"] == link.json_url
    assert manifest_entry["status"] == "downloaded"
    assert manifest_entry["checksum"] == downloaded.checksum

    def failure_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    missing_link = PostmortemRecordLink(
        "01494547-7ee9-4169-a0c0-d921fa309d83",
        f"{POSTMORTEMS_OUTPUT_URL}01494547-7ee9-4169-a0c0-d921fa309d83.json",
    )
    with httpx.Client(transport=httpx.MockTransport(failure_handler)) as client:
        unavailable = download_postmortem_record(
            missing_link,
            client=client,
            raw_dir=tmp_path,
        )

    assert unavailable.status == "unavailable"
    failure_lines = (tmp_path / FAILURE_FILENAME).read_text().splitlines()
    assert len(failure_lines) == 1
    failure_entry = json.loads(failure_lines[0])
    assert failure_entry["uuid"] == missing_link.uuid
    assert failure_entry["http_status"] == 404


def test_caller_owned_client_remains_open(tmp_path) -> None:
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        result = download_postmortem_record(link, client=client, raw_dir=tmp_path)
        assert result.status == "unavailable"
        assert not client.is_closed
    finally:
        client.close()


def test_internally_owned_client_is_closed(tmp_path, monkeypatch) -> None:
    link = PostmortemRecordLink(VALID_UUID, f"{POSTMORTEMS_OUTPUT_URL}{VALID_UUID}.json")
    real_client = httpx.Client
    created_clients: list[httpx.Client] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    def client_factory(*args, **kwargs) -> httpx.Client:
        created = real_client(
            transport=httpx.MockTransport(handler),
            *args,
            **kwargs,
        )
        created_clients.append(created)
        return created

    monkeypatch.setattr("app.ingestion.postmortems.httpx.Client", client_factory)
    result = download_postmortem_record(link, raw_dir=tmp_path)

    assert result.status == "unavailable"
    assert len(created_clients) == 1
    assert created_clients[0].is_closed
