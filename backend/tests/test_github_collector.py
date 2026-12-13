"""Mocked tests for the GitHub Issues collector."""

import json
import math
import sys
from pathlib import Path

import httpx
import pytest
from app.ingestion.collectors.github_collector import (
    collect_github_issues,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.collect_github_issues_test as github_pilot  # noqa: E402

REPOSITORY = "kubernetes/kubernetes"


def make_issue(
    number: int = 123,
    *,
    title: str = "API server outage and timeout",
    body: str = "Production requests were unavailable.",
    labels: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Build a representative GitHub issue API payload."""

    if labels is None:
        labels = [{"name": "incident"}, {"name": "bug"}]
    return {
        "number": number,
        "title": title,
        "body": body,
        "labels": labels,
        "state": "open",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-02T00:00:00Z",
        "html_url": f"https://github.com/{REPOSITORY}/issues/{number}",
        "url": f"https://api.github.com/repos/{REPOSITORY}/issues/{number}",
    }


def test_successful_issue_collection(tmp_path) -> None:
    issue = make_issue()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.github.com"
        return httpx.Response(200, json=[issue])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = collect_github_issues(
            REPOSITORY,
            limit=1,
            client=client,
            raw_dir=tmp_path,
        )

    assert len(results) == 1
    assert results[0].status == "collected"
    assert results[0].issue_number == 123
    assert results[0].file_path is not None
    assert results[0].file_path.is_file()

    with results[0].file_path.open("r", encoding="utf-8") as handle:
        record = json.load(handle)
    assert record["source"]["record_type"] == "reported_issue"
    assert record["source"]["confirmed_incident"] is False
    assert record["issue"]["title"] == issue["title"]
    assert record["issue"]["body"] == issue["body"]


def test_pull_requests_are_excluded(tmp_path) -> None:
    payload = make_issue()
    payload["pull_request"] = {"url": "https://api.github.com/repos/test/pulls/123"}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[payload])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = collect_github_issues(
            REPOSITORY,
            limit=1,
            client=client,
            raw_dir=tmp_path,
        )

    assert len(results) == 1
    assert results[0].status == "skipped_pull_request"
    assert not list(tmp_path.glob("*.json"))


def test_irrelevant_issue_is_filtered(tmp_path) -> None:
    issue = make_issue(
        title="Add documentation section",
        body="Improve the README examples.",
        labels=[{"name": "documentation"}],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[issue])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = collect_github_issues(
            REPOSITORY,
            limit=1,
            client=client,
            raw_dir=tmp_path,
        )

    assert len(results) == 1
    assert results[0].status == "skipped_irrelevant"


@pytest.mark.parametrize(
    "issue",
    [
        {},
        {"number": "123", "title": "outage"},
        make_issue(title="", body="failure"),
        make_issue(labels=[{"name": 123}]),
    ],
)
def test_missing_or_malformed_fields_are_invalid(tmp_path, issue: dict[str, object]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[issue])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = collect_github_issues(
            REPOSITORY,
            limit=1,
            client=client,
            raw_dir=tmp_path,
        )

    assert len(results) == 1
    assert results[0].status == "invalid"


@pytest.mark.parametrize("status_code", [401, 404, 500])
def test_api_errors_are_structured(tmp_path, status_code: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"message": "error"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = collect_github_issues(
            REPOSITORY,
            limit=1,
            client=client,
            raw_dir=tmp_path,
            max_retries=0,
        )

    assert len(results) == 1
    if status_code in {404}:
        assert results[0].status == "unavailable"
    else:
        assert results[0].status == "failed"
    assert results[0].http_status == status_code


def test_rate_limit_retry_after_is_used(tmp_path, monkeypatch) -> None:
    calls = 0
    delays: list[float] = []
    issue = make_issue()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "2"},
            )
        return httpx.Response(200, json=[issue])

    monkeypatch.setattr(
        "app.ingestion.collectors.github_collector.time.sleep",
        lambda delay: delays.append(delay),
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = collect_github_issues(
            REPOSITORY,
            limit=1,
            client=client,
            raw_dir=tmp_path,
        )

    assert calls == 2
    assert delays == [2.0]
    assert results[-1].status == "collected"
    assert results[-1].retry_count == 1


@pytest.mark.parametrize("status_code", [408, 500, 502, 503, 504])
def test_transient_status_retries(tmp_path, monkeypatch, status_code: int) -> None:
    calls = 0
    delays: list[float] = []
    issue = make_issue()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(status_code)
        return httpx.Response(200, json=[issue])

    monkeypatch.setattr(
        "app.ingestion.collectors.github_collector.time.sleep",
        lambda delay: delays.append(delay),
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = collect_github_issues(
            REPOSITORY,
            limit=1,
            client=client,
            raw_dir=tmp_path,
        )

    assert calls == 2
    assert delays == [0.5]
    assert results[-1].status == "collected"


def test_network_failure_retries_then_exhausts(tmp_path, monkeypatch) -> None:
    calls = 0
    delays: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("offline", request=request)

    monkeypatch.setattr(
        "app.ingestion.collectors.github_collector.time.sleep",
        lambda delay: delays.append(delay),
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = collect_github_issues(
            REPOSITORY,
            limit=1,
            client=client,
            raw_dir=tmp_path,
            max_retries=2,
        )

    assert calls == 3
    assert delays == [0.5, 1.0]
    assert results[-1].status == "failed"


def test_pagination_collects_next_page(tmp_path) -> None:
    first_issue = make_issue(
        100,
        title="Documentation update",
        body="Add examples.",
        labels=[{"name": "documentation"}],
    )
    second_issue = make_issue(
        101,
        title="Production outage",
        body="Cluster unavailable.",
    )
    calls = 0
    next_url = (
        "https://api.github.com/repos/kubernetes/kubernetes/issues?state=all&per_page=100&page=2"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                json=[first_issue],
                headers={"Link": f'<{next_url}>; rel="next"'},
            )
        return httpx.Response(200, json=[second_issue])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = collect_github_issues(
            REPOSITORY,
            limit=1,
            client=client,
            raw_dir=tmp_path,
        )

    assert calls == 2
    assert results[-1].status == "collected"
    assert results[-1].issue_number == 101


def test_existing_file_is_not_overwritten(tmp_path) -> None:
    issue = make_issue()
    destination = tmp_path / "kubernetes_kubernetes-123.json"
    original = json.dumps(
        {
            "source": {
                "repository": REPOSITORY,
                "record_type": "reported_issue",
                "confirmed_incident": False,
                "source_url": issue["html_url"],
                "api_url": issue["url"],
            },
            "issue": {
                "number": 123,
                "title": issue["title"],
                "body": issue["body"],
                "labels": [],
                "state": "open",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-02T00:00:00Z",
            },
        }
    ).encode("utf-8")
    destination.write_bytes(original)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[issue])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = collect_github_issues(
            REPOSITORY,
            limit=1,
            client=client,
            raw_dir=tmp_path,
        )

    assert len(results) == 1
    assert results[0].status == "already_exists"
    assert destination.read_bytes() == original


@pytest.mark.parametrize(
    ("limit", "max_retries", "timeout", "backoff", "retry_max"),
    [
        (True, 3, 30.0, 0.5, 300.0),
        (0, 3, 30.0, 0.5, 300.0),
        (1, True, 30.0, 0.5, 300.0),
        (1, -1, 30.0, 0.5, 300.0),
        (1, 11, 30.0, 0.5, 300.0),
        (1, 3, True, 0.5, 300.0),
        (1, 3, -1.0, 0.5, 300.0),
        (1, 3, math.nan, 0.5, 300.0),
        (1, 3, math.inf, 0.5, 300.0),
        (1, 3, 30.0, True, 300.0),
        (1, 3, 30.0, -0.1, 300.0),
        (1, 3, 30.0, math.nan, 300.0),
        (1, 3, 30.0, 0.5, True),
        (1, 3, 30.0, 0.5, -1.0),
        (1, 3, 30.0, 0.5, math.inf),
    ],
)
def test_invalid_numeric_settings_are_rejected(
    tmp_path,
    limit,
    max_retries,
    timeout,
    backoff,
    retry_max,
) -> None:
    results = collect_github_issues(
        REPOSITORY,
        limit=limit,
        raw_dir=tmp_path,
        max_retries=max_retries,
        timeout=timeout,
        backoff_base_seconds=backoff,
        retry_after_max_seconds=retry_max,
    )

    assert len(results) == 1
    assert results[0].status == "invalid"


def write_valid_existing_issue(
    raw_dir: Path,
    repository: str,
    issue_number: int,
) -> Path:
    """Write a representative valid raw pilot record."""

    raw_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{repository.replace('/', '_')}-{issue_number}.json"
    destination = raw_dir / filename
    destination.write_text(
        json.dumps(
            {
                "source": {
                    "repository": repository,
                    "record_type": "reported_issue",
                    "confirmed_incident": False,
                },
                "issue": {
                    "number": issue_number,
                    "title": "Production outage",
                    "body": "Requests timed out.",
                },
            }
        ),
        encoding="utf-8",
    )
    return destination


def test_pilot_first_run_counts_no_existing_records(tmp_path) -> None:
    assert github_pilot.count_valid_existing_records(REPOSITORY, tmp_path) == 0
    assert github_pilot.distribute_limit(10) == [4, 3, 3]


def test_pilot_first_run_requests_full_distributed_targets(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(github_pilot, "PROJECT_ROOT", tmp_path)
    calls: list[tuple[str, int]] = []

    def fake_collect(
        repository: str,
        *,
        limit: int,
        token: str | None,
        raw_dir: Path,
        run_id: str,
    ) -> list:
        calls.append((repository, limit))
        return []

    monkeypatch.setattr(github_pilot, "collect_github_issues", fake_collect)

    assert github_pilot.collect(10) == 0
    assert calls == [
        ("kubernetes/kubernetes", 4),
        ("prometheus/prometheus", 3),
        ("grafana/grafana", 3),
    ]


def test_pilot_existing_records_count_toward_target(tmp_path) -> None:
    write_valid_existing_issue(tmp_path, REPOSITORY, 123)
    write_valid_existing_issue(tmp_path, REPOSITORY, 124)

    assert github_pilot.count_valid_existing_records(REPOSITORY, tmp_path) == 2


def test_pilot_invalid_existing_record_does_not_count(tmp_path) -> None:
    destination = tmp_path / "kubernetes_kubernetes-123.json"
    destination.write_text("{invalid", encoding="utf-8")

    assert github_pilot.count_valid_existing_records(REPOSITORY, tmp_path) == 0


def test_pilot_second_run_satisfied_targets_make_no_collector_calls(
    tmp_path,
    monkeypatch,
) -> None:
    raw_dir = tmp_path / "data" / "raw" / "github_issues"
    for repository, issue_numbers in {
        "kubernetes/kubernetes": (123, 124, 125, 126),
        "prometheus/prometheus": (201, 202, 203),
        "grafana/grafana": (301, 302, 303),
    }.items():
        for issue_number in issue_numbers:
            write_valid_existing_issue(raw_dir, repository, issue_number)

    monkeypatch.setattr(github_pilot, "PROJECT_ROOT", tmp_path)
    calls: list[tuple[str, int]] = []

    def fake_collect(
        repository: str,
        *,
        limit: int,
        token: str | None,
        raw_dir: Path,
        run_id: str,
    ) -> list:
        calls.append((repository, limit))
        return []

    monkeypatch.setattr(github_pilot, "collect_github_issues", fake_collect)

    assert github_pilot.collect(10) == 0
    assert calls == []


def test_pilot_partially_satisfied_targets_only_request_missing_counts(
    tmp_path,
    monkeypatch,
) -> None:
    raw_dir = tmp_path / "data" / "raw" / "github_issues"
    write_valid_existing_issue(raw_dir, "kubernetes/kubernetes", 123)
    write_valid_existing_issue(raw_dir, "prometheus/prometheus", 201)

    monkeypatch.setattr(github_pilot, "PROJECT_ROOT", tmp_path)
    calls: list[tuple[str, int]] = []

    def fake_collect(
        repository: str,
        *,
        limit: int,
        token: str | None,
        raw_dir: Path,
        run_id: str,
    ) -> list:
        calls.append((repository, limit))
        return []

    monkeypatch.setattr(github_pilot, "collect_github_issues", fake_collect)

    assert github_pilot.collect(10) == 0
    assert calls == [
        ("kubernetes/kubernetes", 3),
        ("prometheus/prometheus", 2),
        ("grafana/grafana", 3),
    ]


def test_manifest_entries_include_run_id(tmp_path) -> None:
    issue = make_issue()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[issue])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = collect_github_issues(
            REPOSITORY,
            limit=1,
            client=client,
            raw_dir=tmp_path,
            run_id="test-run-123",
        )

    manifest = tmp_path / "_manifest.jsonl"
    entries = [
        json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(entries) == 1
    assert entries[0]["run_id"] == "test-run-123"
    assert results[0].status == "collected"


def test_invalid_existing_file_is_not_overwritten_and_is_not_already_valid(
    tmp_path,
) -> None:
    issue = make_issue()
    destination = tmp_path / "kubernetes_kubernetes-123.json"
    original = b"{invalid-existing-file"
    destination.write_bytes(original)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[issue])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = collect_github_issues(
            REPOSITORY,
            limit=1,
            client=client,
            raw_dir=tmp_path,
        )

    assert results[0].status == "invalid"
    assert destination.read_bytes() == original
