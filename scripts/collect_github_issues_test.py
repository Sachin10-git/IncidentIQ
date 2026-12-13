"""Limited real-data pilot collection for GitHub public issues."""

import argparse
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ingestion.collectors.github_collector import (  # noqa: E402
    FAILURE_FILENAME,
    MANIFEST_FILENAME,
    TARGET_REPOSITORIES,
    GitHubIssueCollectionResult,
    collect_github_issues,
)


def positive_limit(value: str) -> int:
    """Parse a positive collection limit."""

    try:
        limit = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Limit must be a positive integer.") from exc
    if limit <= 0:
        raise argparse.ArgumentTypeError("Limit must be a positive integer.")
    return limit


def distribute_limit(limit: int) -> list[int]:
    """Distribute a collection limit as evenly as possible."""

    base, remainder = divmod(limit, len(TARGET_REPOSITORIES))
    return [base + (1 if index < remainder else 0) for index in range(len(TARGET_REPOSITORIES))]


def read_json_lines(path: Path) -> list[dict[str, object]]:
    """Read JSON Lines and reject malformed entries."""

    if not path.exists():
        return []

    entries: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Malformed JSON on line {line_number} of {path}") from exc
            if not isinstance(entry, dict):
                raise RuntimeError(f"Non-object JSON entry in {path}")
            entries.append(entry)
    return entries


def verify_saved_issue(result: GitHubIssueCollectionResult, raw_dir: Path) -> bool:
    """Verify a saved raw issue JSON object and source attribution."""

    if result.file_path is None or not result.file_path.is_file():
        return False

    try:
        with result.file_path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False

    if not isinstance(record, dict):
        return False
    source = record.get("source")
    issue = record.get("issue")
    if not isinstance(source, dict) or not isinstance(issue, dict):
        return False

    if source.get("record_type") != "reported_issue":
        return False
    if source.get("confirmed_incident") is not False:
        return False
    if issue.get("number") != result.issue_number:
        return False
    if issue.get("title") is None or not isinstance(issue.get("title"), str):
        return False
    if issue.get("body") is not None and not isinstance(issue.get("body"), str):
        return False
    if source.get("source_url") != result.source_url:
        return False
    if source.get("api_url") != result.api_url:
        return False
    return True


def summarize(results: list[GitHubIssueCollectionResult]) -> dict[str, int]:
    """Summarize GitHub collection outcomes."""

    counts = {
        "collected": 0,
        "already_exists": 0,
        "skipped_pull_request": 0,
        "skipped_irrelevant": 0,
        "invalid": 0,
        "failed": 0,
        "unavailable": 0,
    }
    for result in results:
        counts[result.status] += 1
    return counts


def count_valid_existing_records(repository: str, raw_dir: Path) -> int:
    """Count valid raw JSON files owned by one repository."""

    prefix = f"{repository.replace('/', '_')}-"
    valid_count = 0

    for path in raw_dir.glob(f"{prefix}*.json"):
        try:
            with path.open("r", encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue

        if not isinstance(record, dict):
            continue
        source = record.get("source")
        issue = record.get("issue")
        if not isinstance(source, dict) or not isinstance(issue, dict):
            continue
        if source.get("repository") != repository:
            continue
        if source.get("record_type") != "reported_issue":
            continue
        if source.get("confirmed_incident") is not False:
            continue

        issue_number = issue.get("number")
        if not isinstance(issue_number, int) or isinstance(issue_number, bool):
            continue
        if path.name != f"{prefix}{issue_number}.json":
            continue

        title = issue.get("title")
        body = issue.get("body")
        if not isinstance(title, str) or not title.strip():
            continue
        if body is not None and not isinstance(body, str):
            continue

        valid_count += 1

    return valid_count


def collect(limit: int) -> int:
    """Run the limited GitHub pilot without collecting repository history."""

    raw_dir = PROJECT_ROOT / "data" / "raw" / "github_issues"
    manifest_path = raw_dir / MANIFEST_FILENAME
    failure_path = raw_dir / FAILURE_FILENAME

    manifest_before = read_json_lines(manifest_path)
    failure_before = read_json_lines(failure_path)
    quotas = distribute_limit(limit)
    all_results: list[GitHubIssueCollectionResult] = []
    run_id = uuid4().hex

    token = os.getenv("GITHUB_TOKEN")
    if token:
        print("GitHub authentication: configured")
    else:
        print("GitHub authentication: public unauthenticated")

    for repository, repository_limit in zip(
        TARGET_REPOSITORIES,
        quotas,
        strict=True,
    ):
        if repository_limit == 0:
            continue
        existing_count = count_valid_existing_records(repository, raw_dir)
        needed = max(repository_limit - existing_count, 0)
        print(
            f"Repository={repository} target={repository_limit} "
            f"existing={existing_count} needed={needed}"
        )
        if needed == 0:
            continue
        all_results.extend(
            collect_github_issues(
                repository,
                limit=needed,
                token=token,
                raw_dir=raw_dir,
                run_id=run_id,
            )
        )

    counts = summarize(all_results)
    print("Summary:")
    for status, count in counts.items():
        print(f"  {status}: {count}")

    saved_verified = 0
    for result in all_results:
        if result.status in {"collected", "already_exists"}:
            if verify_saved_issue(result, raw_dir):
                saved_verified += 1

    manifest_after = read_json_lines(manifest_path)
    failure_after = read_json_lines(failure_path)
    manifest_added = manifest_after[len(manifest_before) :]
    failure_added = failure_after[len(failure_before) :]
    manifest_run_ids_valid = all(entry.get("run_id") == run_id for entry in manifest_added)
    failure_run_ids_valid = all(entry.get("run_id") == run_id for entry in failure_added)

    print(f"Saved JSON files verified: {saved_verified}")
    print(f"Manifest entries added: {len(manifest_added)}")
    print(f"Manifest run_id verified: {manifest_run_ids_valid}")
    print(f"Failure entries added: {len(failure_added)}")
    print(f"Failure run_id verified: {failure_run_ids_valid}")

    return 0


def parse_args() -> argparse.Namespace:
    """Parse pilot command-line arguments."""

    parser = argparse.ArgumentParser(description="Collect a limited GitHub Issues pilot dataset.")
    parser.add_argument(
        "--limit",
        type=positive_limit,
        default=10,
        help="Maximum collected issues across all repositories (default: 10).",
    )
    return parser.parse_args()


def main() -> int:
    """Run the pilot collection test."""

    args = parse_args()
    try:
        return collect(args.limit)
    except RuntimeError as exc:
        print(f"Verification failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
