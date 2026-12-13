"""Limited real-data collection test for Postmortems.app."""

import argparse
import json
import re
import sys
from pathlib import Path
from uuid import UUID

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ingestion.postmortems import (  # noqa: E402
    FAILURE_FILENAME,
    MANIFEST_FILENAME,
    PostmortemDownloadResult,
    PostmortemRecordLink,
    PostmortemsDiscoveryError,
    download_postmortem_record,
    fetch_postmortems_directory,
)

CANONICAL_UUID_PATTERN = re.compile(
    r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-"
    r"[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}",
    re.ASCII,
)


def positive_limit(value: str) -> int:
    """Parse a positive collection limit argument."""

    try:
        limit = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Limit must be a positive integer.") from exc

    if limit <= 0:
        raise argparse.ArgumentTypeError("Limit must be a positive integer.")
    return limit


def read_json_lines(path: Path) -> list[dict[str, object]]:
    """Read valid JSON objects from a JSON Lines file."""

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


def verify_raw_record(link: PostmortemRecordLink, raw_dir: Path) -> bool:
    """Verify that a stored raw file is valid JSON with the matching UUID."""

    destination = raw_dir / f"{link.uuid}.json"
    if not destination.is_file():
        return False

    try:
        raw_bytes = destination.read_bytes()
        record = json.loads(raw_bytes)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False

    if not isinstance(record, dict):
        return False

    body_uuid = record.get("UUID")
    if not isinstance(body_uuid, str):
        return False
    if CANONICAL_UUID_PATTERN.fullmatch(body_uuid) is None:
        return False

    try:
        normalized_body_uuid = str(UUID(body_uuid)).lower()
        normalized_link_uuid = str(UUID(link.uuid)).lower()
    except (ValueError, AttributeError):
        return False

    return normalized_body_uuid == normalized_link_uuid


def verify_log_entry(entry: dict[str, object], link: PostmortemRecordLink) -> bool:
    """Verify required fields in a manifest or failure log entry."""

    required_fields = {
        "uuid",
        "source_url",
        "local_path",
        "checksum",
        "status",
        "http_status",
        "timestamp",
        "retry_count",
    }
    if not required_fields.issubset(entry):
        return False
    return entry["uuid"] == link.uuid and entry["source_url"] == link.json_url


def summarize_statuses(results: list[PostmortemDownloadResult]) -> str:
    """Return concise counts for download result statuses."""

    counts = {
        "downloaded": 0,
        "already_exists": 0,
        "unavailable": 0,
        "invalid": 0,
        "failed": 0,
    }
    for result in results:
        counts[result.status] += 1

    return ", ".join(f"{status}={count}" for status, count in counts.items() if count)


def collect(limit: int) -> int:
    """Discover and download a limited number of real Postmortems.app records."""

    raw_dir = PROJECT_ROOT / "data" / "raw" / "postmortems"
    manifest_path = raw_dir / MANIFEST_FILENAME
    failure_path = raw_dir / FAILURE_FILENAME

    manifest_before = read_json_lines(manifest_path)
    failure_before = read_json_lines(failure_path)

    try:
        with httpx.Client(
            follow_redirects=False,
            timeout=httpx.Timeout(30.0),
        ) as client:
            discovered = fetch_postmortems_directory(client)
            selected = discovered[:limit]

            results: list[PostmortemDownloadResult] = []
            for link in selected:
                result = download_postmortem_record(
                    link,
                    client=client,
                    raw_dir=raw_dir,
                )
                results.append(result)
    except (PostmortemsDiscoveryError, httpx.HTTPError, OSError) as exc:
        print(f"Collection failed: {exc}")
        return 1

    manifest_after = read_json_lines(manifest_path)
    failure_after = read_json_lines(failure_path)

    manifest_added = manifest_after[len(manifest_before) :]
    failure_added = failure_after[len(failure_before) :]

    print(f"Discovered records: {len(discovered)}")
    print(f"Requested limit: {limit}")
    print(f"Downloaded selected records: {len(selected)}")
    print(f"Statuses: {summarize_statuses(results)}")

    verified = 0
    manifest_entries_valid = True
    for link, result in zip(selected, results, strict=True):
        if result.status in {"downloaded", "already_exists"}:
            if verify_raw_record(link, raw_dir):
                verified += 1
            else:
                print(f"Verification failed: {link.uuid}")

    for link in selected:
        matching_entries = [
            entry
            for entry in manifest_added
            if entry.get("uuid") == link.uuid and entry.get("source_url") == link.json_url
        ]
        if not any(verify_log_entry(entry, link) for entry in matching_entries):
            manifest_entries_valid = False

    failure_entries_valid = True
    for entry in failure_added:
        matching_link = next(
            (
                link
                for link in selected
                if entry.get("uuid") == link.uuid and entry.get("source_url") == link.json_url
            ),
            None,
        )
        if matching_link is None or not verify_log_entry(entry, matching_link):
            failure_entries_valid = False

    expected_manifest_additions = len(selected)
    print(f"Raw JSON files verified: {verified}")
    print(
        "Manifest entries verified:"
        f" {manifest_entries_valid and len(manifest_added) >= expected_manifest_additions}"
    )
    if failure_added:
        print(f"Failure log entries verified: {failure_entries_valid}")
    else:
        print("Failure log entries: none")

    if not manifest_entries_valid:
        print("Manifest verification found invalid entries.")
        return 1

    if not failure_entries_valid:
        print("Failure log verification found invalid entries.")
        return 1

    if len(manifest_added) < expected_manifest_additions:
        print("Manifest verification found missing entries.")
        return 1

    return 0


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Discover and download up to five Postmortems.app records."
    )
    parser.add_argument(
        "--limit",
        type=positive_limit,
        default=5,
        help="Maximum number of discovered records to download (default: 5).",
    )
    return parser.parse_args()


def main() -> int:
    """Run the limited real-data collection test."""

    args = parse_args()
    try:
        return collect(args.limit)
    except RuntimeError as exc:
        print(f"Verification failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
