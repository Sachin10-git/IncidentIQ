"""Read-only integration smoke test for normalized document chunking."""

import json
import statistics
import sys
from pathlib import Path
from uuid import UUID

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ingestion.chunker import ChunkingConfig, chunk_document  # noqa: E402
from app.ingestion.parsers.github_issue_parser import parse_github_issue_record  # noqa: E402
from app.ingestion.parsers.postmortem_parser import parse_postmortem_record  # noqa: E402
from app.ingestion.parsers.synthetic_parser import parse_synthetic_scenario_directory  # noqa: E402
from app.schemas.document import NormalizedDocument  # noqa: E402

RAW_POSTMORTEMS = PROJECT_ROOT / "data" / "raw" / "postmortems"
RAW_GITHUB_ISSUES = PROJECT_ROOT / "data" / "raw" / "github_issues"
SYNTHETIC_SCENARIOS = PROJECT_ROOT / "data" / "synthetic" / "scenarios"


def percentile(values: list[int], fraction: float) -> float:
    """Calculate an interpolated percentile."""

    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    remainder = position - lower
    return ordered[lower] * (1 - remainder) + ordered[upper] * remainder


def load_documents() -> list[NormalizedDocument]:
    """Load existing records through their source parsers."""

    documents: list[NormalizedDocument] = []

    for path in sorted(RAW_POSTMORTEMS.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        documents.append(parse_postmortem_record(raw))

    for path in sorted(RAW_GITHUB_ISSUES.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        documents.append(parse_github_issue_record(raw))

    for scenario_dir in sorted(SYNTHETIC_SCENARIOS.glob("INC-*")):
        documents.extend(parse_synthetic_scenario_directory(scenario_dir))

    return documents


def main() -> int:
    """Run the read-only chunking integration smoke test."""

    config = ChunkingConfig()
    documents = load_documents()
    chunks = [chunk for document in documents for chunk in chunk_document(document, config)]

    counts_by_source = {
        "postmortem": len(
            [document for document in documents if document.source_type == "postmortem"]
        ),
        "github_issue": len(
            [document for document in documents if document.source_type == "github_issue"]
        ),
        "synthetic": len(
            [document for document in documents if document.source_type == "synthetic"]
        ),
    }
    chunk_counts_by_source = {
        "postmortem": len([chunk for chunk in chunks if chunk.source_type == "postmortem"]),
        "github_issue": len([chunk for chunk in chunks if chunk.source_type == "github_issue"]),
        "synthetic": len([chunk for chunk in chunks if chunk.source_type == "synthetic"]),
    }

    token_counts = [chunk.token_count for chunk in chunks]
    over_limit = [chunk for chunk in chunks if chunk.token_count > 480]

    print(f"Normalized documents: {len(documents)}")
    for source_type in ("postmortem", "github_issue", "synthetic"):
        print(
            f"{source_type}: documents={counts_by_source[source_type]} "
            f"chunks={chunk_counts_by_source[source_type]}"
        )

    if token_counts:
        print(
            "Chunk tokens:"
            f" min={min(token_counts)}"
            f" median={statistics.median(token_counts):.1f}"
            f" average={statistics.mean(token_counts):.1f}"
            f" p75={percentile(token_counts, 0.75):.1f}"
            f" p90={percentile(token_counts, 0.90):.1f}"
            f" max={max(token_counts)}"
        )
    print(f"Chunks over 480 tokens: {len(over_limit)}")

    document_ids = {document.document_id for document in documents}
    represented_ids = {chunk.document_id for chunk in chunks}
    missing_ids = sorted(document_ids - represented_ids)
    print(f"Missing source documents: {len(missing_ids)}")

    deterministic = True
    for document in documents:
        first = chunk_document(document, config)
        second = chunk_document(document, config)
        if [chunk.chunk_id for chunk in first] != [chunk.chunk_id for chunk in second]:
            deterministic = False
            break
    print(f"Deterministic chunk IDs: {deterministic}")

    qdrant_ids_valid = True
    qdrant_ids_unique = len({chunk.qdrant_point_id for chunk in chunks}) == len(chunks)
    for chunk in chunks:
        try:
            if str(UUID(chunk.qdrant_point_id)) != chunk.qdrant_point_id:
                qdrant_ids_valid = False
                break
        except (ValueError, AttributeError):
            qdrant_ids_valid = False
            break
    print(f"Qdrant UUIDs valid: {qdrant_ids_valid}")
    print(f"Qdrant UUIDs unique: {qdrant_ids_unique}")

    ground_truth_files = list(SYNTHETIC_SCENARIOS.glob("INC-*/ground_truth.json"))
    ground_truth_in_chunks = any(
        "ground_truth" in str(chunk.source_metadata).lower() for chunk in chunks
    )
    print(f"Ground-truth files found: {len(ground_truth_files)}")
    print(f"Ground-truth included in chunks: {ground_truth_in_chunks}")

    if (
        over_limit
        or missing_ids
        or not deterministic
        or ground_truth_in_chunks
        or not qdrant_ids_valid
        or not qdrant_ids_unique
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
