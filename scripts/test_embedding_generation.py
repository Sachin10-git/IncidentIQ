"""Read-only smoke test for batch incident-document embedding generation."""

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ingestion.chunker import ChunkingConfig, chunk_document, count_tokens  # noqa: E402
from app.ingestion.embedder import (  # noqa: E402
    EMBEDDING_DIMENSION,
    generate_embedding,
    generate_embeddings_batch,
)
from app.ingestion.parsers.github_issue_parser import parse_github_issue_record  # noqa: E402
from app.ingestion.parsers.postmortem_parser import parse_postmortem_record  # noqa: E402
from app.ingestion.parsers.synthetic_parser import parse_synthetic_scenario_directory  # noqa: E402
from app.schemas.document import NormalizedDocument  # noqa: E402

RAW_POSTMORTEMS = PROJECT_ROOT / "data" / "raw" / "postmortems"
RAW_GITHUB_ISSUES = PROJECT_ROOT / "data" / "raw" / "github_issues"
SYNTHETIC_SCENARIOS = PROJECT_ROOT / "data" / "synthetic" / "scenarios"


def positive_batch_size(value: str) -> int:
    """Parse a positive batch size."""

    try:
        batch_size = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Batch size must be a positive integer.") from exc
    if batch_size <= 0:
        raise argparse.ArgumentTypeError("Batch size must be a positive integer.")
    return batch_size


def load_documents() -> list[NormalizedDocument]:
    """Load and normalize all existing source records."""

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


def vector_norm(vector: Sequence[float]) -> float:
    """Calculate the Euclidean norm of a vector."""

    return math.sqrt(sum(value * value for value in vector))


def validate_vectors(
    vectors: list[list[float]],
    chunk_ids: list[str],
    chunk_texts: list[str],
    chunk_config: ChunkingConfig,
) -> dict[str, object]:
    """Validate vector shape, values, chunk mapping and input limits."""

    dimensions_valid = all(len(vector) == EMBEDDING_DIMENSION for vector in vectors)
    finite_valid = all(math.isfinite(value) for vector in vectors for value in vector)
    normalized_valid = all(abs(vector_norm(vector) - 1.0) <= 0.01 for vector in vectors)
    unique_chunk_ids = len(set(chunk_ids)) == len(chunk_ids)
    no_missing_ids = len(vectors) == len(chunk_ids)
    token_limits_valid = all(count_tokens(text, chunk_config) <= 512 for text in chunk_texts)

    norms = [vector_norm(vector) for vector in vectors]
    return {
        "vector_count": len(vectors),
        "dimensions_valid": dimensions_valid,
        "finite_valid": finite_valid,
        "normalized_valid": normalized_valid,
        "unique_chunk_ids": unique_chunk_ids,
        "chunk_mapping_valid": no_missing_ids,
        "token_limits_valid": token_limits_valid,
        "norm_min": min(norms, default=0.0),
        "norm_max": max(norms, default=0.0),
        "norm_median": statistics.median(norms) if norms else 0.0,
    }


def parse_args() -> argparse.Namespace:
    """Parse smoke-test arguments."""

    parser = argparse.ArgumentParser(
        description="Verify read-only batch embedding generation for IncidentIQ chunks."
    )
    parser.add_argument(
        "--batch-size",
        type=positive_batch_size,
        default=16,
        help="Batch size passed to the existing embedding function (default: 16).",
    )
    parser.add_argument(
        "--individual-consistency",
        action="store_true",
        help="Compare batch vectors with individual embedding calls.",
    )
    return parser.parse_args()


def main() -> int:
    """Generate and verify in-memory embeddings for all actual chunks."""

    args = parse_args()
    chunk_config = ChunkingConfig()
    documents = load_documents()

    chunks = [chunk for document in documents for chunk in chunk_document(document, chunk_config)]
    chunk_texts = [chunk.text for chunk in chunks]
    chunk_ids = [chunk.chunk_id for chunk in chunks]

    start = time.perf_counter()
    vectors = generate_embeddings_batch(
        chunk_texts,
        batch_size=args.batch_size,
    )
    elapsed = time.perf_counter() - start

    validation = validate_vectors(
        vectors,
        chunk_ids,
        chunk_texts,
        chunk_config,
    )

    consistency_valid = True
    consistency_max_error = 0.0
    if args.individual_consistency:
        individual_vectors = [generate_embedding(text) for text in chunk_texts]
        if len(individual_vectors) == len(vectors):
            for batch_vector, individual_vector in zip(
                vectors,
                individual_vectors,
                strict=True,
            ):
                error = max(
                    (
                        abs(batch_value - individual_value)
                        for batch_value, individual_value in zip(
                            batch_vector,
                            individual_vector,
                            strict=True,
                        )
                    ),
                    default=0.0,
                )
                consistency_max_error = max(consistency_max_error, error)
        consistency_valid = consistency_max_error <= 0.0005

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

    print(f"Normalized documents: {len(documents)}")
    for source_type in ("postmortem", "github_issue", "synthetic"):
        print(
            f"{source_type}: documents={counts_by_source[source_type]} "
            f"chunks={chunk_counts_by_source[source_type]}"
        )
    print(f"Chunks: {len(chunks)}")
    print(f"Vectors: {validation['vector_count']}")
    print(f"Dimensions: {EMBEDDING_DIMENSION}")
    print(f"Batch size: {args.batch_size}")
    print(f"Elapsed seconds: {elapsed:.3f}")
    print(f"Norm range: {validation['norm_min']:.6f} to {validation['norm_max']:.6f}")
    print(f"Median norm: {validation['norm_median']:.6f}")
    print(f"Dimensions valid: {validation['dimensions_valid']}")
    print(f"Finite values valid: {validation['finite_valid']}")
    print(f"Normalized vectors valid: {validation['normalized_valid']}")
    print(f"Unique chunk IDs: {validation['unique_chunk_ids']}")
    print(f"Chunk mapping valid: {validation['chunk_mapping_valid']}")
    print(f"Input token limits valid: {validation['token_limits_valid']}")
    if args.individual_consistency:
        print(f"Batch/individual max error: {consistency_max_error:.8f}")
        print(f"Batch/individual consistent: {consistency_valid}")

    success = (
        len(chunks) == len(vectors)
        and len(vectors) == len(chunk_ids)
        and validation["dimensions_valid"]
        and validation["finite_valid"]
        and validation["normalized_valid"]
        and validation["unique_chunk_ids"]
        and validation["chunk_mapping_valid"]
        and validation["token_limits_valid"]
        and consistency_valid
    )
    print(f"Overall validation: {'PASSED' if success else 'FAILED'}")

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
