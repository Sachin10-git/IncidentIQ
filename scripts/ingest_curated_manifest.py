"""Explicitly ingest a curated technical-document manifest into a named collection."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ingestion.qdrant_ingester import (  # noqa: E402
    QdrantIngestionError,
    ingest_curated_manifest,
)
from app.retrieval.qdrant_store import (  # noqa: E402
    QdrantConnectionError,
    create_qdrant_client,
)


def positive_batch_size(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Batch size must be a positive integer.") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Batch size must be a positive integer.")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest validated technical documents from one explicit manifest."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument(
        "--collection",
        required=True,
        help="Explicit Qdrant target collection; no default collection is assumed.",
    )
    parser.add_argument("--batch-size", type=positive_batch_size, default=32)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    client = create_qdrant_client()
    try:
        result = ingest_curated_manifest(
            client,
            args.manifest,
            collection_name=args.collection,
            batch_size=args.batch_size,
        )
    except (QdrantConnectionError, QdrantIngestionError) as exc:
        print(f"Curated ingestion failed: {exc}")
        return 1
    finally:
        client.close()

    print(f"Collection: {result.collection_name}")
    print(f"Documents: {result.total_documents}")
    print(f"Chunks: {result.total_chunks}")
    print(f"Points upserted: {result.total_points_upserted}")
    print(f"Failed batches: {result.failed_batch_count}")
    print(f"Point count before: {result.point_count_before}")
    print(f"Point count after: {result.point_count_after}")
    print(f"Elapsed seconds: {result.elapsed_seconds:.3f}")
    return int(
        result.failed_batch_count > 0
        or result.total_points_upserted != result.total_chunks
    )


if __name__ == "__main__":
    raise SystemExit(main())
