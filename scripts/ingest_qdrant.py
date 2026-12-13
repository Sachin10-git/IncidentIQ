"""CLI entry point for a batched Qdrant ingestion review run."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ingestion.qdrant_ingester import ingest_project_dataset  # noqa: E402
from app.retrieval.qdrant_store import create_qdrant_client  # noqa: E402


def positive_batch_size(value: str) -> int:
    """Parse a positive batch size."""

    try:
        batch_size = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Batch size must be a positive integer.") from exc
    if batch_size <= 0:
        raise argparse.ArgumentTypeError("Batch size must be a positive integer.")
    return batch_size


def parse_args() -> argparse.Namespace:
    """Parse Qdrant ingestion CLI arguments."""

    parser = argparse.ArgumentParser(
        description="Load normalized evidence chunks into the local Qdrant collection."
    )
    parser.add_argument(
        "--batch-size",
        type=positive_batch_size,
        default=32,
        help="Number of points per upsert batch (default: 32).",
    )
    return parser.parse_args()


def main() -> int:
    """Run live ingestion only when explicitly invoked by the user."""

    args = parse_args()
    client = create_qdrant_client()
    try:
        result = ingest_project_dataset(
            client,
            PROJECT_ROOT,
            batch_size=args.batch_size,
        )
    except Exception as exc:
        print(f"Ingestion failed: {exc}")
        return 1
    finally:
        client.close()

    print(f"Documents processed: {result.total_documents}")
    print(f"Chunks generated: {result.total_chunks}")
    print(f"Embeddings generated: {result.total_embeddings}")
    print(f"Points upserted: {result.total_points_upserted}")
    print(f"Failed batches: {result.failed_batch_count}")
    print(f"Collection: {result.collection_name}")
    print(f"Embedding dimension: {result.embedding_dimension}")
    print(f"Batch size: {result.batch_size}")
    print(f"Elapsed seconds: {result.elapsed_seconds:.3f}")

    if result.failed_batch_count > 0:
        return 1
    if result.total_points_upserted != result.total_chunks:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
