"""Read-only CLI smoke test for six IncidentIQ Qdrant retrieval queries."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.retrieval.qdrant_store import create_qdrant_client  # noqa: E402
from app.retrieval.retrieval_verifier import retrieve  # noqa: E402

QUERIES = [
    "Payment service returning HTTP 500 errors after a deployment.",
    "Database connection pool exhaustion and application connection leaks.",
    "Kubernetes pods repeatedly entering CrashLoopBackOff.",
    "Prometheus failing to scrape application metrics.",
    "Grafana dashboard displaying incorrect metric values.",
    "Two services experiencing similar HTTP 5xx errors but having different underlying causes.",
]


def positive_top_k(value: str) -> int:
    """Parse a positive top-k value."""

    try:
        top_k = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Top-k must be a positive integer.") from exc
    if top_k <= 0:
        raise argparse.ArgumentTypeError("Top-k must be a positive integer.")
    return top_k


def truncate(text: object, limit: int = 220) -> str:
    """Truncate evidence text for readable CLI output."""

    if not isinstance(text, str):
        return ""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def parse_args() -> argparse.Namespace:
    """Parse retrieval CLI arguments."""

    parser = argparse.ArgumentParser(
        description="Run read-only retrieval verification for IncidentIQ."
    )
    parser.add_argument(
        "--top-k",
        type=positive_top_k,
        default=5,
        help="Number of results per query (default: 5).",
    )
    parser.add_argument(
        "--expected-point-count",
        type=int,
        default=154,
        help="Expected collection point count (default: 154).",
    )
    return parser.parse_args()


def main() -> int:
    """Execute the six retrieval smoke queries."""

    args = parse_args()
    client = create_qdrant_client()
    try:
        for query in QUERIES:
            print(f"\nQuery: {query}")
            try:
                results = retrieve(
                    query,
                    client=client,
                    top_k=args.top_k,
                    expected_point_count=args.expected_point_count,
                )
            except Exception as exc:
                print(f"Retrieval failed: {exc}")
                return 1

            print(f"Number of results: {len(results)}")
            if not results:
                print("No matching points returned.")
                continue

            for result in results:
                payload = result.payload
                print(
                    f"  Rank: {result.rank}\n"
                    f"  Score: {result.score:.6f}\n"
                    f"  Document ID: {result.document_id}\n"
                    f"  Chunk ID: {result.chunk_id}\n"
                    f"  Source type: {result.source_type}\n"
                    f"  Service: {payload.get('service')}\n"
                    f"  Component: {payload.get('component')}\n"
                    f"  Environment: {payload.get('environment')}\n"
                    f"  Evidence: {truncate(payload.get('text'))}"
                )
    finally:
        client.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
