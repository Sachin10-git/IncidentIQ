"""Utilities for creating and verifying the Qdrant client connection."""

from typing import Literal

from httpx import HTTPError
from qdrant_client import QdrantClient
from qdrant_client.common.client_exceptions import QdrantException
from qdrant_client.http.exceptions import ApiException
from qdrant_client.models import Distance, VectorParams

from app.core.config import Settings, get_settings

COLLECTION_NAME = "incidentiq_knowledge"
VECTOR_DIMENSION = 384


class QdrantConnectionError(ConnectionError):
    """Raised when the application cannot connect to Qdrant."""


def create_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    """Create a Qdrant client using the configured Qdrant URL.

    Args:
        settings: Optional application settings. When omitted, project settings
            are loaded from the environment and ``.env`` file.

    Returns:
        A configured Qdrant client instance.
    """

    app_settings = settings or get_settings()
    return QdrantClient(url=app_settings.QDRANT_URL)


def verify_qdrant_connection(
    client: QdrantClient,
    settings: Settings | None = None,
) -> bool:
    """Verify that Qdrant is reachable by querying its collections API.

    Args:
        client: The Qdrant client to verify.
        settings: Optional application settings for an informative URL in errors.

    Returns:
        ``True`` when Qdrant responds successfully.

    Raises:
        QdrantConnectionError: If Qdrant cannot be reached or rejects the request.
    """

    app_settings = settings or get_settings()

    try:
        client.get_collections()
    except (HTTPError, ApiException, QdrantException) as exc:
        raise QdrantConnectionError(
            f"Could not connect to Qdrant at {app_settings.QDRANT_URL}: {exc}"
        ) from exc

    return True


def create_collection_if_not_exists(
    client: QdrantClient,
    collection_name: str = COLLECTION_NAME,
) -> Literal["created", "already_exists"]:
    """Create the IncidentIQ knowledge collection if it does not exist.

    Args:
        client: The Qdrant client used to inspect and create the collection.

    Returns:
        ``"created"`` when the collection was created, or ``"already_exists"``
        when it was left unchanged.

    Raises:
        QdrantConnectionError: If Qdrant cannot inspect or create the collection.
    """

    try:
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError("collection_name must be a non-empty string.")
        collection_name = collection_name.strip()
        if client.collection_exists(collection_name):
            return "already_exists"

        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=VECTOR_DIMENSION,
                distance=Distance.COSINE,
            ),
        )
    except (HTTPError, ApiException, QdrantException) as exc:
        raise QdrantConnectionError(
            f"Could not manage Qdrant collection '{collection_name}': {exc}"
        ) from exc

    return "created"
