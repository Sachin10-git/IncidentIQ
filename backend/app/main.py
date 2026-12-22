"""FastAPI application entry point for IncidentIQ."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.v1.documents import router as documents_router
from app.api.v1.evaluations import router as evaluations_router
from app.api.v1.incidents import router as incidents_router
from app.api.v1.metrics import router as metrics_router


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Application lifecycle hook; no external resources are initialized yet."""

    yield


app = FastAPI(title="IncidentIQ", version="0.1.0", lifespan=lifespan)
app.include_router(incidents_router)
app.include_router(documents_router)
app.include_router(metrics_router)
app.include_router(evaluations_router)


@app.get("/api/health", tags=["health"])
async def health() -> dict[str, str]:
    """Report that the IncidentIQ API process is available."""

    return {"application": "IncidentIQ", "status": "healthy"}
