# IncidentIQ

IncidentIQ is a self-correcting, agentic incident investigation platform. It is
designed to investigate production incidents using evidence from GitHub issues,
postmortems, technical documentation, runbooks, and synthetic incident scenarios.

The initial scaffold separates the FastAPI backend from the Next.js frontend and
provides package boundaries for ingestion, retrieval, graph orchestration,
investigation, persistence, and evaluation. The RAG pipeline, LangGraph nodes,
LLM integrations, embeddings, and API business logic are intentionally not
implemented yet.

## Project layout

- `backend/` — Python 3.11 FastAPI application and tests
- `frontend/` — Next.js App Router application
- `PROJECT_CONTEXT.md` — objectives, architecture, stack, and development phases
- `docker-compose.yml` — local backend, frontend, and Qdrant services

## Run locally

### Backend

From the project root, create and activate a Python 3.11 virtual environment,
then install the backend dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --app-dir backend --reload
```

The FastAPI application is available at `http://localhost:8000`; its interactive
API documentation is at `http://localhost:8000/docs`.

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

The Next.js application is available at `http://localhost:3000`.

### Containers

Copy `.env.example` to `.env`, then run:

```powershell
docker compose up --build
```

The LLM provider, model services, and application integrations are configuration
placeholders at this stage; no API keys are required to run the scaffold.

## Development checks

```powershell
pip install -r requirements-dev.txt
pytest
```

Frontend linting is available with `npm run lint` from `frontend/`.
