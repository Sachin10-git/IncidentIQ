# IncidentIQ

IncidentIQ is an incident investigation platform designed to investigate
production incidents using evidence from GitHub issues, postmortems, technical
documentation, runbooks, and synthetic incident scenarios.

The project separates the FastAPI backend from the Next.js frontend. The
conventional Phase 2 Naive RAG services are implemented as Python modules; no
investigation API endpoint or frontend flow is exposed yet.

## Project layout

- `backend/` — Python 3.11 FastAPI application and tests
- `frontend/` — Next.js App Router application
- `PROJECT_CONTEXT.md` — objectives, architecture, stack, and development phases
- `docker-compose.yml` — local backend, frontend, and Qdrant services

## Phase 2 Naive RAG baseline

The backend composes query embedding, read-only Qdrant retrieval, prompt
construction, configured LLM generation, evidence citation validation, and
SQLite investigation persistence. Automated tests use mocks. Live evaluation
requires an explicit `--execute-live` flag; see
[`docs/NAIVE_RAG_BASELINE.md`](docs/NAIVE_RAG_BASELINE.md) for configuration,
metrics, and Windows commands. No live evaluation results are claimed here.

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

Live LLM evaluation requires local provider configuration; no API key is needed
for the dry-run or automated mocked test suite.

## Development checks

```powershell
pip install -r requirements-dev.txt
pytest
```

Frontend linting is available with `npm run lint` from `frontend/`.
