# IncidentIQ Project Context

## Objective

Build an AI-powered, self-correcting incident investigation platform that
collects and evaluates evidence from GitHub issues, incident postmortems,
technical documentation, runbooks, and synthetic incident scenarios. The goal
is to help investigators understand production incidents with traceable,
relevant evidence.

## Initial architecture

- **Frontend:** Next.js App Router with React, TypeScript, and Tailwind CSS.
- **API:** FastAPI application organized into API, schema, service, and core
  configuration packages.
- **Ingestion:** Source-specific ingestion modules for incident knowledge.
- **Retrieval:** A future Qdrant-backed retrieval layer using BGE embeddings and
  reranking.
- **Orchestration:** A future LangGraph investigation workflow, including
  corrective retrieval behavior.
- **Investigation:** Domain-level investigation components separate from API
  transport and orchestration.
- **Persistence:** SQLite initially, with PostgreSQL as a later migration
  target.
- **Evaluation:** A dedicated area for evaluating investigation and retrieval
  quality.

This scaffold defines package boundaries only. It does not implement a RAG
pipeline, graph nodes, model calls, embeddings, API business logic, or database
behavior.

## Technology stack

| Area | Technology |
| --- | --- |
| Backend | Python 3.11, FastAPI |
| Orchestration | LangGraph |
| Vector database | Qdrant |
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Reranker | `BAAI/bge-reranker-base` |
| LLM | Groq API or Ollama |
| Frontend | Next.js, React, TypeScript |
| Styling | Tailwind CSS |
| Database | SQLite initially; PostgreSQL later |
| Containers | Docker, Docker Compose |
| Testing | Pytest |

## Development phases

1. Establish independently runnable backend and frontend foundations.
2. Define incident and evidence data models and local persistence.
3. Add evidence ingestion for supported sources.
4. Implement vector indexing, retrieval, and reranking.
5. Add LangGraph investigation and corrective retrieval workflows.
6. Connect configurable Groq and Ollama model providers.
7. Build investigation and evidence experiences in the frontend.
8. Add evaluation datasets, quality checks, and operational hardening.

## Configuration and prerequisites

Copy `.env.example` to `.env` to configure integrations when they are introduced.
Docker is needed for the provided Compose setup. A running LLM provider and
credentials are not required for this initial scaffold.
