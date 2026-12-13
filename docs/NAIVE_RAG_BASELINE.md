# IncidentIQ Naive RAG Baseline

## Scope and execution flow

The baseline is a synchronous, provider-independent Python service with this fixed flow:

1. `NaiveRAGPipeline.run()` accepts the verbatim incident query and optional structured context.
2. The shared BGE query embedder produces one normalized query vector.
3. The read-only retrieval service validates the existing Qdrant collection and uses that vector to fetch top-K evidence.
4. The existing prompt builder formats evidence in retrieval order and applies its configured token budget.
5. The configured LLM generation service is called only when at least one evidence item is included in the prompt.
6. The existing citation handler resolves model references only against prompt-included retrieval evidence.
7. The SQLite investigation repository stores the result and stage timings.
8. The service returns a structured `InvestigationResponse`.

The orchestration is in `backend/app/services/naive_rag.py`; evaluation-only code is in
`backend/app/evaluation/naive_rag.py`. The live runner is
`scripts/run_naive_rag_evaluation.py`. This baseline does not add an API route, frontend,
reranker, query rewrite, corrective retrieval, or workflow framework.

An investigation with no retrieved evidence (or no evidence admitted by the prompt budget)
gets an explicit insufficient-evidence answer. The LLM is skipped, and the result is still
stored with a no-citation summary. Database status is `completed` for that handled outcome;
the returned API-independent response status is `insufficient_evidence`.

## Evaluation dataset and ground-truth isolation

The fixed manifest `backend/app/evaluation/naive_rag_manifest.json` contains six representative
queries, one for each existing synthetic scenario `INC-001` through `INC-006`. The manifest
contains no relevant document IDs or root-cause statements. The evaluation module invokes the
pipeline with only each query; only after the run returns does the evaluation layer read that
scenario's `ground_truth.json` to calculate retrieval metrics. Ground truth is not passed to
embedding, Qdrant, prompt construction, generation, or investigation persistence.

Automatic metrics:

- **Recall@K:** unique relevant document IDs found in the retrieved top K divided by unique
  relevant document IDs for that query; macro mean across cases.
- **Citation validity rate:** valid citation occurrences divided by all extracted valid and
  invalid citation occurrences. It is `N/A` when there are no extracted citation occurrences.
- **Answer completion rate:** completed non-empty generations divided by attempted generations.
  No-evidence runs do not count as attempts; provider failures do.
- **Latency:** arithmetic mean of available retrieval, generation, and total pipeline durations.
- **Failed investigations:** count of responses whose investigation status is `failed`.

These metrics do not measure root-cause accuracy, answer correctness, grounding faithfulness,
or hallucination reduction. Those require separate, documented human review or a defensible
evaluation protocol. No live baseline results are included here: automated checks use mocks,
and live Groq evaluation has not been run.

## Timing and persistence

`PipelineTimer` uses `time.perf_counter()` and records embedding, retrieval, prompt construction,
generation, citation validation, persistence, and total duration independently. Total duration is
measured by the timer itself, not by adding stage durations. The total includes the first SQLite
write; one follow-up SQLite update stores the measured persistence and total values. The duration
of this bookkeeping update is not included in the stored total, avoiding a self-referential
measurement loop.

Errors are returned as failed investigation responses when a run record can be persisted. Error
messages are sanitized, and provider exception details are omitted for LLM failures. If initial
persistence fails, the pipeline raises an explicit persistence error and does not report a saved
run. If the final latency update fails after initial creation, it raises an error identifying that
the row was created but its final timing update failed.

## Configuration and commands (Windows CMD)

Run from the project root. Use Python 3.11 virtual environment and dependencies already installed
for the project. Live mode requires local `.env` values for `LLM_PROVIDER=groq`, `GROQ_API_KEY`,
`GROQ_MODEL`, `LLM_REQUEST_TIMEOUT`, `QDRANT_URL`, and `DATABASE_URL`. The runner checks provider
and key presence without printing the key. It uses the configured SQLite database and only reads
Qdrant points through the existing retrieval service.

Dry-run checks the six cases without loading a model, connecting to Qdrant, calling Groq, or writing
the database:

```cmd
cd /d C:\Users\SACHIN\Desktop\IncidentIQ
backend\.venv\Scripts\python.exe scripts\run_naive_rag_evaluation.py
```

Automated verification (mocked Qdrant and Groq; no live calls):

```cmd
cd /d C:\Users\SACHIN\Desktop\IncidentIQ
backend\.venv\Scripts\python.exe -m pytest backend\tests
backend\.venv\Scripts\ruff.exe check .
git diff --check
```

Only after explicit approval, run one live scenario first:

```cmd
cd /d C:\Users\SACHIN\Desktop\IncidentIQ
backend\.venv\Scripts\python.exe scripts\run_naive_rag_evaluation.py --execute-live --scenario INC-001
```

After reviewing that run, the six-scenario live evaluation can be run explicitly:

```cmd
cd /d C:\Users\SACHIN\Desktop\IncidentIQ
backend\.venv\Scripts\python.exe scripts\run_naive_rag_evaluation.py --execute-live
```

Live mode writes a JSON report under `reports/` and persists investigation records to the
configured SQLite database. It never writes, updates, or deletes Qdrant points. Do not use
`--execute-live` without approval. The runner defaults to dry-run when the flag is omitted.

## Limitations

- A provider/network failure is recorded as an attempted but incomplete answer generation.
- If SQLite itself is unavailable, no failed record can be guaranteed; the service raises a clear
  persistence exception.
- Evaluation is fixed to six synthetic query cases and document-ID recall; it is not a broad
  production benchmark.
- Citation validity confirms evidence-ID provenance only, not whether a citation supports a
  particular claim.
- Live Groq and Qdrant performance results remain unmeasured until the explicitly approved run.
