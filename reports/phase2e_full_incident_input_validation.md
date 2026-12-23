# IncidentIQ Stage 2E — Full Incident Input Validation

- Mode: `read_only_staging_retrieval_no_generation`
- Target collection: `incidentiq_kafka_staging`
- Scenarios: 6
- LLM calls: 0
- SQLite writes: 0
- Qdrant writes: 0

This report uses controlled synthetic incident inputs, not production incidents or ground truth.
Retrieval and reranker scores are ranking signals, not probabilities.

| Scenario | Status | Classification | Corrections | Abstained | Total ms |
|---|---|---|---:|---|---:|
| INC-TEST-01 | measured_retrieval_only | ambiguous | 1 | True | 41572.80 |
| INC-TEST-02 | measured_retrieval_only | ambiguous | 1 | True | 36694.43 |
| INC-TEST-03 | measured_retrieval_only | ambiguous | 1 | True | 31180.04 |
| INC-TEST-04 | measured_retrieval_only | ambiguous | 1 | True | 17643.41 |
| INC-TEST-05 | measured_retrieval_only | ambiguous | 2 | True | 24393.32 |
| INC-TEST-06 | measured_retrieval_only | ambiguous | 1 | True | 15757.69 |

## Limitations

- Generation and generated-report verification are intentionally not run.
- A dry run validates the manifest only; retrieval values are unavailable.
- Executing retrieval requires the local staging collection and local model artifacts.
