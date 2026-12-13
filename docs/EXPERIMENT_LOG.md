# IncidentIQ Experiment Log

This file is the cumulative record of retrieval experiments for IncidentIQ.
Append each new run with its run identifier, date (when known), configuration,
measured results, failures, and interpretation. Do not replace earlier entries
or revise measurements silently. Corrections should be appended as dated or
identified amendments that point to the original entry.

## Objective

Measure whether the optional `BAAI/bge-reranker-base` cross-encoder improves the
ordering of IncidentIQ evidence over the raw Qdrant candidate ranking. The raw
retriever is the comparison baseline. Reranking receives the same query and
candidate-pool size and returns its top K. Runs avoid LLM generation so the
retrieval comparison is independent of answer generation.

## Evaluation methodology

- Use the fixed six-query manifest in
  `backend/app/evaluation/naive_rag_manifest.json`; an individual scenario can
  be analyzed separately when its run is explicitly identified.
- For each query, obtain the raw candidate pool and the reranked candidate
  ordering using the configured candidate K. Compare the first final K results
  from each ordering.
- Load scenario ground truth only in the evaluation layer after retrieval.
  Ground-truth labels are not passed to query embedding, Qdrant, or reranking.
- Keep raw and reranked results, rankings, labels, and timings together per
  scenario. Aggregate multi-scenario metrics are macro averages over scenarios
  with available labels.
- Timing is measured around each retrieval path separately. Reranked-path
  timing includes candidate retrieval and cross-encoder scoring. Cold model
  initialization or download effects must be reported separately from warm
  runs when those measurements are available.
- Relevance labels currently identify documents. The evaluator projects each
  relevant document label onto every retrieved chunk whose parent
  `document_id` matches. These are **projected document-level judgments**, not
  independently annotated chunk relevance. Multiple chunks from one relevant
  document can therefore each receive a positive judgment.
- These automatic retrieval metrics do not establish answer correctness,
  root-cause accuracy, or hallucination reduction.

## Metric definitions

- **Precision@K:** number of relevant projected chunk judgments in the first K
  results divided by K. K remains the denominator when fewer than K results
  are returned.
- **Reciprocal rank (per query):** `1 / rank` of the first relevant result; 0
  when no relevant result is present. **MRR** is the arithmetic mean of
  reciprocal rank across evaluated queries.
- **nDCG@K:** binary-gain discounted cumulative gain through rank K, divided by
  ideal DCG for the available projected judgments. Rank `i` contributes
  `relevance / log2(i + 1)`. A query with no relevant judged results has nDCG
  0; metrics are unavailable when relevance labels are missing.
- **Retrieval latency:** elapsed milliseconds for the retrieval path. Raw
  latency covers candidate embedding and Qdrant candidate search. Reranked
  latency covers those operations plus cross-encoder scoring. Latency is a
  measured duration, not a quality metric; cold and warm observations should
  not be conflated.

## Raw versus reranked comparison

| Run / scenario | Reranker | Candidate K | Final K | Path | Precision@5 | MRR | nDCG@5 | Latency (ms) | Status |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| INC-001 first live comparison (run date not recorded) | None (raw Qdrant) | 20 | 5 | Raw | 0.60 | 1.00 | 0.946902 | 5017.862 | Measured; first-run comparison |
| INC-001 first live comparison (run date not recorded) | `BAAI/bge-reranker-base` | 20 | 5 | Reranked | 0.60 | 1.00 | 0.852928 | 101296.631 | Measured; first-run comparison |
| INC-001 cached-model comparison (date not recorded; new Python process) | `BAAI/bge-reranker-base` | 20 | 5 | Reranked | 0.60 | 1.00 | 0.852928 | 8747.99 | Measured; model weights already downloaded |
| INC-001 cached-model comparison (date not recorded; same-process warm run) | `BAAI/bge-reranker-base` | 20 | 5 | Reranked | 0.60 | 1.00 | 0.852928 | 8358.98 | Measured; current cached-model latency reference |

## Experiment entries

### INC-001 - first live raw versus reranked comparison

- **Run date:** Not recorded in the supplied run results.
- **Scenario:** INC-001.
- **Reranker:** `BAAI/bge-reranker-base`.
- **Candidate K / final K:** 20 / 5.
- **Generation:** Not part of this retrieval comparison.
- **Measured results:** See the two INC-001 rows in the comparison table above.
- **Ranking observation:** An unrelated INC-006 report was promoted to reranked
  position 2. This is a specific observed ordering issue, not a general
  conclusion about all scenarios.
- **Latency qualification at the time of this run:** Model
  initialization/download effects had not been isolated from reranked latency,
  and warm-run latency was pending. The subsequent cached-model section below
  records the same-process INC-001 measurement.
- **Interpretation:** On this scenario, reranking did not change Precision@5 or
  MRR, and measured nDCG@5 was lower than raw retrieval. The cold/first-run
  latency is substantially higher for the reranked path, but its steady-state
  cost is not yet established. This run does not demonstrate a reranking
  improvement.
- **Pending at the time of this first comparison:** Warm-run comparison and
  results across all six scenarios. The cached-model measurements below update
  the warm-run status. The six-scenario pending status was superseded by the
  completed comparison entry below.

### INC-001 - subsequent cached-model comparisons

- **Run date:** Not recorded in the supplied run results.
- **Scenario:** INC-001.
- **Reranker:** `BAAI/bge-reranker-base`.
- **Candidate K / final K:** 20 / 5.
- **Measurements:** A comparison in a new Python process took 8747.99 ms; a
  second comparison in the same process took 8358.98 ms. Both returned
  Precision@5 0.60, MRR 1.00, and nDCG@5 0.852928.
- **Model cache qualification:** Model weights were already downloaded, so
  these measurements exclude the original download-heavy initialization. The
  same-process second comparison is the current cached-model latency reference.
- **Pending at the time of this entry:** A six-scenario comparison; completed
  measurements are appended below. This pending status was superseded by the
  completed six-scenario entry.

## Future experiment runs

Append a new entry for every run. Include the run date or state that it was not
recorded, scenario set, query/manifest version, reranker model, candidate K,
final K, per-path metrics, per-path latency, and whether model loading was cold
or warm. Preserve prior measurements even when a later run corrects or
supersedes an interpretation.

| Run ID / date | Scenario set | Configuration | Results | Status |
| --- | --- | --- | --- | --- |
| INC-001 first live comparison / date not recorded | INC-001 | Candidate K 20; final K 5; `BAAI/bge-reranker-base` | Recorded above | Measured; cold/warm split pending |
| INC-001 cached-model comparison / date not recorded | INC-001 | Candidate K 20; final K 5; weights already downloaded | New process: 8747.99 ms; same-process warm: 8358.98 ms; metrics unchanged | Measured; same-process value is current cached-model latency reference |
| Six-scenario raw versus reranked comparison | INC-001 to INC-006 | To be recorded with run | Not available | Pending at time of earlier entry; superseded by completed entry below |
| Six-scenario Phase 3 retrieval comparison / date not recorded | INC-001 to INC-006 | Candidate K 20; final K 5; `BAAI/bge-reranker-base` | Aggregate metrics and per-scenario MRR/nDCG appended below | Measured |

## Failure analysis

Record candidate-pool misses, relevant results below final K, and irrelevant
results ranked ahead of relevant evidence here. Include the scenario, path
(raw or reranked), affected document/chunk IDs, and the labels used. Do not
classify failures when labels are unavailable. Projected document labels must
be identified as such in every analysis.

For the INC-001 first live comparison, the supplied observed issue is the
unrelated INC-006 report at reranked position 2. No other failure counts or
failure-analysis output were supplied for this run.

## Observations and final conclusions

### Current observations

- INC-001 has equal raw and reranked Precision@5 (0.60) and MRR (1.00).
- INC-001 reranked nDCG@5 (0.852928) is below raw nDCG@5 (0.946902).
- The unrelated INC-006 report at reranked position 2 warrants review in the
  multi-scenario comparison.
- Reranked first-run latency is recorded, but model initialization/download
  effects have not been isolated.
- Subsequent INC-001 reranked comparisons with model weights already
  downloaded measured 8747.99 ms in a new process and 8358.98 ms in the same
  process. The same-process warm measurement is the current cached-model
  latency reference; its Precision@5, MRR, and nDCG@5 match the prior reranked
  measurements.
- The six-scenario evaluation was pending when this observation was first
  recorded; that status was superseded by the completed results below.

### Current conclusion

No reranking improvement has been established. This conclusion is limited to
the measured INC-001 runs and the current document-label-to-chunk projection.
The same-process INC-001 cached-model latency reference is 8358.98 ms. At the
time of this conclusion, six-scenario results were pending; that status was
superseded by the completed six-scenario results below. Retain prior
interpretations for traceability.

### INC-001 to INC-006 - completed Phase 3 retrieval comparison

- **Run date:** Not provided.
- **Reranker:** `BAAI/bge-reranker-base`.
- **Candidate pool / final K:** 20 / 5.
- **Scenarios:** INC-001 through INC-006.
- **Relevance basis:** Existing document-level labels projected onto retrieved
  chunks by parent document ID. These are not independently annotated
  chunk-level relevance judgments.

#### Measured aggregate results

| Path | Precision@5 | MRR | nDCG@5 | Mean latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| Raw retrieval | 0.433333 | 1.000000 | 0.977771 | 2012.38 |
| Reranked retrieval | 0.433333 | 0.783333 | 0.782845 | 8776.52 |

Aggregate percentage change (reranked versus raw): Precision@5 **0%**, MRR
**-21.67%**, nDCG@5 **-19.94%**, and mean latency **+336.14%**. The 8358.98 ms
cached-model value elsewhere in this log is the same-process INC-001
measurement; **8776.52 ms is the six-scenario reranked mean latency** recorded
in this table.

#### Measured per-scenario ranking metrics

| Scenario | MRR raw | MRR reranked | nDCG@5 raw | nDCG@5 reranked |
| --- | ---: | ---: | ---: | ---: |
| INC-001 | 1.00 | 1.00 | 0.946902 | 0.852928 |
| INC-002 | 1.00 | 1.00 | 1.000000 | 0.982892 |
| INC-003 | 1.00 | 1.00 | 1.000000 | 1.000000 |
| INC-004 | 1.00 | 1.00 | 1.000000 | 0.850345 |
| INC-005 | 1.00 | 0.50 | 0.919721 | 0.624051 |
| INC-006 | 1.00 | 0.20 | 1.000000 | 0.386853 |

#### Interpretation

- Mean Precision@5 was unchanged at 0.433333.
- Mean MRR decreased from 1.000000 to 0.783333.
- Mean nDCG@5 decreased from 0.977771 to 0.782845.
- Mean measured latency increased from 2012.38 ms (about 2.01 seconds) to
  8776.52 ms (about 8.78 seconds).
- Aggregate percentage changes were Precision@5 0%, MRR -21.67%, nDCG@5
  -19.94%, and mean latency +336.14% (reranked versus raw).
- INC-006 and INC-005 had the largest observed ranking regressions: their
  reranked nDCG@5 values were 0.386853 and 0.624051, respectively, compared
  with raw values of 1.000000 and 0.919721. Their MRR also fell to 0.20 and
  0.50.
- No retrieval improvement was demonstrated in this experiment. This is a
  preliminary result limited to these six scenarios and projected
  document-level labels; it does not establish that reranking is universally
  ineffective.

### INC-001 to INC-006 - retrieval failure analysis

- **Run date:** Not provided.
- **Configuration:** `BAAI/bge-reranker-base`; candidate pool 20; final K 5.
- **Label basis:** Document-level relevance labels projected onto chunks by
  parent document ID. These findings are not based on independent chunk-level
  labels.
- **Candidate-pool misses:** Shared by the raw and reranked paths because both
  use the same candidate set.

| Scenario | Relevant documents missing from candidate pool |
| --- | --- |
| INC-001 | None |
| INC-002 | None |
| INC-003 | `SYN-INC003-CONFIG-001`, `SYN-INC003-DEPLOY-001` |
| INC-004 | None |
| INC-005 | None |
| INC-006 | `SYN-INC006-CONFIG-001`, `SYN-INC006-RUNBOOK-001` |

#### Relevant documents below top-5

| Scenario | Raw | Reranked |
| --- | --- | --- |
| INC-001 | None | None |
| INC-002 | None | None |
| INC-003 | `SYN-INC003-PODLOGS-001` | `SYN-INC003-PODLOGS-001` |
| INC-004 | `SYN-INC004-CONFIG-001`, `SYN-INC004-RUNBOOK-001` | `SYN-INC004-REPORT-001`, `SYN-INC004-RUNBOOK-001` |
| INC-005 | `SYN-INC005-LOGS-001`, `SYN-INC005-METADATA-001` | `SYN-INC005-LOGS-001`, `SYN-INC005-METADATA-001` |
| INC-006 | `SYN-INC006-IDENTITY-LOGS-001` | `SYN-INC006-REPORT-001` |

#### Irrelevant documents ranked above relevant evidence

| Scenario | Raw | Reranked |
| --- | --- | --- |
| INC-001 | `SYN-INC001-RUNBOOK-001`, `SYN-INC005-WRONG-001` | `SYN-INC001-HIST-001`, `SYN-INC006-REPORT-001` |
| INC-002 | None | `SYN-INC002-HIST-001` |
| INC-003 | `SYN-INC003-RUNBOOK-001`, `github_issue:kubernetes/kubernetes:144876` | `SYN-INC003-RUNBOOK-001`, `github_issue:kubernetes/kubernetes:144876` |
| INC-004 | `SYN-INC004-HIST-001`, `SYN-INC005-LOGS-001`, `github_issue:prometheus/prometheus:20776`, `github_issue:prometheus/prometheus:20780`, `github_issue:prometheus/prometheus:20815` | `SYN-INC004-HIST-001`, `SYN-INC005-LOGS-001`, `github_issue:prometheus/prometheus:20780`, `github_issue:prometheus/prometheus:20815` |
| INC-005 | `SYN-INC005-WRONG-001`, `github_issue:grafana/grafana:140253`, `github_issue:grafana/grafana:140275`, `github_issue:grafana/grafana:140301`, `github_issue:grafana/grafana:140327` | `SYN-INC005-WRONG-001`, `github_issue:grafana/grafana:140203`, `github_issue:grafana/grafana:140253`, `github_issue:grafana/grafana:140275`, `github_issue:grafana/grafana:140301`, `github_issue:grafana/grafana:140327` |
| INC-006 | `SYN-INC001-HIST-001`, `SYN-INC001-LOGS-001`, `SYN-INC001-REPORT-001`, `SYN-INC005-METADATA-001`, `SYN-INC005-WRONG-001` | `SYN-INC001-HIST-001`, `SYN-INC001-REPORT-001`, `SYN-INC004-SCRAPE-001`, `SYN-INC005-METADATA-001`, `SYN-INC005-WRONG-001`, `github_issue:kubernetes/kubernetes:144898` |

#### Failure-analysis interpretation

- Candidate-pool misses originate in initial retrieval and cannot be fixed by
  reranking alone.
- Similar incident symptoms can cause cross-incident false positives.
- Reranking changes which evidence is promoted, but does not consistently
  improve relevance.
- These are document-level failure classifications based on projected
  document labels, not independent chunk-level judgments.
