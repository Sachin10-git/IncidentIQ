# Stage 2D — Baseline vs expanded Kafka knowledge retrieval

## Method

- Read-only raw Qdrant search; no reranking, filters, LLM, LangGraph, SQLite, or collection writes.
- Both collections used `BAAI/bge-small-en-v1.5`, one identical normalized query vector per query, cosine search, and top 10 point results.
- Scores are Qdrant cosine similarity values, not probabilities.
- Relevance labels are manual, document-level judgments from the source text. Direct means the document substantively addresses the queried mechanism; partial means it supports a meaningful part but lacks a key condition; unrelated means keyword overlap without material support.
- Metrics collapse duplicate chunks at the first occurrence of each document. Precision uses the requested K denominator; unused slots caused by duplicate chunks count as non-relevant. MRR and nDCG use unique-document ranks. nDCG grades direct=2, partial=1, unrelated=0.
- Recall uses a pooled judged set: all six curated documents plus unique baseline documents surfaced in these top-10 pools. It is not exhaustive recall over all 154 baseline points; unseen baseline documents were not manually labeled.

## Tokenizer and chunk-input audit

`BAAI/bge-small-en-v1.5` reported `max_seq_length=512`. The 911-token warning came from the chunker calling its tokenizer with `truncation=False` on the long `group.id` semantic source unit (about 4,013 characters) before splitting. It was not a final stored chunk or an embedding batch input. Reconstructed final chunk text includes the source header and metadata context; all 23 staged chunks are below 512 tokens (max 476), so no final embedding input exceeded the model limit and no embedding-time truncation was indicated. The warning is a pre-split token-count warning, not proof of corrupted vectors.

| Source ID | Chunk index | Full chunk tokens (header + body) | Header tokens | Body tokens |
|---|---:|---:|---:|---:|
| `apache-kafka-consumer-configs-4.2` | 0 | 476 | 74 | 404 |
| `apache-kafka-consumer-configs-4.2` | 1 | 476 | 74 | 404 |
| `apache-kafka-consumer-configs-4.2` | 2 | 209 | 74 | 137 |
| `apache-kafka-consumer-rebalance-listener-4.2` | 0 | 476 | 89 | 389 |
| `apache-kafka-consumer-rebalance-listener-4.2` | 1 | 476 | 89 | 389 |
| `apache-kafka-consumer-rebalance-listener-4.2` | 2 | 408 | 89 | 321 |
| `apache-kafka-offset-management-4.2` | 0 | 476 | 62 | 416 |
| `apache-kafka-offset-management-4.2` | 1 | 123 | 62 | 63 |
| `confluent-consumer-lag-monitoring-8.2` | 0 | 476 | 86 | 392 |
| `confluent-consumer-lag-monitoring-8.2` | 1 | 476 | 86 | 392 |
| `confluent-consumer-lag-monitoring-8.2` | 2 | 193 | 86 | 109 |
| `pagerduty-kafka-incident-2025-08-28` | 0 | 476 | 105 | 373 |
| `pagerduty-kafka-incident-2025-08-28` | 1 | 476 | 105 | 373 |
| `pagerduty-kafka-incident-2025-08-28` | 2 | 476 | 105 | 373 |
| `pagerduty-kafka-incident-2025-08-28` | 3 | 476 | 105 | 373 |
| `pagerduty-kafka-incident-2025-08-28` | 4 | 476 | 105 | 373 |
| `pagerduty-kafka-incident-2025-08-28` | 5 | 476 | 105 | 373 |
| `pagerduty-kafka-incident-2025-08-28` | 6 | 340 | 105 | 237 |
| `appsignal-postmortem-2018-04-19` | 0 | 476 | 103 | 375 |
| `appsignal-postmortem-2018-04-19` | 1 | 476 | 103 | 375 |
| `appsignal-postmortem-2018-04-19` | 2 | 476 | 103 | 375 |
| `appsignal-postmortem-2018-04-19` | 3 | 476 | 103 | 375 |
| `appsignal-postmortem-2018-04-19` | 4 | 359 | 103 | 258 |

Chunks verified: 23; max full input tokens: 476. Headers are included in full input token counts.

## Collection-level and report consistency

- `incidentiq_knowledge`: 154 points; `incidentiq_kafka_staging`: 23 points. Both use 384-dimensional COSINE vectors.
- The reconciled staging collection report and the previous CLI ingestion summary differ in wording: the collection report records source extraction status, while the CLI summary recorded 6 documents / 23 chunks / 23 points. The final metadata reconciliation changed PagerDuty from partial to complete because its substantive lessons material is present under “Takeaways” and follow-up headings. The ingestion summary has no persisted separate source-status report and its document/chunk/point counts are unaffected.
- No ground-truth records were read for labels. No Qdrant writes were issued during this evaluation.

## Manual relevance pool

| Query | Relevant staged or pooled documents and rationale |
|---|---|
| Q1 | Consumer Configs — direct timeout/heartbeat settings; ConsumerRebalanceListener — direct rebalance callback lifecycle. |
| Q2 | Consumer Configs — direct max.poll interval behavior; rebalance listener, Confluent lag, and AppSignal are partial supporting evidence, not direct proof of a max.poll failure. Baseline INC-002 database-pool records are partial slow-processing context, not Kafka evidence. |
| Q3 | Confluent — direct consumer-lag definition/metrics; AppSignal — direct Kafka output lag plus worker/database throughput slowdown. Config and PagerDuty are partial. Baseline worker-queue and INC-002 pool records are partial processing bottleneck context. |
| Q4 | ConsumerRebalanceListener and Offset Management — direct callback/commit/restart mechanisms; consumer configuration is partial timeout/auto-commit context. |
| Q5 | PagerDuty — direct Kafka outage, event backlog and delayed notification impact. AppSignal and Confluent are partial queue/lag evidence; baseline incident.io postmortem is partial async-worker failure context, not notification delivery. |
| Q6 | AppSignal — direct worker queue, Kafka lag and database pressure. PagerDuty and Confluent are partial backlog/lag evidence. Baseline INC-002 pool documents and incident.io worker postmortem are partial, respectively, for database bottleneck and async queue failure. |

## Metrics

| Query | Collection | Relevant docs top 5 | Relevant docs top 10 | Precision@5 | Precision@10 | Recall@5 | Recall@10 | MRR | nDCG@10 | Judged relevant pool |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | `incidentiq_knowledge` | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 2 |
| Q1 | `incidentiq_kafka_staging` | 1 | 1 | 0.200 | 0.100 | 0.500 | 0.500 | 1.000 | 0.613 | 2 |
| Q2 | `incidentiq_knowledge` | 3 | 3 | 0.600 | 0.300 | 0.429 | 0.429 | 1.000 | 0.378 | 7 |
| Q2 | `incidentiq_kafka_staging` | 3 | 3 | 0.600 | 0.300 | 0.429 | 0.429 | 1.000 | 0.720 | 7 |
| Q3 | `incidentiq_knowledge` | 3 | 3 | 0.600 | 0.300 | 0.429 | 0.429 | 1.000 | 0.280 | 7 |
| Q3 | `incidentiq_kafka_staging` | 4 | 4 | 0.800 | 0.400 | 0.571 | 0.571 | 1.000 | 0.806 | 7 |
| Q4 | `incidentiq_knowledge` | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 3 |
| Q4 | `incidentiq_kafka_staging` | 3 | 3 | 0.600 | 0.300 | 1.000 | 1.000 | 1.000 | 1.000 | 3 |
| Q5 | `incidentiq_knowledge` | 1 | 1 | 0.200 | 0.100 | 0.250 | 0.250 | 0.500 | 0.138 | 4 |
| Q5 | `incidentiq_kafka_staging` | 2 | 2 | 0.400 | 0.200 | 0.500 | 0.500 | 1.000 | 0.796 | 4 |
| Q6 | `incidentiq_knowledge` | 5 | 6 | 1.000 | 0.600 | 0.556 | 0.667 | 1.000 | 0.528 | 9 |
| Q6 | `incidentiq_kafka_staging` | 3 | 3 | 0.600 | 0.300 | 0.333 | 0.333 | 1.000 | 0.660 | 9 |

| Macro mean | Baseline | — | — | 0.400 | 0.217 | 0.277 | 0.296 | 0.583 | 0.221 | — |
| Macro mean | Expanded | — | — | 0.533 | 0.267 | 0.556 | 0.556 | 1.000 | 0.766 | — |

Recall is pool-based, not full-corpus recall. Each result list below contains the top ten Qdrant points; duplicate chunks repeat document-level labels but are removed for metrics.

## Query-by-query top-10 results

### Q1: Kafka consumer session timeout and heartbeat failures causing repeated rebalances.

**incidentiq_knowledge**

| Rank | Score | Document ID | Source ID | Title | URL | Service | Component | Judgment |
|---:|---:|---|---|---|---|---|---|---|
| 1 | 0.727546 | `postmortem:029b4a8e-0332-4b91-abc3-5f84bdf70094` | `029b4a8e-0332-4b91-abc3-5f84bdf70094` | Intermittent downtime from repeated crashes | https://incident.io/blog/intermittent-downtime | incident.io application | — | Unrelated |
| 2 | 0.723684 | `postmortem:029b4a8e-0332-4b91-abc3-5f84bdf70094` | `029b4a8e-0332-4b91-abc3-5f84bdf70094` | Intermittent downtime from repeated crashes | https://incident.io/blog/intermittent-downtime | incident.io application | — | Unrelated |
| 3 | 0.705560 | `SYN-INC002-DATABASE-001` | `SYN-INC002-DATABASE-001` | PostgreSQL session and wait evidence | — | commerce-order-worker | PostgreSQL connection pool | Unrelated |
| 4 | 0.704608 | `SYN-INC003-PODLOGS-001` | `SYN-INC003-PODLOGS-001` | Catalog pod startup logs | — | retail-catalog-api | catalog worker container | Unrelated |
| 5 | 0.704204 | `SYN-INC002-REPORT-001` | `SYN-INC002-REPORT-001` | Order worker connection exhaustion incident | — | commerce-order-worker | PostgreSQL connection pool | Unrelated |
| 6 | 0.690679 | `SYN-INC006-PROFILE-LOGS-001` | `SYN-INC006-PROFILE-LOGS-001` | Profile synchronization service logs | — | profile-sync-api | profile cache dependency | Unrelated |
| 7 | 0.687054 | `SYN-INC006-IDENTITY-LOGS-001` | `SYN-INC006-IDENTITY-LOGS-001` | Identity session service dependency logs | — | identity-session-api | identity provider dependency | Unrelated |
| 8 | 0.686632 | `github_issue:grafana/grafana:140203` | `grafana/grafana#140203` | Alerting: Redis HA peer panics in filterUnhealthyMembers when MGET fails | https://github.com/grafana/grafana/issues/140203 | — | — | Unrelated |
| 9 | 0.681472 | `postmortem:00b7f759-21f8-4767-8803-f09d863005cd` | `00b7f759-21f8-4767-8803-f09d863005cd` | Amazon SimpleDB US East Region Disruption on June 13 | https://aws.amazon.com/message/65649/ | SimpleDB | — | Unrelated |
| 10 | 0.680596 | `SYN-INC002-HIST-001` | `SYN-INC002-HIST-001` | Historical database capacity incident | — | commerce-order-worker | PostgreSQL connection pool | Unrelated |

**incidentiq_kafka_staging**

| Rank | Score | Document ID | Source ID | Title | URL | Service | Component | Judgment |
|---:|---:|---|---|---|---|---|---|---|
| 1 | 0.803083 | `technical_document:apache-kafka:apache-kafka-consumer-configs-4-2-36e43a929b9d927b` | `apache-kafka-consumer-configs-4.2` | Consumer Configs | https://kafka.apache.org/42/configuration/consumer-configs/ | — | message queue consumer | Directly relevant |
| 2 | 0.779438 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Unrelated |
| 3 | 0.779206 | `technical_document:apache-kafka:apache-kafka-consumer-configs-4-2-36e43a929b9d927b` | `apache-kafka-consumer-configs-4.2` | Consumer Configs | https://kafka.apache.org/42/configuration/consumer-configs/ | — | message queue consumer | Directly relevant |
| 4 | 0.775357 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Unrelated |
| 5 | 0.769620 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Unrelated |
| 6 | 0.762813 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Unrelated |
| 7 | 0.762252 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Unrelated |
| 8 | 0.761698 | `technical_document:confluent:confluent-consumer-lag-monitoring-8-2-7172c0317804ae34` | `confluent-consumer-lag-monitoring-8.2` | Monitor Consumer Lag in Confluent Platform | https://docs.confluent.io/platform/8.2/monitor/monitor-consumer-lag.html | — | message queue consumer | Unrelated |
| 9 | 0.758546 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Unrelated |
| 10 | 0.756560 | `technical_document:appsignal:appsignal-postmortem-2018-04-19-9634d718ecb97f81` | `appsignal-postmortem-2018-04-19` | Post-mortem: April 19th, 2018 \| AppSignal Blog | https://blog.appsignal.com/2018/04/20/post-mortem-april-19th-2018.html | — | asynchronous worker queue | Unrelated |

### Q2: Kafka consumer max poll interval exceeded due to slow message processing.

**incidentiq_knowledge**

| Rank | Score | Document ID | Source ID | Title | URL | Service | Component | Judgment |
|---:|---:|---|---|---|---|---|---|---|
| 1 | 0.663100 | `SYN-INC002-HIST-001` | `SYN-INC002-HIST-001` | Historical database capacity incident | — | commerce-order-worker | PostgreSQL connection pool | Partially relevant |
| 2 | 0.652588 | `SYN-INC002-DATABASE-001` | `SYN-INC002-DATABASE-001` | PostgreSQL session and wait evidence | — | commerce-order-worker | PostgreSQL connection pool | Partially relevant |
| 3 | 0.637867 | `SYN-INC002-REPORT-001` | `SYN-INC002-REPORT-001` | Order worker connection exhaustion incident | — | commerce-order-worker | PostgreSQL connection pool | Partially relevant |
| 4 | 0.630380 | `github_issue:kubernetes/kubernetes:144892` | `kubernetes/kubernetes#144892` | port-forward: a client that half-closes gets no reply; runtimes end the forward 0.5-1 s after either side closes | https://github.com/kubernetes/kubernetes/issues/144892 | — | — | Unrelated |
| 5 | 0.629252 | `github_issue:kubernetes/kubernetes:144892` | `kubernetes/kubernetes#144892` | port-forward: a client that half-closes gets no reply; runtimes end the forward 0.5-1 s after either side closes | https://github.com/kubernetes/kubernetes/issues/144892 | — | — | Unrelated |
| 6 | 0.627550 | `github_issue:kubernetes/kubernetes:144892` | `kubernetes/kubernetes#144892` | port-forward: a client that half-closes gets no reply; runtimes end the forward 0.5-1 s after either side closes | https://github.com/kubernetes/kubernetes/issues/144892 | — | — | Unrelated |
| 7 | 0.626007 | `postmortem:029b4a8e-0332-4b91-abc3-5f84bdf70094` | `029b4a8e-0332-4b91-abc3-5f84bdf70094` | Intermittent downtime from repeated crashes | https://incident.io/blog/intermittent-downtime | incident.io application | — | Unrelated |
| 8 | 0.624958 | `postmortem:029b4a8e-0332-4b91-abc3-5f84bdf70094` | `029b4a8e-0332-4b91-abc3-5f84bdf70094` | Intermittent downtime from repeated crashes | https://incident.io/blog/intermittent-downtime | incident.io application | — | Unrelated |
| 9 | 0.624268 | `postmortem:00b7f759-21f8-4767-8803-f09d863005cd` | `00b7f759-21f8-4767-8803-f09d863005cd` | Amazon SimpleDB US East Region Disruption on June 13 | https://aws.amazon.com/message/65649/ | SimpleDB | — | Unrelated |
| 10 | 0.624186 | `github_issue:kubernetes/kubernetes:144892` | `kubernetes/kubernetes#144892` | port-forward: a client that half-closes gets no reply; runtimes end the forward 0.5-1 s after either side closes | https://github.com/kubernetes/kubernetes/issues/144892 | — | — | Unrelated |

**incidentiq_kafka_staging**

| Rank | Score | Document ID | Source ID | Title | URL | Service | Component | Judgment |
|---:|---:|---|---|---|---|---|---|---|
| 1 | 0.825569 | `technical_document:apache-kafka:apache-kafka-consumer-configs-4-2-36e43a929b9d927b` | `apache-kafka-consumer-configs-4.2` | Consumer Configs | https://kafka.apache.org/42/configuration/consumer-configs/ | — | message queue consumer | Directly relevant |
| 2 | 0.825182 | `technical_document:apache-kafka:apache-kafka-consumer-configs-4-2-36e43a929b9d927b` | `apache-kafka-consumer-configs-4.2` | Consumer Configs | https://kafka.apache.org/42/configuration/consumer-configs/ | — | message queue consumer | Directly relevant |
| 3 | 0.767661 | `technical_document:confluent:confluent-consumer-lag-monitoring-8-2-7172c0317804ae34` | `confluent-consumer-lag-monitoring-8.2` | Monitor Consumer Lag in Confluent Platform | https://docs.confluent.io/platform/8.2/monitor/monitor-consumer-lag.html | — | message queue consumer | Partially relevant |
| 4 | 0.765869 | `technical_document:apache-kafka:apache-kafka-consumer-configs-4-2-36e43a929b9d927b` | `apache-kafka-consumer-configs-4.2` | Consumer Configs | https://kafka.apache.org/42/configuration/consumer-configs/ | — | message queue consumer | Directly relevant |
| 5 | 0.743887 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Unrelated |
| 6 | 0.735143 | `technical_document:confluent:confluent-consumer-lag-monitoring-8-2-7172c0317804ae34` | `confluent-consumer-lag-monitoring-8.2` | Monitor Consumer Lag in Confluent Platform | https://docs.confluent.io/platform/8.2/monitor/monitor-consumer-lag.html | — | message queue consumer | Partially relevant |
| 7 | 0.730384 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Unrelated |
| 8 | 0.709589 | `technical_document:confluent:confluent-consumer-lag-monitoring-8-2-7172c0317804ae34` | `confluent-consumer-lag-monitoring-8.2` | Monitor Consumer Lag in Confluent Platform | https://docs.confluent.io/platform/8.2/monitor/monitor-consumer-lag.html | — | message queue consumer | Partially relevant |
| 9 | 0.706267 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Unrelated |
| 10 | 0.702831 | `technical_document:appsignal:appsignal-postmortem-2018-04-19-9634d718ecb97f81` | `appsignal-postmortem-2018-04-19` | Post-mortem: April 19th, 2018 \| AppSignal Blog | https://blog.appsignal.com/2018/04/20/post-mortem-april-19th-2018.html | — | asynchronous worker queue | Partially relevant |

### Q3: Kafka consumer lag increasing because message processing throughput is lower than incoming throughput.

**incidentiq_knowledge**

| Rank | Score | Document ID | Source ID | Title | URL | Service | Component | Judgment |
|---:|---:|---|---|---|---|---|---|---|
| 1 | 0.639766 | `postmortem:029b4a8e-0332-4b91-abc3-5f84bdf70094` | `029b4a8e-0332-4b91-abc3-5f84bdf70094` | Intermittent downtime from repeated crashes | https://incident.io/blog/intermittent-downtime | incident.io application | — | Partially relevant |
| 2 | 0.634940 | `postmortem:029b4a8e-0332-4b91-abc3-5f84bdf70094` | `029b4a8e-0332-4b91-abc3-5f84bdf70094` | Intermittent downtime from repeated crashes | https://incident.io/blog/intermittent-downtime | incident.io application | — | Partially relevant |
| 3 | 0.623260 | `github_issue:kubernetes/kubernetes:144892` | `kubernetes/kubernetes#144892` | port-forward: a client that half-closes gets no reply; runtimes end the forward 0.5-1 s after either side closes | https://github.com/kubernetes/kubernetes/issues/144892 | — | — | Unrelated |
| 4 | 0.622810 | `github_issue:kubernetes/kubernetes:144892` | `kubernetes/kubernetes#144892` | port-forward: a client that half-closes gets no reply; runtimes end the forward 0.5-1 s after either side closes | https://github.com/kubernetes/kubernetes/issues/144892 | — | — | Unrelated |
| 5 | 0.621524 | `github_issue:kubernetes/kubernetes:144892` | `kubernetes/kubernetes#144892` | port-forward: a client that half-closes gets no reply; runtimes end the forward 0.5-1 s after either side closes | https://github.com/kubernetes/kubernetes/issues/144892 | — | — | Unrelated |
| 6 | 0.621109 | `github_issue:kubernetes/kubernetes:144892` | `kubernetes/kubernetes#144892` | port-forward: a client that half-closes gets no reply; runtimes end the forward 0.5-1 s after either side closes | https://github.com/kubernetes/kubernetes/issues/144892 | — | — | Unrelated |
| 7 | 0.618268 | `github_issue:kubernetes/kubernetes:144892` | `kubernetes/kubernetes#144892` | port-forward: a client that half-closes gets no reply; runtimes end the forward 0.5-1 s after either side closes | https://github.com/kubernetes/kubernetes/issues/144892 | — | — | Unrelated |
| 8 | 0.614128 | `SYN-INC002-DATABASE-001` | `SYN-INC002-DATABASE-001` | PostgreSQL session and wait evidence | — | commerce-order-worker | PostgreSQL connection pool | Partially relevant |
| 9 | 0.613209 | `SYN-INC002-HIST-001` | `SYN-INC002-HIST-001` | Historical database capacity incident | — | commerce-order-worker | PostgreSQL connection pool | Partially relevant |
| 10 | 0.613069 | `github_issue:kubernetes/kubernetes:144892` | `kubernetes/kubernetes#144892` | port-forward: a client that half-closes gets no reply; runtimes end the forward 0.5-1 s after either side closes | https://github.com/kubernetes/kubernetes/issues/144892 | — | — | Unrelated |

**incidentiq_kafka_staging**

| Rank | Score | Document ID | Source ID | Title | URL | Service | Component | Judgment |
|---:|---:|---|---|---|---|---|---|---|
| 1 | 0.861587 | `technical_document:confluent:confluent-consumer-lag-monitoring-8-2-7172c0317804ae34` | `confluent-consumer-lag-monitoring-8.2` | Monitor Consumer Lag in Confluent Platform | https://docs.confluent.io/platform/8.2/monitor/monitor-consumer-lag.html | — | message queue consumer | Directly relevant |
| 2 | 0.800425 | `technical_document:confluent:confluent-consumer-lag-monitoring-8-2-7172c0317804ae34` | `confluent-consumer-lag-monitoring-8.2` | Monitor Consumer Lag in Confluent Platform | https://docs.confluent.io/platform/8.2/monitor/monitor-consumer-lag.html | — | message queue consumer | Directly relevant |
| 3 | 0.781568 | `technical_document:confluent:confluent-consumer-lag-monitoring-8-2-7172c0317804ae34` | `confluent-consumer-lag-monitoring-8.2` | Monitor Consumer Lag in Confluent Platform | https://docs.confluent.io/platform/8.2/monitor/monitor-consumer-lag.html | — | message queue consumer | Directly relevant |
| 4 | 0.768429 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Partially relevant |
| 5 | 0.748604 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Partially relevant |
| 6 | 0.742206 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Partially relevant |
| 7 | 0.737476 | `technical_document:appsignal:appsignal-postmortem-2018-04-19-9634d718ecb97f81` | `appsignal-postmortem-2018-04-19` | Post-mortem: April 19th, 2018 \| AppSignal Blog | https://blog.appsignal.com/2018/04/20/post-mortem-april-19th-2018.html | — | asynchronous worker queue | Directly relevant |
| 8 | 0.732671 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Partially relevant |
| 9 | 0.729787 | `technical_document:apache-kafka:apache-kafka-consumer-configs-4-2-36e43a929b9d927b` | `apache-kafka-consumer-configs-4.2` | Consumer Configs | https://kafka.apache.org/42/configuration/consumer-configs/ | — | message queue consumer | Partially relevant |
| 10 | 0.725791 | `technical_document:appsignal:appsignal-postmortem-2018-04-19-9634d718ecb97f81` | `appsignal-postmortem-2018-04-19` | Post-mortem: April 19th, 2018 \| AppSignal Blog | https://blog.appsignal.com/2018/04/20/post-mortem-april-19th-2018.html | — | asynchronous worker queue | Directly relevant |

### Q4: Kafka consumer partition reassignment and offset commit failures during rebalancing.

**incidentiq_knowledge**

| Rank | Score | Document ID | Source ID | Title | URL | Service | Component | Judgment |
|---:|---:|---|---|---|---|---|---|---|
| 1 | 0.706372 | `github_issue:kubernetes/kubernetes:144904` | `kubernetes/kubernetes#144904` | RWX volume is permanently stranded in NodeResizeInfeasible when one node fails node expansion after another node already completed it | https://github.com/kubernetes/kubernetes/issues/144904 | — | — | Unrelated |
| 2 | 0.704001 | `github_issue:kubernetes/kubernetes:144904` | `kubernetes/kubernetes#144904` | RWX volume is permanently stranded in NodeResizeInfeasible when one node fails node expansion after another node already completed it | https://github.com/kubernetes/kubernetes/issues/144904 | — | — | Unrelated |
| 3 | 0.702815 | `github_issue:kubernetes/kubernetes:144898` | `kubernetes/kubernetes#144898` | Server-side apply via pods/resize and pods/ephemeralcontainers records ownership of dropped fields in managedFields | https://github.com/kubernetes/kubernetes/issues/144898 | — | — | Unrelated |
| 4 | 0.691954 | `github_issue:kubernetes/kubernetes:144876` | `kubernetes/kubernetes#144876` | kubelet rejects running pods with OutOfcpu after restart when the container runtime fails during the first PLEG relist (terminal pods counted as active) | https://github.com/kubernetes/kubernetes/issues/144876 | — | — | Unrelated |
| 5 | 0.690724 | `github_issue:kubernetes/kubernetes:144904` | `kubernetes/kubernetes#144904` | RWX volume is permanently stranded in NodeResizeInfeasible when one node fails node expansion after another node already completed it | https://github.com/kubernetes/kubernetes/issues/144904 | — | — | Unrelated |
| 6 | 0.689464 | `github_issue:kubernetes/kubernetes:144904` | `kubernetes/kubernetes#144904` | RWX volume is permanently stranded in NodeResizeInfeasible when one node fails node expansion after another node already completed it | https://github.com/kubernetes/kubernetes/issues/144904 | — | — | Unrelated |
| 7 | 0.687329 | `github_issue:kubernetes/kubernetes:144904` | `kubernetes/kubernetes#144904` | RWX volume is permanently stranded in NodeResizeInfeasible when one node fails node expansion after another node already completed it | https://github.com/kubernetes/kubernetes/issues/144904 | — | — | Unrelated |
| 8 | 0.686408 | `github_issue:kubernetes/kubernetes:144861` | `kubernetes/kubernetes#144861` | [Flaking Test] [sig-auth] ClusterTrustBundle projection specs fail on Windows nodes with file mode ---------- (ci-kubernetes-e2e-capz-master-windows) | https://github.com/kubernetes/kubernetes/issues/144861 | — | — | Unrelated |
| 9 | 0.684041 | `SYN-INC003-RUNBOOK-001` | `SYN-INC003-RUNBOOK-001` | Catalog Kubernetes restart runbook | — | retail-catalog-api | catalog worker container | Unrelated |
| 10 | 0.681919 | `github_issue:kubernetes/kubernetes:144904` | `kubernetes/kubernetes#144904` | RWX volume is permanently stranded in NodeResizeInfeasible when one node fails node expansion after another node already completed it | https://github.com/kubernetes/kubernetes/issues/144904 | — | — | Unrelated |

**incidentiq_kafka_staging**

| Rank | Score | Document ID | Source ID | Title | URL | Service | Component | Judgment |
|---:|---:|---|---|---|---|---|---|---|
| 1 | 0.841178 | `technical_document:apache-kafka:apache-kafka-consumer-rebalance-listener-4-2-491db18e3cf6e6a9` | `apache-kafka-consumer-rebalance-listener-4.2` | Interface ConsumerRebalanceListener | https://kafka.apache.org/42/javadoc/org/apache/kafka/clients/consumer/ConsumerRebalanceListener.html | — | message queue consumer | Directly relevant |
| 2 | 0.834449 | `technical_document:apache-kafka:apache-kafka-consumer-rebalance-listener-4-2-491db18e3cf6e6a9` | `apache-kafka-consumer-rebalance-listener-4.2` | Interface ConsumerRebalanceListener | https://kafka.apache.org/42/javadoc/org/apache/kafka/clients/consumer/ConsumerRebalanceListener.html | — | message queue consumer | Directly relevant |
| 3 | 0.812492 | `technical_document:apache-kafka:apache-kafka-offset-management-4-2-164bc526be8f857b` | `apache-kafka-offset-management-4.2` | Distribution | https://kafka.apache.org/42/implementation/distribution/ | — | message queue consumer | Directly relevant |
| 4 | 0.807235 | `technical_document:apache-kafka:apache-kafka-offset-management-4-2-164bc526be8f857b` | `apache-kafka-offset-management-4.2` | Distribution | https://kafka.apache.org/42/implementation/distribution/ | — | message queue consumer | Directly relevant |
| 5 | 0.807197 | `technical_document:apache-kafka:apache-kafka-consumer-rebalance-listener-4-2-491db18e3cf6e6a9` | `apache-kafka-consumer-rebalance-listener-4.2` | Interface ConsumerRebalanceListener | https://kafka.apache.org/42/javadoc/org/apache/kafka/clients/consumer/ConsumerRebalanceListener.html | — | message queue consumer | Directly relevant |
| 6 | 0.731690 | `technical_document:apache-kafka:apache-kafka-consumer-configs-4-2-36e43a929b9d927b` | `apache-kafka-consumer-configs-4.2` | Consumer Configs | https://kafka.apache.org/42/configuration/consumer-configs/ | — | message queue consumer | Partially relevant |
| 7 | 0.729346 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Unrelated |
| 8 | 0.721917 | `technical_document:apache-kafka:apache-kafka-consumer-configs-4-2-36e43a929b9d927b` | `apache-kafka-consumer-configs-4.2` | Consumer Configs | https://kafka.apache.org/42/configuration/consumer-configs/ | — | message queue consumer | Partially relevant |
| 9 | 0.709262 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Unrelated |
| 10 | 0.708496 | `technical_document:apache-kafka:apache-kafka-consumer-configs-4-2-36e43a929b9d927b` | `apache-kafka-consumer-configs-4.2` | Consumer Configs | https://kafka.apache.org/42/configuration/consumer-configs/ | — | message queue consumer | Partially relevant |

### Q5: Notification delivery delays caused by Kafka backlog and downstream processing failures.

**incidentiq_knowledge**

| Rank | Score | Document ID | Source ID | Title | URL | Service | Component | Judgment |
|---:|---:|---|---|---|---|---|---|---|
| 1 | 0.697718 | `SYN-INC002-REPORT-001` | `SYN-INC002-REPORT-001` | Order worker connection exhaustion incident | — | commerce-order-worker | PostgreSQL connection pool | Unrelated |
| 2 | 0.694978 | `postmortem:029b4a8e-0332-4b91-abc3-5f84bdf70094` | `029b4a8e-0332-4b91-abc3-5f84bdf70094` | Intermittent downtime from repeated crashes | https://incident.io/blog/intermittent-downtime | incident.io application | — | Partially relevant |
| 3 | 0.683451 | `postmortem:029b4a8e-0332-4b91-abc3-5f84bdf70094` | `029b4a8e-0332-4b91-abc3-5f84bdf70094` | Intermittent downtime from repeated crashes | https://incident.io/blog/intermittent-downtime | incident.io application | — | Partially relevant |
| 4 | 0.681093 | `SYN-INC003-REPORT-001` | `SYN-INC003-REPORT-001` | Catalog CrashLoopBackOff incident report | — | retail-catalog-api | catalog worker container | Unrelated |
| 5 | 0.675239 | `SYN-INC003-PODLOGS-001` | `SYN-INC003-PODLOGS-001` | Catalog pod startup logs | — | retail-catalog-api | catalog worker container | Unrelated |
| 6 | 0.675076 | `postmortem:00b7f759-21f8-4767-8803-f09d863005cd` | `00b7f759-21f8-4767-8803-f09d863005cd` | Amazon SimpleDB US East Region Disruption on June 13 | https://aws.amazon.com/message/65649/ | SimpleDB | — | Unrelated |
| 7 | 0.670006 | `postmortem:00b7f759-21f8-4767-8803-f09d863005cd` | `00b7f759-21f8-4767-8803-f09d863005cd` | Amazon SimpleDB US East Region Disruption on June 13 | https://aws.amazon.com/message/65649/ | SimpleDB | — | Unrelated |
| 8 | 0.669805 | `postmortem:019eb098-9da5-4d2c-a64c-c6498933f165` | `019eb098-9da5-4d2c-a64c-c6498933f165` | Honeycomb query performance and alerting incident (August 2022) | https://www.honeycomb.io/blog/incident-review-designed-failing/ | query engine, triggers, SLOs | — | Unrelated |
| 9 | 0.665671 | `SYN-INC002-HIST-001` | `SYN-INC002-HIST-001` | Historical database capacity incident | — | commerce-order-worker | PostgreSQL connection pool | Unrelated |
| 10 | 0.662658 | `github_issue:kubernetes/kubernetes:144892` | `kubernetes/kubernetes#144892` | port-forward: a client that half-closes gets no reply; runtimes end the forward 0.5-1 s after either side closes | https://github.com/kubernetes/kubernetes/issues/144892 | — | — | Unrelated |

**incidentiq_kafka_staging**

| Rank | Score | Document ID | Source ID | Title | URL | Service | Component | Judgment |
|---:|---:|---|---|---|---|---|---|---|
| 1 | 0.824811 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Directly relevant |
| 2 | 0.818371 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Directly relevant |
| 3 | 0.811840 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Directly relevant |
| 4 | 0.809492 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Directly relevant |
| 5 | 0.808911 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Directly relevant |
| 6 | 0.804442 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Directly relevant |
| 7 | 0.799944 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Directly relevant |
| 8 | 0.766548 | `technical_document:appsignal:appsignal-postmortem-2018-04-19-9634d718ecb97f81` | `appsignal-postmortem-2018-04-19` | Post-mortem: April 19th, 2018 \| AppSignal Blog | https://blog.appsignal.com/2018/04/20/post-mortem-april-19th-2018.html | — | asynchronous worker queue | Partially relevant |
| 9 | 0.765358 | `technical_document:appsignal:appsignal-postmortem-2018-04-19-9634d718ecb97f81` | `appsignal-postmortem-2018-04-19` | Post-mortem: April 19th, 2018 \| AppSignal Blog | https://blog.appsignal.com/2018/04/20/post-mortem-april-19th-2018.html | — | asynchronous worker queue | Partially relevant |
| 10 | 0.762828 | `technical_document:appsignal:appsignal-postmortem-2018-04-19-9634d718ecb97f81` | `appsignal-postmortem-2018-04-19` | Post-mortem: April 19th, 2018 \| AppSignal Blog | https://blog.appsignal.com/2018/04/20/post-mortem-april-19th-2018.html | — | asynchronous worker queue | Partially relevant |

### Q6: Asynchronous worker queue buildup caused by database congestion and slow downstream dependencies.

**incidentiq_knowledge**

| Rank | Score | Document ID | Source ID | Title | URL | Service | Component | Judgment |
|---:|---:|---|---|---|---|---|---|---|
| 1 | 0.751559 | `SYN-INC002-DATABASE-001` | `SYN-INC002-DATABASE-001` | PostgreSQL session and wait evidence | — | commerce-order-worker | PostgreSQL connection pool | Partially relevant |
| 2 | 0.732935 | `SYN-INC002-HIST-001` | `SYN-INC002-HIST-001` | Historical database capacity incident | — | commerce-order-worker | PostgreSQL connection pool | Partially relevant |
| 3 | 0.712428 | `postmortem:029b4a8e-0332-4b91-abc3-5f84bdf70094` | `029b4a8e-0332-4b91-abc3-5f84bdf70094` | Intermittent downtime from repeated crashes | https://incident.io/blog/intermittent-downtime | incident.io application | — | Partially relevant |
| 4 | 0.711211 | `SYN-INC002-REPORT-001` | `SYN-INC002-REPORT-001` | Order worker connection exhaustion incident | — | commerce-order-worker | PostgreSQL connection pool | Partially relevant |
| 5 | 0.706915 | `SYN-INC002-RUNBOOK-001` | `SYN-INC002-RUNBOOK-001` | Database pool exhaustion runbook | — | commerce-order-worker | PostgreSQL connection pool | Partially relevant |
| 6 | 0.706882 | `SYN-INC002-LOGS-001` | `SYN-INC002-LOGS-001` | Order worker connection acquisition logs | — | commerce-order-worker | PostgreSQL connection pool | Partially relevant |
| 7 | 0.699403 | `postmortem:029b4a8e-0332-4b91-abc3-5f84bdf70094` | `029b4a8e-0332-4b91-abc3-5f84bdf70094` | Intermittent downtime from repeated crashes | https://incident.io/blog/intermittent-downtime | incident.io application | — | Partially relevant |
| 8 | 0.692608 | `SYN-INC001-HIST-001` | `SYN-INC001-HIST-001` | Historical database connection timeout | — | billing-payment-api | database authorization token | Unrelated |
| 9 | 0.670552 | `github_issue:prometheus/prometheus:20776` | `prometheus/prometheus#20776` | tsdb: a restart loads a chunk snapshot that is older than the last WAL checkpoint, and loses samples | https://github.com/prometheus/prometheus/issues/20776 | — | — | Unrelated |
| 10 | 0.667957 | `SYN-INC006-IDENTITY-LOGS-001` | `SYN-INC006-IDENTITY-LOGS-001` | Identity session service dependency logs | — | identity-session-api | identity provider dependency | Unrelated |

**incidentiq_kafka_staging**

| Rank | Score | Document ID | Source ID | Title | URL | Service | Component | Judgment |
|---:|---:|---|---|---|---|---|---|---|
| 1 | 0.795184 | `technical_document:appsignal:appsignal-postmortem-2018-04-19-9634d718ecb97f81` | `appsignal-postmortem-2018-04-19` | Post-mortem: April 19th, 2018 \| AppSignal Blog | https://blog.appsignal.com/2018/04/20/post-mortem-april-19th-2018.html | — | asynchronous worker queue | Directly relevant |
| 2 | 0.777833 | `technical_document:appsignal:appsignal-postmortem-2018-04-19-9634d718ecb97f81` | `appsignal-postmortem-2018-04-19` | Post-mortem: April 19th, 2018 \| AppSignal Blog | https://blog.appsignal.com/2018/04/20/post-mortem-april-19th-2018.html | — | asynchronous worker queue | Directly relevant |
| 3 | 0.773056 | `technical_document:appsignal:appsignal-postmortem-2018-04-19-9634d718ecb97f81` | `appsignal-postmortem-2018-04-19` | Post-mortem: April 19th, 2018 \| AppSignal Blog | https://blog.appsignal.com/2018/04/20/post-mortem-april-19th-2018.html | — | asynchronous worker queue | Directly relevant |
| 4 | 0.765805 | `technical_document:appsignal:appsignal-postmortem-2018-04-19-9634d718ecb97f81` | `appsignal-postmortem-2018-04-19` | Post-mortem: April 19th, 2018 \| AppSignal Blog | https://blog.appsignal.com/2018/04/20/post-mortem-april-19th-2018.html | — | asynchronous worker queue | Directly relevant |
| 5 | 0.758671 | `technical_document:appsignal:appsignal-postmortem-2018-04-19-9634d718ecb97f81` | `appsignal-postmortem-2018-04-19` | Post-mortem: April 19th, 2018 \| AppSignal Blog | https://blog.appsignal.com/2018/04/20/post-mortem-april-19th-2018.html | — | asynchronous worker queue | Directly relevant |
| 6 | 0.688412 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Partially relevant |
| 7 | 0.683887 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Partially relevant |
| 8 | 0.678758 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Partially relevant |
| 9 | 0.678187 | `technical_document:pagerduty:pagerduty-kafka-incident-2025-08-28-3c648f008feff6e1` | `pagerduty-kafka-incident-2025-08-28` | August 28 Kafka Outages – What Happened and How We’re Improving | https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/ | — | — | Partially relevant |
| 10 | 0.674444 | `technical_document:confluent:confluent-consumer-lag-monitoring-8-2-7172c0317804ae34` | `confluent-consumer-lag-monitoring-8.2` | Monitor Consumer Lag in Confluent Platform | https://docs.confluent.io/platform/8.2/monitor/monitor-consumer-lag.html | — | message queue consumer | Partially relevant |

## Query-level interpretation

- **Q1:** Staging returns the consumer-configuration document at rank 1, but does not bring the directly relevant rebalance listener into the top ten. Baseline returns no judged Kafka consumer evidence.
- **Q2:** Staging surfaces the exact max.poll configuration. Baseline retrieves multiple INC-002 database-pool documents that explain a possible generic slow-processing bottleneck but do not establish Kafka max.poll behavior.
- **Q3:** Staging provides direct Confluent lag measurement and AppSignal throughput/backlog evidence. Baseline’s best matches are generic queue/database incidents, not Kafka consumer lag.
- **Q4:** Staging retrieves rebalance callback and offset-management documents; baseline’s Kubernetes issues are unrelated.
- **Q5:** Staging retrieves PagerDuty notification/backlog evidence plus supporting AppSignal and Confluent material. Baseline does not retrieve a Kafka notification-delivery document.
- **Q6:** Baseline retains useful INC-002 database-pool evidence; staging supplies the stronger worker-queue/Kafka-lag/database-pressure AppSignal postmortem. A staging-only replacement would lose the baseline’s PostgreSQL-pool-specific evidence.

## Recommendation and limitations

The staging collection is not a safe replacement for the production collection: it contains only six documents and lacks the baseline’s service-specific database-pool evidence. It demonstrates meaningful retrieval gains for Kafka consumer and notification queries, so it is a candidate for additive integration after review. Keep both evidence types available rather than replacing baseline content. This six-query, manually judged comparison is a retrieval baseline only; no answer correctness, root-cause accuracy, or production impact was assessed. Labels are pooled and document-level; recall is not exhaustive over the production corpus. No collection was modified during the comparison.
