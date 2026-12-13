"""Monotonic stage timing for a future investigation orchestrator."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Literal

from app.schemas.investigation import StageLatencies

PipelineStage = Literal[
    "embedding",
    "retrieval",
    "prompt_construction",
    "llm_generation",
    "citation_validation",
    "persistence",
]

_STAGE_FIELDS = {
    "embedding": "embedding_latency_ms",
    "retrieval": "retrieval_latency_ms",
    "prompt_construction": "prompt_construction_latency_ms",
    "llm_generation": "llm_generation_latency_ms",
    "citation_validation": "citation_validation_latency_ms",
    "persistence": "persistence_latency_ms",
}


class PipelineTimer:
    """Measure individual stages and total wall duration using perf_counter.

    Stage measurements are independent and may be accumulated if a caller runs
    a stage more than once. Total duration is measured from timer creation to
    ``finish()`` and is not calculated by summing stage durations.
    """

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or perf_counter
        self._started_at = self._clock()
        self._stage_durations: dict[str, float] = {}
        self._finished_total_ms: float | None = None

    @contextmanager
    def measure(self, stage: PipelineStage) -> Iterator[None]:
        """Measure a stage and record duration even if the stage raises."""

        if stage not in _STAGE_FIELDS:
            raise ValueError(f"Unsupported pipeline stage: {stage}")
        if self._finished_total_ms is not None:
            raise RuntimeError("Pipeline timer is already finished.")
        stage_started_at = self._clock()
        try:
            yield
        finally:
            duration_ms = max(0.0, (self._clock() - stage_started_at) * 1000.0)
            self._stage_durations[stage] = self._stage_durations.get(stage, 0.0) + duration_ms

    def snapshot(self) -> StageLatencies:
        """Return completed stage measurements before total timing is stopped."""

        values = {
            field_name: self._stage_durations.get(stage)
            for stage, field_name in _STAGE_FIELDS.items()
        }
        values["total_pipeline_latency_ms"] = self._finished_total_ms
        return StageLatencies(**values)

    def finish(self) -> StageLatencies:
        """Finish the run timer and return a validated latency snapshot."""

        if self._finished_total_ms is None:
            self._finished_total_ms = max(
                0.0,
                (self._clock() - self._started_at) * 1000.0,
            )
        return self.snapshot()
