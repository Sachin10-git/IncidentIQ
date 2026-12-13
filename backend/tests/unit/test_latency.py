"""Unit tests for monotonic investigation stage timing."""

import pytest
from app.services.latency import PipelineTimer


def test_stage_duration_and_total_use_clock_measurements_not_a_sum() -> None:
    clock_values = iter([10.0, 10.1, 10.125, 10.2, 10.3, 10.5])
    timer = PipelineTimer(clock=lambda: next(clock_values))

    with timer.measure("embedding"):
        pass
    with timer.measure("retrieval"):
        pass
    metrics = timer.finish()

    assert metrics.embedding_latency_ms == pytest.approx(25.0)
    assert metrics.retrieval_latency_ms == pytest.approx(100.0)
    assert metrics.prompt_construction_latency_ms is None
    assert metrics.total_pipeline_latency_ms == pytest.approx(500.0)
    assert metrics.total_pipeline_latency_ms != pytest.approx(
        metrics.embedding_latency_ms + metrics.retrieval_latency_ms
    )


def test_failed_stage_duration_is_recorded() -> None:
    clock_values = iter([1.0, 1.1, 1.4, 1.8])
    timer = PipelineTimer(clock=lambda: next(clock_values))

    with pytest.raises(RuntimeError, match="provider failed"):
        with timer.measure("llm_generation"):
            raise RuntimeError("provider failed")

    metrics = timer.finish()
    assert metrics.llm_generation_latency_ms == pytest.approx(300.0)
    assert metrics.total_pipeline_latency_ms == pytest.approx(800.0)


def test_repeated_stage_measurements_accumulate() -> None:
    clock_values = iter([0.0, 0.0, 0.01, 0.02, 0.04, 0.05])
    timer = PipelineTimer(clock=lambda: next(clock_values))
    with timer.measure("retrieval"):
        pass
    with timer.measure("retrieval"):
        pass

    assert timer.finish().retrieval_latency_ms == pytest.approx(30.0)


def test_invalid_stage_and_double_after_finish_are_rejected() -> None:
    timer = PipelineTimer(clock=lambda: 1.0)
    with pytest.raises(ValueError, match="Unsupported"):
        with timer.measure("database"):
            pass
    timer.finish()
    with pytest.raises(RuntimeError, match="already finished"):
        with timer.measure("embedding"):
            pass
