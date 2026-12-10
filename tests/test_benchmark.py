"""Metric calculations with a fake generator: no model/GPU needed."""
import time

from src.benchmark import metrics_from_result, run_benchmark
from src.runner import GenerationResult


class FakeResult(GenerationResult):
    pass


def _fake(steps, elapsed=0.1, n=4):
    t0 = time.perf_counter()
    ts = [(t0 + s, [1] * k) for s, k in steps]
    return FakeResult(text="x", token_ids=list(range(n)), input_token_count=3,
                      token_timestamps=ts, elapsed_s=elapsed, ttft_s=steps[0][0] if steps else None)


def test_ttft_and_token_step_itl():
    m = metrics_from_result(_fake([(0.01, 1), (0.03, 1), (0.05, 2)]))
    assert m["ttft_ms"] == 10.0
    assert m["itl_ms"] == 15.0  # intervals 20ms/1tok and 20ms/2tok -> median(20,10)
    assert m["itl_basis"] == "token_step"


def test_derived_itl_is_labelled():
    m = metrics_from_result(_fake([(0.01, 4)], elapsed=0.4, n=4))
    assert m["itl_basis"] == "derived_average_approximation"


def test_run_benchmark_aggregates_without_gpu():
    calls = {"n": 0}

    def gen(prompt):
        calls["n"] += 1
        return _fake([(0.01, 1), (0.02, 1)], elapsed=0.05, n=2)

    out = run_benchmark(gen, ["p1", "p2"], warmup=1, runs=2)
    assert out["peak_vram_allocated_gb"] is None  # CPU: honestly None, not 0
    assert out["ttft_ms"]["median"] == 10.0
    assert out["n_prompts"] == 2 and out["runs"] == 2
    assert calls["n"] == 1 + 2 * 2  # warmup on first prompt + measured
