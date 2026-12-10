"""Benchmark engine: warm-up, repeated measured runs, CUDA sync + peak-memory stats.

TTFT is measured separately (first streamer step). ITL uses token-step timestamps;
if only one step exists it falls back to a clearly-labelled derived average.
Median + stdev across runs are reported; single noisy runs are never presented as gains.
"""
from __future__ import annotations

import logging
import statistics
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)


def _stats(values: list[float]) -> dict[str, float | None]:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"median": None, "mean": None, "stdev": None, "min": None, "max": None, "n": 0}
    return {
        "median": round(statistics.median(vals), 4),
        "mean": round(statistics.mean(vals), 4),
        "stdev": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
        "min": round(min(vals), 4), "max": round(max(vals), 4), "n": len(vals),
    }


def metrics_from_result(result: Any) -> dict[str, Any]:
    """Derive per-generation metrics from token-step timestamps."""
    steps = result.token_timestamps or []
    n_tokens = len(result.token_ids)
    itl_ms = None
    itl_basis = "token_step"
    if len(steps) >= 2:
        intervals = [(steps[i][0] - steps[i - 1][0]) * 1000.0 for i in range(1, len(steps))]
        per_token = []
        for i, iv in enumerate(intervals, start=1):
            per_token.append(iv / max(len(steps[i][1]), 1))
        itl_ms = statistics.median(per_token) if per_token else None
    elif n_tokens > 1 and result.elapsed_s:
        itl_ms = result.elapsed_s * 1000.0 / n_tokens
        itl_basis = "derived_average_approximation"  # labelled approximation, never presented as measured ITL
    return {
        "ttft_ms": round(result.ttft_s * 1000.0, 3) if result.ttft_s is not None else None,
        "itl_ms": round(itl_ms, 3) if itl_ms is not None else None,
        "itl_basis": itl_basis,
        "total_latency_s": result.elapsed_s,
        "throughput_tok_s": round(n_tokens / result.elapsed_s, 3) if result.elapsed_s and n_tokens else None,
        "output_tokens": n_tokens,
        "input_tokens": result.input_token_count,
    }


def run_benchmark(generate_once: Callable[[str], Any], prompts: list[str],
                  warmup: int = 1, runs: int = 2, max_new_tokens: int = 32) -> dict[str, Any]:
    """Run warm-up then `runs` measured passes over all prompts. Returns aggregated record."""
    import torch

    cuda = torch.cuda.is_available()
    for p in prompts[:1]:
        for _ in range(max(warmup, 0)):
            generate_once(p)  # warm-up, results discarded

    ttfts, itls, throughputs, latencies = [], [], [], []
    outputs: list[dict[str, Any]] = []
    peak_alloc_gb = peak_reserved_gb = None
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    for _ in range(max(runs, 1)):
        for prompt in prompts:
            if cuda:
                torch.cuda.synchronize()
            res = generate_once(prompt)
            m = metrics_from_result(res)
            ttfts.append(m["ttft_ms"])
            itls.append(m["itl_ms"])
            throughputs.append(m["throughput_tok_s"])
            latencies.append(m["total_latency_s"])
            outputs.append({"prompt": prompt, "text": res.text, "token_ids": res.token_ids,
                            "input_tokens": res.input_token_count, "metrics": m,
                            "assistant_stats": getattr(res, "assistant_stats", {}) or {}})

    if cuda:
        torch.cuda.synchronize()
        peak_alloc_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3)
        peak_reserved_gb = round(torch.cuda.max_memory_reserved() / 1e9, 3)

    return {
        "n_prompts": len(prompts), "runs": runs, "warmup": warmup,
        "ttft_ms": _stats(ttfts), "itl_ms": _stats(itls),
        "itl_basis": outputs[-1]["metrics"]["itl_basis"] if outputs else "token_step",
        "throughput_tok_s": _stats(throughputs), "total_latency_s": _stats(latencies),
        "peak_vram_allocated_gb": peak_alloc_gb, "peak_vram_reserved_gb": peak_reserved_gb,
        "max_new_tokens": max_new_tokens, "outputs": outputs,
    }
