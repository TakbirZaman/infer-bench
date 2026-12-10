"""Benchmark report generation (markdown) from experiment records."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .recommendations import recommend


def _fmt(v: Any, suffix: str = "") -> str:
    return "n/a" if v is None else f"{v}{suffix}"


def build_report(records: list[dict[str, Any]], hardware: dict[str, Any] | None = None,
                 weights: dict[str, float] | None = None) -> str:
    rec = recommend(records, weights)
    lines = [
        "# Infer-Bench Benchmark Report", "",
        "Generated from append-only experiment records in `results/experiments.json`. "
        "Unsupported/unverified features are labelled, never presented as measured wins.", "",
    ]
    if hardware:
        lines += ["## Environment", "",
                  f"- OS: `{hardware.get('os')}`  Python: `{hardware.get('python')}`  "
                  f"torch: `{hardware.get('torch')}`  CUDA: `{hardware.get('cuda_runtime')}` "
                  f"(available={hardware.get('cuda_available')})",
                  f"- GPU: `{hardware.get('gpu')}`", f"- RAM: `{hardware.get('ram')}`",
                  f"- Capabilities: `{hardware.get('capabilities')}`", ""]
    lines += ["## Experiments", "",
              "| Label | tok/s | TTFT ms | ITL ms | Peak VRAM GB | Token agreement | Quality | Verification |",
              "|---|---:|---:|---:|---:|---:|---|---|"]
    for r in records:
        lines.append(
            f"| {r.get('label')} | {_fmt(r.get('throughput_tok_s_median'))} | {_fmt(r.get('ttft_ms_median'))} "
            f"| {_fmt(r.get('itl_ms_median'))} | {_fmt(r.get('peak_vram_gb'))} | {_fmt(r.get('token_agreement'))} "
            f"| {r.get('quality_status')} | {r.get('verification_status')} |")
    base = next((r for r in records if "baseline" in (r.get("label") or "")), None)
    if base and base.get("throughput_tok_s_median"):
        lines += ["", "## vs Baseline", ""]
        for r in records:
            if r is base or not r.get("throughput_tok_s_median"):
                continue
            delta = (r["throughput_tok_s_median"] / base["throughput_tok_s_median"] - 1) * 100
            lines.append(f"- `{r.get('label')}`: throughput {delta:+.1f}% vs baseline, "
                         f"TTFT {_fmt(r.get('ttft_ms_median'))} ms (baseline {_fmt(base.get('ttft_ms_median'))} ms).")
    lines += ["", "## Recommendations", ""]
    for slot in ("fastest", "lowest_vram", "best_quality", "best_overall"):
        b = rec.get(slot)
        lines.append(f"- **{slot}**: {b['label']} (tok/s={b.get('throughput_tok_s')}, "
                     f"VRAM={b.get('peak_vram_gb')} GB, agreement={b.get('token_agreement')}, "
                     f"status={b.get('verification_status')})" if b else f"- **{slot}**: none measured")
    lines += [""] + [f"- {e}" for e in rec["explanations"]]
    lines += ["", "## Limitations", "",
              "- Lexical/token similarity is drift, not semantic-equivalence proof.",
              "- ITL with speculative decoding arrives in bursts; treat it as step latency.",
              "- CPU timings verify the pipeline only and must not be read as GPU performance.", ""]
    return "\n".join(lines)


def write_report(records: list[dict[str, Any]], out_path: str | Path,
                 hardware: dict[str, Any] | None = None, weights: dict[str, float] | None = None) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(build_report(records, hardware, weights), encoding="utf-8")
    return p
