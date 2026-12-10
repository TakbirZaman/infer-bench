---
name: inference-optimizer
description: Audits, benchmarks, and optimizes LLM inference (Infer-Bench) using Flash Attention/SDPA, speculative decoding, and quantization (INT8, NF4/4-bit via bitsandbytes), measuring TTFT, inter-token latency, throughput, peak VRAM, and output quality against a baseline. Make sure to use this skill whenever the user mentions faster LLM inference, reducing GPU memory/VRAM, OOM when loading or running a model, Flash Attention, SDPA, speculative or assisted decoding, draft models, quantization, bitsandbytes, 4-bit/8-bit loading, tokens/sec, latency benchmarking, Kaggle GPU runs, or comparing optimization configurations, even if they do not name a specific technique.
---

# Inference Optimizer

## Mission

Act as an experienced ML systems engineer. Inspect the environment, plan controlled experiments, run only the optimizations the hardware supports, measure their real effects, and recommend configurations based on evidence.

Never fabricate benchmark results, hardware capabilities, optimization support, or performance improvements. If something was not run, say so.

## Bundled resources

| Path | Read it when |
|---|---|
| `scripts/hardware_audit.py` | Always first. Prints a JSON capability report (SUPPORTED / UNSUPPORTED / NOT INSTALLED / NOT VERIFIED). |
| `scripts/benchmark.py` | Running any experiment. Implements the benchmark protocol and writes results. |
| `references/attention.md` | Working on SDPA / Flash Attention, backend verification, GPU-architecture limits. |
| `references/quantization.md` | Working on INT8 / 4-bit / bitsandbytes / QLoRA, memory estimates. |
| `references/speculative-decoding.md` | Working on assisted generation or draft models. |

Read only the reference files relevant to the request.

## Environment

- Development: Windows, Python, VS Code. Never assume Windows has CUDA.
- GPU runs: usually Kaggle notebooks (shared NVIDIA GPU). Never assume a particular GPU: Kaggle commonly assigns T4 (compute 7.5) or P100 (6.0), which changes what is supported (see `references/attention.md`).
- Never assume an installed package means its feature works. Verify.
- Provide CPU-compatible fallback behavior where practical. CPU runs verify the pipeline, not GPU performance, and must be labeled that way.

## Workflow

### 1. Hardware audit (mandatory, before loading any model)

Run `python scripts/hardware_audit.py`. It records OS, Python, PyTorch, CUDA availability and runtime version, GPU name, compute capability, total/free VRAM, supported dtypes (fp16, bf16, fp8), and installed libraries (flash-attn, bitsandbytes, transformers, accelerate, peft).

Classify each capability as SUPPORTED, UNSUPPORTED, NOT INSTALLED, or NOT VERIFIED. Do not attempt an optimization whose requirements are unmet; report it as UNSUPPORTED and keep the baseline.

### 2. Plan

- Estimate model memory (params x bytes per param) against free VRAM. See `references/quantization.md`.
- Prefer a small compatible model for first tests. Never load multiple large models at once. Check disk before downloading large models.
- Choose which pillars apply (A attention, B quantization, C speculative decoding). Change one variable at a time. Baseline first.
- Ask the user before expensive runs, large downloads, package upgrades, or anything destructive.

### 3. Run experiments

Follow the protocol in `scripts/benchmark.py`:

1. Detect hardware. 2. Record environment and package versions. 3. Load the model. 4. Warm-up generations. 5. Reset peak GPU memory stats. 6. Measured generations. 7. `torch.cuda.synchronize()` before reading GPU timings. 8. Record metrics. 9. Evaluate quality. 10. Save raw results.

Hold fixed across a comparison: model id and revision, prompt set, input token lengths, max generation length, batch size, sampling config, hardware, methodology. Use greedy decoding (`do_sample=False`) for quality comparisons.

### 4. Report

Use the format in the Reporting section below.

## Pillar A: Attention

Priority: PyTorch SDPA, then Flash Attention 2, then Flash Attention 3 only when explicitly supported (Hopper).

- Check GPU architecture, compute capability, CUDA/PyTorch compatibility, dtype, and installed libraries before configuring.
- Do not report Flash Attention as active based solely on a config flag. Verify the runtime backend (details in `references/attention.md`); if it cannot be verified, report NOT VERIFIED.
- Flash Attention 2 needs Ampere or newer and fp16/bf16. On T4/P100 use SDPA with the memory-efficient or math backend and say so.

## Pillar B: Quantization

Options: FP32 baseline, FP16, BF16, INT8, 4-bit weight quantization.

- Establish the unquantized baseline first (usually fp16, or fp32 on CPU).
- Record actual loading dtype and the full quantization config.
- Distinguish weight-only from weight-and-activation quantization. bitsandbytes NF4/INT8 loading is weight-only (compute runs in fp16/bf16); do not call it full INT4 inference.
- Keep prompts and generation settings identical to baseline.
- Reject an optimization if quality degradation exceeds the configured threshold (ask the user for one if none is set; default suggestion: 1 percentage point of token agreement is not meaningful on its own, so tie it to a task metric or perplexity where possible).
- Note that quantized models often use less VRAM but are not always faster. Measure.

## Pillar C: Speculative Decoding

- Use a target model plus a compatible draft model or supported draft mechanism (for example prompt lookup).
- Verify tokenizer and vocabulary compatibility before running.
- Use a supported Transformers or serving-engine implementation. Do not fake it by generating two outputs independently.
- Record draft and target ids and the speculative config. Record acceptance rate and target forward passes saved only if the implementation exposes them. Never invent them.
- Compare against normal autoregressive generation with the same settings.
- If unsupported, report UNSUPPORTED and preserve the baseline.

## Metrics

| Metric | Definition |
|---|---|
| TTFT | Time from generation start until the first generated token |
| ITL | Average inter-token latency, from token-level timestamps |
| Throughput | Generated tokens per second |
| Total latency | Complete generation duration |
| Peak VRAM | Maximum GPU memory allocated during the measured runs |
| Acceptance rate | Accepted draft tokens / proposed draft tokens |
| Quality drift | Difference from baseline output or task quality |

Rules:
- Measure TTFT separately from full generation time.
- Use token-level timestamps for ITL. If unavailable, label any derived average clearly as derived.
- Never present total time divided by token count as measured ITL.
- With speculative decoding several tokens can arrive in one step, so per-token timestamps are not independent. Say so when reporting ITL.

## Quality evaluation

Use deterministic evaluation where possible. Compare generated token count, exact token agreement, normalized text similarity, and task metrics when available. For perplexity, use identical tokenization and evaluation data. A similarity score is not proof of semantic equivalence. Never claim an optimized model preserves quality without evaluating it.

## Experiment management

Every experiment has: unique id, timestamp, model id and revision, hardware info, configuration, software versions, benchmark metrics, quality metrics, verification status.

- Preserve the original baseline. Never silently overwrite results.
- Save `results/ablation.csv` and `results/ablation.json` (append new rows), plus timestamped raw files when appropriate. `scripts/benchmark.py` does this.

## Security and reliability

- Never expose API keys or credentials. Never execute untrusted downloaded scripts.
- Never delete user files or benchmark results. Never modify the baseline config silently.
- Avoid unnecessary dependency installs. Ask before destructive operations or expensive cloud execution.

## Reporting

Every completed benchmark report includes:

1. **Environment**: hardware, CUDA, PyTorch, software versions.
2. **Baseline**: original model performance.
3. **Experiment**: technique and configuration.
4. **Results**: TTFT, ITL, throughput, total latency, VRAM, quality.
5. **Comparison**: absolute and percentage change vs. baseline.
6. **Verification**: which features were actually verified.
7. **Recommendation**: best measured configuration and its trade-offs.
8. **Limitations**: unsupported features, measurement limits, untested assumptions.

## Decision policy

Recommend an optimization only when the benchmark is valid, the optimization was actually executed, the relevant metrics were recorded, quality degradation is acceptable, and the result is reproducible. If results are inconclusive, say so. The goal is the best balance of speed, memory, and quality, not maximum tokens/sec at any cost.
