# Infer-Bench — LLM Inference Optimization Laboratory

Reproducible benchmarking of LLM inference optimizations: **Flash Attention / SDPA**,
**quantization (INT8, NF4 4-bit)**, and **speculative decoding** — measured against a
frozen baseline with TTFT, inter-token latency, throughput, peak VRAM and output-quality
drift. Every claim is backed by an append-only experiment record; unsupported features are
recorded `UNSUPPORTED`, never faked.

Authoritative methodology: [`agent/inference-optimizer/SKILL.md`](agent/inference-optimizer/SKILL.md)
(preserved from the original `.skill` bundle, with its `references/` and `scripts/`).

## Quick start (Windows)

```powershell
cd D:\infer-bench
pip install -r requirements.txt          # CPU-runnable core; GPU extras below
python -m src.cli audit                  # hardware/capability report (JSON) — always first
python -m src.cli baseline               # FP32/eager baseline: freezes the quality reference
python -m src.cli benchmark --config configs/default.yaml --label sdpa --attention sdpa
python -m src.cli ablation               # controlled one-variable-at-a-time study
python -m src.cli compare                # fastest / lowest-VRAM / best-quality / best-overall
python -m src.cli report                 # writes results/report.md
python -m pytest tests -q                # unit tests (no GPU, no model download)
```

GPU extras (CUDA host only — never on CPU Windows):
`pip install bitsandbytes>=0.43` and, for Flash Attention 2 on Ampere+ with matching CUDA,
`pip install flash-attn --no-build-isolation`. Absence is reported honestly
(`NOT INSTALLED`) with SDPA fallback.

## Google Colab

Open `notebooks/infer_bench_colab.ipynb`. It audits the *assigned* GPU first (never assumes
T4/A100), installs deps, clones/uploads the project, runs baseline → single experiments →
ablation → compare/report, and zips `results/` for download (or copy to Drive). Results are
append-only files, so a disconnect loses nothing already saved.

## Architecture

```
configs/            default.yaml · models.yaml · benchmark.yaml  (single source of truth)
src/
  hardware.py       OS/Python/torch/CUDA/GPU/RAM/lib audit; SUPPORTED/UNSUPPORTED/…
  config.py         YAML merge + validation (dtype/attention/quant/device/spec gates)
  attention.py      backend resolution + forced-backend probe verification
  quantization.py   dtype / INT8 / NF4 descriptors (weight-only, labelled as such)
  speculative.py    genuine assisted-generation compatibility + exposed-stats only
  runner.py         HF loading (centralised), deterministic generate, token-step streamer
  benchmark.py      warm-up, repeated runs, CUDA sync, peak allocated/reserved VRAM,
                    TTFT (separate), ITL (token-step; derived averages labelled)
  evaluation.py     token agreement, text similarity, length drift, perplexity hook
  experiment.py     append-only records -> results/experiments.{json,csv}, results/raw/<id>.json
  recommendations.py fastest / lowest-VRAM / best-quality / best-overall (weighted, verified-only)
  reporting.py      markdown report vs baseline, with limitations
  pipeline.py       one-experiment orchestration with hardware gates
  cli.py            audit | baseline | benchmark | ablation | compare | report
scripts/            thin wrappers for the same commands
agent/inference-optimizer/  preserved SKILL.md + references/ + scripts/
```

## Benchmark methodology

- Baseline first (FP32/eager on CPU, FP16/SDPA-eligible on GPU), then **one variable at a time**.
- Fixed across a comparison: model id+revision, prompts, token limits, greedy decoding
  (`do_sample=False`), seed, hardware, warm-up + repeated runs (median ± stdev reported).
- TTFT from the first token-step timestamp; ITL from token-step intervals (labelled
  `derived_average_approximation` when only a single step exists). With speculative decoding
  tokens arrive in bursts, so step latency is reported as such.
- `torch.cuda.synchronize()` before timers/memory reads; `reset_peak_memory_stats()` per run.
- Quality: exact token agreement + normalized text similarity + length drift vs the frozen
  baseline. Lexical similarity is **drift, not semantic-equivalence proof**. Below
  `quality.min_token_agreement` (default 0.80) a run is `REJECTED` and never recommended.
- Quantized runs keep identical prompts/settings; bitsandbytes INT8/NF4 are **weight-only**
  (dequantise for matmul) and are labelled that way.
- Acceptance rate is reported only if the installed transformers exposes it; otherwise
  "not exposed". Speculative decoding uses real `assistant_model` / `prompt_lookup_num_tokens`
  assisted generation — never two independent generations stitched together.

## Supported / unsupported

| Feature | Needs | On CPU-only Windows | On Colab GPU |
|---|---|---|---|
| Baseline FP32 + SDPA probe | torch | ✅ verified locally | ✅ |
| Flash Attention 2 | flash-attn + Ampere+ + fp16/bf16 | NOT INSTALLED → SDPA fallback | depends on assigned GPU |
| Flash Attention 3 / FP8 | Hopper + FA3 interface | UNSUPPORTED | only H100-class |
| INT8 / NF4 (bitsandbytes) | CUDA + bitsandbytes (+accelerate) | UNSUPPORTED (recorded) | ✅ if installed |
| Speculative: prompt-lookup | transformers | ✅ (genuine assisted gen) | ✅ |
| Speculative: assistant draft | same-vocab smaller draft | needs a compatible pair; default target has no smaller Qwen2.5 draft → prompt-lookup is used | pair Qwen2.5-1.5B target + 0.5B draft |

Model memory estimate: weights GB ≈ params × bytes/param (fp32 4, fp16/bf16 2, int8 1, nf4 ~0.5)
plus KV cache, activations and ~1 GB CUDA context — compare against *free* VRAM from `audit`.

## Results format

`results/experiments.json` (append-only list), `results/experiments.csv`, and immutable
`results/raw/<experiment_id>.json` per run. Each record carries: id, timestamp, model+revision,
hardware, software versions, attention (requested/resolved/status), quantization, speculative
config, token counts, metrics, quality, verification status, config hash.

## Reproducing an experiment

```powershell
python -m src.cli baseline
python -m src.cli benchmark --label sdpa --attention sdpa --dtype auto
python -m src.cli benchmark --label nf4 --quantization nf4 --dtype float16 --attention sdpa   # GPU only
python -m src.cli benchmark --label spec_lookup --speculative prompt_lookup --attention sdpa
python -m src.cli compare; python -m src.cli report
```

## Troubleshooting

- `device=cuda requested but CUDA is unavailable` → run `audit`; on CPU use `--dtype auto`
  (resolves to FP32) — never force CUDA.
- `UNSUPPORTED: bitsandbytes…` on a GPU host → `pip install bitsandbytes` matching your torch
  CUDA build; check `python -c "import bitsandbytes"`.
- Flash Attention falls back to SDPA → expected on T4/P100/pre-Ampere or without `flash-attn`;
  the record shows the fallback and reason.
- OOM with quantization → smaller model, shorter inputs, or NF4; CPU/disk offload distorts
  latency and is not used silently.
- Tests need no GPU and no downloads: `python -m pytest tests -q`.

## Verified on GPU — Tesla T4, Google Colab (2026-12-10)

torch 2.14.1+cu130, CUDA 13.0, `Qwen/Qwen2.5-0.5B-Instruct`, 3 prompts × (1 warmup + 2 runs), 32 new tokens, greedy.

| Experiment | tok/s (median) | TTFT ms | Peak VRAM GB | Token agreement | Status |
|---|---:|---:|---:|---:|---|
| baseline (FP32/eager) | 31.142 | 41.1 | 1.991 | 1.0 | VERIFIED / ACCEPTED |
| SDPA (fp16) | 33.756 | 35.7 | 1.014 | 1.0 | VERIFIED / ACCEPTED |
| SDPA + prompt-lookup speculative | 36.421 | 35.95 | 1.014 | 1.0 | VERIFIED / ACCEPTED |
| FlashAttention-2 request | 33.353 | 36.6 | 1.014 | 1.0 | VERIFIED as **SDPA fallback** (flash-attn NOT INSTALLED; T4 cc 7.5 < 8.0 anyway) |
| INT8 (bitsandbytes, weight-only) | 7.784 | 147.45 | 0.645 | 1.0 | VERIFIED / ACCEPTED (exact output, ~4× slower — dequant overhead) |
| NF4 4-bit (bitsandbytes, weight-only) | 23.519 | 45.7 | 0.477 | 0.3125 | VERIFIED / **REJECTED** (below `min_token_agreement` 0.80 — quality gate working as designed) |
| Ablation `best_combination` (SDPA + prompt-lookup) | 37.597 | 34.05 | 1.014 | 1.0 | VERIFIED / ACCEPTED |

Clean ablation re-run (fixed labelling, same T4): baseline 29.29 → SDPA 33.05 → SDPA-fallback
(FA2 request) 36.59 → INT8 8.13 ACCEPTED → NF4 23.67 REJECTED (agreement 0.3125, reproduced) →
prompt-lookup 35.64 → derived best_combination 36.93 tok/s, all agreement 1.0 except NF4.

Assistant-model speculative decoding (genuine `assistant_model`, 1.5B target + 0.5B draft, T4):
baseline 1.5B = 27.79 tok/s @ 3.10 GB; assisted = 22.29 tok/s @ 4.15 GB, token agreement **1.0**
(exact greedy equivalence), acceptance rate *not exposed* by transformers 4.57. Verdict: mechanism
VERIFIED, but slower on this short-prompt workload (draft overhead dominates at 32 tokens) — not
recommended at this scale. (The 1.5B baseline record's REJECTED flag is a cross-model comparison
artifact vs the previous 0.5B reference; its metrics are valid and it correctly served as the
reference for the assisted run.)

Caveats: in the first Colab ablation pass, rows other than the explicit baseline inherited
`speculative=prompt_lookup` from `default.yaml` (a labelling bug, since fixed + regression-tested);
those rows are SDPA+lookup runs. Measurements themselves were real generations. Token
agreement is exact-position greedy agreement vs FP32 baseline — harsh for 4-bit; NF4's 0.31 does
not mean the text is unreadable, it means drift is real and was rejected by policy.

## Limitations

- Short-sequence attention gains are small; long-context effects are not claimed from short prompts.
- Verified on one Colab Tesla T4 (cc 7.5) and one CPU Windows host. Cross-GPU behaviour
  (Ampere+ FlashAttention-2, Hopper FA3, A100/L4/H100) remains `NOT VERIFIED` until run there.
  Colab's free tier does not ship `bitsandbytes` — install it (`pip install bitsandbytes`)
  before quantization experiments, as the notebook's quantization cell does.
- Pre-existing unrelated files (`ARCHITECTURE.md`, `DATABASE_DESIGN.md`, `ERP_INTEGRATION.md`)
  were left untouched.

## Release preparation

```powershell
git init; git add -A; git commit -m "Infer-Bench 1.0.0"
# push to your fork (remote: TakbirZaman/infer-bench); Colab notebook clones it directly
python -m pytest tests -q
```
