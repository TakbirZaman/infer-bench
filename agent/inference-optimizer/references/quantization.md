# Quantization (Pillar B)

## Contents
- Memory estimation
- bitsandbytes configs
- What the numbers mean
- QLoRA and 8-bit optimizers (training)
- Alternatives
- Common issues

## Memory estimation

Weights only: `GB = params x bytes_per_param / 1e9`
- FP32 4, FP16/BF16 2, INT8 1, 4-bit ~0.5 (plus overhead: quantization constants, embeddings/lm_head often kept in fp16).

Example, 7B model: fp16 14 GB, int8 ~7 GB, 4-bit ~3.5-4 GB. Add KV cache (grows with batch x sequence), activations, and CUDA context (~1 GB). Compare with *free* VRAM from the audit. Kaggle T4 has ~15 GB, so a 7B fp16 model barely fits weights alone; a 1-3B model is the sensible first test.

## bitsandbytes configs

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

# 8-bit
cfg8 = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)

# 4-bit NF4
cfg4 = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,   # use float16 on T4; bfloat16 needs Ampere+
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=cfg4, device_map="auto")
```

Requirements: NVIDIA GPU (compute >= 7.0 for 4-bit paths in practice), recent bitsandbytes, accelerate. Not usable on a CPU-only Windows setup without a compatible build; classify NOT INSTALLED / UNSUPPORTED accordingly.

Record in results: `quant_config` (the full config dict), actual `torch_dtype`, and `model.get_memory_footprint()`.

## What the numbers mean

- These are weight-only schemes: weights stored in 8/4 bits, dequantized for matmul, compute in fp16/bf16. Do not call it INT4 inference.
- Claims like "<1% accuracy loss" or "50%/75% memory reduction" come from papers on specific models. Treat as hypotheses; measure on your model and prompts.
- 8-bit (LLM.int8) is frequently slower than fp16 for generation; 4-bit may be faster or slower depending on batch size and kernels. Do not assume a speedup.
- Prefer NF4 over FP4 for accuracy.

## QLoRA and 8-bit optimizers (training only)

Only relevant if the user is fine-tuning, which is outside the core inference benchmark.
- QLoRA: load base in NF4, `prepare_model_for_kbit_training`, add LoRA adapters with `peft`.
- 8-bit optimizers: `optim="paged_adamw_8bit"` in `TrainingArguments`, or `bnb.optim.AdamW8bit`. Optimizer state memory drops roughly 4x versus fp32 Adam states.

## Alternatives

- GPTQ / AWQ: often faster for production serving than bitsandbytes.
- GGUF (llama.cpp): CPU or mixed inference.
- FP8: Hopper-class GPUs with hardware support.
Only benchmark these if the environment supports them and the user asks.

## Common issues

- **CUDA/bitsandbytes load error**: version mismatch between torch CUDA build and bitsandbytes; reinstall bitsandbytes, check `python -m bitsandbytes`.
- **Slow loading**: large model with offload; use `max_memory` or a smaller model.
- **Quality worse than expected**: try 8-bit, NF4 + double quant, or a larger compute dtype.
- **OOM even with 4-bit**: shorter inputs/outputs, smaller batch, smaller model; CPU/disk offload will distort latency metrics, so label it.
