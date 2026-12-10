# Attention backends (Pillar A)

## Contents
- Support matrix by GPU
- SDPA usage and forcing a backend
- Verifying the backend actually used
- flash-attn library
- Hopper / FP8 caveat
- Common issues

## Support matrix by GPU

| GPU (compute cap.) | SDPA flash | SDPA mem-efficient | flash-attn 2 | bf16 | FA3/FP8 |
|---|---|---|---|---|---|
| P100 (6.0) | no | yes | no | no | no |
| V100 (7.0) | no | yes | no | no | no |
| T4 (7.5) | no (in most PyTorch builds) | yes | no (FA2 needs Ampere+) | no (emulated/slow) | no |
| A100/A10/3090/4090 (8.x) | yes | yes | yes | yes | no |
| H100/H800 (9.0) | yes | yes | yes | yes | yes (FA3, separate Hopper interface) |

Treat the table as a starting point and confirm with `scripts/hardware_audit.py` and the verification step below. Kaggle often gives T4 or P100, so expect SDPA mem-efficient or math, not flash.

Note: the "2-4x speedup / 10-20x memory reduction" figures quoted for Flash Attention apply to the attention computation at long sequences, not whole-model VRAM, and they depend on sequence length. Below roughly 512 tokens gains are small. Measure; do not quote.

## SDPA usage

```python
import torch.nn.functional as F
out = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # [batch, heads, seq, dim]
```

Force or restrict a backend (current API; `torch.backends.cuda.sdp_kernel` is deprecated):

```python
from torch.nn.attention import sdpa_kernel, SDPBackend
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):          # raises if not usable
    out = F.scaled_dot_product_attention(q, k, v)
```

Backends: `FLASH_ATTENTION`, `EFFICIENT_ATTENTION`, `CUDNN_ATTENTION` (newer PyTorch), `MATH`.

With Transformers: `AutoModelForCausalLM.from_pretrained(..., attn_implementation="sdpa")` or `"flash_attention_2"` (requires flash-attn installed, Ampere+, fp16/bf16) or `"eager"` as baseline.

## Verifying the backend actually used

A config flag is not proof. Options, strongest first:
1. Force a single backend with `sdpa_kernel(...)` on a probe call. If it raises, that backend is unusable for that shape/dtype/GPU. Success means it is usable, which is good evidence for supported but still not proof the full model path uses it.
2. Profile a generation with `torch.profiler` and look for kernel names (`flash_fwd`, `fmha`/`efficient_attention`, or plain `bmm`/`softmax` for math).
3. Inspect `model.config._attn_implementation` (reports what was requested/resolved by Transformers, not the kernel).

Report VERIFIED only for 1 or 2 on the real model path; otherwise NOT VERIFIED.

## flash-attn library

```bash
pip install flash-attn --no-build-isolation   # compiles; slow; needs CUDA toolkit matching torch
python -c "from flash_attn import flash_attn_func; print('ok')"
```

Import success does not mean the GPU is supported. Check compute capability >= 8.0. Layout is `[batch, seqlen, heads, dim]` (transposed vs SDPA). Supports causal, `window_size=(left, right)` sliding window, and MQA/GQA when K/V have fewer heads. Dtype must be fp16 or bf16.

## Hopper / FP8 caveat

Do not assume casting tensors to `torch.float8_e4m3fn` and calling `flash_attn_func` runs FA3 FP8 kernels. FA3 ships a separate Hopper interface and FP8 needs per-tensor scaling. Only attempt on H100/H800, follow the installed flash-attn version's documentation, and mark NOT VERIFIED unless a profile confirms the kernels. Reported peak numbers (e.g. ~1.2 PFLOPS) are vendor benchmarks, not results.

## Common issues

- **ImportError flash_attn**: install with `--no-build-isolation`; make sure CUDA toolkit version matches torch's CUDA.
- **No speedup**: sequence too short, or fell back to math/mem-efficient. Check backend.
- **CUDA error / unsupported arch**: compute capability too low; use SDPA.
- **Accuracy difference**: fp16/bf16 kernels differ numerically from eager at ~1e-3. Compare with tolerance, not equality.
- **float32 inputs**: flash kernels do not support them; cast or use another backend.
