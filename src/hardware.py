"""Hardware detection. Every capability: SUPPORTED/UNSUPPORTED/NOT INSTALLED/NOT VERIFIED.

Never assumes a GPU. Works CPU-only. Import is cheap: torch is imported lazily inside audit()
so unit tests for config/metrics can run without torch.
"""
from __future__ import annotations

import importlib
import importlib.metadata as md
import platform
import shutil
import sys
from typing import Any

SUPPORTED, UNSUPPORTED, NOT_INSTALLED, NOT_VERIFIED = (
    "SUPPORTED", "UNSUPPORTED", "NOT INSTALLED", "NOT VERIFIED",
)


def _pkg(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def _sdpa_probes(torch: Any, device: str) -> dict[str, str]:
    """Actually call SDPA under each forced backend; success = usable for this shape/dtype."""
    probes: dict[str, str] = {}
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except Exception as e:  # very old torch
        return {"error": repr(e)}
    try:
        import torch.nn.functional as F

        dtype = torch.float16 if device == "cuda" else torch.float32
        q = torch.randn(1, 4, 128, 64, device=device, dtype=dtype)
        for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
            backend = getattr(SDPBackend, name, None)
            if backend is None:
                probes[name] = NOT_INSTALLED
                continue
            try:
                with sdpa_kernel(backend):
                    F.scaled_dot_product_attention(q, q, q, is_causal=True)
                    if device == "cuda":
                        torch.cuda.synchronize()
                probes[name] = SUPPORTED
            except Exception as e:
                probes[name] = f"{UNSUPPORTED} ({type(e).__name__})"
    except Exception as e:
        probes["error"] = repr(e)
    return probes


def audit() -> dict[str, Any]:
    """Return a JSON-serialisable hardware/capability report."""
    rep: dict[str, Any] = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": platform.processor() or None,
        "packages": {p: _pkg(p) for p in
                     ("torch", "transformers", "accelerate", "bitsandbytes", "flash-attn", "peft", "psutil")},
        "disk_free_gb": round(shutil.disk_usage(".").free / 1e9, 2),
        "capabilities": {},
    }
    caps: dict[str, str] = rep["capabilities"]

    # RAM
    try:
        import psutil

        vm = psutil.virtual_memory()
        rep["ram"] = {"total_gb": round(vm.total / 1e9, 2), "available_gb": round(vm.available / 1e9, 2)}
    except Exception:
        rep["ram"] = {"total_gb": None, "available_gb": None}

    try:
        torch = importlib.import_module("torch")
    except Exception as e:
        rep["torch_error"] = repr(e)
        for k in ("cuda", "sdpa", "flash_attention_2", "flash_attention_3", "bf16_gpu",
                  "fp16_gpu", "int8_bitsandbytes", "nf4_bitsandbytes", "speculative_decoding"):
            caps[k] = NOT_INSTALLED
        return rep

    rep["torch"] = torch.__version__
    rep["cuda_runtime"] = torch.version.cuda
    cuda = bool(torch.cuda.is_available())
    rep["cuda_available"] = cuda
    caps["cuda"] = SUPPORTED if cuda else UNSUPPORTED

    cc = None
    if cuda:
        p = torch.cuda.get_device_properties(0)
        cc = (p.major, p.minor)
        free, total = torch.cuda.mem_get_info(0)
        rep["gpu"] = {
            "count": torch.cuda.device_count(), "name": p.name,
            "compute_capability": f"{p.major}.{p.minor}",
            "total_memory_gb": round(total / 1e9, 2), "free_memory_gb": round(free / 1e9, 2),
        }
    else:
        rep["gpu"] = None

    caps["sdpa"] = SUPPORTED if hasattr(torch.nn.functional, "scaled_dot_product_attention") else UNSUPPORTED
    caps["fp16_gpu"] = SUPPORTED if cuda else UNSUPPORTED
    caps["bf16_gpu"] = SUPPORTED if (cuda and torch.cuda.is_bf16_supported()) else UNSUPPORTED

    # Flash Attention: import success != GPU support.
    if _pkg("flash-attn") is None:
        caps["flash_attention_2"] = NOT_INSTALLED
    elif not cuda or cc is None or cc < (8, 0):
        caps["flash_attention_2"] = UNSUPPORTED
    else:
        caps["flash_attention_2"] = NOT_VERIFIED  # installed + Ampere+; needs a real probe/run
    caps["flash_attention_3"] = (
        NOT_VERIFIED if (cuda and cc and cc >= (9, 0) and _pkg("flash-attn")) else
        (NOT_INSTALLED if _pkg("flash-attn") is None else UNSUPPORTED))

    rep["sdpa_backend_probes"] = _sdpa_probes(torch, "cuda" if cuda else "cpu")

    if _pkg("bitsandbytes") is None:
        caps["int8_bitsandbytes"] = caps["nf4_bitsandbytes"] = NOT_INSTALLED
    elif not cuda:
        caps["int8_bitsandbytes"] = caps["nf4_bitsandbytes"] = UNSUPPORTED
    else:
        try:
            importlib.import_module("bitsandbytes")
            ok = cc is not None and cc >= (7, 0)
            caps["int8_bitsandbytes"] = caps["nf4_bitsandbytes"] = NOT_VERIFIED if ok else UNSUPPORTED
        except Exception as e:
            caps["int8_bitsandbytes"] = caps["nf4_bitsandbytes"] = f"{UNSUPPORTED} ({type(e).__name__})"

    caps["speculative_decoding"] = SUPPORTED if _pkg("transformers") else NOT_INSTALLED
    rep["speculative_note"] = (
        "Transformers assisted generation (assistant_model / prompt_lookup_num_tokens) available; "
        "tokenizer/vocab compatibility must be checked per model pair."
        if _pkg("transformers") else "transformers not installed")
    return rep


def is_cuda_capable(rep: dict[str, Any]) -> bool:
    return bool(rep.get("cuda_available"))
