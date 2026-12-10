"""Quantization: FP32/FP16/BF16 dtypes + bitsandbytes INT8 / NF4 (weight-only).

bitsandbytes schemes are weight-only: weights are stored in 8/4 bits and dequantised for
matmul (compute in fp16/bf16). They are NOT full INT8/INT4 activation inference.
"""
from __future__ import annotations

from typing import Any

from .hardware import NOT_INSTALLED, UNSUPPORTED


class UnsupportedQuantization(RuntimeError):
    pass


BYTES_PER_PARAM = {"float32": 4.0, "float16": 2.0, "bfloat16": 2.0, "int8": 1.0, "nf4": 0.5}


def estimate_weight_gb(params_b: float, method: str) -> float:
    return round(params_b * BYTES_PER_PARAM[method], 3)


def build_quant_config(method: str, dtype_name: str, audit: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-serialisable description + (on GPU) the BitsAndBytesConfig builder info.

    Raises UnsupportedQuantization when the hardware/library cannot support it.
    Pure apart from the optional transformers import inside the caller.
    """
    caps = audit.get("capabilities", {})
    if method == "none":
        return {"method": "none", "kind": "dtype-only", "compute_dtype": dtype_name}
    if not audit.get("cuda_available"):
        raise UnsupportedQuantization(
            "bitsandbytes quantization requires a CUDA GPU; this host is exposed as UNSUPPORTED, baseline preserved")
    cap = caps.get("int8_bitsandbytes") if method == "int8" else caps.get("nf4_bitsandbytes")
    if cap == NOT_INSTALLED or audit.get("packages", {}).get("bitsandbytes") is None:
        raise UnsupportedQuantization("bitsandbytes not installed (NOT INSTALLED)")
    if str(cap).startswith(UNSUPPORTED):
        raise UnsupportedQuantization(f"bitsandbytes {method} unsupported on this GPU: {cap}")
    if method == "int8":
        return {"method": "int8", "kind": "weight-only (LLM.int8)", "load_in_8bit": True,
                "llm_int8_threshold": 6.0, "compute_dtype": dtype_name}
    if method == "nf4":
        compute = dtype_name if dtype_name in ("float16", "bfloat16") else "float16"
        return {"method": "nf4", "kind": "weight-only 4-bit NF4 + double quant", "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": compute,
                "bnb_4bit_use_double_quant": True}
    raise UnsupportedQuantization(f"unknown quantization method: {method!r}")


def to_bitsandbytes_config(desc: dict[str, Any], torch: Any) -> Any:
    from transformers import BitsAndBytesConfig

    compute = getattr(torch, desc.get("compute_dtype", "float16"), torch.float16)
    if desc["method"] == "int8":
        return BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=compute, bnb_4bit_use_double_quant=True)
