#!/usr/bin/env python3
"""Hardware and capability audit for LLM inference optimization.

Prints a JSON report. Every capability is one of:
SUPPORTED, UNSUPPORTED, NOT INSTALLED, NOT VERIFIED.
Works without torch installed (reports NOT INSTALLED).

Usage: python hardware_audit.py [--out audit.json]
"""
import argparse
import importlib
import importlib.metadata as md
import json
import platform
import shutil
import sys

S, U, N, V = "SUPPORTED", "UNSUPPORTED", "NOT INSTALLED", "NOT VERIFIED"


def pkg_version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def audit():
    rep = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "packages": {p: pkg_version(p) for p in
                     ["torch", "transformers", "accelerate", "bitsandbytes",
                      "flash-attn", "peft", "vllm", "numpy"]},
        "disk_free_gb": round(shutil.disk_usage(".").free / 1e9, 1),
        "capabilities": {},
    }
    caps = rep["capabilities"]

    torch = None
    try:
        torch = importlib.import_module("torch")
    except Exception as e:  # not installed or broken
        rep["torch_error"] = repr(e)
    if torch is None:
        for k in ["cuda", "sdpa", "flash_attention_2", "flash_attention_3_fp8",
                  "bf16", "fp16_gpu", "int8_bitsandbytes", "nf4_bitsandbytes",
                  "speculative_decoding"]:
            caps[k] = N
        return rep

    rep["torch"] = torch.__version__
    cuda = torch.cuda.is_available()
    rep["cuda_available"] = cuda
    rep["cuda_runtime"] = torch.version.cuda
    caps["cuda"] = S if cuda else U

    major = minor = None
    if cuda:
        props = torch.cuda.get_device_properties(0)
        major, minor = props.major, props.minor
        free, total = torch.cuda.mem_get_info(0)
        rep["gpu"] = {
            "count": torch.cuda.device_count(),
            "name": props.name,
            "compute_capability": f"{major}.{minor}",
            "total_gb": round(total / 1e9, 2),
            "free_gb": round(free / 1e9, 2),
        }

    cc = (major, minor) if cuda else None
    has_sdpa = hasattr(torch.nn.functional, "scaled_dot_product_attention")
    caps["sdpa"] = S if has_sdpa else U
    caps["fp16_gpu"] = S if cuda else U
    caps["bf16"] = (S if (cuda and torch.cuda.is_bf16_supported()
                          and cc >= (8, 0)) else U)

    # Flash Attention 2: needs library + Ampere+ GPU. Import != operational.
    if pkg_version("flash-attn") is None:
        caps["flash_attention_2"] = N
    elif not cuda:
        caps["flash_attention_2"] = U
    elif cc < (8, 0):
        caps["flash_attention_2"] = U
    else:
        caps["flash_attention_2"] = V  # installed + arch ok; run probe to verify
    caps["flash_attention_3_fp8"] = (
        V if (cuda and cc >= (9, 0) and pkg_version("flash-attn")) else
        (N if pkg_version("flash-attn") is None else U))

    # SDPA backend probes (usable on this GPU/dtype?)
    probes = {}
    if cuda and has_sdpa:
        try:
            from torch.nn.attention import sdpa_kernel, SDPBackend
            q = torch.randn(1, 8, 256, 64, device="cuda", dtype=torch.float16)
            for name in ["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH"]:
                try:
                    with sdpa_kernel(getattr(SDPBackend, name)):
                        torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
                        torch.cuda.synchronize()
                    probes[name] = S
                except Exception as e:
                    probes[name] = f"{U} ({type(e).__name__})"
        except Exception as e:
            probes["error"] = repr(e)
    rep["sdpa_backend_probes_fp16"] = probes or V

    # bitsandbytes
    if pkg_version("bitsandbytes") is None:
        caps["int8_bitsandbytes"] = caps["nf4_bitsandbytes"] = N
    elif not cuda:
        caps["int8_bitsandbytes"] = caps["nf4_bitsandbytes"] = U
    else:
        try:
            importlib.import_module("bitsandbytes")
            ok = cc >= (7, 0)
            caps["int8_bitsandbytes"] = caps["nf4_bitsandbytes"] = V if ok else U
        except Exception as e:
            caps["int8_bitsandbytes"] = caps["nf4_bitsandbytes"] = f"{U} ({type(e).__name__})"

    caps["speculative_decoding"] = (S if pkg_version("transformers") else N)
    caps["speculative_decoding_note"] = (
        "Transformers assisted generation available; tokenizer/vocab compat must be checked per model pair"
        if pkg_version("transformers") else "transformers not installed")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="write JSON report to this path")
    a = ap.parse_args()
    report = audit()
    text = json.dumps(report, indent=2)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
