"""Centralised configuration loading/validation. Nothing in src/ hardcodes model settings."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

VALID_DTYPES = {"auto", "float32", "float16", "bfloat16"}
VALID_ATTENTION = {"eager", "sdpa", "flash_attention_2"}
VALID_QUANT = {"none", "int8", "nf4"}
VALID_SPEC = {"none", "prompt_lookup", "assistant"}
VALID_DEVICE = {"auto", "cpu", "cuda"}


class ConfigError(ValueError):
    pass


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"config not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"config must be a mapping: {p}")
    return data


def load_config(default_path: str | Path = "configs/default.yaml",
                models_path: str | Path | None = None,
                benchmark_path: str | Path | None = None) -> dict[str, Any]:
    """Merge default.yaml <- models.yaml(model block) <- benchmark.yaml(benchmark/gen prompts) <- explicit file if given as default_path."""
    cfg = load_yaml(default_path)
    if models_path and Path(models_path).exists():
        registry = load_yaml(models_path)
        cfg["_model_registry"] = registry  # kept for reference; not required at runtime
    if benchmark_path and Path(benchmark_path).exists():
        over = load_yaml(benchmark_path)
        for key in ("benchmark", "generation", "prompts"):
            if key in over:
                cfg[key] = over[key] if key == "benchmark" and "prompts" not in over.get("benchmark", {}) else cfg.get(key, {})
        bench = over.get("benchmark", {})
        if "prompts" in bench:
            cfg["prompts"] = bench["prompts"]
        if "max_new_tokens" in bench:
            cfg.setdefault("generation", {})["max_new_tokens"] = bench["max_new_tokens"]
    validate(cfg)
    return cfg


def validate(cfg: dict[str, Any]) -> None:
    model = cfg.get("model", {})
    gen = cfg.get("generation", {})
    if not model.get("id"):
        raise ConfigError("model.id is required")
    if model.get("dtype", "auto") not in VALID_DTYPES:
        raise ConfigError(f"model.dtype must be one of {sorted(VALID_DTYPES)}, got {model.get('dtype')}")
    if model.get("attention", "sdpa") not in VALID_ATTENTION:
        raise ConfigError(f"model.attention must be one of {sorted(VALID_ATTENTION)}")
    if model.get("quantization", "none") not in VALID_QUANT:
        raise ConfigError(f"model.quantization must be one of {sorted(VALID_QUANT)}")
    if model.get("device", "auto") not in VALID_DEVICE:
        raise ConfigError(f"model.device must be one of {sorted(VALID_DEVICE)}")
    spec = (model.get("speculative") or {}).get("mode", "none")
    if spec not in VALID_SPEC:
        raise ConfigError(f"model.speculative.mode must be one of {sorted(VALID_SPEC)}")
    if spec == "assistant" and not model.get("draft_model"):
        raise ConfigError("speculative mode 'assistant' requires model.draft_model")
    mnt = int(gen.get("max_new_tokens", 32))
    if mnt <= 0:
        raise ConfigError("generation.max_new_tokens must be > 0")
    w = (cfg.get("recommendation", {}) or {}).get("weights", {})
    if w and abs(sum(float(v) for v in w.values()) - 1.0) > 1e-6:
        raise ConfigError(f"recommendation.weights must sum to 1.0, got {w}")


def resolve_dtype_and_device(model_cfg: dict[str, Any], cuda_available: bool) -> tuple[str, str]:
    """Return (torch_dtype_name, device). auto -> fp16 on CUDA, fp32 on CPU."""
    dev_req = model_cfg.get("device", "auto")
    device = ("cuda" if cuda_available else "cpu") if dev_req == "auto" else dev_req
    if device == "cuda" and not cuda_available:
        raise ConfigError("device=cuda requested but CUDA is unavailable (see `cli audit`)")
    dtype = model_cfg.get("dtype", "auto")
    if dtype == "auto":
        dtype = "float16" if device == "cuda" else "float32"
    return dtype, device
