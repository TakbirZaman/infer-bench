"""Attention backend resolution + verification.

Rule (from the preserved skill): a config flag is NOT proof. VERIFIED requires a real
forced-backend SDPA probe (or profiler evidence); otherwise NOT VERIFIED.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .hardware import NOT_INSTALLED, NOT_VERIFIED, SUPPORTED, UNSUPPORTED


class UnsupportedAttention(RuntimeError):
    pass


@dataclass
class AttentionDecision:
    requested: str
    transformers_impl: str
    fallback_used: bool
    status: str  # SUPPORTED / NOT VERIFIED / UNSUPPORTED / NOT INSTALLED
    reason: str


def resolve_attention(requested: str, audit: dict[str, Any], dtype_name: str) -> AttentionDecision:
    """Map requested backend to a transformers impl, with honest fallbacks. Pure (testable)."""
    caps = audit.get("capabilities", {})
    if requested == "eager":
        return AttentionDecision(requested, "eager", False, SUPPORTED, "explicit eager baseline")
    if requested == "sdpa":
        if caps.get("sdpa") == NOT_INSTALLED:
            return AttentionDecision(requested, "eager", True, NOT_INSTALLED,
                                     "torch SDPA unavailable; falling back to eager")
        return AttentionDecision(requested, "sdpa", False, NOT_VERIFIED,
                                 "sdpa requested; kernel verification happens via probe_sdpa_backend()")
    if requested == "flash_attention_2":
        if caps.get("flash_attention_2") == NOT_INSTALLED:
            return AttentionDecision(requested, "sdpa", True, NOT_INSTALLED,
                                     "flash-attn not installed; falling back to sdpa")
        if caps.get("flash_attention_2") == UNSUPPORTED or not audit.get("cuda_available"):
            return AttentionDecision(requested, "sdpa", True, UNSUPPORTED,
                                     "flash_attention_2 needs CUDA + Ampere (cc>=8.0) + fp16/bf16; falling back to sdpa")
        if dtype_name not in ("float16", "bfloat16"):
            return AttentionDecision(requested, "sdpa", True, UNSUPPORTED,
                                     f"flash_attention_2 requires fp16/bf16, got {dtype_name}; falling back to sdpa")
        return AttentionDecision(requested, "flash_attention_2", False, NOT_VERIFIED,
                                 "flash_attention_2 requested; kernel use must be confirmed on the real model path")
    raise UnsupportedAttention(f"unknown attention backend: {requested!r}")


def probe_sdpa_backend(torch: Any, device: str) -> dict[str, str]:
    """Force each SDPA backend on a probe tensor. SUPPORTED means usable for that shape/dtype."""
    from .hardware import _sdpa_probes

    return _sdpa_probes(torch, device)


def verify_model_attention(model: Any, decision: AttentionDecision) -> dict[str, Any]:
    """Inspect what transformers actually resolved. Config says what was requested, not the kernel."""
    resolved = getattr(getattr(model, "config", None), "_attn_implementation", None)
    return {
        "requested": decision.requested,
        "transformers_impl_requested": decision.transformers_impl,
        "transformers_resolved": resolved,
        "fallback_used": decision.fallback_used,
        "status": decision.status,
        "reason": decision.reason,
        "note": "VERIFIED only via forced-backend probe/profiler on the real path; resolved config alone is NOT VERIFIED.",
    }
