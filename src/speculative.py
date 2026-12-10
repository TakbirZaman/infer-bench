"""Speculative decoding via genuine Transformers assisted generation.

Two real mechanisms (never simulated with two independent generate() calls):
  * prompt_lookup_num_tokens  -- n-gram draft from the prompt itself (no draft model).
  * assistant_model           -- a smaller same-vocab draft model verified by the target.

Acceptance rate is reported ONLY if the installed transformers exposes it
(GenerationOutput / candidate-generator statistics); otherwise "not exposed".
"""
from __future__ import annotations

from typing import Any


class SpeculativeUnsupported(RuntimeError):
    pass


def check_draft_compatibility(target_tok: Any, draft_tok: Any,
                              target_params_b: float | None = None,
                              draft_params_b: float | None = None) -> dict[str, Any]:
    """Tokenizer/vocab + size checks that must pass before any assisted run."""
    checks = {
        "target_vocab_size": len(target_tok.get_vocab()) if target_tok else None,
        "draft_vocab_size": len(draft_tok.get_vocab()) if draft_tok else None,
    }
    same_vocab = (target_tok.get_vocab() == draft_tok.get_vocab()) if (target_tok and draft_tok) else False
    checks["vocab_identical"] = same_vocab
    checks["special_tokens_match"] = (
        getattr(target_tok, "eos_token", None) == getattr(draft_tok, "eos_token", None)
        and getattr(target_tok, "pad_token", None) == getattr(draft_tok, "pad_token", None)
        or getattr(target_tok, "eos_token", None) == getattr(draft_tok, "eos_token", None))
    checks["draft_smaller"] = (
        (draft_params_b is None or target_params_b is None) or draft_params_b < target_params_b)
    checks["compatible"] = bool(same_vocab and checks["draft_smaller"])
    checks["reason"] = ("ok" if checks["compatible"] else
                        "draft must share the target vocabulary exactly and be smaller than the target")
    return checks


def extract_assistant_stats(output: Any) -> dict[str, Any]:
    """Pull acceptance statistics only if transformers exposes them; never invent them."""
    stats: dict[str, Any] = {"acceptance_rate": None, "acceptance_basis": "not exposed by installed transformers"}
    for attr in ("num_assistant_tokens", "assistant_tokens", "accepted_tokens"):
        val = getattr(output, attr, None)
        if val is not None:
            stats["raw_" + attr] = divmod(int(val), 1)[0] if isinstance(val, int) else val
    gen = getattr(output, "generation_config", None)
    for attr in ("num_assistant_tokens", "num_assistant_tokens_schedule"):
        val = getattr(gen, attr, None) if gen else None
        if val is not None:
            stats["generation_config_" + attr] = val
    return stats
