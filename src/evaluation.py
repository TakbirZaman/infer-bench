"""Output-quality evaluation vs a baseline.

Lexical similarity is NOT proof of semantic equivalence; it is reported as drift only.
Perplexity is supported on identical tokenisation/data (see perplexity()).
"""
from __future__ import annotations

import difflib
import re
import statistics
from typing import Any

_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return _WS.sub(" ", (text or "").strip().lower())


def token_agreement(baseline_ids: list[int], candidate_ids: list[int]) -> float:
    """Exact positional token agreement over the shorter sequence (1.0 = identical prefix & length)."""
    if not baseline_ids and not candidate_ids:
        return 1.0
    if not baseline_ids or not candidate_ids:
        return 0.0
    n = min(len(baseline_ids), len(candidate_ids))
    agree = sum(1 for i in range(n) if baseline_ids[i] == candidate_ids[i])
    return round(agree / max(len(baseline_ids), len(candidate_ids)), 4)


def text_similarity(a: str, b: str) -> float:
    return round(difflib.SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio(), 4)


def compare_outputs(baseline_outputs: list[dict[str, Any]], candidate_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate quality drift across prompts. Baseline outputs are the frozen reference."""
    agreements, similarities, length_devs = [], [], []
    per_prompt = []
    for b, c in zip(baseline_outputs, candidate_outputs, strict=False):
        agree = token_agreement(b.get("token_ids", []), c.get("token_ids", []))
        sim = text_similarity(b.get("text", ""), c.get("text", ""))
        blen = max(len(b.get("token_ids", [])), 1)
        dev = abs(len(c.get("token_ids", [])) - blen) / blen
        agreements.append(agree)
        similarities.append(sim)
        length_devs.append(dev)
        per_prompt.append({"prompt": c.get("prompt", b.get("prompt", "")),
                           "token_agreement": agree, "text_similarity": sim,
                           "length_ratio_dev": round(dev, 4)})
    agg = {
        "token_agreement": round(statistics.median(agreements), 4) if agreements else None,
        "text_similarity": round(statistics.median(similarities), 4) if similarities else None,
        "length_ratio_dev": round(statistics.median(length_devs), 4) if length_devs else None,
        "per_prompt": per_prompt,
        "note": "Lexical/token drift vs baseline; not proof of semantic equivalence.",
    }
    return agg


def quality_status(quality: dict[str, Any] | None, min_agreement: float,
                   max_length_dev: float) -> str:
    """ACCEPTED / REJECTED / NOT_EVALUATED against configured thresholds."""
    if not quality or quality.get("token_agreement") is None:
        return "NOT_EVALUATED"
    if quality["token_agreement"] < min_agreement:
        return "REJECTED"
    if quality.get("length_ratio_dev") is not None and quality["length_ratio_dev"] > max_length_dev:
        return "REJECTED"
    return "ACCEPTED"


def perplexity(model: Any, tokenizer: Any, text: str, device: str = "cpu") -> float | None:
    """Token-level perplexity on identical tokenisation. Only meaningful on shared eval data."""
    import torch

    try:
        enc = tokenizer(text, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        if ids.shape[1] < 2:
            return None
        with torch.no_grad():
            out = model(ids, labels=ids)
        return round(float(torch.exp(out.loss)), 3)
    except Exception:
        return None
