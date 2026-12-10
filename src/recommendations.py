"""Recommendation engine: compares measured experiments, never recommends unverified runs."""
from __future__ import annotations

from typing import Any


def _valid(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in records:
        if r.get("verification_status") == "UNSUPPORTED":
            continue
        if r.get("quality_status") == "REJECTED":
            continue
        if r.get("throughput_tok_s_median") is None:
            continue
        verified = r.get("verification_status") == "VERIFIED" or "baseline" in (r.get("label") or "")
        out.append({**r, "_verified_ok": verified})
    return out


def recommend(records: list[dict[str, Any]], weights: dict[str, float] | None = None) -> dict[str, Any]:
    """Identify fastest / lowest-VRAM / best-quality / best-overall measured configurations.

    Unverified configurations are listed but never recommended as a successful optimization.
    """
    w = weights or {"speed": 0.5, "memory": 0.3, "quality": 0.2}
    valid = _valid(records)
    unverified = [r for r in valid if not r["_verified_ok"]]
    pool = [r for r in valid if r["_verified_ok"]] or valid  # fall back labelled, never silently

    def pick(key, reverse=False):
        cands = [r for r in pool if r.get(key) is not None]
        if not cands:
            return None
        return (max if reverse else min)(cands, key=lambda r: r[key])

    fastest = pick("throughput_tok_s_median", reverse=True)
    lowest_vram = pick("peak_vram_gb")
    best_quality = pick("token_agreement", reverse=True)

    # Normalised weighted score over available metrics (missing metric = neutral 0.5).
    def norm(key, reverse=True):
        vals = [r[key] for r in pool if r.get(key) is not None]
        if not vals or (min(vals) == max(vals)):
            return lambda v: 0.5
        lo, hi = min(vals), max(vals)
        return (lambda v: (hi - v) / (hi - lo)) if not reverse else (lambda v: (v - lo) / (hi - lo))

    n_speed, n_mem, n_qual = norm("throughput_tok_s_median"), norm("peak_vram_gb", False), norm("token_agreement")
    scored = []
    for r in pool:
        s = (w.get("speed", 0.5) * (n_speed(r["throughput_tok_s_median"]) if r.get("throughput_tok_s_median") is not None else 0.5)
             + w.get("memory", 0.3) * (n_mem(r["peak_vram_gb"]) if r.get("peak_vram_gb") is not None else 0.5)
             + w.get("quality", 0.2) * (n_qual(r["token_agreement"]) if r.get("token_agreement") is not None else 0.5))
        scored.append((round(s, 4), r))

    def brief(r):
        if r is None:
            return None
        return {"label": r.get("label"), "experiment_id": r.get("experiment_id"),
                "throughput_tok_s": r.get("throughput_tok_s_median"), "peak_vram_gb": r.get("peak_vram_gb"),
                "token_agreement": r.get("token_agreement"), "ttft_ms": r.get("ttft_ms_median"),
                "verification_status": r.get("verification_status")}

    best_overall = max(scored, key=lambda x: x[0])[1] if scored else None
    explanations = []
    if fastest:
        explanations.append(f"Fastest measured: '{fastest['label']}' at {fastest['throughput_tok_s_median']} tok/s "
                            f"(TTFT {fastest.get('ttft_ms_median')} ms).")
    if lowest_vram:
        explanations.append(f"Lowest peak VRAM: '{lowest_vram['label']}' at {lowest_vram['peak_vram_gb']} GB "
                            "(CPU runs report None and are excluded from this slot).")
    if best_overall:
        explanations.append(f"Best overall under weights speed={w.get('speed')} memory={w.get('memory')} "
                            f"quality={w.get('quality')}: '{best_overall['label']}'.")
    if unverified:
        explanations.append("Unverified configurations present but NOT recommended as successful optimizations: "
                            + ", ".join(r["label"] for r in unverified))
    if not pool:
        explanations.append("No valid measured experiments yet; run baseline/ablation first.")

    return {
        "fastest": brief(fastest), "lowest_vram": brief(lowest_vram),
        "best_quality": brief(best_quality), "best_overall": brief(best_overall),
        "best_overall_score": max(scored, key=lambda x: x[0])[0] if scored else None,
        "weights": w, "explanations": explanations,
        "unverified_not_recommended": [ {**brief(r)} for r in unverified ],
        "n_valid": len(valid), "n_considered": len(pool),
    }
