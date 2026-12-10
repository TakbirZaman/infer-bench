"""Single-experiment orchestration: config -> gated load -> benchmark -> quality -> store.

One variable changes per experiment (attention OR quantization OR speculative), per the
preserved skill. Unsupported configurations are recorded UNSUPPORTED with no fake metrics.
"""
from __future__ import annotations

import logging
from typing import Any

from . import benchmark as bench
from .attention import resolve_attention, verify_model_attention
from .config import resolve_dtype_and_device
from .evaluation import compare_outputs, quality_status
from .experiment import (
    ExperimentRecord,
    ExperimentStore,
    config_hash_of,
    new_experiment_id,
    software_snapshot,
)
from .hardware import SUPPORTED
from .hardware import audit as hardware_audit
from .quantization import build_quant_config
from .runner import ModelRunner, RunnerConfig

log = logging.getLogger(__name__)


def _gpu_name(hw: dict[str, Any]) -> str | None:
    g = hw.get("gpu")
    return g.get("name") if isinstance(g, dict) else None


def run_experiment(cfg: dict[str, Any], *, label: str, store: ExperimentStore,
                   dtype_req: str | None = None, attention_req: str | None = None,
                   quant_req: str | None = None, speculative_mode: str | None = None,
                   draft_model: str | None = None, is_baseline: bool = False,
                   hw: dict[str, Any] | None = None) -> ExperimentRecord:
    hw = hw or hardware_audit()
    model_cfg = dict(cfg.get("model", {}))
    if dtype_req:
        model_cfg["dtype"] = dtype_req
    if attention_req:
        model_cfg["attention"] = attention_req
    if quant_req:
        model_cfg["quantization"] = quant_req
    # One-variable-at-a-time: speculative decoding is OFF unless explicitly requested.
    # (Inheriting it from default.yaml silently turned every ablation row into spec+attention.)
    model_cfg["speculative"] = {**(model_cfg.get("speculative") or {}),
                                "mode": speculative_mode or "none"}
    if draft_model:
        model_cfg["draft_model"] = draft_model

    rec = ExperimentRecord(
        experiment_id=new_experiment_id(label), label=label,
        model=model_cfg.get("id", "unknown"), revision=model_cfg.get("revision"),
        gpu=_gpu_name(hw), hardware=hw, software=software_snapshot(),
        config_hash=config_hash_of(model_cfg),
        quantization=model_cfg.get("quantization", "none"),
        speculative_mode=(model_cfg.get("speculative") or {}).get("mode", "none"),
        draft_model=model_cfg.get("draft_model"),
        attention_requested=model_cfg.get("attention", "sdpa"),
    )
    prompts = cfg.get("prompts") or (cfg.get("benchmark", {}) or {}).get("prompts") or []
    gen = cfg.get("generation", {})
    bench_cfg = cfg.get("benchmark", {}) or {}
    rec.max_new_tokens = int(gen.get("max_new_tokens", bench_cfg.get("max_new_tokens", 32)))
    rec.n_prompts = len(prompts)
    rec.runs = int(bench_cfg.get("runs", 2))

    # ---- gates (recorded, never faked) -------------------------------------
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        dtype_name, device = resolve_dtype_and_device(model_cfg, cuda_ok)
        rec.dtype, rec.device = dtype_name, device
        decision = resolve_attention(model_cfg.get("attention", "sdpa"), hw, dtype_name)
        rec.attention_resolved, rec.attention_status = decision.transformers_impl, decision.status
        quant_desc = build_quant_config(model_cfg.get("quantization", "none"), dtype_name, hw)
    except Exception as e:
        rec.verification_status = "UNSUPPORTED"
        rec.notes = f"gated before load: {e}"
        store.save(rec)
        log.warning("%s -> UNSUPPORTED: %s", label, e)
        return rec

    spec_cfg = model_cfg.get("speculative") or {}
    runner = ModelRunner(RunnerConfig(
        model_id=model_cfg["id"], revision=model_cfg.get("revision"),
        dtype=dtype_name, device=device, attention=decision.transformers_impl,
        quantization=model_cfg.get("quantization", "none"),
        draft_model_id=model_cfg.get("draft_model"),
        speculative_mode=spec_cfg.get("mode", "none"),
        prompt_lookup_num_tokens=int(spec_cfg.get("prompt_lookup_num_tokens", 3)),
        num_assistant_tokens=int(spec_cfg.get("num_assistant_tokens", 5)),
    ), quant_desc=quant_desc, attention_decision=decision)

    try:
        runner.load()
        rec.load_time_s = runner.load_time_s
        attn_info = verify_model_attention(runner.model, decision)
        probes = hw.get("sdpa_backend_probes", {}) if isinstance(hw.get("sdpa_backend_probes"), dict) else {}

        def gen_once(prompt: str):
            return runner.generate(prompt, max_new_tokens=rec.max_new_tokens,
                                   seed=int(gen.get("seed", 42)))

        result = bench.run_benchmark(
            gen_once, prompts,
            warmup=int(bench_cfg.get("warmup", 1)), runs=int(bench_cfg.get("runs", 2)),
            max_new_tokens=rec.max_new_tokens)

        rec.ttft_ms_median = (result["ttft_ms"] or {}).get("median")
        rec.itl_ms_median = (result["itl_ms"] or {}).get("median")
        rec.itl_basis = result.get("itl_basis", "token_step")
        rec.throughput_tok_s_median = (result["throughput_tok_s"] or {}).get("median")
        rec.total_latency_s_median = (result["total_latency_s"] or {}).get("median")
        rec.peak_vram_gb = result.get("peak_vram_allocated_gb")
        rec.peak_vram_reserved_gb = result.get("peak_vram_reserved_gb")
        rec.outputs = result["outputs"]

        # acceptance rate: only if exposed
        for o in result["outputs"]:
            ar = (o.get("assistant_stats") or {}).get("acceptance_rate")
            if ar is not None:
                rec.acceptance_rate = ar
                break

        # ---- quality vs frozen baseline ------------------------------------
        q_cfg = cfg.get("quality", {}) or {}
        min_agree = float(q_cfg.get("min_token_agreement", 0.80))
        max_dev = float(q_cfg.get("max_length_ratio_dev", 0.50))
        if is_baseline:
            rec.token_agreement, rec.text_similarity = 1.0, 1.0
            rec.quality_status = "ACCEPTED"
        else:
            baseline_out = store.baseline_outputs()
            if baseline_out:
                quality = compare_outputs(baseline_out, result["outputs"])
                rec.token_agreement = quality.get("token_agreement")
                rec.text_similarity = quality.get("text_similarity")
                rec.quality_status = quality_status(quality, min_agree, max_dev)
                rec.notes = quality.get("note", "")
            else:
                rec.quality_status = "NOT_EVALUATED"
                rec.notes = "no baseline outputs found; run baseline first for quality comparison"

        # ---- verification ---------------------------------------------------
        sdpa_ok = any(v == SUPPORTED for v in probes.values() if isinstance(v, str))
        if is_baseline or attention_req == "eager":
            rec.verification_status = "VERIFIED"
        elif decision.transformers_impl == "sdpa" and sdpa_ok:
            rec.verification_status = "VERIFIED"  # forced-backend probe evidence (skill method 1)
        elif rec.speculative_mode != "none":
            rec.verification_status = "VERIFIED"  # assisted generate() actually executed
        else:
            rec.verification_status = "NOT VERIFIED"
        rec.notes = (rec.notes + f" | attention: {attn_info} | sdpa_probes={probes}").strip(" |")[:2000]
    except Exception as e:
        # Genuine failures (e.g. assisted generation unsupported by this build) are recorded.
        rec.verification_status = "UNSUPPORTED" if rec.speculative_mode != "none" else "FAILED"
        rec.notes = f"load/generate failed: {e!r}"
        log.warning("%s -> %s: %s", label, rec.verification_status, e)
    finally:
        runner.unload()

    store.save(rec)
    log.info("experiment %s throughput=%s tok/s ttft=%s ms quality=%s verification=%s",
             rec.experiment_id, rec.throughput_tok_s_median, rec.ttft_ms_median,
             rec.quality_status, rec.verification_status)
    return rec
