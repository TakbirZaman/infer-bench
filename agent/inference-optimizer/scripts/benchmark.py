#!/usr/bin/env python3
"""Infer-Bench: controlled single-experiment benchmark for HF Transformers models.

One run = one configuration. Run the baseline first (--is-baseline), then change ONE
variable per subsequent run (attention backend, quantization, or draft model).

Examples
  python benchmark.py --model Qwen/Qwen2.5-0.5B-Instruct --label baseline --is-baseline
  python benchmark.py --model Qwen/Qwen2.5-0.5B-Instruct --label sdpa --attn sdpa
  python benchmark.py --model <target> --label nf4 --quant nf4
  python benchmark.py --model <target> --label spec --draft <draft-model>

Outputs (never overwritten, only appended):
  results/ablation.json, results/ablation.csv, results/raw/<experiment_id>.json
Never fabricates metrics: anything not measurable is recorded as null / "not exposed".
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import difflib
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone

DEFAULT_PROMPTS = [
    "Explain in three sentences why the sky appears blue.",
    "Write a Python function that returns the n-th Fibonacci number, with a docstring.",
    "Summarize the main causes of the French Revolution.",
    "List five tips for debugging a slow SQL query.",
]

CSV_COLUMNS = [
    "experiment_id", "timestamp", "label", "model", "revision", "device", "gpu",
    "dtype", "attn_requested", "quant", "draft_model", "batch_size", "max_new_tokens",
    "n_prompts", "runs", "ttft_ms", "itl_ms", "itl_basis", "throughput_tok_s",
    "total_latency_s", "peak_vram_gb", "load_time_s", "acceptance_rate",
    "token_agreement", "text_similarity", "attn_verification", "quality_status",
]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--label", required=True, help="e.g. baseline, sdpa, nf4, spec")
    ap.add_argument("--is-baseline", action="store_true", help="store outputs as the quality reference")
    ap.add_argument("--attn", default=None, choices=[None, "eager", "sdpa", "flash_attention_2"])
    ap.add_argument("--quant", default="none", choices=["none", "int8", "nf4"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    ap.add_argument("--draft", default=None, help="draft model id for assisted generation")
    ap.add_argument("--prompts", default=None, help="text file, one prompt per line")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--runs", type=int, default=3, help="measured passes over all prompts")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--min-agreement", type=float, default=None,
                    help="reject (flag) if token agreement with baseline is below this (0-1)")
    return ap.parse_args()


def main():
    a = parse()
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from transformers.generation.streamers import BaseStreamer
    except Exception as e:
        sys.exit(f"torch/transformers not available ({e!r}). Run scripts/hardware_audit.py and install what is needed.")

    # 1-2. Detect hardware, record environment
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    gpu = torch.cuda.get_device_name(0) if cuda else None
    cc = torch.cuda.get_device_capability(0) if cuda else None
    env = {
        "os": platform.platform(), "python": sys.version.split()[0],
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "transformers": transformers.__version__, "gpu": gpu,
        "compute_capability": f"{cc[0]}.{cc[1]}" if cc else None,
    }
    try:
        import importlib.metadata as md
        for p in ["bitsandbytes", "flash-attn", "accelerate"]:
            try:
                env[p] = md.version(p)
            except md.PackageNotFoundError:
                env[p] = None
    except Exception:
        pass

    # Compatibility gates: refuse unsupported configs instead of silently degrading.
    if a.quant != "none" and not cuda:
        sys.exit("UNSUPPORTED: bitsandbytes quantization requires a CUDA GPU. Baseline preserved.")
    if a.attn == "flash_attention_2" and (not cuda or cc < (8, 0) or env.get("flash-attn") is None):
        sys.exit("UNSUPPORTED/NOT INSTALLED: flash_attention_2 needs flash-attn and an Ampere+ GPU. Use --attn sdpa.")

    if a.dtype == "auto":
        dtype = torch.float16 if cuda else torch.float32
    else:
        dtype = getattr(torch, a.dtype)
    if dtype == torch.bfloat16 and cuda and cc < (8, 0):
        sys.exit("UNSUPPORTED: bfloat16 is not natively supported on this GPU. Use --dtype float16.")

    prompts = DEFAULT_PROMPTS
    if a.prompts:
        with open(a.prompts, encoding="utf-8") as f:
            prompts = [l.strip() for l in f if l.strip()]
    prompts_hash = hashlib.sha1("\n".join(prompts).encode()).hexdigest()[:10]
    slug = a.model.replace("/", "_")

    # 3. Load model (timed)
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"revision": a.revision}
    qcfg = None
    if a.quant == "int8":
        qcfg = BitsAndBytesConfig(load_in_8bit=True)
    elif a.quant == "nf4":
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=dtype if dtype != torch.float32 else torch.float16,
                                  bnb_4bit_use_double_quant=True)
    if qcfg is not None:
        kw["quantization_config"] = qcfg
        kw["device_map"] = "auto"
    else:
        kw["torch_dtype"] = dtype
    if a.attn:
        kw["attn_implementation"] = a.attn

    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    if qcfg is None:
        model.to(device)
    model.eval()
    if cuda:
        torch.cuda.synchronize()
    load_time = time.perf_counter() - t0

    draft = None
    if a.draft:
        dtok = AutoTokenizer.from_pretrained(a.draft)
        if dtok.get_vocab() != tok.get_vocab():
            sys.exit("UNSUPPORTED: draft and target vocabularies differ; speculative decoding not attempted. Baseline preserved.")
        draft = AutoModelForCausalLM.from_pretrained(a.draft, torch_dtype=dtype).to(device).eval()

    actual = {
        "loaded_dtype": str(next(model.parameters()).dtype),
        "attn_implementation_resolved": getattr(model.config, "_attn_implementation", None),
        "memory_footprint_gb": round(model.get_memory_footprint() / 1e9, 3),
        "quant_config": qcfg.to_dict() if qcfg is not None else None,
    }

    # Attention verification: probe only. A resolved config flag is NOT proof.
    attn_verification = "NOT VERIFIED"
    if cuda and a.attn in ("sdpa", "flash_attention_2"):
        try:
            from torch.nn.attention import sdpa_kernel, SDPBackend
            q = torch.randn(1, 8, 128, 64, device="cuda", dtype=torch.float16)
            backend = SDPBackend.FLASH_ATTENTION
            with sdpa_kernel(backend):
                torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
            attn_verification = "PROBE ONLY: SDPA flash backend usable on this GPU; model path not profiled"
        except Exception as e:
            attn_verification = f"NOT VERIFIED: SDPA flash backend probe failed ({type(e).__name__})"

    class TimeStreamer(BaseStreamer):
        """Records a timestamp per put(); first put is the prompt and is skipped."""
        def __init__(self):
            self.stamps, self.counts, self._seen_prompt = [], [], False
        def put(self, value):
            if not self._seen_prompt:
                self._seen_prompt = True
                return
            if cuda:
                torch.cuda.synchronize()
            self.stamps.append(time.perf_counter())
            self.counts.append(int(value.numel()))
        def end(self):
            pass

    def generate_one(prompt):
        inputs = tok(prompt, return_tensors="pt").to(device)
        st = TimeStreamer()
        gen_kw = dict(max_new_tokens=a.max_new_tokens, do_sample=False, streamer=st,
                      pad_token_id=tok.pad_token_id)
        if draft is not None:
            gen_kw["assistant_model"] = draft
        if cuda:
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, **gen_kw)
        if cuda:
            torch.cuda.synchronize()
        t_end = time.perf_counter()
        new_ids = out[0, inputs["input_ids"].shape[1]:].tolist()
        return new_ids, st, t_start, t_end

    # 4. Warm-up
    for i in range(a.warmup):
        generate_one(prompts[i % len(prompts)])

    # 5. Reset peak stats
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    # 6-8. Measured runs
    ttfts, itl_steps, burst_sizes, totals, tputs = [], [], [], [], []
    outputs = None
    for r in range(a.runs):
        run_out = []
        for p in prompts:
            ids, st, t0_, t1_ = generate_one(p)
            run_out.append(ids)
            if not st.stamps:
                continue
            ttfts.append(st.stamps[0] - t0_)
            for j in range(1, len(st.stamps)):
                itl_steps.append(st.stamps[j] - st.stamps[j - 1])
                burst_sizes.append(st.counts[j])
            totals.append(t1_ - t0_)
            if len(ids):
                tputs.append(len(ids) / (t1_ - t0_))
        if outputs is None:
            outputs = run_out  # token ids from first measured run (greedy => deterministic)

    peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 3) if cuda else None

    if not itl_steps:
        itl_ms, itl_basis = None, "not measurable (too few tokens)"
    else:
        multi = any(b > 1 for b in burst_sizes)
        itl_ms = round(statistics.mean(itl_steps) * 1000, 3)
        itl_basis = ("per-step (multi-token bursts present; not per-token)" if multi
                     else "per-token (token-level timestamps)")

    # 9. Quality vs baseline
    os.makedirs(os.path.join(a.results_dir, "raw"), exist_ok=True)
    base_path = os.path.join(a.results_dir, f"baseline_{slug}_{prompts_hash}_{a.max_new_tokens}.json")
    agreement = similarity = None
    quality_status = "no baseline to compare"
    if a.is_baseline:
        if os.path.exists(base_path):
            sys.exit(f"Refusing to overwrite existing baseline {base_path}. Move it or use a different --results-dir.")
        with open(base_path, "w") as f:
            json.dump({"model": a.model, "token_ids": outputs, "prompts": prompts}, f)
        quality_status = "this run is the baseline"
    elif os.path.exists(base_path):
        base = json.load(open(base_path))["token_ids"]
        agree, total_t, sims = 0, 0, []
        for b, o in zip(base, outputs):
            n = min(len(b), len(o))
            agree += sum(1 for i in range(n) if b[i] == o[i])
            total_t += max(len(b), len(o))
            sims.append(difflib.SequenceMatcher(None, tok.decode(b), tok.decode(o)).ratio())
        agreement = round(agree / total_t, 4) if total_t else None
        similarity = round(statistics.mean(sims), 4)
        quality_status = "compared to baseline (token agreement is positional, not semantic equivalence)"
        if a.min_agreement is not None and agreement is not None and agreement < a.min_agreement:
            quality_status = f"REJECTED: token agreement {agreement} < threshold {a.min_agreement}"

    row = {
        "experiment_id": uuid.uuid4().hex[:12], "timestamp": now(), "label": a.label,
        "model": a.model, "revision": a.revision, "device": device, "gpu": gpu,
        "dtype": actual["loaded_dtype"], "attn_requested": a.attn, "quant": a.quant,
        "draft_model": a.draft, "batch_size": 1, "max_new_tokens": a.max_new_tokens,
        "n_prompts": len(prompts), "runs": a.runs,
        "ttft_ms": round(statistics.mean(ttfts) * 1000, 3) if ttfts else None,
        "itl_ms": itl_ms, "itl_basis": itl_basis,
        "throughput_tok_s": round(statistics.mean(tputs), 3) if tputs else None,
        "total_latency_s": round(statistics.mean(totals), 4) if totals else None,
        "peak_vram_gb": peak_vram, "load_time_s": round(load_time, 3),
        "acceptance_rate": "not exposed" if a.draft else None,
        "token_agreement": agreement, "text_similarity": similarity,
        "attn_verification": attn_verification, "quality_status": quality_status,
    }

    # 10. Save raw results (append-only)
    detail = {**row, "environment": env, "actual_config": actual,
              "ttft_samples_s": ttfts, "device_note": "CPU run: pipeline check only" if not cuda else None}
    with open(os.path.join(a.results_dir, "raw", f"{row['experiment_id']}.json"), "w") as f:
        json.dump(detail, f, indent=2)

    jpath = os.path.join(a.results_dir, "ablation.json")
    existing = json.load(open(jpath)) if os.path.exists(jpath) else []
    existing.append(detail)
    json.dump(existing, open(jpath, "w"), indent=2)

    cpath = os.path.join(a.results_dir, "ablation.csv")
    new = not os.path.exists(cpath)
    with open(cpath, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)

    print(json.dumps(row, indent=2))
    del model, draft
    if cuda:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
