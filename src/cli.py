"""CLI: audit | baseline | benchmark | ablation | compare | report

Examples:
  python -m src.cli audit
  python -m src.cli baseline
  python -m src.cli benchmark --config configs/default.yaml
  python -m src.cli ablation
  python -m src.cli compare
  python -m src.cli report
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import ConfigError, load_config
from .experiment import ExperimentStore
from .hardware import audit


def _setup() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _load(args) -> dict:
    return load_config(getattr(args, "config", "configs/default.yaml"),
                       "configs/models.yaml", "configs/benchmark.yaml")


def _store(args) -> ExperimentStore:
    return ExperimentStore(getattr(args, "results_dir", "results"))


def cmd_audit(args) -> int:
    rep = audit()
    text = json.dumps(rep, indent=2, default=str)
    print(text)
    if getattr(args, "out", None):
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"[written] {args.out}", file=sys.stderr)
    return 0


def cmd_baseline(args) -> int:
    from .pipeline import run_experiment

    cfg = _load(args)
    rec = run_experiment(cfg, label="baseline", store=_store(args),
                         dtype_req="float32", attention_req="eager", quant_req="none",
                         speculative_mode="none", is_baseline=True)
    print(json.dumps({k: rec.to_dict().get(k) for k in
                      ("experiment_id", "label", "throughput_tok_s_median", "ttft_ms_median",
                       "verification_status", "quality_status")}, indent=2, default=str))
    return 0 if rec.throughput_tok_s_median else 2


def cmd_benchmark(args) -> int:
    from .pipeline import run_experiment

    cfg = _load(args)
    rec = run_experiment(
        cfg, label=args.label or "benchmark", store=_store(args),
        dtype_req=args.dtype, attention_req=args.attention, quant_req=args.quantization,
        speculative_mode=args.speculative, draft_model=args.draft,
        is_baseline=args.is_baseline)
    print(f"{rec.experiment_id}: tok/s={rec.throughput_tok_s_median} ttft_ms={rec.ttft_ms_median} "
          f"quality={rec.quality_status} verification={rec.verification_status} notes={rec.notes[:200]}")
    return 0 if rec.throughput_tok_s_median else 2


def cmd_ablation(args) -> int:
    from .pipeline import run_experiment

    cfg = _load(args)
    store = _store(args)
    hw = audit()
    exps = (cfg.get("benchmark", {}) or {}).get("experiments") or []
    if not exps:  # benchmark.yaml may not be merged into cfg['benchmark'] experiments; read it directly
        try:
            from .config import load_yaml

            exps = load_yaml("configs/benchmark.yaml").get("experiments", [])
        except Exception:
            exps = []
    if not exps:
        print("no experiments defined in configs/benchmark.yaml", file=sys.stderr)
        return 2
    if store.baseline_outputs() is None:
        print("[ablation] no baseline found; running baseline first")
        run_experiment(cfg, label="baseline", store=store, dtype_req="float32",
                       attention_req="eager", quant_req="none", speculative_mode="none",
                       is_baseline=True, hw=hw)
    ran: list = []
    for e in exps:
        label = e.get("label", "exp")
        if label == "best_combination":
            continue  # derived from measured results below, never a hardcoded duplicate
        print(f"[ablation] {label} ...")
        ran.append(run_experiment(cfg, label=label, store=store,
                       dtype_req=e.get("dtype") if e.get("dtype") not in (None, "auto") else None,
                       attention_req=e.get("attention"),
                       quant_req=e.get("quantization"),
                       speculative_mode=e.get("speculative_mode"),
                       draft_model=e.get("draft_model"), hw=hw))
    ran.append(_run_best_combination(cfg, store, hw, ran))
    print("[ablation] done; run `python -m src.cli report` for the comparison report")
    return 0


def _run_best_combination(cfg, store, hw, ran) -> object | None:
    """Experiment 7: best measured compatible combination (attention + quant/spec only
    if that pillar actually ran, was ACCEPTED, and was at least as fast as plain sdpa)."""
    from .pipeline import run_experiment

    ok = [r for r in ran if r.throughput_tok_s_median and r.quality_status == "ACCEPTED"]
    attn = [r for r in ok if r.label in ("sdpa", "flash_attention_2")]
    quant = [r for r in ok if (r.quantization or "none") != "none"]
    spec = [r for r in ok if (r.speculative_mode or "none") != "none"]
    if not attn and not quant and not spec:
        print("[ablation] best_combination: no compatible measured pillar to combine; skipping")
        return None
    best_attn = max(attn, key=lambda r: r.throughput_tok_s_median) if attn else None
    best_quant = max(quant, key=lambda r: r.throughput_tok_s_median) if quant else None
    best_spec = max(spec, key=lambda r: r.throughput_tok_s_median) if spec else None
    ref = best_attn.throughput_tok_s_median if best_attn else 0.0
    # A pillar joins the combination only if it did not slow things down vs plain attention.
    use_quant = best_quant if (best_quant and best_quant.throughput_tok_s_median >= ref) else None
    use_spec = best_spec if (best_spec and best_spec.throughput_tok_s_median >= ref) else None
    print(f"[ablation] best_combination: attention={best_attn.attention_requested if best_attn else 'eager'} "
          f"quant={use_quant.quantization if use_quant else 'none'} "
          f"spec={use_spec.speculative_mode if use_spec else 'none'}")
    return run_experiment(
        cfg, label="best_combination", store=store, hw=hw,
        attention_req=(best_attn.attention_requested if best_attn else "eager"),
        quant_req=(use_quant.quantization if use_quant else "none"),
        speculative_mode=(use_spec.speculative_mode if use_spec else "none"),
        draft_model=(use_spec.draft_model if use_spec else None))


def cmd_compare(args) -> int:
    from .recommendations import recommend

    cfg = _load(args)
    records = _store(args).load_all()
    rec = recommend(records, (cfg.get("recommendation", {}) or {}).get("weights"))
    print(json.dumps(rec, indent=2, default=str))
    return 0


def cmd_report(args) -> int:
    from .reporting import write_report

    cfg = _load(args)
    records = _store(args).load_all()
    out = Path(_store(args).dir) / "report.md"
    write_report(records, out, hardware=audit(),
                 weights=(cfg.get("recommendation", {}) or {}).get("weights"))
    print(f"[written] {out}")
    print(out.read_text(encoding="utf-8"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="infer-bench", description="LLM inference optimization laboratory")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--results-dir", default="results")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("audit", help="hardware + capability audit (JSON)")
    a.add_argument("--out", default=None)
    a.set_defaults(fn=cmd_audit)

    for name, fn, help_ in (("baseline", cmd_baseline, "run FP32/eager baseline experiment"),
                            ("ablation", cmd_ablation, "run controlled ablation experiments"),
                            ("compare", cmd_compare, "recommend best measured configuration"),
                            ("report", cmd_report, "write results/report.md")):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)

    b = sub.add_parser("benchmark", help="run one experiment (config-driven, one variable at a time)")
    b.add_argument("--label", default=None)
    b.add_argument("--is-baseline", action="store_true")
    b.add_argument("--dtype", default=None, choices=[None, "auto", "float32", "float16", "bfloat16"])
    b.add_argument("--attention", default=None, choices=[None, "eager", "sdpa", "flash_attention_2"])
    b.add_argument("--quantization", default=None, choices=[None, "none", "int8", "nf4"])
    b.add_argument("--speculative", default=None, choices=[None, "none", "prompt_lookup", "assistant"])
    b.add_argument("--draft", default=None, help="draft model id (speculative=assistant)")
    b.set_defaults(fn=cmd_benchmark)
    return p


def main(argv: list[str] | None = None) -> int:
    _setup()
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        print(f"not found: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
