"""Experiment records: append-only CSV + JSON stores. Never silently overwrites."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CSV_COLUMNS = [
    "experiment_id", "timestamp", "label", "model", "revision", "device", "gpu",
    "dtype", "attention_requested", "attention_resolved", "attention_status",
    "quantization", "speculative_mode", "draft_model", "max_new_tokens",
    "n_prompts", "runs", "ttft_ms_median", "itl_ms_median", "itl_basis",
    "throughput_tok_s_median", "total_latency_s_median", "peak_vram_gb",
    "load_time_s", "acceptance_rate", "token_agreement", "text_similarity",
    "quality_status", "verification_status",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_experiment_id(label: str) -> str:
    return f"{label}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"


@dataclass
class ExperimentRecord:
    experiment_id: str
    label: str
    model: str
    timestamp: str = field(default_factory=now_iso)
    revision: str | None = None
    device: str | None = None
    gpu: str | None = None
    dtype: str | None = None
    attention_requested: str | None = None
    attention_resolved: str | None = None
    attention_status: str = "NOT VERIFIED"
    quantization: str = "none"
    speculative_mode: str = "none"
    draft_model: str | None = None
    max_new_tokens: int = 32
    n_prompts: int = 0
    runs: int = 0
    ttft_ms_median: float | None = None
    itl_ms_median: float | None = None
    itl_basis: str = "token_step"
    throughput_tok_s_median: float | None = None
    total_latency_s_median: float | None = None
    peak_vram_gb: float | None = None
    peak_vram_reserved_gb: float | None = None
    load_time_s: float | None = None
    acceptance_rate: float | None = None
    token_agreement: float | None = None
    text_similarity: float | None = None
    quality_status: str = "NOT_EVALUATED"
    verification_status: str = "NOT VERIFIED"  # VERIFIED | NOT VERIFIED | UNSUPPORTED | FAILED
    hardware: dict[str, Any] = field(default_factory=dict)
    software: dict[str, Any] = field(default_factory=dict)
    config_hash: str = ""
    outputs: list[dict[str, Any]] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def csv_row(self) -> dict[str, Any]:
        d = self.to_dict()
        return {c: d.get(c) for c in CSV_COLUMNS}


def software_snapshot() -> dict[str, Any]:
    snap = {"os": platform.platform(), "python": sys.version.split()[0]}
    try:
        import torch

        snap["torch"] = torch.__version__
        snap["cuda_runtime"] = torch.version.cuda
    except Exception as e:
        snap["torch"] = f"unavailable ({e!r})"
    try:
        import transformers

        snap["transformers"] = transformers.__version__
    except Exception:
        pass
    return snap


def config_hash_of(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


class ExperimentStore:
    """Append-only stores under results/: experiments.json (list), experiments.csv, raw/<id>.json."""

    def __init__(self, results_dir: str | Path = "results"):
        self.dir = Path(results_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "raw").mkdir(exist_ok=True)
        self.json_path = self.dir / "experiments.json"
        self.csv_path = self.dir / "experiments.csv"

    def load_all(self) -> list[dict[str, Any]]:
        if not self.json_path.exists():
            return []
        try:
            data = json.loads(self.json_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def save(self, record: ExperimentRecord, *, overwrite_raw: bool = False) -> Path:
        """Append to JSON list + CSV; write immutable raw/<id>.json. Refuses raw overwrite."""
        raw_path = self.dir / "raw" / f"{record.experiment_id}.json"
        if raw_path.exists() and not overwrite_raw:
            raise FileExistsError(f"refusing to overwrite experiment record: {raw_path}")
        all_records = self.load_all()
        if any(r.get("experiment_id") == record.experiment_id for r in all_records):
            raise FileExistsError(f"experiment_id already exists (append-only): {record.experiment_id}")
        all_records.append(record.to_dict())
        self.json_path.write_text(json.dumps(all_records, indent=2, default=str), encoding="utf-8")
        raw_path.write_text(json.dumps(record.to_dict(), indent=2, default=str), encoding="utf-8")

        write_header = not self.csv_path.exists()
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if write_header:
                w.writeheader()
            w.writerow({k: ("" if v is None else v) for k, v in record.csv_row().items()})
        return raw_path

    def baseline_outputs(self) -> list[dict[str, Any]] | None:
        """Most recent ACCEPTED-or-baseline record's outputs, as the quality reference."""
        for r in reversed(self.load_all()):
            if "baseline" in (r.get("label") or "") and r.get("outputs"):
                return r["outputs"]
        return None
