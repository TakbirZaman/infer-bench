"""HF model runner: centralised loading, deterministic generation, token-level timing.

TTFT/ITL come from a streamer that timestamps every generation step (token-level timing).
With speculative decoding several tokens can arrive in one step, so ITL there is labelled
'step' basis, not independent per-token latency (per skill methodology).
"""
from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


class TokenTimestampStreamer:
    """Minimal streamer compatible with transformers' generate(streamer=...) protocol.

    Records (timestamp, new_token_ids) at every step so TTFT and ITL are measured, not derived.
    Duck-typed like BaseStreamer: put()/end() methods.
    """

    def __init__(self, prompt_len: int):
        self.prompt_len = prompt_len
        self.steps: list[tuple[float, list[int]]] = []
        self._calls = 0
        self._last: list[int] = []

    def put(self, value: Any) -> bool:
        """transformers calls put() with the prompt ids first, then only the new tokens
        per step (1-D in _sample, [batch, k] for assisted generation). Handle both:
        a new-token call is recorded verbatim; a full-sequence call records the suffix
        beyond the previously seen prefix."""
        if hasattr(value, "detach"):
            ids = [int(i) for i in value.detach().cpu().reshape(-1).tolist()]
        else:
            ids = [int(i) for i in value]
        self._calls += 1
        if self._calls == 1:
            self._last = ids  # prompt echo; not a generated step
            return True
        if self._last and len(ids) > len(self._last) and ids[:len(self._last)] == self._last:
            new_ids = ids[len(self._last):]
        else:
            new_ids = ids  # new-tokens-only call (standard _sample path)
        self._last = ids if (self._last and len(ids) > len(new_ids)) else self._last + new_ids
        if new_ids:
            self.steps.append((time.perf_counter(), new_ids))
        return True

    def end(self) -> None:
        pass


@dataclass
class GenerationResult:
    text: str
    token_ids: list[int]
    input_token_count: int
    token_timestamps: list[tuple[float, list[int]]] = field(default_factory=list)
    elapsed_s: float = 0.0
    ttft_s: float | None = None
    itl_basis: str = "token_step"  # token_step | derived_average_approximation
    assistant_stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunnerConfig:
    model_id: str
    revision: str | None = None
    dtype: str = "float16"        # resolved torch dtype name
    device: str = "cuda"          # resolved device
    attention: str = "sdpa"       # transformers impl to request
    quantization: str = "none"
    draft_model_id: str | None = None
    speculative_mode: str = "none"  # none | prompt_lookup | assistant
    prompt_lookup_num_tokens: int = 3
    num_assistant_tokens: int = 5


class ModelRunner:
    def __init__(self, cfg: RunnerConfig, quant_desc: dict[str, Any] | None = None,
                 attention_decision: Any = None):
        self.cfg = cfg
        self.quant_desc = quant_desc or {"method": "none"}
        self.attention_decision = attention_decision
        self.model = None
        self.draft_model = None
        self.tokenizer = None
        self.draft_tokenizer = None
        self.load_time_s: float | None = None
        self.memory_footprint_gb: float | None = None

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .quantization import to_bitsandbytes_config as to_bnb

        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(self.cfg.model_id, revision=self.cfg.revision)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self.tokenizer = tok

        kwargs: dict[str, Any] = {"revision": self.cfg.revision,
                                  "attn_implementation": self.cfg.attention}
        try:
            kwargs["dtype"] = getattr(torch, self.cfg.dtype)  # transformers >=4.56
        except Exception:
            kwargs["torch_dtype"] = getattr(torch, self.cfg.dtype)
        if self.cfg.quantization != "none":
            kwargs["quantization_config"] = to_bnb(self.quant_desc, torch)
            kwargs["device_map"] = "auto"  # requires accelerate (GPU/Colab); quant is GPU-gated upstream

        self.model = AutoModelForCausalLM.from_pretrained(self.cfg.model_id, **kwargs)
        if self.cfg.quantization == "none" and self.cfg.device not in (None, "auto"):
            self.model = self.model.to(self.cfg.device)
        try:
            self.memory_footprint_gb = round(self.model.get_memory_footprint() / 1e9, 3)
        except Exception:
            self.memory_footprint_gb = None

        if self.cfg.speculative_mode == "assistant":
            if not self.cfg.draft_model_id:
                raise ValueError("speculative_mode='assistant' requires draft_model_id")
            dtok = AutoTokenizer.from_pretrained(self.cfg.draft_model_id, revision=self.cfg.revision)
            if dtok.pad_token is None:
                dtok.pad_token = dtok.eos_token
            self.draft_tokenizer = dtok
            dkwargs: dict[str, Any] = {"revision": self.cfg.revision, "attn_implementation": self.cfg.attention,
                                       "dtype": getattr(torch, self.cfg.dtype)}
            self.draft_model = AutoModelForCausalLM.from_pretrained(self.cfg.draft_model_id, **dkwargs)
            if self.cfg.device not in (None, "auto"):
                self.draft_model = self.draft_model.to(self.cfg.device)
        self.load_time_s = round(time.perf_counter() - t0, 3)
        log.info("loaded %s in %.2fs (dtype=%s attn=%s quant=%s)", self.cfg.model_id,
                 self.load_time_s, self.cfg.dtype, self.cfg.attention, self.cfg.quantization)

    def unload(self) -> None:
        self.model = None
        self.draft_model = None
        self.tokenizer = None
        self.draft_tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ------------------------------------------------------------------ generation
    def _encode(self, prompt: str):

        if self.tokenizer.chat_template and getattr(self.tokenizer, "chat_template", None):
            try:
                messages = [{"role": "user", "content": prompt}]
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                enc = self.tokenizer(text, return_tensors="pt")
            except Exception:
                enc = self.tokenizer(prompt, return_tensors="pt")
        else:
            enc = self.tokenizer(prompt, return_tensors="pt")
        dev = next(self.model.parameters()).device
        return {k: v.to(dev) for k, v in enc.items()}

    def generate(self, prompt: str, max_new_tokens: int = 32, seed: int = 42) -> GenerationResult:
        """One deterministic generation with token-step timestamps (TTFT/ITL inputs)."""
        import torch

        from .speculative import (
            SpeculativeUnsupported,
            check_draft_compatibility,
            extract_assistant_stats,
        )

        if self.model is None:
            raise RuntimeError("model not loaded; call load() first")
        torch.manual_seed(seed)
        inputs = self._encode(prompt)
        prompt_len = inputs["input_ids"].shape[1]
        streamer = TokenTimestampStreamer(prompt_len)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
            "streamer": streamer,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        assistant_stats: dict[str, Any] = {}
        if self.cfg.speculative_mode == "prompt_lookup":
            gen_kwargs["prompt_lookup_num_tokens"] = int(self.cfg.prompt_lookup_num_tokens)
        elif self.cfg.speculative_mode == "assistant":
            compat = check_draft_compatibility(self.tokenizer, self.draft_tokenizer)
            if not compat["compatible"]:
                raise SpeculativeUnsupported(f"draft incompatible: {compat['reason']} ({compat})")
            gen_kwargs["assistant_model"] = self.draft_model
            gen_kwargs["num_assistant_tokens"] = int(self.cfg.num_assistant_tokens)

        start = time.perf_counter()
        try:
            out = self.model.generate(**inputs, **gen_kwargs)
        except Exception as e:
            if self.cfg.speculative_mode != "none":
                raise SpeculativeUnsupported(f"assisted generation failed in installed transformers: {e!r}") from e
            raise
        if self.cfg.device == "cuda" or str(next(self.model.parameters()).device).startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        gen_ids = out[0, prompt_len:].tolist()
        ttft = (streamer.steps[0][0] - start) if streamer.steps else None
        if self.cfg.speculative_mode != "none":
            assistant_stats = extract_assistant_stats(out)
        return GenerationResult(
            text=self.tokenizer.decode(gen_ids, skip_special_tokens=True),
            token_ids=[int(i) for i in gen_ids],
            input_token_count=int(prompt_len),
            token_timestamps=streamer.steps,
            elapsed_s=round(elapsed, 4),
            ttft_s=round(ttft, 4) if ttft is not None else None,
            assistant_stats=assistant_stats,
        )
