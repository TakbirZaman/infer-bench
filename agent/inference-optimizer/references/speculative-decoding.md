# Speculative decoding (Pillar C)

## Contents
- How it works (brief)
- Transformers assisted generation
- Compatibility checks
- Measuring
- Pitfalls

## How it works

A cheap draft proposes several tokens; the target model verifies them in one forward pass and keeps the longest correct prefix. With greedy decoding the output matches the target's own greedy output; speed-up depends on the acceptance rate and draft cost.

## Transformers assisted generation

```python
target = AutoModelForCausalLM.from_pretrained(TARGET_ID, torch_dtype=torch.float16, device_map="auto")
draft  = AutoModelForCausalLM.from_pretrained(DRAFT_ID,  torch_dtype=torch.float16, device_map="auto")
tok    = AutoTokenizer.from_pretrained(TARGET_ID)

out = target.generate(**inputs, assistant_model=draft, do_sample=False, max_new_tokens=128)
```

Alternatives that need no second model:
- `prompt_lookup_num_tokens=10` (n-gram lookup from the prompt; good for summarization/code editing, weak otherwise).
- Newer Transformers/serving engines (vLLM, SGLang) offer additional mechanisms; use only if installed and documented for the version in use.

Limits to check in the installed version: batch size 1 is commonly required; draft and target usually must be on the same device; some features are version-dependent. If `generate` raises, report UNSUPPORTED with the error.

## Compatibility checks (do before running)

- Same tokenizer/vocabulary: compare `tok_target.get_vocab() == tok_draft.get_vocab()` or at least identical vocab size and special tokens. Different families usually fail unless universal assisted decoding is supported by the installed Transformers (then pass `tokenizer=` and `assistant_tokenizer=`).
- Draft is meaningfully smaller than target (same family, e.g. 1B draft for 8B target). Typical pairs must be chosen by the user or checked on the hub; do not assume a pair exists.
- VRAM holds both models. Estimate before loading.

## Measuring

- Baseline: same target, same prompts, no assistant.
- Speed-up = baseline latency / speculative latency, measured on identical prompts and settings.
- Acceptance rate: only report if exposed. Some versions expose assistant statistics through the generation config / candidate generator (e.g. `num_assistant_tokens` and its schedule); inspect what the installed version actually returns rather than assuming. Otherwise write "acceptance rate: not exposed".
- Verify exact token agreement with the baseline under greedy decoding. Disagreement indicates numerical differences (fp16, batching) or a bug; investigate before recommending.
- ITL: tokens arrive in bursts. Report TTFT, total latency, and throughput as primary; label per-step ITL accordingly.

## Pitfalls

- Never "simulate" speculative decoding by generating from two models and comparing.
- Do not tune the draft length on the evaluation prompts and then report on the same prompts without saying so.
- Gains shrink with sampling (temperature) and with poorly matched drafts.
