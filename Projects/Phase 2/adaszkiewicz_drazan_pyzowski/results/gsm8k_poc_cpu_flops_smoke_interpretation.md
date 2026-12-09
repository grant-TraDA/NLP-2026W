# Qwen/Qwen3-0.6B on GSM8K (smoke, n=3)

| Metric | K=1 | K=2 | Absolute change | Relative change |
|---|---:|---:|---:|---:|
| Correct answers | 0 | 0 | +0 | Undefined |
| Accuracy | 0.0% | 0.0% | +0.0 pp | Undefined |
| Format deviations | 2 | 3 | +1 | +50.0% |
| Extraction failures | 1 | 1 | +0 | +0.0% |
| Median generation latency | 0.968 s | 1.124 s | +0.156 s | +16.1% |
| Mean estimated TFLOPs per question | 0.108 TFLOPs | 0.123 TFLOPs | +0.015 TFLOPs | +13.5% |
| Mean output tokens | 14.7 | 16.0 | +1.3 | +9.1% |
| Prefill depth | 28 | 32 | +4 | +14.3% |
| Peak GPU memory | — | — | — | — |

Relative changes use K=1 as the baseline and are undefined when that baseline is zero. Accuracy differences in pp are percentage points.

- **Paired outcomes.** 0/3 (0.0%) went from wrong to right and 0/3 (0.0%) went from right to wrong.
- **Cost.** FLOPs estimate matrix operations in prefill and decoding. Generation latency includes both phases and can vary with output length.
- **Scoring.** A format deviation can still earn credit when the extracted number matches the reference. Extraction failures count as incorrect and are included in the format deviation count.
- **Scope.** This smoke run checks the pipeline. Its accuracy is descriptive for these questions.

## Run configuration

- **Model.** `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca`.
- **Dataset.** `openai/gsm8k` at `740312add88f781978c0658806c59bc2815b9866`, `main/test`, sample seed `42`.
- **Device.** CPU (`cpu`), float32, unquantized.
- **Looping.** K=1, 2, mode `naive`, layers 15–18 (inclusive), `prefill_only=True`, early halting disabled.
- **Generation.** `max_new_tokens=512`, `do_sample=False`, `num_beams=1`, `use_cache=True`, `logits_to_keep=1`, `enable_thinking=False`.

Prompt template

```text
{question}

Solve the problem briefly. End with a plain-text line in the format Final answer: <number>. Give just the number on that line, with no units or Markdown.
```
