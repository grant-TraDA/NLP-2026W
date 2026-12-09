# Qwen/Qwen3-0.6B on MATH-500 (smoke, n=3)

| Metric | K=1 | K=2 | Absolute change | Relative change |
|---|---:|---:|---:|---:|
| Correct answers | 1 | 1 | +0 | +0.0% |
| Accuracy | 33.3% | 33.3% | +0.0 pp | +0.0% |
| Format deviations | 2 | 1 | -1 | -50.0% |
| Extraction failures | 2 | 0 | -2 | -100.0% |
| Truncated generations | 1 | 1 | +0 | +0.0% |
| Median generation latency | 52.816 s | 29.663 s | -23.153 s | -43.8% |
| Mean estimated TFLOPs per question | 0.822 TFLOPs | 0.774 TFLOPs | -0.049 TFLOPs | -6.0% |
| Mean output tokens | 554.7 | 506.7 | -48.0 | -8.7% |
| Prefill depth | 28 | 32 | +4 | +14.3% |
| Peak GPU memory | — | — | — | — |

Relative changes use K=1 as the baseline and are undefined when that baseline is zero. Accuracy differences in pp are percentage points.

- **Paired outcomes.** 0/3 (0.0%) went from wrong to right and 0/3 (0.0%) went from right to wrong.
- **Cost.** FLOPs estimate matrix operations in prefill and decoding. Generation latency includes both phases and can vary with output length.
- **Scoring.** A format deviation can still earn credit when the extracted answer matches the reference. Extraction failures count as incorrect and are included in the format deviation count.
- **Scope.** This smoke run checks the pipeline. Its accuracy is descriptive for these questions.

## Run configuration

- **Model.** `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca`.
- **Dataset.** `HuggingFaceH4/MATH-500` at `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`, `default/test`, sample seed `42`.
- **Device.** CPU (`cpu`), float32, unquantized.
- **Looping.** K=1, 2, mode `naive`, layers 15–18 (inclusive), `prefill_only=True`, early halting disabled.
- **Generation.** `do_sample=False`, `num_beams=1`, `use_cache=True`, `logits_to_keep=1`, `max_new_tokens=1024`, `eos_token_id=[151645, 151643]`, `enable_thinking=False`.
- **Grader.** Math-Verify `0.9.0`.

Prompt template

```text
{question}

Solve the problem and show your reasoning. End with a separate line that starts with `Final answer:` followed by just the answer.
```
