# Qwen/Qwen3-0.6B on ARC-Challenge (smoke, n=3)

| Metric | K=1 | K=2 | Absolute change | Relative change |
|---|---:|---:|---:|---:|
| Correct answers | 1 | 0 | -1 | -100.0% |
| Accuracy | 33.3% | 0.0% | -33.3 pp | -100.0% |
| Format deviations | 3 | 3 | +0 | +0.0% |
| Extraction failures | 0 | 0 | +0 | Undefined |
| Median generation latency | 4.768 s | 6.339 s | +1.571 s | +32.9% |
| Mean estimated TFLOPs per question | 0.161 TFLOPs | 0.184 TFLOPs | +0.022 TFLOPs | +13.9% |
| Mean output tokens | 51.3 | 58.0 | +6.7 | +13.0% |
| Prefill depth | 28 | 32 | +4 | +14.3% |
| Peak GPU memory | — | — | — | — |

Relative changes use K=1 as the baseline and are undefined when that baseline is zero. Accuracy differences in pp are percentage points.

- **Paired outcomes.** 0/3 (0.0%) went from wrong to right and 1/3 (33.3%) went from right to wrong.
- **Cost.** FLOPs estimate matrix operations in prefill and decoding. Generation latency includes both phases and can vary with output length.
- **Scoring.** A format deviation can still earn credit when the extracted choice matches the reference. Extraction failures count as incorrect and are included in the format deviation count.
- **Scope.** This smoke run checks the pipeline. Its accuracy is descriptive for these questions.

## Run configuration

- **Model.** `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca`.
- **Dataset.** `allenai/ai2_arc` at `210d026faf9955653af8916fad021475a3f00453`, `ARC-Challenge/test`, sample seed `42`.
- **Device.** CPU (`cpu`), float32, unquantized.
- **Looping.** K=1, 2, mode `naive`, layers 15–18 (inclusive), `prefill_only=True`, early halting disabled.
- **Generation.** `do_sample=False`, `num_beams=1`, `use_cache=True`, `logits_to_keep=1`, `max_new_tokens=128`, `enable_thinking=False`.

Prompt template

```text
{question}

Choices:
{choices}

Choose the best answer and give a brief explanation. End with a separate line that starts with `Final answer:` followed by only the chosen letter.
```
