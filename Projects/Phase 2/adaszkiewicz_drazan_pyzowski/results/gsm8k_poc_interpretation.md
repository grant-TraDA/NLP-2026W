# Qwen/Qwen3-4B on GSM8K (evaluation, n=30)

| Metric | K=1 | K=2 | Absolute change | Relative change |
|---|---:|---:|---:|---:|
| Correct answers | 26 | 26 | +0 | +0.0% |
| Accuracy | 86.7% | 86.7% | +0.0 pp | +0.0% |
| Format deviations | 0 | 1 | +1 | Undefined |
| Extraction failures | 0 | 1 | +1 | Undefined |
| Median generation latency | 9.887 s | 10.815 s | +0.928 s | +9.4% |
| Mean estimated TFLOPs per question | 1.641 TFLOPs | 1.957 TFLOPs | +0.315 TFLOPs | +19.2% |
| Mean output tokens | 106.8 | 134.5 | +27.7 | +25.9% |
| Prefill depth | 36 | 40 | +4 | +11.1% |
| Peak GPU memory | 2,820 MiB | 2,865 MiB | +45 MiB | +1.6% |

Relative changes use K=1 as the baseline and are undefined when that baseline is zero. Accuracy differences in pp are percentage points.

- **Paired outcomes.** 1/30 (3.3%) went from wrong to right and 1/30 (3.3%) went from right to wrong.
- **Cost.** FLOPs estimate matrix operations in prefill and decoding. Generation latency includes both phases and can vary with output length.
- **Scoring.** A format deviation can still earn credit when the extracted number matches the reference. Extraction failures count as incorrect and are included in the format deviation count.
- **Scope.** These differences describe the sampled questions in this pilot run.

## Run configuration

- **Model.** `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c`.
- **Dataset.** `openai/gsm8k` at `740312add88f781978c0658806c59bc2815b9866`, `main/test`, sample seed `42`.
- **Device.** NVIDIA GeForce RTX 3060 (`cuda:0`), bfloat16, 4-bit.
- **Looping.** K=1, 2, mode `naive`, layers 15–18 (inclusive), `prefill_only=True`, early halting disabled.
- **Generation.** `max_new_tokens=512`, `do_sample=False`, `num_beams=1`, `use_cache=True`, `logits_to_keep=1`, `enable_thinking=False`.

Prompt template

```text
{question}

Solve the problem briefly. End with a plain-text line in the format Final answer: <number>. Give just the number on that line, with no units or Markdown.
```
