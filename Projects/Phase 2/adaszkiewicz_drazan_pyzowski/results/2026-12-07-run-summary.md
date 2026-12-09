# GPU evaluation runs from 7 December 2026

Two evaluation batches were checked in on 7 December. The Phase 2 suite sweeps loop depths and layer windows on GSM8K. Night 1 compares two Qwen3-4B conditions on GSM8K, ARC-Challenge, and MATH-500. Both used BF16 on a 12 GB RTX 3060.

## Night 1 paired benchmark runs

The [19:44 attempt](night1-20261207-194401) completed ARC-Challenge and saved only a GSM8K start record. The [19:53 attempt](night1-20261207-195359) completed all three benchmarks. Both ARC runs used the same 30 questions and produced identical completions for all 60 generations. Use the 19:53 reports for results and treat the first ARC run as a repeat of the same sample.

Each benchmark uses a 30-question test sample with seed 42. Qwen3-4B uses greedy decoding with thinking mode disabled. The comparison is one pass (`K=1`) versus two passes (`K=2`) through layers 15–18 with damped Euler updates during prefill. Decode depth stays at 36.

| Benchmark | Correct K=1 → K=2 | Paired improvements / regressions | Unparseable K=1 → K=2 | Truncated K=1 → K=2 | Output cap | Median latency K=1 → K=2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [GSM8K](night1-20261207-195359/gsm8k.json) | 28/30 → 28/30 | 1 / 1 | 0 → 0 | 0 → 0 | 512 | 6.81 → 6.90 s |
| [ARC-Challenge](night1-20261207-195359/arc-challenge.json) | 21/30 → 20/30 | 1 / 2 | 5 → 7 | 4 → 6 | 128 | 4.84 → 5.21 s |
| [MATH-500](night1-20261207-195359/math500.json) | 18/30 → 21/30 | 4 / 1 | 10 → 8 | 6 → 6 | 1,024 | 37.48 → 36.56 s |

MATH-500 used Math-Verify 0.9.0. All five MATH-500 correctness flips involved an unparseable answer in one condition. The 10 percentage-point gain is a gain in scored final-answer accuracy on this sample. Its dependence on answer extraction limits what it says about reasoning. Both ARC regressions also produced unparseable answers at `K=2`. Every truncated completion in these ARC and MATH-500 reports was unparseable.

The GSM8K sample is exactly the first 30 questions of the Phase 2 Qwen3-4B sweep. Both conditions produced identical completions across the two batches on those questions. They form one set of paired outcomes for accuracy analysis.

## Phase 2 GSM8K suite

The four full generation reports contain every planned question-condition pair. Use the full reports for analysis. The separate smoke files document earlier trials, including failed Ouro and Huginn attempts.

| Stage | Design | Stored result |
| --- | --- | --- |
| [1. Qwen3-4B prefill diagnostics](phase2_stage1_diagnostics_bf16.json) | 200 prompts, 24 conditions across early, middle, and late blocks | Middle-block damped Euler at `K=8` retains 79.0% next-token top-1 agreement with `K=1` and changes mean logit norm by −5.18%. Naive looping at the same depth retains 0% agreement and changes the norm by −25.06%. |
| [2. Qwen3-4B generation](phase2_stage2_qwen3_4b_bf16.json) | 150 questions × 9 prefill-only conditions, 1,350 predictions | Middle `[15,18]` baseline 134/150. Damped Euler at `K=2,4,8` yields 136, 133, and 133. The `K=2` gain is +1.33 percentage points (paired 95% CI −2.67 to +5.33, exact McNemar p=0.754). Early `[3,6]` at `K=2` gives 1/150, with 146 unparseable answers. Late `[28,31]` at `K=2` gives 134/150. |
| [3. Qwen3-1.7B dense baseline](phase2_stage3_qwen3_1_7b_bf16.json) | Same 150 questions, 150 predictions | 76/150, with median latency 3.17 s and an estimated 0.536 trillion FLOPs per question. |
| [4A. Ouro-2.6B](phase2_stage4a_ouro_2_6b_bf16.json) | First 100 of the same questions, 4-shot prompts, 400 predictions | At `T=1,2,4`, accuracy is 33%, 74%, and 89%, with median latencies of 7.19, 11.80, and 23.02 s. `T=4` with Q-Exit threshold 0.5 scores 88% at 23.09 s median. |
| [4B. Huginn-3.5B](phase2_stage4b_huginn_3_5b_bf16.json) | Same 100 questions as Ouro, 4-shot prompts, 500 predictions | At `r=1,4,8,16,32`, accuracy is 0%, 1%, 16%, 29%, and 22%. Median latency at `r=16` is 63.06 s and at `r=32` is 113.46 s. |

### Limits for reuse

- The prefill diagnostics show how the next-token distribution and representations change. Use Stage 2 for claims about downstream GSM8K accuracy. Its best middle-block result is small and the paired interval includes zero.
- Match the question IDs before comparing across models. The native models use 4-shot prompts, and Qwen uses a zero-shot chat prompt and prefill-only recurrence. Huginn's report records cache disabled. These runs support within-model comparisons and descriptive comparisons across models under their respective protocols.
- Native-model generation settings need reconciliation before making clean cost comparisons. The current [Phase 2 runner](../scripts/run_phase2_suite.py) requests 256 new tokens for both models, but the saved reports contain generations of up to 384 tokens (16 Ouro rows and 9 Huginn rows above 256). The reports lack per-generation truncation flags, and the runner can resume from saved predictions.
- At Huginn `r=1`, 95 of 100 answers are unparseable. Nine generations take over five minutes, and the longest takes 28.5 minutes. The full Huginn report's per-question latencies sum to 12.09 hours, while the saved invocation timer reads 3.07 hours. Use those fields separately. The `r=32` rows alone account for 3.72 hours of logged generation.
- Ouro's Q-Exit result measures accuracy and latency at the configured threshold. The [tracker](../src/models/ouro_loader.py) stores configured loop counts, so the recorded loop counts and FLOP estimates cannot establish realized early-exit depth or compute savings.
