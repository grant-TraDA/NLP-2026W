"""Measure 16-bit inference speed on a small GSM8K sample and estimate full-dataset runtime."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
from statistics import mean, median, stdev
import sys
import time

from datasets import load_dataset
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_MODEL_IDS, LoopConfig
from src.models import load_looped_model, reconfigure_loop

GSM8K_TEST_SIZE = 1319
MATH500_TEST_SIZE = 500
ARC_C_TEST_SIZE = 1172

PROMPT = (
    "{question}\n\nSolve the problem briefly. End with a plain-text line in the format "
    "Final answer: <number>. Give just the number on that line, with no units or Markdown."
)


def fmt_duration(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours, rem = divmod(int(round(seconds)), 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def encode(bundle, question: str, enable_thinking: bool = False):
    device = bundle.model.get_input_embeddings().weight.device
    messages = [{"role": "user", "content": PROMPT.format(question=question)}]
    prompt = bundle.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    return bundle.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)


@torch.inference_mode()
def run_one(bundle, inputs, max_new_tokens: int) -> tuple[float, int, float | None]:
    is_cuda = inputs["input_ids"].is_cuda
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    output = bundle.model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        logits_to_keep=1,
        return_dict_in_generate=False,
    )
    if is_cuda:
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    gen_tokens = int(output.shape[1] - inputs["input_ids"].shape[1])
    peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2) if is_cuda else None
    return dt, gen_tokens, peak_mib


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_IDS["qwen3"], help="Hugging Face model ID.")
    parser.add_argument("--sample-size", type=int, default=10, help="Number of GSM8K test questions to time.")
    parser.add_argument("--loops", type=int, nargs="+", default=[1, 2, 4], help="Loop counts K to benchmark.")
    parser.add_argument(
        "--mode",
        choices=("naive", "damped_euler", "uniform_avg"),
        default="damped_euler",
        help="Trajectory stabilization mode.",
    )
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16", help="16-bit weight dtype.")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Maximum generated tokens per question.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for GSM8K sampling.")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable Qwen3 thinking mode.")
    args = parser.parse_args()

    use_cuda = torch.cuda.is_available()
    device = "cuda:0" if use_cuda else "cpu"
    dtype = args.dtype
    if use_cuda and dtype == "bfloat16" and torch.cuda.get_device_capability(0)[0] < 8:
        print("GPU does not natively support bfloat16; falling back to float16.", flush=True)
        dtype = "float16"
    if not use_cuda:
        print("WARNING: CUDA unavailable, running on CPU (estimates will not reflect GPU speed).", flush=True)
        dtype = "float32"

    print(f"Device: {torch.cuda.get_device_name(0) if use_cuda else 'CPU'} | dtype: {dtype} | 4-bit: False", flush=True)
    if use_cuda:
        total_mib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
        print(f"Total GPU VRAM: {total_mib:.0f} MiB", flush=True)

    t_load = time.perf_counter()
    config = LoopConfig(
        model_type="qwen3",
        model_name_or_path=args.model_id,
        num_loops=args.loops[0],
        preset_block="middle",
        mode=args.mode,
        prefill_only=True,
        load_in_4bit=False,
        torch_dtype=dtype,
        device_map=device,
    )
    bundle = load_looped_model(config)
    load_sec = time.perf_counter() - t_load
    if use_cuda:
        alloc_mib = torch.cuda.memory_allocated() / (1024 ** 2)
        print(f"Loaded {args.model_id} in {load_sec:.1f}s | Model VRAM: {alloc_mib:.0f} MiB", flush=True)
    else:
        print(f"Loaded {args.model_id} in {load_sec:.1f}s", flush=True)

    dataset = load_dataset("openai/gsm8k", "main", split="test")
    indices = random.Random(args.seed).sample(range(len(dataset)), args.sample_size)
    questions = [dataset[i]["question"] for i in indices]

    print(f"\nBenchmarking {args.sample_size} GSM8K test questions (mode={args.mode}, max_new_tokens={args.max_new_tokens})", flush=True)

    per_k_means: dict[int, float] = {}
    for k in args.loops:
        reconfigure_loop(bundle, num_loops=k, mode=args.mode)
        # Warmup pass (excluded from timing)
        _ = run_one(bundle, encode(bundle, questions[0], args.enable_thinking), args.max_new_tokens)

        latencies: list[float] = []
        tokens_list: list[int] = []
        peaks: list[float] = []

        for idx, q in enumerate(questions, start=1):
            dt, n_tok, peak = run_one(bundle, encode(bundle, q, args.enable_thinking), args.max_new_tokens)
            latencies.append(dt)
            tokens_list.append(n_tok)
            if peak is not None:
                peaks.append(peak)
            print(f"  K={k} [{idx:2d}/{args.sample_size}] {dt:6.2f}s | {n_tok:3d} tok ({n_tok / dt:5.1f} tok/s)", flush=True)

        avg_lat = mean(latencies)
        med_lat = median(latencies)
        sd_lat = stdev(latencies) if len(latencies) > 1 else 0.0
        avg_tok = mean(tokens_list)
        tps = sum(tokens_list) / sum(latencies)
        peak_str = f" | Peak VRAM: {max(peaks):.0f} MiB" if peaks else ""

        per_k_means[k] = avg_lat
        print(
            f"\n=> K={k} summary: mean={avg_lat:.2f}s (sd={sd_lat:.2f}s), median={med_lat:.2f}s, "
            f"mean_tok={avg_tok:.1f}, speed={tps:.1f} tok/s{peak_str}",
            flush=True,
        )
        print(
            f"   Estimated full GSM8K ({GSM8K_TEST_SIZE} q): "
            f"{fmt_duration(avg_lat * GSM8K_TEST_SIZE)} (by mean) | "
            f"{fmt_duration(med_lat * GSM8K_TEST_SIZE)} (by median)\n",
            flush=True,
        )

    total_gsm8k_sec = sum(lat * GSM8K_TEST_SIZE for lat in per_k_means.values())
    total_math500_approx = sum(lat * MATH500_TEST_SIZE for lat in per_k_means.values())
    total_arc_approx = sum(lat * ARC_C_TEST_SIZE for lat in per_k_means.values())

    print("=" * 72)
    print(f"TOTAL ESTIMATE across K={args.loops} (mode={args.mode}, dtype={dtype}):")
    print(f"  Full GSM8K test ({GSM8K_TEST_SIZE} q x {len(args.loops)} K):      {fmt_duration(total_gsm8k_sec)}")
    print(f"  MATH-500 ({MATH500_TEST_SIZE} q, assuming GSM8K length): {fmt_duration(total_math500_approx)}  (expect ~1.5-2x if longer CoT)")
    print(f"  ARC-C ({ARC_C_TEST_SIZE} q, upper bound at GSM8K len): {fmt_duration(total_arc_approx)}  (much faster if short MC outputs)")
    print("=" * 72)


if __name__ == "__main__":
    main()
