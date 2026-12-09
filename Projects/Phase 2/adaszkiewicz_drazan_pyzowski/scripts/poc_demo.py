"""Proof of Concept (PoC) demonstration script for Looped Transformers (Nov 18 / Dec 2).

Supports two execution modes:
1. `--quick-mock`: Runs immediately on CPU/GPU without downloading multi-GB checkpoints,
   verifying trajectory convergence (||Delta x_k|| / ||x_k||) for Naive vs. Damped Euler
   vs. Uniform Averaging and outputting a Markdown summary table for the presentation.
2. Real Hugging Face model inference (`--models qwen3 huginn ouro`): Runs sample GSM8K and
   ARC-Challenge reasoning problems across loop counts K in {1, 2, 4} and logs accuracy,
   latency, peak VRAM, effective depth D_eff, and relative state-change trajectories.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import torch

# Ensure project root is on sys.path when invoked as `python scripts/poc_demo.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LoopConfig
from src.models import LoopedModelBundle, apply_qwen_loop_wrapper, load_looped_model, reconfigure_loop
from src.utils.metrics_tracker import LoopMetricsTracker
from tests.test_qwen_wrapper import DummyKVCache, ToyQwenForCausalLM

SAMPLE_PROBLEMS: List[Dict[str, str]] = [
    {
        "id": "gsm8k_1",
        "benchmark": "GSM8K",
        "prompt": (
            "Question: Natalia sold clips to 48 of her friends in April, and then she sold "
            "half as many clips in May. How many clips did Natalia sell altogether in April and May?\n"
            "Answer: Let's think step by step."
        ),
        "reference": "72",
    },
    {
        "id": "gsm8k_2",
        "benchmark": "GSM8K",
        "prompt": (
            "Question: A robe takes 2 bolts of blue fiber and half that much white fiber. "
            "How many bolts in total does it take?\n"
            "Answer: Let's think step by step."
        ),
        "reference": "3",
    },
    {
        "id": "arc_c_1",
        "benchmark": "ARC-Challenge",
        "prompt": (
            "Question: Which property of a mineral can be determined just by looking at it?\n"
            "Choices:\n(A) luster\n(B) mass\n(C) weight\n(D) hardness\n"
            "Answer:"
        ),
        "reference": "A",
    },
]


def run_mock_poc(loop_counts: List[int]) -> List[Dict[str, Any]]:
    """Run synthetic 36-layer Qwen3 PoC experiment demonstrating loop stabilization & telemetry."""
    torch.manual_seed(42)
    model = ToyQwenForCausalLM(num_layers=36, hidden_size=64, vocab_size=256)
    model.eval()
    input_ids = torch.randint(0, 256, (1, 24))

    tracker = LoopMetricsTracker(total_layers=36)
    base_cfg = LoopConfig(model_type="qwen3", num_loops=1, preset_block="middle", mode="damped_euler")
    apply_qwen_loop_wrapper(model, base_cfg, tracker)
    bundle = LoopedModelBundle(model=model, tokenizer=None, config=base_cfg, tracker=tracker)

    results: List[Dict[str, Any]] = []
    for mode in ("naive", "damped_euler", "uniform_avg"):
        for k in loop_counts:
            reconfigure_loop(bundle, num_loops=k, mode=mode, preset_block="middle")
            cache = DummyKVCache(num_layers=36)
            with tracker.track_step(input_tokens=input_ids.shape[1], generated_tokens=1) as stats:
                with torch.no_grad():
                    logits, _ = model(input_ids, past_key_value=cache, use_cache=True)

            results.append(
                {
                    "model": "Qwen3-4B (Mock-36L)",
                    "mode": mode,
                    "layer_range": stats.layer_range,
                    "K_config": k,
                    "K_actual": stats.actual_loops,
                    "D_eff": int(stats.effective_depth),
                    "latency_ms": round(stats.latency_sec * 1000.0, 2),
                    "kv_cached_len": cache.key_cache[15].shape[1] if cache.key_cache[15] is not None else 0,
                    "rel_deltas": [round(d, 4) for d in stats.rel_deltas],
                    "logit_norm": round(float(logits.float().norm().item()), 3),
                }
            )
    return results


def run_hf_poc(
    models: List[str],
    loop_counts: List[int],
    max_new_tokens: int,
    load_in_4bit: bool,
) -> List[Dict[str, Any]]:
    """Run real Hugging Face checkpoints across loop configurations on sample benchmarks."""
    results: List[Dict[str, Any]] = []

    for model_type in models:
        print(f"\n=== Loading model: {model_type} ===")
        init_cfg = LoopConfig(
            model_type=model_type,  # type: ignore[arg-type]
            num_loops=loop_counts[0],
            preset_block="middle" if model_type == "qwen3" else None,
            mode="damped_euler",
            load_in_4bit=load_in_4bit,
        )
        bundle = load_looped_model(init_cfg)
        model, tokenizer, tracker = bundle.model, bundle.tokenizer, bundle.tracker
        device = next(model.parameters()).device

        modes_to_run = ["naive", "damped_euler"] if model_type == "qwen3" else ["native"]

        for mode in modes_to_run:
            for k in loop_counts:
                if model_type == "qwen3":
                    reconfigure_loop(bundle, num_loops=k, mode=mode)  # type: ignore[arg-type]
                else:
                    reconfigure_loop(bundle, num_loops=k)

                for item in SAMPLE_PROBLEMS:
                    inputs = tokenizer(item["prompt"], return_tensors="pt").to(device)
                    in_len = int(inputs["input_ids"].shape[1])

                    with tracker.track_step(input_tokens=in_len) as stats:
                        with torch.no_grad():
                            out_ids = model.generate(
                                **inputs,
                                max_new_tokens=max_new_tokens,
                                do_sample=False,
                                use_cache=True,
                            )
                        gen_ids = out_ids[0][in_len:]
                        stats.generated_tokens = int(gen_ids.shape[0])

                    answer_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                    results.append(
                        {
                            "model": bundle.config.model_name_or_path,
                            "problem_id": item["id"],
                            "benchmark": item["benchmark"],
                            "mode": stats.mode,
                            "layer_range": stats.layer_range,
                            "K_config": k,
                            "K_actual": stats.actual_loops,
                            "D_eff": int(stats.effective_depth),
                            "latency_sec": round(stats.latency_sec, 3),
                            "peak_vram_mb": round(stats.peak_vram_mb, 1),
                            "rel_deltas": [round(d, 4) for d in stats.rel_deltas],
                            "reference": item["reference"],
                            "prediction_snippet": answer_text[:120].replace("\n", " "),
                        }
                    )
    return results


def print_markdown_summary(results: List[Dict[str, Any]]) -> None:
    """Print a clean Markdown table ready for PoC slides or reports."""
    if not results:
        return
    print("\n### PoC Experimental Summary Table\n")
    headers = list(results[0].keys())
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in results:
        vals = [str(row[h]) for h in headers]
        print("| " + " | ".join(vals) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Looped Transformers PoC Runner")
    parser.add_argument(
        "--quick-mock",
        action="store_true",
        help="Run fast synthetic 36-layer Qwen3 verification without downloading HF weights.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen3"],
        choices=["qwen3", "huginn", "ouro"],
        help="Models to evaluate in Hugging Face mode.",
    )
    parser.add_argument(
        "--loops",
        nargs="+",
        type=int,
        default=[1, 2, 4],
        help="Loop counts K to evaluate.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum generated tokens per problem.",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Enable 4-bit quantization via bitsandbytes for 12 GB VRAM GPUs.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="results/poc_summary.json",
        help="Path to save JSON telemetry output.",
    )
    args = parser.parse_args()

    if args.quick_mock:
        results = run_mock_poc(args.loops)
    else:
        results = run_hf_poc(
            models=args.models,
            loop_counts=args.loops,
            max_new_tokens=args.max_new_tokens,
            load_in_4bit=args.load_in_4bit,
        )

    print_markdown_summary(results)

    out_path = PROJECT_ROOT / args.output_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved telemetry JSON to: {out_path}")


if __name__ == "__main__":
    main()
