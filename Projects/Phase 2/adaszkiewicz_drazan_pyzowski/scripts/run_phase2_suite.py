"""Unified Phase 2 experiment suite covering all 3 priorities + Ouro & Huginn (~7-8h in BF16).

Stages (all in 16-bit bfloat16, auto-resuming, checkpointed every 20 questions):
  Stage 1 — Priority 2 (~10 min):
    Qwen3-4B prefill representation & layer-window diagnostics on N=200 GSM8K prompts
    (Early [3,6], Middle [15,18], Late [28,31] x naive/damped_euler/uniform_avg x K in {1,2,4,8}).

  Stage 2 — Priority 1 (~2h 40m):
    Qwen3-4B paired GSM8K generation (N=150; first 30 match Nov 24 pilot) across 9 configs:
    baseline K=1; middle damped_euler K=2,4,8; middle uniform_avg K=2,4; middle naive K=2;
    early damped_euler K=2; late damped_euler K=2.

  Stage 3 — Priority 3A (~10 min):
    Qwen3-1.7B non-looped dense baseline (K=1) on the exact same N=150 GSM8K questions
    for Accuracy-vs-TFLOPs Pareto comparison.

  Stage 4 — Priority 3B (~2h 30m - 3h 00m):
    Natively looped models on the first N=100 questions of the same GSM8K subset (4-shot CoT):
      - Stage 4A: ByteDance/Ouro-2.6B at T in {1, 2, 4} + Q-Exit (T=4, threshold=0.5)
      - Stage 4B: tomg-group-umd/huginn-0125 at r in {1, 4, 8, 16, 32}

Total estimated time on RTX 3060 12 GB (BF16): ~6h 00m - 6h 45m.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from decimal import Decimal
import gc
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
from statistics import mean, median, stdev
import sys
import time
from typing import Any

from datasets import load_dataset
from huggingface_hub import HfApi
import torch
import torch.nn.functional as F
from transformers import StoppingCriteria, StoppingCriteriaList

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_MODEL_IDS, PRESET_LAYER_BLOCKS, LoopConfig
from src.models import LoopedModelBundle, load_looped_model, reconfigure_loop
from src.models.qwen_loop import _get_decoder_layers
from scripts.eval_poc import (
    BENCHMARKS,
    GSM8K,
    GSM8K_PROMPT as QWEN_PROMPT,
    SAMPLE_SEED,
    SAMPLE_SIZE as PILOT_SIZE,
    encode as _encode_qwen_prompt,
    extract_answer,
    normalize_number,
)

DATASET_ID = BENCHMARKS[GSM8K].dataset_id
QWEN_GENERATION = BENCHMARKS[GSM8K].generation


def encode_qwen(bundle: LoopedModelBundle, question: str):
    return _encode_qwen_prompt(bundle, QWEN_PROMPT.format(question=question))

# Stage 1 prefill diagnostics grid: (preset_block, mode, K_list)
STAGE1_DIAG_GRID: list[tuple[str, str, tuple[int, ...]]] = [
    ("middle", "naive", (2, 4, 8)),
    ("middle", "damped_euler", (2, 4, 8)),
    ("middle", "uniform_avg", (2, 4, 8)),
    ("early", "naive", (2, 4, 8)),
    ("early", "damped_euler", (2, 4, 8)),
    ("late", "naive", (2, 4, 8)),
    ("late", "damped_euler", (2, 4, 8)),
]


def fmt_duration(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours, rem = divmod(int(round(seconds)), 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def select_gsm8k_examples(dataset, count: int) -> list[dict]:
    """Select `count` deterministic GSM8K test examples whose first 30 match the Nov 24 pilot."""
    total = len(dataset)
    if count > total:
        raise ValueError(f"Requested {count} examples, but GSM8K test has only {total}.")

    pilot_indices = random.Random(SAMPLE_SEED).sample(range(total), PILOT_SIZE)
    if count <= PILOT_SIZE:
        chosen = pilot_indices[:count]
    else:
        pilot_set = set(pilot_indices)
        remaining = [idx for idx in range(total) if idx not in pilot_set]
        extra = random.Random(SAMPLE_SEED + 1).sample(remaining, count - PILOT_SIZE)
        chosen = pilot_indices + extra

    examples = []
    for index in chosen:
        row = dataset[index]
        _, marker, answer = row["answer"].rpartition("####")
        reference = normalize_number(answer) if marker else None
        if reference is None:
            raise ValueError(f"GSM8K test row {index} has an invalid reference answer.")
        examples.append({"id": index, "question": row["question"], "reference": str(reference)})
    return examples


def effective_rank(hidden_2d: torch.Tensor) -> tuple[float, float]:
    """Roy & Vetterli (2007) effective rank and normalized effective rank of [seq_len, dim]."""
    s = torch.linalg.svdvals(hidden_2d.float())
    s = s[s > 1e-12]
    if s.numel() == 0:
        return 0.0, 0.0
    p = s / s.sum()
    entropy = -(p * torch.log(p)).sum().item()
    erank = math.exp(entropy)
    max_rank = min(hidden_2d.shape[0], hidden_2d.shape[1])
    return erank, erank / float(max_rank)


def mcnemar_exact_p(wrong_to_right: int, right_to_wrong: int) -> float:
    """Exact two-sided McNemar's test p-value using binomial tail."""
    n = wrong_to_right + right_to_wrong
    if n == 0:
        return 1.0
    k = min(wrong_to_right, right_to_wrong)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    baseline_correct: list[bool],
    cond_correct: list[bool],
    *,
    n_resamples: int = 4000,
    seed: int = 42,
) -> tuple[float, float]:
    """95% paired bootstrap confidence interval for accuracy delta (cond - baseline)."""
    n = len(baseline_correct)
    if n == 0:
        return 0.0, 0.0
    diffs = [int(c) - int(b) for b, c in zip(baseline_correct, cond_correct)]
    rng = random.Random(seed)
    samples = []
    for _ in range(n_resamples):
        total = 0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        samples.append(total / n)
    samples.sort()
    return samples[int(0.025 * n_resamples)], samples[int(0.975 * n_resamples)]


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


@torch.inference_mode()
def run_stage_a_diagnostics(
    bundle: LoopedModelBundle,
    examples: list[dict],
    output_path: Path,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Stage 1: Prefill-only representation, stabilization, and layer-window diagnostics."""
    print(f"\n{'=' * 76}", flush=True)
    print(f"STAGE 1: Prefill Representation & Layer-Window Diagnostics ({len(examples)} GSM8K prompts)", flush=True)
    print(f"{'=' * 76}", flush=True)

    encoded_prompts = [encode_qwen(bundle, ex["question"]) for ex in examples]
    records: list[dict[str, Any]] = []
    t_stage = time.perf_counter()

    for block in ("middle", "early", "late"):
        block_configs = [(mode, k) for b, mode, ks in STAGE1_DIAG_GRID if b == block for k in ks]
        layer_start, layer_end = PRESET_LAYER_BLOCKS[block]
        print(f"\n--- Block: {block} [{layer_start}, {layer_end}] ---", flush=True)

        reconfigure_loop(bundle, num_loops=1, preset_block=block, mode="damped_euler", prefill_only=True)
        head_module = _get_decoder_layers(bundle.model)[layer_start]
        captured: dict[str, torch.Tensor] = {}

        def _hook(_mod, hook_in, hook_out):
            captured["x0"] = hook_in[0].detach()
            captured["x_out"] = (hook_out[0] if isinstance(hook_out, tuple) else hook_out).detach()

        handle = head_module.register_forward_hook(_hook)
        baseline_cache: list[dict[str, Any]] = []
        base_norms, base_entropies, base_eranks, base_eranks_norm = [], [], [], []
        base_latencies, base_vrams = [], []

        try:
            _ = bundle.model(**encoded_prompts[0], use_cache=False, output_hidden_states=True, logits_to_keep=1)
            for inputs in encoded_prompts:
                captured.clear()
                with bundle.tracker.track_step(
                    input_tokens=inputs["input_ids"].shape[1], device=inputs["input_ids"].device
                ) as stats:
                    out = bundle.model(**inputs, use_cache=False, output_hidden_states=True, logits_to_keep=1)
                logits_last = out.logits[0, -1, :].float()
                probs = F.softmax(logits_last, dim=-1)
                log_probs = F.log_softmax(logits_last, dim=-1)
                entropy = float(-(probs * log_probs).sum().item())
                logit_norm = float(torch.linalg.vector_norm(logits_last, ord=2).item())

                h_final = out.hidden_states[-1][0].detach()
                erank, erank_norm = effective_rank(h_final)

                base_norms.append(logit_norm)
                base_entropies.append(entropy)
                base_eranks.append(erank)
                base_eranks_norm.append(erank_norm)
                base_latencies.append(stats.latency_sec * 1000.0)
                base_vrams.append(stats.peak_vram_mb)

                baseline_cache.append({
                    "x0": captured["x0"][0].to(dtype=torch.float16, device="cpu"),
                    "x1": captured["x_out"][0].to(dtype=torch.float16, device="cpu"),
                    "h1": h_final.to(dtype=torch.float16, device="cpu"),
                    "logits1": logits_last.to(dtype=torch.float16, device="cpu"),
                    "top1": int(logits_last.argmax().item()),
                })
        finally:
            handle.remove()

        base_norm_mean = mean(base_norms)
        base_rec = {
            "preset_block": block,
            "layer_range": [layer_start, layer_end],
            "mode": "baseline",
            "K": 1,
            "effective_depth": bundle.config.compute_effective_depth(bundle.tracker.total_layers, actual_loops=1),
            "num_prompts": len(examples),
            "logit_norm_mean": base_norm_mean,
            "logit_norm_std": stdev(base_norms) if len(base_norms) > 1 else 0.0,
            "logit_norm_pct_vs_k1": 0.0,
            "kl_div_vs_k1_mean": 0.0,
            "top1_agreement_vs_k1": 1.0,
            "predictive_entropy_mean": mean(base_entropies),
            "block_cos_sim_to_k1_mean": 1.0,
            "block_rel_shift_from_k1_mean": 0.0,
            "block_rel_shift_from_x0_mean": mean(
                float(
                    (
                        torch.linalg.vector_norm(c["x1"].float() - c["x0"].float(), dim=-1)
                        / torch.linalg.vector_norm(c["x0"].float(), dim=-1).clamp(min=1e-8)
                    ).mean().item()
                )
                for c in baseline_cache
            ),
            "final_hidden_cos_sim_to_k1_mean": 1.0,
            "effective_rank_mean": mean(base_eranks),
            "effective_rank_norm_mean": mean(base_eranks_norm),
            "step_deltas_mean": [],
            "step_deltas_std": [],
            "mean_latency_ms": mean(base_latencies),
            "peak_vram_mib": max(base_vrams),
        }
        records.append(base_rec)
        print(
            f"  K=1 baseline     | norm={base_norm_mean:7.2f} | H={base_rec['predictive_entropy_mean']:.3f} | "
            f"erank={base_rec['effective_rank_mean']:5.2f} | shift_x0={base_rec['block_rel_shift_from_x0_mean']:.4f} | "
            f"{base_rec['mean_latency_ms']:.1f}ms",
            flush=True,
        )

        for mode, k in block_configs:
            reconfigure_loop(bundle, num_loops=k, preset_block=block, mode=mode, prefill_only=True)
            head_module = _get_decoder_layers(bundle.model)[layer_start]
            handle = head_module.register_forward_hook(_hook)

            norms, kls, top1_hits, entropies = [], [], [], []
            b_cos_list, b_shift_k1_list, b_shift_x0_list, h_cos_list = [], [], [], []
            eranks, eranks_norm, latencies, vrams = [], [], [], []
            per_step_deltas: list[list[float]] = [[] for _ in range(k)]

            try:
                for inputs, base in zip(encoded_prompts, baseline_cache):
                    captured.clear()
                    with bundle.tracker.track_step(
                        input_tokens=inputs["input_ids"].shape[1], device=inputs["input_ids"].device
                    ) as stats:
                        out = bundle.model(**inputs, use_cache=False, output_hidden_states=True, logits_to_keep=1)

                    logits_k = out.logits[0, -1, :].float()
                    logits_1 = base["logits1"].to(device=logits_k.device, dtype=torch.float32)

                    probs_1 = F.softmax(logits_1, dim=-1)
                    log_probs_1 = F.log_softmax(logits_1, dim=-1)
                    probs_k = F.softmax(logits_k, dim=-1)
                    log_probs_k = F.log_softmax(logits_k, dim=-1)

                    kl_val = float((probs_1 * (log_probs_1 - log_probs_k)).sum().clamp(min=0.0).item())
                    ent_val = float(-(probs_k * log_probs_k).sum().item())
                    norm_val = float(torch.linalg.vector_norm(logits_k, ord=2).item())
                    top1_hit = 1.0 if int(logits_k.argmax().item()) == base["top1"] else 0.0

                    x_k = captured["x_out"][0].float()
                    x_1 = base["x1"].to(device=x_k.device, dtype=torch.float32)
                    x_0 = base["x0"].to(device=x_k.device, dtype=torch.float32)
                    h_k = out.hidden_states[-1][0].detach().float()
                    h_1 = base["h1"].to(device=h_k.device, dtype=torch.float32)

                    b_cos = float(F.cosine_similarity(x_k, x_1, dim=-1).mean().item())
                    b_shift_k1 = float(
                        (
                            torch.linalg.vector_norm(x_k - x_1, dim=-1)
                            / torch.linalg.vector_norm(x_1, dim=-1).clamp(min=1e-8)
                        ).mean().item()
                    )
                    b_shift_x0 = float(
                        (
                            torch.linalg.vector_norm(x_k - x_0, dim=-1)
                            / torch.linalg.vector_norm(x_0, dim=-1).clamp(min=1e-8)
                        ).mean().item()
                    )
                    h_cos = float(F.cosine_similarity(h_k, h_1, dim=-1).mean().item())
                    erank, erank_n = effective_rank(h_k)

                    norms.append(norm_val)
                    kls.append(kl_val)
                    top1_hits.append(top1_hit)
                    entropies.append(ent_val)
                    b_cos_list.append(b_cos)
                    b_shift_k1_list.append(b_shift_k1)
                    b_shift_x0_list.append(b_shift_x0)
                    h_cos_list.append(h_cos)
                    eranks.append(erank)
                    eranks_norm.append(erank_n)
                    latencies.append(stats.latency_sec * 1000.0)
                    vrams.append(stats.peak_vram_mb)
                    for step_idx, d_val in enumerate(stats.rel_deltas[:k]):
                        per_step_deltas[step_idx].append(d_val)
            finally:
                handle.remove()

            norm_mean = mean(norms)
            pct_norm = ((norm_mean - base_norm_mean) / base_norm_mean) * 100.0
            rec = {
                "preset_block": block,
                "layer_range": [layer_start, layer_end],
                "mode": mode,
                "K": k,
                "effective_depth": bundle.config.compute_effective_depth(bundle.tracker.total_layers, actual_loops=k),
                "num_prompts": len(examples),
                "logit_norm_mean": norm_mean,
                "logit_norm_std": stdev(norms) if len(norms) > 1 else 0.0,
                "logit_norm_pct_vs_k1": pct_norm,
                "kl_div_vs_k1_mean": mean(kls),
                "kl_div_vs_k1_std": stdev(kls) if len(kls) > 1 else 0.0,
                "top1_agreement_vs_k1": mean(top1_hits),
                "predictive_entropy_mean": mean(entropies),
                "block_cos_sim_to_k1_mean": mean(b_cos_list),
                "block_rel_shift_from_k1_mean": mean(b_shift_k1_list),
                "block_rel_shift_from_x0_mean": mean(b_shift_x0_list),
                "final_hidden_cos_sim_to_k1_mean": mean(h_cos_list),
                "effective_rank_mean": mean(eranks),
                "effective_rank_norm_mean": mean(eranks_norm),
                "step_deltas_mean": [mean(step) if step else 0.0 for step in per_step_deltas],
                "step_deltas_std": [stdev(step) if len(step) > 1 else 0.0 for step in per_step_deltas],
                "mean_latency_ms": mean(latencies),
                "peak_vram_mib": max(vrams),
            }
            records.append(rec)
            print(
                f"  K={k} {mode:12s} | norm={norm_mean:7.2f} ({pct_norm:+6.1f}%) | "
                f"KL={rec['kl_div_vs_k1_mean']:6.4f} | top1={rec['top1_agreement_vs_k1']*100:5.1f}% | "
                f"cos(xK,x1)={rec['block_cos_sim_to_k1_mean']:.4f} | shift_k1={rec['block_rel_shift_from_k1_mean']:.4f} | "
                f"erank={rec['effective_rank_mean']:5.2f}",
                flush=True,
            )

            save_json(output_path, {
                "status": "in_progress",
                "stage": "stage1_diagnostics",
                **meta,
                "num_prompts": len(examples),
                "example_ids": [ex["id"] for ex in examples],
                "records": records,
            })

        baseline_cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t_stage
    result = {
        "status": "complete",
        "stage": "stage1_diagnostics",
        **meta,
        "num_prompts": len(examples),
        "example_ids": [ex["id"] for ex in examples],
        "elapsed_sec": elapsed,
        "records": records,
    }
    save_json(output_path, result)
    print(f"\nStage 1 complete in {fmt_duration(elapsed)} -> saved {output_path}", flush=True)
    return result

QWEN_4B_ID = DEFAULT_MODEL_IDS["qwen3"]
QWEN_1_7B_ID = "Qwen/Qwen3-1.7B"
OURO_ID = DEFAULT_MODEL_IDS["ouro"]
HUGINN_ID = DEFAULT_MODEL_IDS["huginn"]

# Stage 2: Qwen3-4B (9 high-priority configs, ~2h 40m on N=150)
STAGE2_QWEN4B_CONDITIONS: list[dict[str, Any]] = [
    {"name": "middle_baseline_k1", "preset_block": "middle", "mode": "damped_euler", "K": 1},
    {"name": "middle_damped_euler_k2", "preset_block": "middle", "mode": "damped_euler", "K": 2},
    {"name": "middle_damped_euler_k4", "preset_block": "middle", "mode": "damped_euler", "K": 4},
    {"name": "middle_damped_euler_k8", "preset_block": "middle", "mode": "damped_euler", "K": 8},
    {"name": "middle_uniform_avg_k2", "preset_block": "middle", "mode": "uniform_avg", "K": 2},
    {"name": "middle_uniform_avg_k4", "preset_block": "middle", "mode": "uniform_avg", "K": 4},
    {"name": "middle_naive_k2", "preset_block": "middle", "mode": "naive", "K": 2},
    {"name": "early_damped_euler_k2", "preset_block": "early", "mode": "damped_euler", "K": 2},
    {"name": "late_damped_euler_k2", "preset_block": "late", "mode": "damped_euler", "K": 2},
]

# Stage 4A: Ouro-2.6B (T in {1, 2, 4} + learned Q-Exit)
STAGE4_OURO_CONDITIONS: list[dict[str, Any]] = [
    {"name": "ouro_t1", "K": 1, "ouro_exit_threshold": 1.0},
    {"name": "ouro_t2", "K": 2, "ouro_exit_threshold": 1.0},
    {"name": "ouro_t4", "K": 4, "ouro_exit_threshold": 1.0},
    {"name": "ouro_t4_qexit05", "K": 4, "ouro_exit_threshold": 0.5},
]

# Stage 4B: Huginn-3.5B (r in {1, 4, 8, 16, 32}; ordered fastest-first)
STAGE4_HUGINN_CONDITIONS: list[dict[str, Any]] = [
    {"name": "huginn_r1", "K": 1},
    {"name": "huginn_r4", "K": 4},
    {"name": "huginn_r8", "K": 8},
    {"name": "huginn_r16", "K": 16},
    {"name": "huginn_r32", "K": 32},
]

# 4-shot CoT prompt for base / non-chat models (Ouro-2.6B & Huginn-3.5B)
BASE_MODEL_FEWSHOT_PREFIX = (
    "Question: A bakery made 24 muffins in the morning and sold 15 of them. "
    "In the afternoon, it baked 12 more muffins. How many muffins are left?\n"
    "Solution: After selling 15 muffins, 24 - 15 = 9 muffins remain. "
    "Baking 12 more gives 9 + 12 = 21 muffins.\n"
    "Final answer: 21\n\n"
    "Question: A notebook costs 4 dollars and a pen costs 2 dollars. "
    "Maya buys 3 notebooks and 5 pens. How much does she pay in total?\n"
    "Solution: 3 notebooks cost 3 * 4 = 12 dollars. "
    "5 pens cost 5 * 2 = 10 dollars. In total, 12 + 10 = 22 dollars.\n"
    "Final answer: 22\n\n"
    "Question: A train travels 60 miles per hour for 2 hours and then 45 miles per hour for 2 hours. "
    "What is the total distance traveled?\n"
    "Solution: First part: 60 * 2 = 120 miles. Second part: 45 * 2 = 90 miles. "
    "Total distance: 120 + 90 = 210 miles.\n"
    "Final answer: 210\n\n"
    "Question: Sam has 36 stickers and shares them equally among 4 friends. "
    "Each friend gives 2 stickers back to Sam. How many stickers does each friend have now?\n"
    "Solution: Each friend starts with 36 / 4 = 9 stickers. "
    "After giving 2 back, each friend has 9 - 2 = 7 stickers.\n"
    "Final answer: 7\n\n"
)


def free_gpu_memory(bundle: LoopedModelBundle | None = None) -> None:
    if bundle is not None:
        del bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def estimate_transformer_flops(
    config: Any,
    *,
    input_tokens: int,
    output_tokens: int,
    prefill_depth: int,
    decode_depth: int,
) -> tuple[int, int]:
    """Generalized algorithmic FLOP estimator supporting Qwen3, Ouro, and Huginn configs."""
    hidden = int(getattr(config, "hidden_size", None) or getattr(config, "n_embd", 2048))
    intermediate = int(getattr(config, "intermediate_size", None) or (4 * hidden))
    num_heads = int(getattr(config, "num_attention_heads", None) or getattr(config, "n_heads", 16))
    num_kv_heads = int(getattr(config, "num_key_value_heads", None) or num_heads)
    head_dim = int(getattr(config, "head_dim", None) or (hidden // max(1, num_heads)))
    vocab_size = int(getattr(config, "vocab_size", None) or getattr(config, "padded_vocab_size", 65536))

    query_width = num_heads * head_dim
    kv_width = num_kv_heads * head_dim

    projection_flops = 2 * hidden * (2 * query_width + 2 * kv_width + 3 * intermediate)
    attention_flops_per_pair = 4 * query_width
    logits_flops = 2 * hidden * vocab_size

    prefill_pairs = input_tokens * (input_tokens + 1) // 2
    prefill_flops = int(prefill_depth) * (
        input_tokens * projection_flops + prefill_pairs * attention_flops_per_pair
    ) + logits_flops

    decode_tokens = max(0, output_tokens - 1)
    decode_pairs = decode_tokens * input_tokens + decode_tokens * (decode_tokens + 1) // 2
    decode_flops = int(decode_depth) * (
        decode_tokens * projection_flops + decode_pairs * attention_flops_per_pair
    ) + decode_tokens * logits_flops

    return prefill_flops, decode_flops


def encode_base_fewshot(bundle: LoopedModelBundle, question: str) -> dict[str, torch.Tensor]:
    """Encode a 4-shot GSM8K CoT prompt for base models (Ouro-2.6B, Huginn-3.5B)."""
    device = bundle.model.get_input_embeddings().weight.device
    text = f"{BASE_MODEL_FEWSHOT_PREFIX}Question: {question}\nSolution:"
    encoded = bundle.tokenizer(text, return_tensors="pt")
    return {k: v.to(device) for k, v in encoded.items() if k in ("input_ids", "attention_mask")}


def clean_base_completion(raw_text: str) -> str:
    """Truncate base-model output before it hallucinates a follow-up Question."""
    for stop_marker in ("\n\nQuestion:", "\nQuestion:", "\n\n**Question", "\n**Question", "\n\nProblem:"):
        idx = raw_text.find(stop_marker)
        if idx != -1:
            raw_text = raw_text[:idx]
    return raw_text.strip()


class _StopOnNextQuestion(StoppingCriteria):
    """Stop base-model few-shot generation as soon as a new Question starts."""

    def __init__(self, tokenizer: Any, prompt_len: int) -> None:
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        gen_ids = input_ids[0, self.prompt_len:]
        if gen_ids.numel() < 4:
            return False
        tail = self.tokenizer.decode(gen_ids[-16:].tolist(), skip_special_tokens=True)
        return any(m in tail for m in ("\nQuestion:", "\n\nQuestion:", "\n**Question", "\n\nProblem:"))


def summarize_predictions(
    conditions: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    baseline_cond_name: str,
) -> dict[str, Any]:
    by_cond: dict[str, list[dict]] = {}
    for row in predictions:
        by_cond.setdefault(row["condition"], []).append(row)

    baseline_rows = by_cond.get(baseline_cond_name, [])
    baseline_map = {r["id"]: r["correct"] for r in baseline_rows}

    summaries = []
    for cond in conditions:
        name = cond["name"]
        rows = by_cond.get(name, [])
        if not rows:
            continue
        n = len(rows)
        correct = sum(r["correct"] for r in rows)
        unparseable = sum(r["answer"] is None for r in rows)
        format_devs = sum(not r["format_compliant"] for r in rows)
        parseable_n = n - unparseable
        peak_vrams = [r["peak_vram_mib"] for r in rows if r["peak_vram_mib"] is not None]

        entry: dict[str, Any] = {
            "condition": name,
            "K": cond["K"],
            "questions": n,
            "correct": correct,
            "accuracy": correct / n,
            "parseable_accuracy": (correct / parseable_n) if parseable_n > 0 else 0.0,
            "format_deviations": format_devs,
            "format_deviation_rate": format_devs / n,
            "unparseable": unparseable,
            "unparseable_rate": unparseable / n,
            "median_latency_sec": median(r["latency_sec"] for r in rows),
            "mean_latency_sec": mean(r["latency_sec"] for r in rows),
            "mean_output_tokens": mean(r["output_tokens"] for r in rows),
            "peak_vram_mib": max(peak_vrams) if peak_vrams else None,
            "prefill_depth": rows[0]["prefill_depth"],
            "decode_depth": rows[0]["decode_depth"],
            "mean_prefill_flops": mean(r["estimated_prefill_flops"] for r in rows),
            "mean_decode_flops": mean(r["estimated_decode_flops"] for r in rows),
            "mean_total_flops": mean(r["estimated_flops"] for r in rows),
        }
        if "preset_block" in cond:
            entry["preset_block"] = cond["preset_block"]
            entry["layer_range"] = list(PRESET_LAYER_BLOCKS[cond["preset_block"]])
        if "mode" in cond:
            entry["mode"] = "baseline" if cond["K"] == 1 else cond["mode"]
        if "ouro_exit_threshold" in cond:
            entry["ouro_exit_threshold"] = cond["ouro_exit_threshold"]

        if name != baseline_cond_name and baseline_map:
            paired_ids = [r["id"] for r in rows if r["id"] in baseline_map]
            if paired_ids:
                cond_map = {r["id"]: r["correct"] for r in rows}
                b_vec = [baseline_map[i] for i in paired_ids]
                c_vec = [cond_map[i] for i in paired_ids]
                w2r = sum((not b) and c for b, c in zip(b_vec, c_vec))
                r2w = sum(b and (not c) for b, c in zip(b_vec, c_vec))
                delta = (sum(c_vec) - sum(b_vec)) / len(paired_ids)
                ci_lo, ci_hi = paired_bootstrap_ci(b_vec, c_vec)
                entry.update({
                    "paired_n": len(paired_ids),
                    "accuracy_delta_vs_baseline": delta,
                    "ci95_delta_vs_baseline": [ci_lo, ci_hi],
                    "wrong_to_right": w2r,
                    "right_to_wrong": r2w,
                    "mcnemar_p_value": mcnemar_exact_p(w2r, r2w),
                })

        summaries.append(entry)

    return {"conditions": summaries}


@torch.inference_mode()
def run_generation_stage(
    *,
    stage_label: str,
    bundle: LoopedModelBundle,
    examples: list[dict],
    conditions: list[dict[str, Any]],
    baseline_cond_name: str,
    output_path: Path,
    meta: dict[str, Any],
    is_base_model: bool,
    max_new_tokens: int,
    t_global_start: float,
    resume: bool,
    checkpoint_every: int = 20,
) -> dict[str, Any]:
    """Generic resumable paired GSM8K generation runner for Qwen3, Ouro, and Huginn."""
    print(f"\n{'=' * 76}", flush=True)
    print(
        f"{stage_label}: {bundle.config.model_name_or_path} "
        f"({len(examples)} q x {len(conditions)} configs)",
        flush=True,
    )
    print(f"{'=' * 76}", flush=True)

    predictions: list[dict] = []
    done_keys: set[tuple[str, int]] = set()

    if resume and output_path.exists():
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        predictions = existing.get("predictions", [])
        done_keys = {(p["condition"], p["id"]) for p in predictions}
        print(f"Resuming from {output_path}: {len(done_keys)} predictions already saved.", flush=True)

    use_cache_flag = True
    use_stopping_flag = is_base_model
    pad_token_id = bundle.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = bundle.tokenizer.eos_token_id

    def _generate_tokens(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        nonlocal use_cache_flag, use_stopping_flag
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "num_beams": 1,
            "use_cache": use_cache_flag,
        }
        if pad_token_id is not None:
            gen_kwargs["pad_token_id"] = pad_token_id
        if use_stopping_flag:
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                [_StopOnNextQuestion(bundle.tokenizer, inputs["input_ids"].shape[1])]
            )
        if bundle.config.model_type == "qwen3":
            gen_kwargs["logits_to_keep"] = 1
            gen_kwargs["return_dict_in_generate"] = False
        if bundle.config.model_type == "huginn":
            gen_kwargs["num_steps"] = bundle.config.num_loops

        for _attempt in range(3):
            try:
                out = bundle.model.generate(**inputs, **gen_kwargs)
                break
            except Exception as exc:
                if use_stopping_flag and "stopping_criteria" in str(exc):
                    print(f"  [WARN] {bundle.config.model_type} does not accept stopping_criteria; disabling.", flush=True)
                    use_stopping_flag = False
                    gen_kwargs.pop("stopping_criteria", None)
                elif use_cache_flag and bundle.config.model_type in ("ouro", "huginn"):
                    print(
                        f"  [WARN] {bundle.config.model_type} generate failed with use_cache=True ({exc}); "
                        "retrying with use_cache=False.",
                        flush=True,
                    )
                    use_cache_flag = False
                    gen_kwargs["use_cache"] = False
                else:
                    raise

        seq = out.sequences if hasattr(out, "sequences") else out
        return seq[0, inputs["input_ids"].shape[1]:]

    for cond in conditions:
        name = cond["name"]
        k = cond["K"]

        pending = [ex for ex in examples if (name, ex["id"]) not in done_keys]
        if not pending:
            print(f"[SKIP] {name}: all {len(examples)} questions already complete.", flush=True)
            continue

        elapsed_total = time.perf_counter() - t_global_start

        reconfig_kwargs: dict[str, Any] = {"num_loops": k}
        if "preset_block" in cond:
            reconfig_kwargs["preset_block"] = cond["preset_block"]
        if "mode" in cond:
            reconfig_kwargs["mode"] = cond["mode"]
        if "ouro_exit_threshold" in cond:
            reconfig_kwargs["ouro_exit_threshold"] = cond["ouro_exit_threshold"]
        if bundle.config.model_type == "qwen3":
            reconfig_kwargs["prefill_only"] = True

        reconfigure_loop(bundle, **reconfig_kwargs)

        encode_fn = encode_base_fewshot if is_base_model else encode_qwen
        # Warmup pass (excluded from metrics)
        _ = _generate_tokens(encode_fn(bundle, pending[0]["question"]))

        print(
            f"\nRunning {name} (K={k}) — {len(pending)} remaining | elapsed={fmt_duration(elapsed_total)}",
            flush=True,
        )

        cond_start = time.perf_counter()
        completed_in_cond = 0
        try:
            for ex in pending:
                inputs = encode_fn(bundle, ex["question"])
                input_ids = inputs["input_ids"]
                with bundle.tracker.track_step(input_tokens=input_ids.shape[1], device=input_ids.device) as stats:
                    out_ids = _generate_tokens(inputs)
                    stats.generated_tokens = out_ids.numel()

                raw_completion = bundle.tokenizer.decode(out_ids.tolist(), skip_special_tokens=True)
                completion = clean_base_completion(raw_completion) if is_base_model else raw_completion.strip()
                answer, format_compliant = extract_answer(completion)

                prefill_depth = int(round(stats.effective_depth))
                if bundle.config.model_type == "qwen3":
                    decode_depth = int(bundle.tracker.total_layers)
                else:
                    decode_depth = prefill_depth

                prefill_flops, decode_flops = estimate_transformer_flops(
                    bundle.model.config,
                    input_tokens=stats.input_tokens,
                    output_tokens=stats.generated_tokens,
                    prefill_depth=prefill_depth,
                    decode_depth=decode_depth,
                )

                predictions.append({
                    "condition": name,
                    "model_type": bundle.config.model_type,
                    "K": k,
                    "id": ex["id"],
                    "completion": completion,
                    "answer": str(answer) if answer is not None else None,
                    "reference": ex["reference"],
                    "correct": answer == Decimal(ex["reference"]),
                    "format_compliant": format_compliant,
                    "input_tokens": stats.input_tokens,
                    "output_tokens": stats.generated_tokens,
                    "latency_sec": stats.latency_sec,
                    "peak_vram_mib": stats.peak_vram_mb if input_ids.is_cuda else None,
                    "prefill_loops": stats.actual_loops,
                    "prefill_depth": prefill_depth,
                    "decode_depth": decode_depth,
                    "rel_deltas": stats.rel_deltas,
                    "estimated_flops": prefill_flops + decode_flops,
                    "estimated_prefill_flops": prefill_flops,
                    "estimated_decode_flops": decode_flops,
                })
                done_keys.add((name, ex["id"]))
                completed_in_cond += 1

                if completed_in_cond % checkpoint_every == 0 or completed_in_cond == len(pending):
                    cond_rows = [r for r in predictions if r["condition"] == name]
                    acc_now = sum(r["correct"] for r in cond_rows) / len(cond_rows)
                    unp_now = sum(r["answer"] is None for r in cond_rows)
                    avg_lat = (time.perf_counter() - cond_start) / completed_in_cond
                    print(
                        f"  [{len(cond_rows):3d}/{len(examples)}] acc={acc_now*100:5.1f}% | unparseable={unp_now} | "
                        f"avg={avg_lat:.2f}s/q | total_elapsed={fmt_duration(time.perf_counter() - t_global_start)}",
                        flush=True,
                    )
                    save_json(output_path, {
                        "status": "in_progress",
                        "stage": stage_label,
                        "use_cache_actual": use_cache_flag,
                        "prompt_mode": "4shot_base" if is_base_model else "chat_template_nothink",
                        **meta,
                        "conditions_planned": conditions,
                        "examples": examples,
                        "predictions": predictions,
                        "summary": summarize_predictions(conditions, predictions, baseline_cond_name=baseline_cond_name),
                    })
        except KeyboardInterrupt:
            print(f"\n[INTERRUPTED] Saving {len(predictions)} completed predictions to {output_path} before exit...", flush=True)
            save_json(output_path, {
                "status": "interrupted",
                "stage": stage_label,
                "use_cache_actual": use_cache_flag,
                "prompt_mode": "4shot_base" if is_base_model else "chat_template_nothink",
                **meta,
                "elapsed_sec": time.perf_counter() - t_global_start,
                "conditions_planned": conditions,
                "examples": examples,
                "predictions": predictions,
                "summary": summarize_predictions(conditions, predictions, baseline_cond_name=baseline_cond_name),
            })
            raise

    summary = summarize_predictions(conditions, predictions, baseline_cond_name=baseline_cond_name)
    final_status = "complete"
    report = {
        "status": final_status,
        "stage": stage_label,
        "use_cache_actual": use_cache_flag,
        "prompt_mode": "4shot_base" if is_base_model else "chat_template_nothink",
        **meta,
        "elapsed_sec": time.perf_counter() - t_global_start,
        "conditions_planned": conditions,
        "examples": examples,
        "predictions": predictions,
        "summary": summary,
    }
    save_json(output_path, report)

    print(f"\n--- {stage_label} SUMMARY ({final_status}) ---", flush=True)
    for row in summary["conditions"]:
        delta_str = ""
        if "accuracy_delta_vs_baseline" in row:
            delta_str = (
                f" | dAcc={row['accuracy_delta_vs_baseline']*100:+5.2f}pp "
                f"(+{row['wrong_to_right']}/-{row['right_to_wrong']}, p={row['mcnemar_p_value']:.3f})"
            )
        vram_str = f" | {row['peak_vram_mib']:.0f} MiB" if row["peak_vram_mib"] is not None else ""
        print(
            f"  {row['condition']:24s} | n={row['questions']:3d} | acc={row['accuracy']*100:5.2f}% "
            f"(parse={row['parseable_accuracy']*100:5.2f}%) | unp={row['unparseable']:2d} | "
            f"tok={row['mean_output_tokens']:5.1f} | {row['median_latency_sec']:5.2f}s | "
            f"{row['mean_total_flops']/1e12:.3f} TF{vram_str}{delta_str}",
            flush=True,
        )
    print(f"Saved {output_path}", flush=True)
    return report


def resolve_revision(api: HfApi, repo_id: str) -> str:
    try:
        sha = api.model_info(repo_id, revision="main").sha
        return sha or "main"
    except Exception:
        return "main"


def build_meta(config: LoopConfig, dataset_revision: str) -> dict[str, Any]:
    return {
        "model": asdict(config),
        "dataset": {
            "id": DATASET_ID,
            "revision": dataset_revision,
            "config": "main",
            "split": "test",
            "seed": SAMPLE_SEED,
        },
        "device": torch.cuda.get_device_name(0),
        "gpu_total_memory_mib": torch.cuda.get_device_properties(0).total_memory / (1024 ** 2),
        "cuda_version": torch.version.cuda,
        "python_version": sys.version.split()[0],
        "package_versions": {
            pkg: version(pkg) for pkg in ("torch", "transformers", "datasets", "huggingface-hub", "accelerate")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("1", "2", "3", "4a", "4b"),
        default=["1", "2", "3", "4a", "4b"],
        help="Stages to run: 1=Qwen4B diag, 2=Qwen4B gen, 3=Qwen1.7B dense, 4a=Ouro-2.6B, 4b=Huginn-3.5B.",
    )
    parser.add_argument("--diag-samples", type=int, default=200, help="Stage 1 prefill diagnostic prompt count.")
    parser.add_argument("--qwen-samples", type=int, default=150, help="Stage 2 & 3 paired GSM8K question count.")
    parser.add_argument("--native-samples", type=int, default=100, help="Stage 4A (Ouro) & 4B (Huginn) GSM8K question count.")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16", help="16-bit precision.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore previous stage checkpoints and start fresh.")
    parser.add_argument("--smoke", action="store_true", help="Fast sanity check of ALL selected stages (2 questions each).")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results", help="Directory for JSON outputs.")
    args = parser.parse_args()

    if args.smoke:
        args.diag_samples = 2
        args.qwen_samples = 2
        args.native_samples = 2

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to PyTorch. This 16-bit suite requires a CUDA GPU.")

    dtype = args.dtype
    if dtype == "bfloat16" and torch.cuda.get_device_capability(0)[0] < 8:
        print("GPU does not natively support bfloat16; falling back to float16.", flush=True)
        dtype = "float16"

    t_global = time.perf_counter()
    resume = not args.no_resume
    suffix = "_smoke" if args.smoke else ""
    stages = set(args.stages)

    print(
        f"Phase 2 Unified Suite | GPU: {torch.cuda.get_device_name(0)} | dtype: {dtype} | "
        f"stages: {args.stages}",
        flush=True,
    )

    api = HfApi()
    dataset_revision = api.dataset_info(DATASET_ID, revision="main").sha or "main"
    dataset = load_dataset(DATASET_ID, "main", split="test", revision=dataset_revision)

    # ---------------- STAGES 1 & 2: Qwen3-4B (load once for both stages) ----------------
    if "1" in stages or "2" in stages:
        qwen4b_cfg = LoopConfig(
            model_type="qwen3",
            model_name_or_path=QWEN_4B_ID,
            model_revision=resolve_revision(api, QWEN_4B_ID),
            num_loops=1,
            preset_block="middle",
            mode="damped_euler",
            prefill_only=True,
            load_in_4bit=False,
            torch_dtype=dtype,
            device_map="cuda:0",
        )
        qwen4b_meta = build_meta(qwen4b_cfg, dataset_revision)
        qwen4b_meta["prompt_template"] = QWEN_PROMPT
        qwen4b_meta["enable_thinking"] = False
        qwen4b_meta["generation"] = QWEN_GENERATION

        bundle = load_looped_model(qwen4b_cfg)
        try:
            if "1" in stages:
                diag_path = args.output_dir / f"phase2_stage1_diagnostics_bf16{suffix}.json"
                run_stage_a_diagnostics(
                    bundle,
                    select_gsm8k_examples(dataset, args.diag_samples),
                    diag_path,
                    qwen4b_meta,
                )

            if "2" in stages:
                q4b_path = args.output_dir / f"phase2_stage2_qwen3_4b_bf16{suffix}.json"
                run_generation_stage(
                    stage_label="STAGE 2 (Priority 1: Qwen3-4B Looped)",
                    bundle=bundle,
                    examples=select_gsm8k_examples(dataset, args.qwen_samples),
                    conditions=STAGE2_QWEN4B_CONDITIONS,
                    baseline_cond_name="middle_baseline_k1",
                    output_path=q4b_path,
                    meta=qwen4b_meta,
                    is_base_model=False,
                    max_new_tokens=QWEN_GENERATION["max_new_tokens"],
                    t_global_start=t_global,
                    resume=resume,
                )
        finally:
            free_gpu_memory(bundle)

    # ---------------- STAGE 3: Qwen3-1.7B Dense Non-Looped Baseline ----------------
    if "3" in stages:
        qwen17_cfg = LoopConfig(
            model_type="qwen3",
            model_name_or_path=QWEN_1_7B_ID,
            model_revision=resolve_revision(api, QWEN_1_7B_ID),
            num_loops=1,
            preset_block="middle",
            mode="damped_euler",
            prefill_only=True,
            load_in_4bit=False,
            torch_dtype=dtype,
            device_map="cuda:0",
        )
        qwen17_meta = build_meta(qwen17_cfg, dataset_revision)
        qwen17_meta["prompt_template"] = QWEN_PROMPT
        qwen17_meta["enable_thinking"] = False
        qwen17_meta["generation"] = QWEN_GENERATION

        bundle = None
        try:
            bundle = load_looped_model(qwen17_cfg)
            q17_path = args.output_dir / f"phase2_stage3_qwen3_1_7b_bf16{suffix}.json"
            run_generation_stage(
                stage_label="STAGE 3 (Priority 3A: Qwen3-1.7B Dense Baseline)",
                bundle=bundle,
                examples=select_gsm8k_examples(dataset, args.qwen_samples),
                conditions=[{"name": "qwen3_1_7b_dense_k1", "preset_block": "middle", "mode": "damped_euler", "K": 1}],
                baseline_cond_name="qwen3_1_7b_dense_k1",
                output_path=q17_path,
                meta=qwen17_meta,
                is_base_model=False,
                max_new_tokens=QWEN_GENERATION["max_new_tokens"],
                t_global_start=t_global,
                resume=resume,
            )
        except Exception as exc:
            print(f"[ERROR] Stage 3 (Qwen3-1.7B) failed: {exc}", flush=True)
            save_json(args.output_dir / f"phase2_stage3_qwen3_1_7b_bf16{suffix}_error.json", {"error": repr(exc)})
        finally:
            free_gpu_memory(bundle)

    # ---------------- STAGE 4A: Ouro-2.6B (Native Whole-Stack LoopLM) ----------------
    if "4a" in stages:
        ouro_cfg = LoopConfig(
            model_type="ouro",
            model_name_or_path=OURO_ID,
            num_loops=1,
            ouro_exit_threshold=1.0,
            load_in_4bit=False,
            torch_dtype=dtype,
            device_map="cuda:0",
        )
        ouro_meta = build_meta(ouro_cfg, dataset_revision)
        ouro_meta["model"]["model_revision"] = resolve_revision(api, OURO_ID)

        bundle = None
        try:
            bundle = load_looped_model(ouro_cfg)
            ouro_path = args.output_dir / f"phase2_stage4a_ouro_2_6b_bf16{suffix}.json"
            run_generation_stage(
                stage_label="STAGE 4A (Priority 3B: Ouro-2.6B Native Looped)",
                bundle=bundle,
                examples=select_gsm8k_examples(dataset, args.native_samples),
                conditions=STAGE4_OURO_CONDITIONS,
                baseline_cond_name="ouro_t1",
                output_path=ouro_path,
                meta=ouro_meta,
                is_base_model=True,
                max_new_tokens=256,
                t_global_start=t_global,
                resume=resume,
                checkpoint_every=5,
            )
        except Exception as exc:
            print(f"[ERROR] Stage 4A (Ouro-2.6B) failed: {exc}", flush=True)
            save_json(args.output_dir / f"phase2_stage4a_ouro_2_6b_bf16{suffix}_error.json", {"error": repr(exc)})
        finally:
            free_gpu_memory(bundle)

    # ---------------- STAGE 4B: Huginn-3.5B (Native Recurrent-Depth Sandwich) ----------------
    if "4b" in stages:
        huginn_cfg = LoopConfig(
            model_type="huginn",
            model_name_or_path=HUGINN_ID,
            num_loops=1,
            load_in_4bit=False,
            torch_dtype=dtype,
            device_map="cuda:0",
        )
        huginn_meta = build_meta(huginn_cfg, dataset_revision)
        huginn_meta["model"]["model_revision"] = resolve_revision(api, HUGINN_ID)

        bundle = None
        try:
            bundle = load_looped_model(huginn_cfg)
            huginn_path = args.output_dir / f"phase2_stage4b_huginn_3_5b_bf16{suffix}.json"
            run_generation_stage(
                stage_label="STAGE 4B (Priority 3B: Huginn-3.5B Native Recurrent)",
                bundle=bundle,
                examples=select_gsm8k_examples(dataset, args.native_samples),
                conditions=STAGE4_HUGINN_CONDITIONS,
                baseline_cond_name="huginn_r1",
                output_path=huginn_path,
                meta=huginn_meta,
                is_base_model=True,
                max_new_tokens=256,
                t_global_start=t_global,
                resume=resume,
                checkpoint_every=5,
            )
        except Exception as exc:
            print(f"[ERROR] Stage 4B (Huginn-3.5B) failed: {exc}", flush=True)
            save_json(args.output_dir / f"phase2_stage4b_huginn_3_5b_bf16{suffix}_error.json", {"error": repr(exc)})
        finally:
            free_gpu_memory(bundle)

    print(f"\nALL SELECTED STAGES FINISHED in {fmt_duration(time.perf_counter() - t_global)}.", flush=True)


if __name__ == "__main__":
    main()
