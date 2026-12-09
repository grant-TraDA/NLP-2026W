"""Run the paired Qwen3 evaluation on GSM8K, ARC-Challenge, or MATH-500."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from decimal import Decimal
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
from statistics import mean, median
from string import ascii_uppercase
import sys

from datasets import load_dataset
from huggingface_hub import HfApi
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_MODEL_IDS, LoopConfig
from src.models import LoopedModelBundle, load_looped_model, reconfigure_loop, unwrap_qwen_loop
from src.utils.flops import estimate_qwen_flops
from src.utils.metrics_tracker import StepStats

MODEL_ID = DEFAULT_MODEL_IDS["qwen3"]
SMALL_MODEL_ID = "Qwen/Qwen3-0.6B"
GSM8K = "gsm8k"
ARC_CHALLENGE = "arc-challenge"
MATH500 = "math500"
SAMPLE_SEED = 42
SAMPLE_SIZE = 30
SMOKE_SIZE = 3
LOOP_COUNTS = (1, 2)
GSM8K_PROMPT = (
    "{question}\n\nSolve the problem briefly. End with a plain-text line in the format "
    "Final answer: <number>. Give just the number on that line, with no units or Markdown."
)
ARC_PROMPT = (
    "{question}\n\nChoices:\n{choices}\n\n"
    "Choose the best answer and give a brief explanation. "
    "End with a separate line that starts with `Final answer:` followed by only the chosen letter."
)
MATH500_PROMPT = (
    "{question}\n\nSolve the problem and show your reasoning. "
    "End with a separate line that starts with `Final answer:` followed by just the answer."
)
GENERATION = {"do_sample": False, "num_beams": 1, "use_cache": True, "logits_to_keep": 1}
NUMBER = re.compile(r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)")
FINAL_ANSWER = re.compile(r"Final answer:\s*(.*)", re.IGNORECASE)
ANSWER_MARKUP = re.compile(r"(\*\*|__|`)(.+)\1")
RELAXED_ANSWER = re.compile(
    rf"(?:[$€£]\s*)?(?P<number>{NUMBER.pattern})"
    r"(?:\s*(?:%|(?:(?:square|cubic)\s+)?"
    r"(?!(?:and|or|to|is|are|was|were|maybe)\b)[a-z]+(?:\s+per\s+[a-z]+)?))?\.?",
    re.IGNORECASE,
)
DECORATED_CHOICE = re.compile(r"(?:\(([A-Za-z])\)|<([A-Za-z])>|([A-Za-z])[.):])(?:\s+(.+))?")


@dataclass(frozen=True)
class Benchmark:
    name: str
    dataset_id: str
    dataset_config: str
    prompt_template: str
    max_new_tokens: int

    @property
    def generation(self) -> dict:
        return {**GENERATION, "max_new_tokens": self.max_new_tokens}


BENCHMARKS = {
    GSM8K: Benchmark("GSM8K", "openai/gsm8k", "main", GSM8K_PROMPT, 512),
    ARC_CHALLENGE: Benchmark("ARC-Challenge", "allenai/ai2_arc", "ARC-Challenge", ARC_PROMPT, 128),
    MATH500: Benchmark("MATH-500", "HuggingFaceH4/MATH-500", "default", MATH500_PROMPT, 1024),
}


def normalize_number(text: str) -> Decimal | None:
    text = text.strip()
    if NUMBER.fullmatch(text):
        return Decimal(text.replace(",", ""))
    return None


def strip_answer_markup(text: str) -> str:
    text = text.strip()
    match = ANSWER_MARKUP.fullmatch(text)
    return match[2].strip() if match else text


def extract_answer(completion: str) -> tuple[Decimal | None, bool]:
    """Extract one final number and indicate whether the requested format was followed."""
    lines = completion.strip().splitlines()
    line = lines[-1].strip() if lines else ""
    match = FINAL_ANSWER.fullmatch(line)
    if match and (number := normalize_number(match[1].removesuffix("."))) is not None:
        return number, True

    line = strip_answer_markup(line)
    match = FINAL_ANSWER.fullmatch(line)
    candidate = strip_answer_markup(match[1]) if match else line
    # Recover a single numeric answer with optional units, currency, or punctuation.
    # Match the entire candidate so ranges, equations, and prose stay unscored.
    relaxed = RELAXED_ANSWER.fullmatch(candidate)
    return (normalize_number(relaxed["number"]) if relaxed else None), False


def arc_example(row: dict) -> dict:
    source_labels = row["choices"]["label"]
    texts = row["choices"]["text"]
    answer_key = row["answerKey"]
    if (
        not 2 <= len(source_labels) <= len(ascii_uppercase)
        or len(source_labels) != len(texts)
        or len(set(source_labels)) != len(source_labels)
        or answer_key not in source_labels
    ):
        raise ValueError(f"ARC-Challenge row {row['id']} has invalid choices or answer key.")
    choices = [{"label": label, "text": text} for label, text in zip(ascii_uppercase, texts)]
    return {
        "id": row["id"],
        "question": row["question"],
        "choices": choices,
        "reference": choices[source_labels.index(answer_key)]["label"],
    }


def extract_arc_answer(completion: str, choices: list[dict]) -> tuple[str | None, bool]:
    """Extract a displayed label and check whether it follows ARC's requested format."""
    texts_by_label = {choice["label"]: choice["text"] for choice in choices}

    def normalized(text: str) -> str:
        return " ".join(text.strip().removesuffix(".").casefold().split())

    def resolve(candidate: str) -> str | None:
        candidate = strip_answer_markup(candidate)
        without_period = candidate.removesuffix(".").strip()
        if re.fullmatch(r"[A-Za-z]", without_period):
            label = without_period.upper()
            return label if label in texts_by_label else None

        if decorated := DECORATED_CHOICE.fullmatch(without_period):
            label = (decorated[1] or decorated[2] or decorated[3]).upper()
            text = decorated[4]
            if label in texts_by_label and (text is None or normalized(text) == normalized(texts_by_label[label])):
                return label
            return None

        choice_text = normalized(candidate)
        matches = [label for label, text in texts_by_label.items() if normalized(text) == choice_text]
        return matches[0] if choice_text and len(matches) == 1 else None

    lines = completion.strip().splitlines()
    last_line = lines[-1].strip() if lines else ""
    # Explicit final answers can precede an explanation. Require them to agree.
    selected = {
        resolve(marked[1])
        for line in lines
        if (marked := FINAL_ANSWER.fullmatch(strip_answer_markup(line)))
    }
    if not selected:
        return resolve(last_line), False
    if len(selected) != 1 or None in selected:
        return None, False

    label = selected.pop()
    last_marked = FINAL_ANSWER.fullmatch(last_line)
    if not last_marked and (last_choice := resolve(last_line)) is not None and last_choice != label:
        return None, False
    compliant = bool(last_marked and last_marked[1].removesuffix(".").strip().upper() == label)
    return label, compliant


def select_examples(dataset, smoke: bool, *, benchmark: str = GSM8K, full: bool = False) -> list[dict]:
    indices = range(len(dataset)) if full else random.Random(SAMPLE_SEED).sample(range(len(dataset)), SAMPLE_SIZE)
    if smoke:
        indices = indices[:SMOKE_SIZE]
    examples = []
    for index in indices:
        row = dataset[index]
        if benchmark == ARC_CHALLENGE:
            examples.append(arc_example(row))
            continue
        if benchmark == MATH500:
            examples.append({"id": row["unique_id"], "question": row["problem"], "reference": row["answer"]})
            continue
        _, marker, answer = row["answer"].rpartition("####")
        reference = normalize_number(answer) if marker else None
        if reference is None:
            raise ValueError(f"GSM8K test row {index} has an invalid reference answer.")
        examples.append({"id": index, "question": row["question"], "reference": str(reference)})
    return examples


def render_prompt(example: dict, template: str) -> str:
    choices = "\n".join(f"{choice['label']}. {choice['text']}" for choice in example.get("choices", []))
    return template.format(question=example["question"], choices=choices)


def encode(bundle: LoopedModelBundle, prompt: str):
    device = bundle.model.get_input_embeddings().weight.device
    messages = [{"role": "user", "content": prompt}]
    prompt = bundle.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return bundle.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)


@torch.inference_mode()
def generate(bundle: LoopedModelBundle, inputs, generation: dict) -> torch.Tensor:
    input_tokens = inputs["input_ids"].shape[1]
    return bundle.model.generate(**inputs, **generation, return_dict_in_generate=False)[0, input_tokens:]


def generation_settings(bundle: LoopedModelBundle, benchmark: Benchmark) -> dict:
    eos_token_id = bundle.model.generation_config.eos_token_id
    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]
    return {**benchmark.generation, "eos_token_id": eos_token_id}


def was_truncated(tokens: list[int], max_new_tokens: int, eos_token_ids: list[int] | None) -> bool:
    return len(tokens) >= max_new_tokens and tokens[-1] not in (eos_token_ids or ())


def check_prefill(
    stats: StepStats, loops: int, expected_depth: float, example_id: int | str, benchmark_name: str = "GSM8K"
) -> None:
    expected_deltas = loops if loops > 1 else 0
    if (
        stats.actual_loops != loops
        or stats.effective_depth != expected_depth
        or len(stats.rel_deltas) != expected_deltas
    ):
        raise RuntimeError(
            f"{benchmark_name} row {example_id}, K={loops}: expected {loops} prefill passes "
            f"at depth {expected_depth}, observed {stats.actual_loops} at depth "
            f"{stats.effective_depth} with {len(stats.rel_deltas)} convergence measurements."
        )


def evaluate(
    bundle: LoopedModelBundle, examples: list[dict], *, smoke: bool, benchmark: str = GSM8K,
    generation: dict | None = None,
) -> tuple[list[dict], dict]:
    settings = BENCHMARKS[benchmark]
    if generation is None:
        generation = generation_settings(bundle, settings)
    if benchmark == MATH500:
        from src.utils.math500 import grade_answer, parse_reference

        references = {row["id"]: parse_reference(row["reference"], row["id"]) for row in examples}
    prompts = [(example, render_prompt(example, settings.prompt_template)) for example in examples]
    unwrapped_outputs = {}
    if smoke:
        unwrap_qwen_loop(bundle.model)
        for example, prompt in prompts:
            inputs = encode(bundle, prompt)
            unwrapped_outputs[example["id"]] = generate(bundle, inputs, generation).cpu()

    predictions = []
    for loops in LOOP_COUNTS:
        config = reconfigure_loop(bundle, num_loops=loops)
        expected_depth = config.compute_effective_depth(bundle.tracker.total_layers)
        print(f"Running K={loops} on {len(examples)} questions", flush=True)
        generate(bundle, encode(bundle, prompts[0][1]), generation)

        for example, prompt in prompts:
            inputs = encode(bundle, prompt)
            input_ids = inputs["input_ids"]
            with bundle.tracker.track_step(input_tokens=input_ids.shape[1], device=input_ids.device) as stats:
                tokens = generate(bundle, inputs, generation)
                stats.generated_tokens = tokens.numel()
            check_prefill(stats, loops, expected_depth, example["id"], settings.name)
            if smoke and loops == 1 and not torch.equal(tokens.cpu(), unwrapped_outputs[example["id"]]):
                raise RuntimeError(
                    f"Wrapped K=1 differs from unwrapped generation on {settings.name} row {example['id']}."
                )

            generated_ids = tokens.tolist()
            truncated = was_truncated(generated_ids, generation["max_new_tokens"], generation["eos_token_id"])
            completion = bundle.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            if benchmark == ARC_CHALLENGE:
                answer, format_compliant = extract_arc_answer(completion, example["choices"])
                correct = answer == example["reference"]
            elif benchmark == MATH500:
                answer, correct, format_compliant = grade_answer(completion, references[example["id"]])
            else:
                answer, format_compliant = extract_answer(completion)
                correct = answer == Decimal(example["reference"])
            prefill_depth = int(stats.effective_depth)
            prefill_flops, decode_flops = estimate_qwen_flops(
                bundle.model.config, input_tokens=stats.input_tokens,
                output_tokens=stats.generated_tokens, prefill_depth=prefill_depth,
            )
            predictions.append({
                "id": example["id"],
                "K": loops,
                "completion": completion,
                "answer": str(answer) if answer is not None else None,
                "reference": example["reference"],
                "correct": correct,
                "format_compliant": format_compliant,
                "input_tokens": stats.input_tokens,
                "output_tokens": stats.generated_tokens,
                "truncated": truncated,
                "latency_sec": stats.latency_sec,
                "peak_vram_mib": stats.peak_vram_mb if input_ids.is_cuda else None,
                "prefill_loops": stats.actual_loops,
                "prefill_depth": prefill_depth,
                "estimated_flops": prefill_flops + decode_flops,
                "estimated_prefill_flops": prefill_flops,
                "estimated_decode_flops": decode_flops,
            })

    return predictions, summarize(predictions)


def summarize(predictions: list[dict]) -> dict:
    conditions = []
    for loops in LOOP_COUNTS:
        rows = [row for row in predictions if row["K"] == loops]
        correct = sum(row["correct"] for row in rows)
        peak_vram = (row["peak_vram_mib"] for row in rows if row["peak_vram_mib"] is not None)
        flops = [row["estimated_flops"] for row in rows]
        conditions.append({
            "K": loops,
            "questions": len(rows),
            "correct": correct,
            "accuracy": correct / len(rows),
            "format_deviations": sum(not row["format_compliant"] for row in rows),
            "unparseable": sum(row["answer"] is None for row in rows),
            "truncated_generations": sum(row["truncated"] for row in rows),
            "median_latency_sec": median(row["latency_sec"] for row in rows),
            "mean_output_tokens": mean(row["output_tokens"] for row in rows),
            "peak_vram_mib": max(peak_vram, default=None),
            "prefill_depth": rows[0]["prefill_depth"],
            "mean_estimated_flops": mean(flops),
            "total_estimated_flops": sum(flops),
        })
    baseline = {row["id"]: row["correct"] for row in predictions if row["K"] == 1}
    looped = {row["id"]: row["correct"] for row in predictions if row["K"] == 2}
    return {
        "conditions": conditions,
        "accuracy_delta": conditions[1]["accuracy"] - conditions[0]["accuracy"],
        "wrong_to_right": sum(not baseline[index] and correct for index, correct in looped.items()),
        "right_to_wrong": sum(baseline[index] and not correct for index, correct in looped.items()),
    }


def save_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=BENCHMARKS, default=GSM8K)
    run_size = parser.add_mutually_exclusive_group()
    run_size.add_argument("--smoke", action="store_true", help="Run three paired questions and check the unwrapped baseline.")
    run_size.add_argument("--full", action="store_true", help="Run the full ARC-Challenge or MATH-500 test split.")
    parser.add_argument("--output-json", type=Path, help="Override the result path.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Use 16-bit BF16/FP16 CUDA when available (or 4-bit with --load-in-4bit) or CPU inference.")
    parser.add_argument("--mode", choices=("naive", "damped_euler", "uniform_avg"), default="damped_euler",
                        help="Loop trajectory stabilization mode (default: damped_euler).")
    parser.add_argument("--load-in-4bit", action="store_true",
                        help="Enable 4-bit NF4 quantization on CUDA instead of default 16-bit BF16/FP16.")
    parser.add_argument("--model-id", choices=(MODEL_ID, SMALL_MODEL_ID), default=MODEL_ID,
                        help="Use the smaller Qwen checkpoint for local development runs.")
    parser.add_argument("--model-revision", default="main", help="Hugging Face checkpoint ref or commit SHA.")
    parser.add_argument("--dataset-revision", default="main", help="Hugging Face dataset ref or commit SHA.")
    args = parser.parse_args()
    if args.full and args.benchmark == GSM8K:
        parser.error("--full requires --benchmark arc-challenge or --benchmark math500.")
    settings = BENCHMARKS[args.benchmark]
    use_cuda = args.device != "cpu" and torch.cuda.is_available()
    if args.device == "cuda" and not use_cuda:
        parser.error("CUDA is unavailable to PyTorch. Use --device cpu or check the NVIDIA driver and PyTorch build.")
    device = "cuda:0" if use_cuda else "cpu"
    load_in_4bit = bool(use_cuda and args.load_in_4bit)
    print(
        f"Running {args.model_id} on {settings.name} ({device}, mode={args.mode}, 4-bit={load_in_4bit})",
        flush=True,
    )

    api = HfApi()
    model_revision = api.model_info(args.model_id, revision=args.model_revision).sha
    dataset_revision = api.dataset_info(settings.dataset_id, revision=args.dataset_revision).sha
    if not model_revision or not dataset_revision:
        raise RuntimeError("Could not resolve immutable model and dataset revisions.")
    dataset = load_dataset(settings.dataset_id, settings.dataset_config, split="test", revision=dataset_revision)
    examples = select_examples(dataset, args.smoke, benchmark=args.benchmark, full=args.full)
    dtype = "float32"
    if use_cuda:
        dtype = "bfloat16" if torch.cuda.get_device_capability(0)[0] >= 8 else "float16"
    config = LoopConfig(
        model_type="qwen3", model_name_or_path=args.model_id, model_revision=model_revision,
        num_loops=1, preset_block="middle", mode=args.mode, prefill_only=True, halt_eps=None,
        load_in_4bit=load_in_4bit, torch_dtype=dtype, device_map=device,
    )
    stem = f"{args.benchmark.replace('-', '_')}_poc"
    suffix = "_smoke" if args.smoke else "_full" if args.full else ""
    filename = f"{stem}{suffix}.json"
    path = args.output_json or PROJECT_ROOT / "results" / filename
    report = {
        "status": "started",
        "run": "smoke" if args.smoke else "full" if args.full else "evaluation",
        "benchmark": args.benchmark,
        "model": asdict(config),
        "loop_counts": list(LOOP_COUNTS),
        "dataset": {
            "id": settings.dataset_id, "revision": dataset_revision, "config": settings.dataset_config,
            "split": "test", "seed": None if args.full else SAMPLE_SEED,
        },
        "examples": examples,
        "prompt_template": settings.prompt_template,
        "enable_thinking": False,
        "generation": settings.generation,
        "flops_estimate": {
            "method": "Qwen3 causal matmuls with KV cache",
            "flops_per_mac": 2,
            "includes": ["attention projections", "causal attention score and value matmuls", "MLP", "LM head"],
            "excludes": ["elementwise ops", "quantization overhead", "kernel overhead"],
        },
        "device": torch.cuda.get_device_name(0) if use_cuda else "CPU",
        "gpu_total_memory_mib": torch.cuda.get_device_properties(0).total_memory / (1024 ** 2) if use_cuda else None,
        "cuda_version": torch.version.cuda if use_cuda else None,
        "python_version": sys.version.split()[0],
        "package_versions": {
            name: version(name)
            for name in ("torch", "transformers", "datasets", "huggingface-hub", "accelerate")
        },
    }
    if load_in_4bit:
        report["package_versions"]["bitsandbytes"] = version("bitsandbytes")
    if args.benchmark == MATH500:
        report["package_versions"]["math-verify"] = version("math-verify")
    save_report(path, report)
    bundle = load_looped_model(config)
    report["generation"] = generation_settings(bundle, settings)
    predictions, summary = evaluate(
        bundle, examples, smoke=args.smoke, benchmark=args.benchmark, generation=report["generation"]
    )
    report.update(status="complete", predictions=predictions, summary=summary)
    if args.smoke:
        report["unwrapped_k1_matches"] = len(examples)
    save_report(path, report)

    for row in summary["conditions"]:
        peak_vram = row["peak_vram_mib"]
        memory = f"  {peak_vram:.0f} MiB peak VRAM" if peak_vram is not None else ""
        print(
            f"K={row['K']}  {row['correct']}/{row['questions']} correct  "
            f"{row['median_latency_sec']:.3f}s median  {row['mean_output_tokens']:.1f} mean output tokens  "
            f"{row['mean_estimated_flops'] / 1e12:.3f} mean estimated TFLOPs  "
            f"prefill depth {row['prefill_depth']}  {row['format_deviations']} format deviations  "
            f"{row['unparseable']} extraction failures  {row['truncated_generations']} truncated{memory}"
        )
    print(f"Wrong -> right: {summary['wrong_to_right']}  |  Right -> wrong: {summary['right_to_wrong']}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
