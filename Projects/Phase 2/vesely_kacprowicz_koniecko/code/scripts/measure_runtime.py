"""Measured latency and memory for every stage of the pipeline (rubric 2.7).

    python scripts/measure_runtime.py                     # CPU stages only
    python scripts/measure_runtime.py --gpu               # + the model stages
    python scripts/measure_runtime.py --gpu --items 20    # shorter GPU pass

Criterion 2.7 asks for *measured* training and inference latency, memory
footprint and the hardware they were measured on -- not estimates. Every
number this script prints came out of `time.perf_counter()` and, on the GPU
stages, `torch.cuda.max_memory_allocated()` reset immediately before the
stage, so one stage's peak cannot be attributed to another.

Nothing here is trained: the only fitted object in the project is a threshold
(and GeneralQPP's logistic model, whose own fit is reported by
scripts/train_general_qpp_transfer.py), so "training latency" is the
calibration pass, measured with the CPU stages.

The GPU pass loads each model in turn and runs it over the first `--items`
questions of the real course run, which is what makes the per-item numbers
comparable with the full runs in outputs/. It needs the GPU lock on a shared
host (`gpu-run python scripts/measure_runtime.py --gpu`).
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402


class Stage:
    """Times a block and, on CUDA, its peak allocation."""

    def __init__(self, name, report, cuda=False, items=None):
        self.name = name
        self.report = report
        self.cuda = cuda
        self.items = items

    def __enter__(self):
        if self.cuda:
            import torch

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        self.started = time.perf_counter()
        return self

    def __exit__(self, *exc):
        wall = time.perf_counter() - self.started
        row = {"seconds": round(wall, 4)}
        if self.items:
            row["items"] = self.items
            row["seconds_per_item"] = round(wall / self.items, 4)
        if self.cuda:
            import torch

            row["peak_vram_allocated_mib"] = round(
                torch.cuda.max_memory_allocated() / 1024**2, 1
            )
            row["peak_vram_reserved_mib"] = round(
                torch.cuda.max_memory_reserved() / 1024**2, 1
            )
        self.report[self.name] = row
        suffix = ""
        if self.items:
            suffix += f"  {row['seconds_per_item'] * 1000:.0f} ms/item"
        if self.cuda:
            suffix += f"  peak VRAM {row['peak_vram_allocated_mib']:.0f} MiB"
        print(f"  {self.name:<42} {wall:8.2f} s{suffix}")
        return False


def hardware():
    """What the numbers above were measured on, read rather than assumed."""
    facts = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor() or platform.machine(),
    }
    model_name = Path("/proc/cpuinfo")
    if model_name.exists():
        for line in model_name.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                facts["cpu"] = line.split(":", 1)[1].strip()
                break
        facts["cpu_threads"] = sum(
            1
            for line in model_name.read_text(encoding="utf-8", errors="ignore").splitlines()
            if line.startswith("processor")
        )
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal"):
                facts["ram_gib"] = round(int(line.split()[1]) / 1024**2, 1)
                break
    try:
        import torch

        facts["torch"] = torch.__version__
        facts["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            facts["gpu"] = properties.name
            facts["gpu_vram_gib"] = round(properties.total_memory / 1024**3, 1)
            facts["gpu_backend"] = (
                "rocm " + torch.version.hip if getattr(torch.version, "hip", None)
                else "cuda " + str(torch.version.cuda)
            )
    except Exception as error:
        facts["torch"] = f"unavailable ({type(error).__name__})"
    try:
        import transformers

        facts["transformers"] = transformers.__version__
    except Exception:
        pass
    try:
        import numpy

        facts["numpy"] = numpy.__version__
    except Exception:
        pass
    return facts


def cpu_stages(args, report):
    """Corpus, passages, index, retrieval, B1 and the calibration pass."""
    from src import corpus as corpus_module
    from src.baselines import run_b1
    from src.passages import build_passages
    from src.retrieval import BM25Index, retrieve_run

    print("\n--- CPU stages, full course corpus ---")
    with Stage("load corpus (pypdf text layer)", report):
        units = corpus_module.load_course_files()
    with Stage("split into passages", report):
        passages = build_passages(units)
    with Stage("build BM25 index", report):
        index = BM25Index(passages)

    from src.questions import load_questions

    items = load_questions().get("items", [])
    queries = [{"query_id": i["id"], "text": i["question"]} for i in items]
    with Stage("retrieve top-5, every question", report, items=len(queries)):
        run = retrieve_run(index, queries, k=config.TOP_K, path=None)
    with Stage("B1 classical answer", report, items=len(run)):
        run_b1(run, idf=index.idf)

    report["corpus"] = {
        "units": len(units),
        "passages": len(passages),
        "questions": len(queries),
    }

    # The only "training" in the pipeline: the threshold calibration pass of
    # scripts/run_protocol.py, measured on whatever outputs are present.
    try:
        from src.protocol import load_items
    except Exception:
        return run
    try:
        protocol_items = load_items("bm25", backend="local", corpus="course_files")
    except SystemExit:
        print("  (skipping the calibration pass: the B1/B2 runs are not on disk yet)")
        return run
    import numpy as np

    from src.protocol import (
        CALIBRATION_REPEATS,
        SPLIT_SEED,
        g1_scores,
        stratified_split,
        tau_for_coverage,
    )

    rng = np.random.default_rng(SPLIT_SEED)
    pool = list(range(len(protocol_items)))
    with Stage(
        f"calibrate tau, {CALIBRATION_REPEATS} redraws", report, items=CALIBRATION_REPEATS
    ):
        for _ in range(CALIBRATION_REPEATS):
            drawn, rest = stratified_split(protocol_items, pool, 40, rng)
            tau_for_coverage(g1_scores(protocol_items, drawn, drawn), 0.9)
    return run


def gpu_stages(args, report, run):
    """Reader, generator, self-judge and support judge, each loaded in turn."""
    import torch

    if not torch.cuda.is_available():
        print("\n--- GPU stages skipped: torch reports no CUDA/ROCm device ---")
        return
    subset = run[: args.items]
    print(f"\n--- GPU stages, first {len(subset)} questions of the real run ---")

    from src.reader import Reader, run_g2

    with Stage("load G2 reader (DeBERTa-v3 SQuAD2)", report, cuda=True):
        reader = Reader(device="cuda")
    with Stage("G2 score a question", report, cuda=True, items=len(subset)):
        run_g2(subset, reader)
    del reader
    torch.cuda.empty_cache()

    from src.baselines import Generator, build_prompt

    with Stage(
        f"load B2 generator ({'4-bit' if not args.no_4bit else 'bf16'})", report, cuda=True
    ):
        generator = Generator(load_4bit=not args.no_4bit, device="cuda")

    prompts = [build_prompt(item["question"], item["hits"]) for item in subset]
    answers, new_tokens = [], []
    with Stage("B2 generate an answer", report, cuda=True, items=len(subset)):
        for prompt in prompts:
            answer = generator.generate(prompt, seed=0)
            answers.append(answer)
            new_tokens.append(len(generator.tokenizer.encode(answer)))
    report["B2 generate an answer"]["mean_new_tokens"] = round(
        sum(new_tokens) / max(1, len(new_tokens)), 1
    )
    report["B2 generate an answer"]["tokens_per_second"] = round(
        sum(new_tokens) / report["B2 generate an answer"]["seconds"], 1
    )

    from src.judge import Judge

    judge = Judge(generator)
    with Stage("G3 self-judge, one forward pass", report, cuda=True, items=len(subset)):
        for item in subset:
            judge.score(item["question"], item["hits"])

    from src.support_judge import SupportJudge

    support = SupportJudge(generator)
    with Stage("support judge, one forward pass", report, cuda=True, items=len(subset)):
        for item, answer in zip(subset, answers):
            support.score(item["question"], answer, item["hits"])

    report["generator"] = generator.describe()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="also measure the model stages")
    parser.add_argument("--items", type=int, default=20, help="questions per GPU stage")
    parser.add_argument("--no-4bit", action="store_true", help="load the generator unquantised")
    parser.add_argument("--out", default=None, help="where to write the JSON report")
    args = parser.parse_args(argv)

    report = {}
    facts = hardware()
    print("=" * 72)
    print("measured runtime and memory (rubric 2.7)")
    print("=" * 72)
    for key, value in facts.items():
        print(f"  {key:<20} {value}")

    run = cpu_stages(args, report)
    if args.gpu:
        gpu_stages(args, report, run)

    out_path = Path(args.out) if args.out else config.OUTPUT_DIR / "runtime_memory.json"
    out_path.write_text(
        json.dumps({"hardware": facts, "stages": report}, indent=2), encoding="utf-8"
    )
    print(f"\nwrote {out_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
