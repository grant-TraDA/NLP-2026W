"""Generate plots and a short interpretation from a completed PoC evaluation report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CONDITIONS = (1, 2)
COLORS = ("#2155A3", "#C44700")
MARKERS = ("o", "D")
BENCHMARK_NAMES = {"gsm8k": "GSM8K", "arc-challenge": "ARC-Challenge", "math500": "MATH-500"}
ANSWER_TYPES = {"gsm8k": "number", "arc-challenge": "choice", "math500": "answer"}


def paired_rows(report: dict) -> tuple[list[dict], list[dict]]:
    """Align both conditions by question ID."""
    if report.get("status") != "complete":
        raise ValueError("Expected a completed evaluation report.")
    groups: dict[int, dict[int | str, dict]] = {loops: {} for loops in CONDITIONS}
    for row in report["predictions"]:
        group = groups[row["K"]]
        if row["id"] in group:
            raise ValueError(f"Duplicate prediction for question {row['id']}, K={row['K']}.")
        group[row["id"]] = row
    baseline, looped = groups[1], groups[2]
    if not baseline or baseline.keys() != looped.keys():
        raise ValueError("Expected matching question IDs for K=1 and K=2.")
    return list(baseline.values()), [looped[index] for index in baseline]


def write_plots(
    directory: Path, title: str, conditions: list[dict], pairs: tuple[list[dict], list[dict]], summary: dict,
    *, wrong_answer_label: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    def chart(heading):
        fig, ax = plt.subplots(figsize=(6.4, 4.5), layout="constrained")
        fig.suptitle(heading, fontsize=15, fontweight="bold")
        ax.set_title(title, fontsize=10, color="#4A5564", pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        return ax

    def save(ax, name):
        ax.figure.savefig(directory / name, dpi=180, facecolor="white")
        plt.close(ax.figure)

    directory.mkdir(parents=True, exist_ok=True)
    n = len(pairs[0])
    labels = ["K=1", "K=2"]

    accuracy = chart("Answer scores")
    correct = [row["correct"] for row in conditions]
    deviations = [row["format_deviations"] for row in conditions]
    unparseable = [row["unparseable"] for row in conditions]
    incorrect = [n - good - missing for good, missing in zip(correct, unparseable)]
    accuracy.bar(labels, correct, width=0.52, color=COLORS[0], label="Correct")
    accuracy.bar(labels, incorrect, width=0.52, bottom=correct, color="#AEB8C6", label=wrong_answer_label)
    accuracy.bar(
        labels, unparseable, width=0.52, bottom=[n - missing for missing in unparseable],
        color=COLORS[1], label="Extraction failed",
    )
    for x, (count, deviation) in enumerate(zip(correct, deviations)):
        accuracy.text(x, n * 1.025, f"{count}/{n} correct\n{deviation}/{n} format deviations", ha="center", fontsize=9)
    accuracy.set(ylabel="Questions", ylim=(0, n * 1.35))
    accuracy.yaxis.set_major_locator(MaxNLocator(integer=True))
    accuracy.legend(loc="upper center", ncols=3, frameon=False, fontsize=7.8)
    save(accuracy, "answer_scores.png")

    latency = chart("Generation latency by question")
    for baseline, looped in zip(*pairs):
        latency.plot(labels, [baseline["latency_sec"], looped["latency_sec"]], color="#8998AA", alpha=0.5, linewidth=1)
    for label, color, marker, row in zip(labels, COLORS, MARKERS, conditions):
        latency.scatter(label, row["median_latency_sec"], s=75, color=color, marker=marker, edgecolor="white", zorder=3)
    latency.set(ylabel="Seconds", xlim=(-0.3, 1.3))
    latency.grid(axis="y", alpha=0.25)
    latency.text(0.02, 0.98, "Colored markers show medians", transform=latency.transAxes, va="top", fontsize=8)
    save(latency, "generation_latency.png")

    flips = chart("Paired changes in correctness")
    changes = [summary["wrong_to_right"], summary["right_to_wrong"]]
    changes.append(n - sum(changes))
    bars = flips.barh(["Wrong → right", "Right → wrong", "Same correctness"], changes,
                      color=[*COLORS, "#AEB8C6"])
    flips.bar_label(bars, padding=4)
    flips.invert_yaxis()
    flips.set(xlabel="Questions", xlim=(0, n * 1.15))
    flips.xaxis.set_major_locator(MaxNLocator(integer=True))
    save(flips, "paired_correctness.png")

    tokens = chart("Output length and latency")
    for label, color, marker, rows in zip(labels, COLORS, MARKERS, pairs):
        tokens.scatter(
            [row["output_tokens"] for row in rows], [row["latency_sec"] for row in rows],
            color=color, marker=marker, label=label, s=64, alpha=0.9, edgecolor="white", linewidth=0.7,
        )
    tokens.set(xlabel="Generated tokens", ylabel="Seconds")
    tokens.grid(alpha=0.25)
    tokens.legend(frameon=False)

    save(tokens, "output_length_latency.png")


def comparison_row(name, baseline, looped, *, decimals=0, unit="", delta_unit=None) -> str:
    def value(number):
        return "—" if number is None else f"{number:,.{decimals}f}{unit}"

    absolute = relative = "—"
    if baseline is not None and looped is not None:
        suffix = unit if delta_unit is None else delta_unit
        absolute = f"{looped - baseline:+,.{decimals}f}{suffix}"
        relative = f"{(looped - baseline) / baseline:+.1%}" if baseline else "Undefined"
    return f"| {name} | {value(baseline)} | {value(looped)} | {absolute} | {relative} |"


def interpretation(report: dict, conditions: list[dict], title: str) -> str:
    baseline, looped = conditions
    summary = report["summary"]
    n = baseline["questions"]
    lines = [
        f"# {title}",
        "",
        "| Metric | K=1 | K=2 | Absolute change | Relative change |",
        "|---|---:|---:|---:|---:|",
        comparison_row("Correct answers", baseline["correct"], looped["correct"]),
        comparison_row("Accuracy", baseline["accuracy"] * 100, looped["accuracy"] * 100,
                       decimals=1, unit="%", delta_unit=" pp"),
        comparison_row("Format deviations", baseline["format_deviations"], looped["format_deviations"]),
        comparison_row("Extraction failures", baseline["unparseable"], looped["unparseable"]),
        comparison_row("Truncated generations", baseline.get("truncated_generations"), looped.get("truncated_generations")),
        comparison_row("Median generation latency", baseline["median_latency_sec"], looped["median_latency_sec"],
                       decimals=3, unit=" s"),
        comparison_row("Mean estimated TFLOPs per question",
                       baseline["mean_estimated_flops"] / 1e12, looped["mean_estimated_flops"] / 1e12,
                       decimals=3, unit=" TFLOPs"),
        comparison_row("Mean output tokens", baseline["mean_output_tokens"], looped["mean_output_tokens"], decimals=1),
        comparison_row("Prefill depth", baseline["prefill_depth"], looped["prefill_depth"]),
        comparison_row("Peak GPU memory", baseline["peak_vram_mib"], looped["peak_vram_mib"], unit=" MiB"),
        "",
        "Relative changes use K=1 as the baseline and are undefined when that baseline is zero. "
        "Accuracy differences in pp are percentage points.",
        "",
    ]
    improved = summary["wrong_to_right"]
    regressed = summary["right_to_wrong"]
    lines.extend([
        f"- **Paired outcomes.** {improved}/{n} ({improved / n:.1%}) went from wrong to right and "
        f"{regressed}/{n} ({regressed / n:.1%}) went from right to wrong.",
        "- **Cost.** FLOPs estimate matrix operations in prefill and decoding. "
        "Generation latency includes both phases and can vary with output length.",
    ])
    answer_type = ANSWER_TYPES[report.get("benchmark", "gsm8k")]
    lines.append(f"- **Scoring.** A format deviation can still earn credit when the extracted {answer_type} "
                 "matches the reference. Extraction failures count as incorrect and are included in the format deviation count.")
    if report["run"] == "smoke":
        lines.append("- **Scope.** This smoke run checks the pipeline. Its accuracy is descriptive for these questions.")
    elif report["run"] == "full":
        lines.append("- **Scope.** This run covers the full test split.")
    else:
        lines.append("- **Scope.** These differences describe the sampled questions in this pilot run.")

    model = report["model"]
    dataset = report["dataset"]
    sampling = "dataset order" if dataset["seed"] is None else f"sample seed `{dataset['seed']}`"
    generation = ", ".join(f"`{key}={value}`" for key, value in report["generation"].items())
    loops = ", ".join(str(k) for k in report["loop_counts"])
    quantization = "4-bit" if model["load_in_4bit"] else "unquantized"
    halt_eps = model["halt_eps"] if model["halt_eps"] is not None else "disabled"
    lines.extend([
        "",
        "## Run configuration",
        "",
        f"- **Model.** `{model['model_name_or_path']}` at `{model['model_revision']}`.",
        f"- **Dataset.** `{dataset['id']}` at `{dataset['revision']}`, "
        f"`{dataset['config']}/{dataset['split']}`, {sampling}.",
        f"- **Device.** {report['device']} (`{model['device_map']}`), {model['torch_dtype']}, {quantization}.",
        f"- **Looping.** K={loops}, mode `{model['mode']}`, layers "
        f"{model['layer_start']}–{model['layer_end']} (inclusive), "
        f"`prefill_only={model['prefill_only']}`, early halting {halt_eps}.",
        f"- **Generation.** {generation}, `enable_thinking={report['enable_thinking']}`.",
        *(
            [f"- **Grader.** Math-Verify `{report['package_versions']['math-verify']}`."]
            if report.get("benchmark") == "math500" else []
        ),
        "",
        "Prompt template",
        "",
        "```text",
        report["prompt_template"],
        "```",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Completed report from scripts/eval_poc.py.")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the report's directory.")
    args = parser.parse_args()

    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        pairs = paired_rows(report)
        summary = report["summary"]
        by_k = {row["K"]: row for row in summary["conditions"]}
        conditions = [by_k[loops] for loops in CONDITIONS]
        benchmark = report.get("benchmark", "gsm8k")
        benchmark_name = BENCHMARK_NAMES[benchmark]
        title = f"{report['model']['model_name_or_path']} on {benchmark_name} ({report['run']}, n={len(pairs[0])})"
        notes = interpretation(report, conditions, title)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"Could not read PoC report: {error}")

    output_dir = args.output_dir or args.report.parent
    plot_dir = output_dir / f"{args.report.stem}_plots"
    text_path = output_dir / f"{args.report.stem}_interpretation.md"
    try:
        write_plots(
            plot_dir, title, conditions, pairs, summary,
            wrong_answer_label=f"Wrong {ANSWER_TYPES[benchmark]}",
        )
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        parser.error("Install the plotting dependency with python -m pip install matplotlib.")
    text_path.write_text(notes, encoding="utf-8")
    print(notes, end="")
    print(f"\nSaved four plots in {plot_dir} and the summary at {text_path}")


if __name__ == "__main__":
    main()
