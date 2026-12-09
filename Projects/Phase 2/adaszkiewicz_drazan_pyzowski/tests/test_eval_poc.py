from decimal import Decimal
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from scripts import eval_poc
from src.config import LoopConfig
from src.utils.flops import estimate_qwen_flops
from src.utils import math500
from src.utils.math500 import grade_answer, parse_reference
from src.utils.metrics_tracker import LoopMetricsTracker, StepStats


@pytest.mark.parametrize(
    ("completion", "expected", "format_compliant"),
    [
        ("First add 900 and 300.\nFinal answer: +1,200.00\n", Decimal("1200"), True),
        ("Final answer: -.5", Decimal("-0.5"), True),
        ("Final answer: 12 hours.", Decimal("12"), False),
        ("Final answer: 12 apples", Decimal("12"), False),
        ("Final answer: $1,200.00", Decimal("1200"), False),
        ("Final answer: 12.", Decimal("12"), True),
        ("Final answer: 12.5.", Decimal("12.5"), True),
        ("Final answer: 12..", None, False),
        ("The two trips take 6 hours each.\n12 hours.", Decimal("12"), False),
        ("**Final answer: 12 miles per hour.**", Decimal("12"), False),
        ("Final answer: 1,20", None, False),
        ("Final answer: 12 or 14 hours", None, False),
        ("Final answer: 12–14 hours", None, False),
        ("Final answer: 6 + 6 = 12", None, False),
        ("Final answer: 12 is unlikely.", None, False),
        ("I calculated 42.", None, False),
        ("Final answer: 42\nActually, let me check.", None, False),
        ("", None, False),
    ],
)
def test_extract_answer(completion, expected, format_compliant):
    assert eval_poc.extract_answer(completion) == (expected, format_compliant)


def test_smoke_evaluates_same_questions_and_saves_scored_rows(monkeypatch, tmp_path):
    dataset = [{"question": str(i), "answer": "Solution.\n#### 1"} for i in range(50)]
    examples = eval_poc.select_examples(dataset, smoke=True)
    assert examples == eval_poc.select_examples(dataset, smoke=False)[:3]
    index_by_question = {row["question"]: index for index, row in enumerate(examples)}

    tracker = LoopMetricsTracker(total_layers=28)
    model = SimpleNamespace(
        loops=1,
        generation_config=SimpleNamespace(eos_token_id=1),
        config=SimpleNamespace(
            hidden_size=4, intermediate_size=8, head_dim=2, num_attention_heads=2,
            num_key_value_heads=1, vocab_size=10, num_hidden_layers=28,
        ),
    )
    completions = {0: "Final answer: 0", 1: "Final answer: 1 hour.", 2: "Final answer: 1 or 2 hours"}
    tokenizer = SimpleNamespace(decode=lambda tokens, **_: completions[tokens[0]])
    bundle = SimpleNamespace(model=model, tokenizer=tokenizer, tracker=tracker)

    def set_loops(bundle, *, num_loops):
        bundle.model.loops = num_loops
        return LoopConfig(num_loops=num_loops, preset_block="middle")

    def encode(_bundle, prompt):
        question = prompt.splitlines()[0]
        position = index_by_question[question]
        return {"input_ids": torch.tensor([[0, position] + [0] * position ** 2])}

    def generate(bundle, inputs, generation):
        assert generation["max_new_tokens"] == 512
        loops = bundle.model.loops
        position = inputs["input_ids"][0, 1].item()
        if not loops:
            return torch.tensor([position])
        tracker.record_loop_execution(
            loops, loops, [0.1, 0.2] if loops == 2 else [], False, 24 + 4 * loops, "naive", "[15, 18]"
        )
        output = (1, 0, 1)[position] if loops == 2 else position
        return torch.tensor([output])

    monkeypatch.setattr(eval_poc, "unwrap_qwen_loop", lambda model: setattr(model, "loops", 0))
    monkeypatch.setattr(eval_poc, "reconfigure_loop", set_loops)
    monkeypatch.setattr(eval_poc, "encode", encode)
    monkeypatch.setattr(eval_poc, "generate", generate)

    def unexpected_cuda_check():
        pytest.fail("CPU evaluation queried CUDA availability")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_cuda_check)
    predictions, summary = eval_poc.evaluate(bundle, examples, smoke=True)
    path = tmp_path / "report.json"
    eval_poc.save_report(path, {"predictions": predictions, "summary": summary})
    report = json.loads(path.read_text())
    ids = [row["id"] for row in examples]
    assert [row["id"] for row in report["predictions"]] == ids * 2
    assert [row["correct"] for row in report["predictions"]] == [False, True, False, True, False, True]
    assert [row["format_compliant"] for row in report["predictions"]] == [True, False, False, False, True, False]
    assert [row["format_deviations"] for row in report["summary"]["conditions"]] == [2, 2]
    assert [row["unparseable"] for row in report["summary"]["conditions"]] == [1, 0]
    assert [row["truncated_generations"] for row in report["summary"]["conditions"]] == [0, 0]
    assert [row["correct"] for row in report["summary"]["conditions"]] == [1, 2]
    assert [row["prefill_depth"] for row in report["summary"]["conditions"]] == [28, 32]
    for row in report["predictions"]:
        assert row["estimated_flops"] == row["estimated_prefill_flops"]
        assert row["estimated_decode_flops"] == 0
    for condition in report["summary"]["conditions"]:
        flops = [row["estimated_flops"] for row in report["predictions"] if row["K"] == condition["K"]]
        assert condition["total_estimated_flops"] == sum(flops)
        assert condition["mean_estimated_flops"] == sum(flops) / len(flops)
    assert report["predictions"][3]["estimated_flops"] > report["predictions"][0]["estimated_flops"]
    assert all(row["peak_vram_mib"] is None for row in report["predictions"])
    assert report["summary"]["wrong_to_right"] == 2
    assert report["summary"]["right_to_wrong"] == 1


@pytest.mark.parametrize(
    ("source_labels", "answer_key", "expected"),
    [
        (["D", "B", "A"], "A", "C"),
        (["1", "2", "3", "4", "5"], "5", "E"),
    ],
)
def test_arc_preserves_order_and_remaps_source_labels(source_labels, answer_key, expected):
    texts = [f"Option {label}" for label in source_labels]
    example = eval_poc.arc_example({
        "id": "original-id", "question": "Which option?",
        "choices": {"label": source_labels, "text": texts}, "answerKey": answer_key,
    })
    assert example["id"] == "original-id"
    assert example["reference"] == expected
    assert [choice["text"] for choice in example["choices"]] == texts
    assert [choice["label"] for choice in example["choices"]] == list("ABCDE"[:len(texts)])


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        ("Because plants need it.\nFinal answer: b.", ("B", True)),
        ("Final answer: B", ("B", True)),
        ("(B)", ("B", False)),
        ("Final answer: (B).", ("B", False)),
        ("Final answer: <B>", ("B", False)),
        ("Final answer: <B> Carbon dioxide.", ("B", False)),
        ("Final answer: Carbon dioxide.", ("B", False)),
        ("**Final answer: B**", ("B", False)),
        ("Final answer: B) Carbon dioxide", ("B", False)),
        ("Final answer: B) Oxygen", (None, False)),
        ("Final answer: B.\nBecause plants need it.", ("B", False)),
        ("Final answer: B.\nExplanation.\nFinal answer: B", ("B", True)),
        ("Final answer: B.\nExplanation.\nFinal answer: C", (None, False)),
        ("Final answer: B.\nExplanation.\n(C)", (None, False)),
        ("Final answer: B or C", (None, False)),
        ("Final answer: D", (None, False)),
        ("Final answer: Hydrogen", (None, False)),
        ("Carbon dioxide is probably the answer.", (None, False)),
        ("", (None, False)),
    ],
)
def test_extract_arc_answer(completion, expected):
    choices = [
        {"label": "A", "text": "Oxygen"},
        {"label": "B", "text": "Carbon dioxide"},
        {"label": "C", "text": "Nitrogen"},
    ]
    assert eval_poc.extract_arc_answer(completion, choices) == expected


def test_arc_rejects_non_unique_choice_text():
    choices = [{"label": label, "text": "Oxygen"} for label in ("A", "B")]
    assert eval_poc.extract_arc_answer("Final answer: Oxygen", choices) == (None, False)


@pytest.mark.parametrize("benchmark", [eval_poc.ARC_CHALLENGE, eval_poc.MATH500])
@pytest.mark.parametrize(
    ("size_flags", "mode", "sample_size", "suffix"),
    [
        ([], "evaluation", 30, ""),
        (["--smoke"], "smoke", 3, "_smoke"),
        (["--full"], "full", None, "_full"),
    ],
)
def test_cli_runs_paired_questions_in_each_mode(monkeypatch, tmp_path, benchmark, size_flags, mode, sample_size, suffix):
    if benchmark == eval_poc.ARC_CHALLENGE:
        dataset = [
            {
                "id": f"arc-{index}", "question": f"Question {index}?",
                "choices": {"label": ["3", "1", "2"], "text": ["Oxygen", "Carbon dioxide", "Nitrogen"]},
                "answerKey": "1",
            }
            for index in range(1172)
        ]
        dataset_args = ("allenai/ai2_arc", "ARC-Challenge")
        id_field, stem, token_cap = "id", "arc_challenge_poc", 128
        outputs = {1: "Final answer: B.", 2: "Final answer: Carbon dioxide"}
    else:
        dataset = [
            {"unique_id": f"math-{index}", "problem": f"Problem {index}?", "answer": r"\frac{1}{2}"}
            for index in range(500)
        ]
        dataset_args = ("HuggingFaceH4/MATH-500", "default")
        id_field, stem, token_cap = "unique_id", "math500_poc", 1024
        outputs = {1: "Final answer: 0.5.", 2: "$1/2$"}
    sample_size = sample_size or len(dataset)
    sampled = eval_poc.select_examples(dataset, False, benchmark=benchmark)
    assert len({item["id"] for item in sampled}) == 30
    expected_ids = (
        [row[id_field] for row in dataset] if mode == "full" else [row["id"] for row in sampled[:sample_size]]
    )
    tracker = LoopMetricsTracker(total_layers=28)
    model = SimpleNamespace(
        loops=1,
        generation_config=SimpleNamespace(eos_token_id=[7, 8]),
        config=SimpleNamespace(
            hidden_size=4, intermediate_size=8, head_dim=2, num_attention_heads=2,
            num_key_value_heads=1, vocab_size=10, num_hidden_layers=28,
        ),
    )
    visits = {loops: [] for loops in (0, 1, 2)}

    def load_dataset(repo, config, *, split, revision):
        assert (repo, config) == dataset_args
        assert (split, revision) == ("test", "dataset-sha")
        return dataset

    def encode(_bundle, prompt):
        visits[model.loops].append(prompt)
        return {"input_ids": torch.tensor([[0, 1]])}

    def generate(_bundle, inputs, generation):
        assert generation["max_new_tokens"] == token_cap and generation["do_sample"] is False
        assert generation["eos_token_id"] == [7, 8]
        loops = model.loops
        tracker.record_loop_execution(
            loops, loops, [0.1, 0.2] if loops == 2 else [], False, 24 + 4 * loops, "naive", "[15, 18]"
        )
        if loops == 2:
            return torch.full((token_cap,), 2)
        return torch.tensor([1] * (token_cap - 1) + [8])

    def set_loops(bundle, *, num_loops):
        model.loops = num_loops
        return LoopConfig(num_loops=num_loops, preset_block="middle")

    bundle = SimpleNamespace(
        model=model, tracker=tracker, tokenizer=SimpleNamespace(decode=lambda tokens, **_: outputs[tokens[0]])
    )
    repo_api = SimpleNamespace(
        model_info=lambda *_args, **_kwargs: SimpleNamespace(sha="model-sha"),
        dataset_info=lambda *_args, **_kwargs: SimpleNamespace(sha="dataset-sha"),
    )
    monkeypatch.setattr(sys, "argv", ["eval_poc.py", "--benchmark", benchmark, "--device", "cpu", *size_flags])
    monkeypatch.setattr(eval_poc, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(eval_poc, "HfApi", lambda: repo_api)
    monkeypatch.setattr(eval_poc, "load_dataset", load_dataset)
    monkeypatch.setattr(eval_poc, "load_looped_model", lambda config: bundle)
    monkeypatch.setattr(eval_poc, "unwrap_qwen_loop", lambda model: setattr(model, "loops", 0))
    monkeypatch.setattr(eval_poc, "reconfigure_loop", set_loops)
    monkeypatch.setattr(eval_poc, "encode", encode)
    monkeypatch.setattr(eval_poc, "generate", generate)

    eval_poc.main()
    report = json.loads((tmp_path / "results" / f"{stem}{suffix}.json").read_text())
    assert report["benchmark"] == benchmark and report["run"] == mode
    assert report["generation"]["max_new_tokens"] == token_cap
    assert report["generation"]["eos_token_id"] == [7, 8]
    assert [row["id"] for row in report["examples"]] == expected_ids
    assert [row["id"] for row in report["predictions"]] == expected_ids * 2
    assert [row["format_deviations"] for row in report["summary"]["conditions"]] == [0, sample_size]
    assert [row["truncated_generations"] for row in report["summary"]["conditions"]] == [0, sample_size]
    assert [row["truncated"] for row in report["predictions"]] == [False] * sample_size + [True] * sample_size
    assert all(row["correct"] for row in report["predictions"])
    assert visits[1][1:] == visits[2][1:] and len(visits[1][1:]) == sample_size
    assert not visits[0] or visits[0] == visits[1][1:]
    if benchmark == eval_poc.ARC_CHALLENGE:
        assert "A. Oxygen\nB. Carbon dioxide\nC. Nitrogen" in visits[1][1]
    else:
        assert "math-verify" in report["package_versions"]
        assert "Final answer:" in visits[1][1]


@pytest.mark.parametrize(
    ("tokens", "eos_ids", "truncated"),
    [
        ([8], [7, 8], False),
        ([1, 7], [7, 8], False),
        ([1, 8], [7, 8], False),
        ([1, 2], [7, 8], True),
        ([1, 2], None, True),
        ([], [7, 8], False),
    ],
)
def test_token_cap_truncation(tokens, eos_ids, truncated):
    assert eval_poc.was_truncated(tokens, max_new_tokens=2, eos_token_ids=eos_ids) is truncated


@pytest.mark.parametrize(
    ("completion", "reference", "expected"),
    [
        ("Final answer: 0.5.", r"\frac{1}{2}", ("0.5", True, True)),
        ("Final answer:\n0.5", r"\frac{1}{2}", ("0.5", True, False)),
        (r"Final answer: x^2 + 2x + 1", "(x + 1)^2", ("x^2 + 2x + 1", True, True)),
        (r"Final answer: \{2, 1\}", r"\{1, 2\}", (r"\{2, 1\}", True, True)),
        (r"Thus $\boxed{\frac{1}{2}}$.", "0.5", (r"\frac{1}{2}", True, False)),
        (r"\boxed{1}" + "\n" + r"\boxed{2}", "2", (None, False, False)),
        ("Final answer: " + r"\boxed{" + "\n" + r"\frac{1}{2}" + "\n}", "0.5", (r"\frac{1}{2}", True, True)),
        ("Work.\n$1/2$", "0.5", ("1/2", True, False)),
        ("Final answer: (C)", r"\text{(C)}", ("(C)", True, True)),
        ("Final answer: Evelyn.", r"\text{Evelyn}", ("Evelyn", True, True)),
        ("Final answer: Navin", r"\text{Evelyn}", ("Navin", False, True)),
        ("Final answer: 7/8", "0.5", ("7/8", False, True)),
        (r"Final answer: 15\mbox{ cm}^2", r"15\mbox{ cm}^2", (r"15\mbox{ cm}^2", True, True)),
        ("Work uses 12 and 42.", "42", (None, False, False)),
        ("Final answer: 1/2 or 3/4", "3/4", (None, False, False)),
        (r"Final answer: $\boxed{\frac{1}{2}$", "0.5", (None, False, False)),
        ("Final answer: 0.5\nFinal answer: 1/2", "0.5", ("1/2", True, True)),
        ("Final answer: 0.5\nFinal answer: 1/4", "0.5", (None, False, False)),
        ("Final answer: 0.5\n$1/4$", "0.5", (None, False, False)),
    ],
)
def test_grade_math500_answer(completion, reference, expected):
    assert grade_answer(completion, parse_reference(reference, "test-question")) == expected


def test_math500_unsupported_reference_includes_question_id():
    with pytest.raises(ValueError, match="unsupported-question"):
        parse_reference("", "unsupported-question")


def test_math500_grades_without_the_platform_timeout(monkeypatch):
    monkeypatch.setattr(math500, "_TIMEOUT_SECONDS", None)
    assert grade_answer("Final answer: 0.5", parse_reference("1/2", "test-question")) == ("0.5", True, True)


@pytest.mark.parametrize("flags", [["--full"], ["--benchmark", "arc-challenge", "--full", "--smoke"]])
def test_invalid_full_run_flags(monkeypatch, capsys, flags):
    monkeypatch.setattr(sys, "argv", ["eval_poc.py", *flags])
    with pytest.raises(SystemExit) as exc_info:
        eval_poc.main()
    assert exc_info.value.code == 2
    assert "--full" in capsys.readouterr().err


def test_prefill_check_rejects_stale_telemetry():
    stats = StepStats(actual_loops=2, effective_depth=40)
    with pytest.raises(RuntimeError, match="GSM8K row 12, K=2"):
        eval_poc.check_prefill(stats, loops=2, expected_depth=40, example_id=12)


def test_estimated_flops_count_extra_layers_only_in_prefill():
    config = SimpleNamespace(
        hidden_size=4, intermediate_size=8, head_dim=2, num_attention_heads=2,
        num_key_value_heads=1, vocab_size=10, num_hidden_layers=3,
    )
    # Two prompt positions attend to 1 and 2 keys. The next two forwards
    # attend to 3 and 4 keys, and the LM head runs three times in total.
    assert estimate_qwen_flops(config, input_tokens=2, output_tokens=3, prefill_depth=3) == (1952, 2224)
    assert estimate_qwen_flops(config, input_tokens=2, output_tokens=3, prefill_depth=4) == (2576, 2224)
