"""Export Phase II metrics without course text, answers, or annotation quotes."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DEST = OUTPUTS / "phase2"
RETRIEVERS = ("bm25", "colpali", "nemotron")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(name, value):
    (DEST / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def rows(name, fields, expected_ids):
    source = OUTPUTS / name
    data = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    ids = [row["query_id"] for row in data]
    if len(ids) != 120 or len(set(ids)) != 120 or set(ids) != expected_ids:
        raise ValueError(f"{name}: expected the final 120 unique question IDs")
    # Explicit field allowlists: new free-text fields never enter the export.
    selected = [{key: row[key] for key in fields if key in row} for row in data]
    (DEST / name).write_text(
        "".join(json.dumps(row) + "\n" for row in selected), encoding="utf-8", newline="\n"
    )


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    questions = read(ROOT / "data/questions/questions.json")["items"]
    ids = {row["id"] for row in questions}
    if len(questions) != 120 or len(ids) != 120:
        raise ValueError("Export requires the final 120-item benchmark")
    write("benchmark.json", [
        {key: row[key] for key in ("id", "answerability", "split")}
        for row in questions
    ])
    score_fields = ("query_id", "arm", "score", "p_full", "p_partial", "p_no")
    rows("scores_G0_course_files.jsonl", score_fields, ids)
    for retriever in RETRIEVERS:
        for prefix in ("primary", "protocol"):
            name = f"{prefix}_course_files_{retriever}.json"
            report = read(OUTPUTS / name)
            split = report["split"]
            if split.get("validation", split.get("calibration")) != 40 or split["test"] != 80:
                raise ValueError(f"{name}: expected a 40/80 split")
            write(name, report)
        rows(f"answers_B1_course_files_{retriever}.jsonl",
             ("query_id", "arm", "abstained", "sentence_score", "score_stats"), ids)
        rows(f"scores_G2_course_files_{retriever}.jsonl",
             ("query_id", "arm", "score", "best_rank"), ids)
        rows(f"scores_G3_course_files_{retriever}_local.jsonl", score_fields, ids)
        rows(f"scores_Bconf_course_files_{retriever}_local_seed0.jsonl",
             ("query_id", "arm", "answered", "score", "confidence", "no_citation"), ids)
        for seed in range(3):
            rows(f"answers_B2_course_files_{retriever}_local_seed{seed}.jsonl",
                 ("query_id", "arm", "seed", "abstained", "latency_s", "score_stats", "generator"), ids)
            rows(f"support_course_files_{retriever}_local_seed{seed}.jsonl",
                 ("query_id", "answered", "label", "unsupported", "score", "p_supported",
                  "p_partial", "p_no", "no_citation", "refusal_like", "n_evidence", "evidence_ranks"), ids)
    for name in ("general_qpp_transfer.json", "eda_course_files.json", "runtime_memory.json"):
        write(name, read(OUTPUTS / name))
    write("status.json", {
        "date": "2026-12-01",
        "automated_runs_complete": True,
        "generator": "Qwen/Qwen2.5-3B-Instruct, local bf16, not 4-bit",
        "support_judge_human_validation": "deferred; support labels are automated",
        "dataset_validation": {
            "errors": 1, "warnings": 118,
            "issue": "WK040 evidence quote fails validation on lecture04.pdf page 62; annotation unchanged",
        },
        "split_caveat": "EDA flags WK014/WK022 as a near-duplicate pair across validation/test",
        "export": "Answer text, extracted reader answers, questions, annotation quotes, retrieved passages and raw model replies are excluded",
        "benchmark": "benchmark.json records the final IDs, labels and splits; the full finalized annotated dataset remains local",
        "reproduction": "Published answer files contain metadata only and are not inputs to the raw-answer pipeline",
    })
    write("manifest.json", {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(DEST.iterdir()) if path.is_file() and path.name != "manifest.json"
    })
    print(f"Exported Phase II metrics to {DEST}")


if __name__ == "__main__":
    main()
