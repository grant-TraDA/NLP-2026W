"""CPU-only readers for the sanitized Phase II release."""
import hashlib
import json
from collections import Counter


def apply_split(items, benchmark):
    expected = {r["id"]: r for r in benchmark}
    ids = [r["id"] for r in items]
    if len(expected) != len(benchmark) or len(set(ids)) != len(ids) or set(ids) != set(expected):
        raise ValueError("benchmark/question IDs differ or are duplicated")
    if Counter(r["split"] for r in benchmark) != {"validation": 40, "test": 80}:
        raise ValueError("expected the published 40/80 split")
    for row in items:
        release = expected[row["id"]]
        if row["answerability"] != release["answerability"]:
            raise ValueError("benchmark label differs: " + row["id"])
        if row.get("split") and row["split"] != release["split"]:
            raise ValueError("explicit split conflicts with release: " + row["id"])
    for row in items:
        row["split"] = expected[row["id"]]["split"]


def verify_release(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest.items():
        path = (root / name).resolve()
        if path.parent != root.resolve():
            raise ValueError("invalid manifest path")
        # Git text files may be checked out with CRLF on Windows.
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("release checksum mismatch: " + name)


def load_published(root, retriever, seed=0):
    verify_release(root)
    benchmark = json.loads((root / "benchmark.json").read_text(encoding="utf-8"))
    apply_split(benchmark, benchmark)
    ids = [r["id"] for r in benchmark]
    def rows(name, optional=False):
        path = root / name
        if optional and not path.exists():
            return [{} for _ in ids]
        data = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if [r["query_id"] for r in data] != ids:
            raise ValueError("release row alignment mismatch: " + name)
        return data
    b1 = rows(f"answers_B1_course_files_{retriever}.jsonl")
    b2 = rows(f"answers_B2_course_files_{retriever}_local_seed{seed}.jsonl")
    gates = {
        "g0": rows("scores_G0_course_files.jsonl"),
        "g2": rows(f"scores_G2_course_files_{retriever}.jsonl"),
        "g3": rows(f"scores_G3_course_files_{retriever}_local.jsonl"),
        "bconf": rows(f"scores_Bconf_course_files_{retriever}_local_seed{seed}.jsonl", optional=True),
    }
    return [dict(query_id=q["id"], klass=q["answerability"], split=q["split"],
                 stats=b1[i]["score_stats"], b1_abstained=b1[i]["abstained"],
                 b2_abstained=b2[i]["abstained"],
                 **{k + "_score": v[i].get("score") for k, v in gates.items()})
            for i, q in enumerate(benchmark)]
